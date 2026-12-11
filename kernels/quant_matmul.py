"""
Fused INT8 weight-only dequant + GEMM (Triton).

    y[m, n] = scale[n] * sum_k x[m, k] * q[n, k]

With per-output-channel scales the dequantisation factors out of the K-sum, so
the kernel only needs to cast the INT8 weight tile to fp16 *in registers* and
apply `scale[n]` once in the epilogue. The fp16 weight matrix is never
materialised in HBM, so the kernel reads half the weight bytes of an fp16
Linear. Decode (small M) is memory-bound, which is where this pays off.

x: [M, K] fp16, qweight: [N, K] int8, scale: [N] or [N, 1] fp16  ->  y: [M, N] fp16
"""

import torch
import triton
import triton.language as tl


def _configs():
    cfgs = []
    for bm in (16, 32, 64, 128):
        for bn in (32, 64, 128):
            for bk in (64, 128, 256):
                for warps in (2, 4, 8):
                    # keep tiles that fit comfortably in shared memory
                    if bm * bk * 2 + bn * bk * 3 > 98304:
                        continue
                    cfgs.append(
                        triton.Config(
                            {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk},
                            num_warps=warps,
                            num_stages=3,
                        )
                    )
    return cfgs


@triton.autotune(configs=_configs(), key=["M", "N", "K"])
@triton.jit
def _quant_matmul_kernel(
    x_ptr, q_ptr, scale_ptr, y_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_qn, stride_qk,
    stride_ym, stride_yn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    q_ptrs = q_ptr + offs_n[None, :] * stride_qn + offs_k[:, None] * stride_qk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_mask = offs_k < K - k * BLOCK_K
        x = tl.load(x_ptrs, mask=(offs_m[:, None] < M) & k_mask[None, :], other=0.0)
        q = tl.load(q_ptrs, mask=(offs_n[None, :] < N) & k_mask[:, None], other=0)
        # INT8 -> fp16 in registers; the fp16 weight never touches HBM
        acc += tl.dot(x, q.to(tl.float16))
        x_ptrs += BLOCK_K * stride_xk
        q_ptrs += BLOCK_K * stride_qk

    scale = tl.load(scale_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
    acc = acc * scale[None, :]

    y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    tl.store(y_ptrs, acc.to(tl.float16), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def quant_matmul(x: torch.Tensor, qweight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Fused dequant + GEMM. x: [..., K] fp16, qweight: [N, K] int8, scale: [N] / [N, 1]."""
    assert x.is_cuda and x.dtype == torch.float16, "x must be fp16 on CUDA"
    assert qweight.dtype == torch.int8 and qweight.ndim == 2
    lead = x.shape[:-1]
    K = x.shape[-1]
    N = qweight.shape[0]
    assert qweight.shape[1] == K

    x2 = x.reshape(-1, K)
    M = x2.shape[0]
    scale = scale.reshape(-1).contiguous()
    y = torch.empty((M, N), device=x.device, dtype=torch.float16)

    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), triton.cdiv(M, meta["BLOCK_M"]))
    _quant_matmul_kernel[grid](
        x2, qweight, scale, y,
        M, N, K,
        x2.stride(0), x2.stride(1),
        qweight.stride(0), qweight.stride(1),
        y.stride(0), y.stride(1),
    )
    return y.reshape(*lead, N)
