"""QuantLinear (INT8 weight-only) vs fp16 nn.Linear.

Compares fp16 nn.Linear, the unfused INT8 reference (dequant to fp16 then GEMM) and
the fused Triton dequant+GEMM kernel. Reports resident weight memory, median
latency (triton.testing.do_bench) and relative error vs the fp16 layer.

Run from the repo root: PYTHONPATH=. python benchmarks/quant_linear_bench.py
"""
import torch
import triton.testing as tt

from kernels.quant_linear import QuantLinear


def bench(f):
    return tt.do_bench(f, warmup=100, rep=500, return_mode="median")


if __name__ == "__main__":
    torch.manual_seed(0)
    print(f"{'in x out':>12} {'M':>4} {'fp16 MB':>8} {'int8 MB':>8} {'fp16 ms':>8} "
          f"{'unfused':>8} {'fused':>8} {'fused vs fp16':>14} {'rel err':>8}")
    for dim_in, dim_out in ((2048, 2048), (4096, 4096), (4096, 11008)):
        w = torch.randn(dim_out, dim_in, device="cuda", dtype=torch.float16) * 0.02
        lin = torch.nn.Linear(dim_in, dim_out, bias=False).cuda().half()
        lin.weight.data.copy_(w)
        q = QuantLinear(w)
        fp16_mb = w.numel() * 2 / 1e6
        int8_mb = (q.qweight.numel() + q.scale.numel() * q.scale.element_size()) / 1e6
        for M in (1, 16, 512):
            x = torch.randn(M, dim_in, device="cuda", dtype=torch.float16)
            q(x)  # trigger autotune outside the timed region
            a, u, f = bench(lambda: lin(x)), bench(lambda: q.forward_unfused(x)), bench(lambda: q(x))
            ref, out = lin(x).float(), q(x).float()
            rel = ((out - ref).norm() / ref.norm()).item()
            print(f"{dim_in:>5}x{dim_out:<6} {M:>4} {fp16_mb:>8.2f} {int8_mb:>8.2f} "
                  f"{a:>8.4f} {u:>8.4f} {f:>8.4f} {a / f:>13.2f}x {rel:>8.4f}")
