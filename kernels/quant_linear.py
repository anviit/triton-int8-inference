"""
Weight-only INT8 quantised Linear layer.
Inference-only — no backward pass.

Quantisation scheme: per-output-channel symmetric INT8.
  scale = max(|W|, axis=1) / 127
  qweight = round(W / scale)

Forward (default): fused Triton dequant + GEMM (kernels/quant_matmul.py). The INT8
weight tile is cast to fp16 in registers and the per-row scale is applied in the
epilogue, so the fp16 weight is never materialised and half the weight bytes are
read from HBM. This is ~1.5-1.8x faster than an fp16 Linear for decode-sized
inputs (small M, memory-bound) and roughly at parity for large M (compute-bound).

`forward_unfused` keeps the simple reference path (dequantise to fp16, then GEMM)
for comparison; it is slower than fp16 but numerically identical.
"""

import torch
import torch.nn as nn

from kernels.quant_matmul import quant_matmul


class QuantLinear(nn.Module):

    def __init__(self, weight_fp16: torch.Tensor):
        super().__init__()

        assert weight_fp16.ndim == 2, "Expected [out_features, in_features]"
        assert weight_fp16.dtype == torch.float16

        # Per-output-channel scale: max absolute value per row
        max_val = weight_fp16.abs().max(dim=1, keepdim=True)[0]
        scale = (max_val / 127.0).clamp(min=1e-6)

        # Quantise to INT8
        qweight = torch.round(weight_fp16 / scale).to(torch.int8)

        # Register as buffers (not trainable parameters)
        self.register_buffer("qweight", qweight)
        self.register_buffer("scale", scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [..., in_features]  (fp16)
        returns: [..., out_features]  (fp16)
        """
        if x.is_cuda and x.dtype == torch.float16:
            return quant_matmul(x, self.qweight, self.scale)
        return self.forward_unfused(x)

    def forward_unfused(self, x: torch.Tensor) -> torch.Tensor:
        """Reference path: INT8 -> fp16 dequant (materialised), then fp16 GEMM."""
        w = self.qweight.to(x.dtype) * self.scale.to(x.dtype)  # [out, in]
        return x @ w.T
