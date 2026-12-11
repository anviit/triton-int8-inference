"""
Weight-only INT8 quantised Linear layer.
Inference-only — no backward pass.

Quantisation scheme: per-output-channel symmetric INT8.
  scale = max(|W|, axis=1) / 127
  qweight = round(W / scale)

Forward: dequantise weights on the fly, then matmul with fp16 activations.
Weights are stored as INT8 (2x smaller than fp16, plus a small per-row scale).
Dequantisation to fp16 is NOT fused with the GEMM: it materialises a transient fp16
copy of the weight each call, so latency is slower than a plain fp16 Linear while
resident weight memory is ~2x lower. A fused dequant+GEMM kernel (Marlin,
GPTQ-triton) would recover the latency at the cost of implementation complexity.
"""

import torch
import torch.nn as nn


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
        # Dequantise: INT8 → fp16 (INT8 values are exact in fp16), then scale
        w = self.qweight.to(x.dtype) * self.scale.to(x.dtype)  # [out, in]
        return x @ w.T                                         # [..., out], fp16 GEMM
