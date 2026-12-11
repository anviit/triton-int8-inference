import torch
from kernels.quant_linear import QuantLinear


def test_quant_linear():
    torch.manual_seed(0)

    # Shapes
    B = 2
    IN = 128
    OUT = 64

    x = torch.randn(B, IN, device="cuda", dtype=torch.float16)
    w = torch.randn(OUT, IN, device="cuda", dtype=torch.float16)

    # Baseline fp16 Linear
    linear = torch.nn.Linear(IN, OUT, bias=False).cuda().half()
    linear.weight.data.copy_(w)

    # Quantized Linear
    qlinear = QuantLinear(w)

    y_fp16 = linear(x)
    y_int8 = qlinear(x)

    torch.testing.assert_close(
        y_fp16,
        y_int8,
        rtol=2e-1,
        atol=2e-1,
    )

    print("✅ QuantLinear output matches fp16 Linear (approx)")


def test_fused_matches_unfused():
    """Fused Triton kernel must match the unfused reference on awkward shapes."""
    torch.manual_seed(1)
    for M, K, N, lead in ((1, 64, 32, ()), (1, 100, 70, ()), (5, 4096, 4096, ()),
                          (33, 130, 257, ()), (7, 96, 50, (2, 3))):
        w = torch.randn(N, K, device="cuda", dtype=torch.float16) * 0.05
        q = QuantLinear(w)
        x = torch.randn(*lead, M, K, device="cuda", dtype=torch.float16)
        fused, ref = q(x), q.forward_unfused(x)
        assert fused.shape == ref.shape == (*lead, M, N)
        rel = ((fused.float() - ref.float()).norm() / ref.float().norm()).item()
        assert rel < 2e-3, f"M={M} K={K} N={N}: rel err {rel}"
    print("✅ fused kernel matches unfused reference (M=1, ragged K/N, 3D input)")


if __name__ == "__main__":
    test_quant_linear()
    test_fused_matches_unfused()
