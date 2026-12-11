"""QuantLinear (INT8 weight-only, unfused dequant) vs fp16 nn.Linear.

Reports resident weight memory, median latency and max error at realistic layer
sizes. Run from the repo root: PYTHONPATH=. python benchmarks/quant_linear_bench.py
"""
import torch
import triton.testing as tt

from kernels.quant_linear import QuantLinear


def bench(f):
    return tt.do_bench(f, warmup=100, rep=500, return_mode="median")


if __name__ == "__main__":
    torch.manual_seed(0)
    print(f"{'in x out':>12} {'M':>5} {'fp16 MB':>8} {'int8 MB':>8} {'fp16 ms':>8} "
          f"{'int8 ms':>8} {'slowdown':>8} {'rel err':>8}")
    for dim_in, dim_out in ((64, 64), (2048, 2048), (4096, 4096), (4096, 11008)):
        w = torch.randn(dim_out, dim_in, device="cuda", dtype=torch.float16) * 0.02
        lin = torch.nn.Linear(dim_in, dim_out, bias=False).cuda().half()
        lin.weight.data.copy_(w)
        q = QuantLinear(w)
        fp16_mb = w.numel() * 2 / 1e6
        int8_mb = (q.qweight.numel() + q.scale.numel() * q.scale.element_size()) / 1e6
        for M in (1, 512):
            x = torch.randn(M, dim_in, device="cuda", dtype=torch.float16)
            a, b = bench(lambda: lin(x)), bench(lambda: q(x))
            ref, out = lin(x).float(), q(x).float()
            rel = ((out - ref).norm() / ref.norm()).item()
            print(f"{dim_in:>5}x{dim_out:<6} {M:>5} {fp16_mb:>8.2f} {int8_mb:>8.2f} "
                  f"{a:>8.4f} {b:>8.4f} {b / a:>7.2f}x {rel:>8.4f}")
