"""
End-to-end mini block benchmark: TorchMiniBlock vs OptimizedMiniBlock.

Latency is the median GPU time from triton.testing.do_bench (a back-to-back
wall-clock loop is CPU-launch-bound for a block this small and varies 1-2.5x
run to run on a laptop). Peak VRAM is measured separately.

Typical result (B=2, H=8, seq=256, D=64, RTX 4050 Laptop):
  Latency: ~0.138 ms -> ~0.037 ms  (~3.7x faster)
  VRAM:    16.40 MB  -> 10.11 MB   (-38.3%)
"""

import torch
import triton.testing
from models.mini_block import TorchMiniBlock, OptimizedMiniBlock




def benchmark(model: torch.nn.Module, x: torch.Tensor) -> tuple[float, float]:
    for _ in range(10):  # warmup (Triton JIT compile)
        model(x)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    model(x)
    torch.cuda.synchronize()
    peak_vram_mb = torch.cuda.max_memory_allocated() / 1e6

    latency_ms = triton.testing.do_bench(
        lambda: model(x), warmup=200, rep=1000, return_mode="median"
    )
    return latency_ms, peak_vram_mb


if __name__ == "__main__":
    torch.manual_seed(0)

    B, H, M, D = 2, 8, 256, 64
    x = torch.randn(B, H, M, D, device="cuda", dtype=torch.float16)

    torch_block = TorchMiniBlock(D).cuda().half()
    opt_block = OptimizedMiniBlock(D)

    torch_lat, torch_mem = benchmark(torch_block, x)
    opt_lat, opt_mem = benchmark(opt_block, x)

    latency_delta_pct = (opt_lat - torch_lat) / torch_lat * 100
    vram_delta_pct = (torch_mem - opt_mem) / torch_mem * 100
    speedup = torch_lat / opt_lat

    print("\n=== MINI BLOCK COMPARISON ===")
    print(f"  Config     : B={B}, H={H}, M={M}, D={D}")
    print(f"  PyTorch    : {torch_lat:.4f} ms | {torch_mem:.2f} MB")
    print(f"  Optimised  : {opt_lat:.4f} ms | {opt_mem:.2f} MB")
    print(f"  Latency Δ  : {latency_delta_pct:+.1f}% ({speedup:.2f}× faster)")
    print(f"  VRAM Δ     : -{vram_delta_pct:.1f}% ({torch_mem:.1f} MB → {opt_mem:.1f} MB)")
