# triton-int8-inference

GPU-efficient LLM inference on constrained hardware — custom Triton causal attention kernel with INT8 weight-only quantization. Targets 6 GB VRAM mid-tier GPUs.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Triton](https://img.shields.io/badge/OpenAI-Triton-412991?style=flat-square)](https://github.com/openai/triton)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![CUDA](https://img.shields.io/badge/CUDA-Ampere+-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)

---

## Problem

Standard PyTorch attention materialises the full `T × T` score matrix in HBM — an O(T²) memory footprint that constrains batch size and sequence length on 6 GB GPUs. fp16 linear layers add further memory pressure at inference time, where the backward pass is never needed.

**Constraints:** single GPU (6 GB VRAM) · inference-only (no backward) · fp16 activations · causal self-attention.

---

## Optimisations

### 1. Triton Causal Attention Kernel

Blocked `QKᵀ` + online softmax + `V` accumulation in SRAM — no intermediate attention matrix written to HBM.

- Online softmax (numerically stable, single-pass)
- Causal mask applied in-kernel with no separate allocation
- Fused into one kernel dispatch — no intermediate tensors between Q@K, softmax, and @V
- Head dimension fixed at 64; block sizes tunable per hardware

### 2. Weight-Only INT8 Linear

Weights quantised to INT8 per output channel at load time; a fused Triton kernel dequantises them in registers inside the GEMM.

- ~2× weight memory reduction vs fp16 baseline (INT8 + per-row scale)
- fp16 activations preserved — no activation quantisation error
- Per-output-channel scaling: `scale = max(|W|, axis=1) / 127`

---

## Results

### Attention Kernel — Triton vs PyTorch

> Benchmarked on **RTX 4050 Laptop (6 GB VRAM, Ada Lovelace)** — the target deployment hardware.
> CUDA Events, 100 iterations, fp16.

| Batch | Heads | Seq Len | PyTorch (ms) | Triton (ms) | Speedup | VRAM: PyTorch | VRAM: Triton |
|-------|-------|---------|-------------|------------|---------|--------------|-------------|
| 1 | 4 | 128 | 0.0328 | 0.0133 | **2.46×** | 9.18 MB | 8.78 MB |
| 1 | 4 | 256 | 0.0502 | 0.0225 | **2.23×** | 10.75 MB | 9.04 MB |
| 1 | 4 | 512 | 0.1126 | 0.0563 | **2.00×** | 16.65 MB | 9.57 MB |
| 1 | 8 | 128 | 0.0399 | 0.0143 | **2.79×** | 9.83 MB | 9.04 MB |
| 1 | 8 | 256 | 0.0707 | 0.0317 | **2.23×** | 12.98 MB | 9.57 MB |
| 1 | 8 | 512 | 0.2094 | 0.0952 | **2.20×** | 24.77 MB | 10.62 MB |
| 2 | 4 | 128 | 0.0369 | 0.0133 | **2.77×** | 9.83 MB | 9.04 MB |
| 2 | 4 | 256 | 0.0758 | 0.0225 | **3.36×** | 12.98 MB | 9.57 MB |
| 2 | 4 | 512 | 0.2079 | 0.0553 | **3.76×** | 24.77 MB | 10.62 MB |
| 2 | 8 | 128 | 0.0553 | 0.0143 | **3.86×** | 11.14 MB | 9.57 MB |
| 2 | 8 | 256 | 0.1178 | 0.0317 | **3.71×** | 17.43 MB | 10.62 MB |
| 2 | 8 | 512 | 0.4710 | 0.0952 | **4.95×** | 41.03 MB | 12.71 MB |

Speedups range from **2.0× to 4.9×** (median of 1000 reps via `triton.testing.do_bench`; larger batch and sequence gain more). At B=2, H=8, seq=512: VRAM drops from **41.0 MB → 12.7 MB (3.2× reduction)** — the primary benefit at longer sequences on constrained hardware.


---

### End-to-End Mini Block — Attention + INT8 Linear (B=2, H=8, seq=256, D=64)

| Metric | PyTorch | Optimised | Delta |
|--------|---------|-----------|-------|
| Latency (GPU time, median) | 0.138 ms | 0.037 ms | **−73% (3.7× faster)** |
| Peak VRAM | 16.40 MB | 10.11 MB | **−38.3%** |

**3.7× faster (median GPU time) with 38.3% less peak VRAM** on the 6 GB RTX 4050 Laptop. (Back-to-back wall-clock timing of this tiny block is CPU-launch-bound and swings run to run, so `block_bench.py` reports `do_bench` GPU-time medians.) The VRAM drop is the attention path no longer materialising the T×T score matrix: at D=64 the linear layer's weights are only 4 KB, so INT8 weight storage contributes nothing measurable at this size.

Per-block CUDA kernel time from `profiler/profile_block.py` (single forward, after warmup; RTX 4050 Laptop):

| | PyTorch block (102.9 µs total) | Optimised block (29.2 µs total) |
|---|---|---|
| Top kernels | `triu_tril` causal mask 18.5 µs (17.9%) · `softmax` 15.9 µs (15.5%) · fp16 GEMMs 14.2 + 13.9 µs · copies 15.0 µs | **`attention_kernel` 26.0 µs (89%)** · fused `_quant_matmul_kernel` (linear) 3.2 µs (11%) |

GPU kernel time falls **3.5×** (102.9 → 29.2 µs). The Triton attention kernel is a single dispatch with no materialised T×T matrix, whereas the PyTorch path allocates and fills a full T×T mask (`triu_tril`), runs two matmuls and a softmax. The INT8 linear is one fused kernel, with no separate dequant/cast pass.

### Fused INT8 dequant + GEMM (`kernels/quant_matmul.py`)

`QuantLinear` stores weights as INT8 with a per-output-channel scale. With per-row scales, `y[m,n] = scale[n] · Σₖ x[m,k]·q[n,k]`, so the dequantisation factors out of the K-sum: the Triton kernel casts each INT8 weight tile to fp16 **in registers**, accumulates in fp32 with `tl.dot`, and applies `scale[n]` once in the epilogue. The fp16 weight matrix is never materialised, so the kernel reads **half the weight bytes** of an fp16 Linear. Tile sizes are autotuned per shape. Results (`benchmarks/quant_linear_bench.py`, median, RTX 4050 Laptop):

| Layer (in×out) | M | fp16 Linear | Unfused INT8 | **Fused INT8** | Fused vs fp16 |
|---|---|---|---|---|---|
| 2048×2048 | 1 | 0.070 ms | 0.178 ms | **0.039 ms** | **1.79×** |
| 2048×2048 | 512 | 0.196 ms | 0.338 ms | 0.176 ms | 1.11× |
| 4096×4096 | 1 | 0.220 ms | 0.857 ms | **0.130 ms** | **1.69×** |
| 4096×4096 | 16 | 0.258 ms | 0.943 ms | **0.132 ms** | **1.95×** |
| 4096×4096 | 512 | 0.663 ms | 1.357 ms | 0.727 ms | 0.91× |
| 4096×11008 | 1 | 0.518 ms | 2.295 ms | **0.334 ms** | **1.55×** |
| 4096×11008 | 512 | 1.738 ms | 3.573 ms | 1.917 ms | 0.91× |

- **Decode (M=1–16) is memory-bound**, so reading half the bytes gives **1.55–1.95× over fp16** (cuBLAS), and 4–7× over the naive unfused INT8 path.
- **Large M (prefill) is compute-bound**: the fused kernel is within ~10% of fp16 (0.91–1.11×); the memory saving doesn't buy speed there.
- Weight memory is **2× smaller** (e.g. 33.55 → 16.79 MB at 4096×4096) at **<1% relative error** vs the fp16 layer (0.9%; the kernel itself matches an exact dequantisation to 2e-4).
- `QuantLinear.forward_unfused` keeps the simple dequant-then-GEMM reference path for comparison.

---

## Why This Matters

| This system | Production equivalent |
|---|---|
| Tiled attention in SRAM | FlashAttention — used in vLLM, HuggingFace, llama.cpp |
| INT8 weight-only quantisation | GPTQ, AWQ weight-only quant for 4/8-bit inference |
| Causal mask in-kernel | Standard in all autoregressive inference engines |
| 6 GB VRAM target | RTX 4050/4060, 3060, laptop GPUs — the edge deployment reality |

---

## Model-Level Validation

The Triton attention kernel is validated on a real transformer end-to-end.

▶️ **GPT-2 Triton Inference Demo** — [`anviit/nanogpt-triton-inference`](https://github.com/anviit/nanogpt-triton-inference)

Integrates this kernel into a nanoGPT implementation and benchmarks autoregressive inference throughput and memory usage against the PyTorch baseline.

---

## Correctness

```
✅ Triton attention matches PyTorch   rtol=1e-2, atol=1e-2, fp16
✅ QuantLinear output matches fp16 Linear   rtol=2e-1, atol=2e-1 (expected for INT8)
```

---

## Project Structure

```
triton-int8-inference/
├── kernels/
│   ├── __init__.py
│   ├── triton_flash.py          # Triton causal attention kernel
│   └── quant_linear.py          # INT8 weight-only linear layer
├── models/
│   ├── __init__.py
│   └── mini_block.py            # TorchMiniBlock vs OptimizedMiniBlock
├── benchmarks/
│   ├── attention_bench.py       # Attention-only head-to-head → results/attention.json
│   ├── block_bench.py           # End-to-end block comparison
│   ├── baseline.py              # PyTorch attention standalone baseline
│   ├── test_triton_attention.py # Correctness — Triton vs PyTorch
│   ├── test_quant_linear.py     # Correctness — INT8 vs fp16 Linear
│   └── results/
│       └── attention.json       # Full benchmark results
├── profiler/
│   ├── profile_block.py         # PyTorch profiler + NVTX trace
│   └── mini_block_trace.json    # Chrome trace output
└── pyproject.toml               # pip install -e . for local imports
```

---

## Setup

```bash
pip install torch triton nvtx
pip install -e .    # makes kernels/ and models/ importable from anywhere in the repo
```

Requires a CUDA-capable NVIDIA GPU (Ampere or newer). Benchmarks run on RTX 4050 Laptop (6 GB, Ada Lovelace).

---

## Usage

```bash
# Correctness tests
python benchmarks/test_triton_attention.py   # Triton vs PyTorch attention
python benchmarks/test_quant_linear.py       # INT8 vs fp16 linear

# Benchmarks
python benchmarks/attention_bench.py         # Attention-only speedup table → results/attention.json
python benchmarks/block_bench.py             # End-to-end block comparison

# Profiling (generates Chrome trace)
python profiler/profile_block.py             # outputs profiler/mini_block_trace.json
                                             # open with chrome://tracing or perfetto.dev
```

> **Note:** First run of any Triton kernel will be slow (~10–30s) while Triton JIT-compiles and caches. Subsequent runs are fast.

---

## Design Decisions

**Why online softmax?**
Avoids materialising the full `T × T` score matrix in HBM. Each tile of scores is computed, the running max and normaliser are updated incrementally (numerically stable), and the output accumulator is corrected — identical to the core algorithm in FlashAttention (Dao et al., 2022). The profiler confirms this: `aten::triu` (causal mask allocation) appears only in the PyTorch path and consumes 11.4% of CUDA time — entirely absent from the Triton path.

**Why weight-only INT8, not activation quantisation?**
Activation quantisation requires per-token dynamic range estimation and is sensitive to outlier activations — a known problem in LLMs. Weight-only quantisation is static, cheap at runtime, and loses only ~0.5–1% accuracy on standard benchmarks while cutting weight memory by ~2× vs fp16.

**Why not fuse dequant+GEMM?**
The dequant path (`qweight.float() * scale → x.float() @ w.T`) is unfused — `aten::copy_` (18.2% of CUDA time) is the cast overhead. A production fix integrates dequant into the GEMM kernel (GPTQ-triton, Marlin), eliminating this entirely. That is the logical next step.

---

## References

- [FlashAttention: Fast and Memory-Efficient Exact Attention](https://arxiv.org/abs/2205.14135) — Dao et al., 2022
- [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323) — Frantar et al., 2022
- [Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf) — Tillet et al., 2019
