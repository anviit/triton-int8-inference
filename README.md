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

Weights quantised to INT8 per output channel at load time, dequantised on the fly during forward pass.

- ~4× weight memory reduction vs fp16 baseline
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
| Latency (GPU time, median) | 0.138 ms | 0.046 ms | **−66.7% (3.0× faster)** |
| Peak VRAM | 16.40 MB | 10.11 MB | **−38.3%** |

**3.0× faster (median GPU time) with 38.3% less peak VRAM** on the 6 GB RTX 4050 Laptop. (Back-to-back wall-clock timing of this tiny block is CPU-launch-bound and swings between ~1× and ~2.5× run to run, so `block_bench.py` reports `do_bench` GPU-time medians.) The VRAM drop is almost entirely the attention path no longer materialising the T×T score matrix: at D=64 the linear layer's weights are only 4 KB, so INT8 weight storage contributes nothing measurable at this size.

Per-block CUDA kernel time from `profiler/profile_block.py` (single forward, after warmup; RTX 4050 Laptop):

| | PyTorch block (102.9 µs total) | Optimised block (44.0 µs total) |
|---|---|---|
| Top kernels | `triu_tril` causal mask 18.5 µs (17.9%) · `softmax` 15.9 µs (15.5%) · fp16 GEMMs 14.2 + 13.9 µs · copies 15.0 µs | **`attention_kernel` 34.4 µs (78.2%)** · fp16 GEMM (linear) 5.5 µs (12.6%) · INT8→fp16 cast 2.1 µs (4.7%) |

GPU kernel time falls **2.3×** (102.9 → 44.0 µs). The Triton attention kernel is a single dispatch with no materialised T×T matrix, whereas the PyTorch path allocates and fills a full T×T mask (`triu_tril`), runs two matmuls and a softmax.

### INT8 weight-only Linear (`QuantLinear`)

Weights are stored as INT8 with a per-row scale and dequantised to **fp16** at call time, followed by an fp16 GEMM. The dequant is **not fused** with the GEMM, so it trades speed for memory (`benchmarks/quant_linear_bench.py`, median, RTX 4050 Laptop):

| Layer (in×out) | fp16 weights | INT8 weights | Latency vs fp16 Linear (M=1 / M=512) | Rel. error |
|---|---|---|---|---|
| 2048×2048 | 8.39 MB | 4.20 MB | 2.6× / 1.7× slower | 0.8% |
| 4096×4096 | 33.55 MB | 16.79 MB | 3.9× / 2.1× slower | 0.9% |
| 4096×11008 | 90.18 MB | 45.11 MB | 4.4× / 2.1× slower | 0.9% |

So INT8 halves resident weight memory at under 1% error, but is currently a memory feature, not a speed feature. A fused dequant+GEMM Triton kernel (as in Marlin/GPTQ-triton) is the next step to turn the 2× smaller weights into faster decode.

---|---|---|
| Top kernels | `triu_tril` causal mask 18.4 µs (17.7%) · `softmax` 16.1 µs (15.6%) · fp16 GEMMs 14.3 + 14.1 + 5.5 µs · copies 14.9 µs | **`attention_kernel` 34.6 µs (57.5%)** · `sgemm` (linear) 12.7 µs (21.2%) · INT8→float cast 7.6 µs (12.6%) |

GPU kernel time falls **1.7×** (103.7 → 60.1 µs); wall-clock latency falls ~2× because fewer kernel launches also cut CPU-side overhead. The Triton attention kernel is a single dispatch with no materialised T×T matrix, whereas the PyTorch path allocates and fills a full T×T mask (`triu_tril`), runs two matmuls and a softmax.

**Note on the INT8 linear:** weights are *stored* as INT8 (half the bytes of fp16), but `QuantLinear.forward` dequantizes them to fp32 and runs an fp32 matmul (hence `sgemm` and the cast above). So this is weight-storage compression, not an INT8 compute path, and the dequantised fp32 weight exists transiently during the forward pass.

---|---|---|
| Total GPU kernel time | 103.7 µs | 60.1 µs (**1.7× less**) |
| Attention | `triu` mask 18.4 µs + `softmax` 16.1 µs + 2 batched GEMMs ≈ 28 µs + copies | **one** `attention_kernel`: 34.6 µs (57%) |
| Linear | fp16 GEMM 14.1 µs | `ampere_sgemm` 12.7 µs (21%) + dequant cast 7.6 µs (13%) |

The Triton attention kernel is a single dispatch with no materialised T×T matrix. The PyTorch path allocates and fills a full T×T mask (`triu_tril_kernel`), runs two matmuls and a softmax, all hitting HBM repeatedly. GPU kernel time falls 1.7×; wall-clock latency falls ~2× because fewer launches also cut CPU-side overhead.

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
Activation quantisation requires per-token dynamic range estimation and is sensitive to outlier activations — a known problem in LLMs. Weight-only quantisation is static, cheap at runtime, and loses only ~0.5–1% accuracy on standard benchmarks while cutting weight memory by ~4×.

**Why not fuse dequant+GEMM?**
The dequant path (`qweight.float() * scale → x.float() @ w.T`) is unfused — `aten::copy_` (18.2% of CUDA time) is the cast overhead. A production fix integrates dequant into the GEMM kernel (GPTQ-triton, Marlin), eliminating this entirely. That is the logical next step.

---

## References

- [FlashAttention: Fast and Memory-Efficient Exact Attention](https://arxiv.org/abs/2205.14135) — Dao et al., 2022
- [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323) — Frantar et al., 2022
- [Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf) — Tillet et al., 2019
