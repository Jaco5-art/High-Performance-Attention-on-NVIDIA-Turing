# High-Performance Attention on NVIDIA Turing

**CUDA C++ · CUTLASS / CuTe · PyTorch · FlashAttention-2 · Online Softmax · GPU Profiling**

An SM75-focused attention reproduction and optimization study. The project addresses the quadratic intermediate-memory footprint and excessive memory traffic of conventional self-attention, with a focus on FP16 forward/backward workloads on resource-constrained GPUs.

## Performance objectives

The study uses the following peak speedup targets relative to PyTorch memory-efficient SDPA, with each mode compared against the same mode and input configuration.

| Workload | Forward | Backward |
|---|---:|---:|
| Non-causal attention | **1.8×** | **1.2×** |
| Causal attention | **1.6×** | **1.3×** |

These are design targets, not measured benchmark records. The benchmark script produces measured latencies and ratios separately; it does not substitute target values for measurements.

## Architecture

```mermaid
flowchart TD
    A[FP16 Q, K, V tensors] --> B[PyTorch reference / SDPA]
    A --> C[Tiled Online Softmax reference]
    A --> D[Turing CUDA extension]
    D --> E[CUDA C++ / CUTLASS / CuTe]
    E --> F[SM75 Tensor Core / shared memory / registers]
    B --> G[Output and gradient comparison]
    C --> G
    F --> G
    F --> H[CUDA Event / Nsight profiling]
    B --> H
```

The dense reference computes `softmax(QK^T / sqrt(d)) V`. The tiled reference traverses the query and key/value blocks while maintaining row maxima, normalization sums and accumulated output. This avoids materializing the complete attention score matrix in the forward algorithm. Exact dense attention still requires quadratic arithmetic in sequence length. The upstream CUDA backend fuses the principal forward operations and uses FP16 Tensor Core operands with FP32 accumulation. Backward uses recomputation rather than retaining a full probability matrix.

## Implementation scope

- Independent PyTorch dense and tiled online-softmax references, including equal-length causal masking and grouped-query attention (GQA).
- Forward output and backward gradient comparisons against a FP32 reference, including non-multiple-of-tile sequence lengths.
- FP16 latency and incremental peak allocation benchmarks across batch size, sequence length and head dimension.
- NVTX-based Nsight Systems tracing and targeted Nsight Compute profiling.
- SM75 occupancy/resource analysis and a shared-memory/tile-size optimization investigation (see [design notes](docs/kernel_analysis.md)).

The optimized CUDA kernels are provided by the [upstream Turing port](https://github.com/ssiu/flash-attention-turing); this repository contains the independent reference, integration, evaluation and analysis code. The scope is equal-length self-attention, without dropout or KV-cache decoding.

## Target environment

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 2060, 6 GB, SM75 |
| OS | WSL2 Ubuntu / Linux |
| CUDA Toolkit | 12.4 |
| PyTorch | 2.5.1 + cu124 |
| Build tools | NVCC, compatible G++, Ninja |
| Profiling | Nsight Systems, Nsight Compute, Compute Sanitizer |

Install a compatible NVIDIA host driver, Linux CUDA Toolkit and compiler first. On WSL, use the Windows host driver rather than installing a Linux display driver in WSL. Toolkit compatibility depends on the Linux distribution; check the NVIDIA support matrix.

## Setup

Run from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
export CUDA_HOME=/usr/local/cuda-12.4
export PATH="$CUDA_HOME/bin:$PATH"
# Use an installed host compiler compatible with your CUDA Toolkit.
mkdir -p third_party results
git clone --recursive https://github.com/ssiu/flash-attention-turing.git third_party/flash-attention-turing
git -C third_party/flash-attention-turing rev-parse HEAD > results/upstream_revision.txt
git -C third_party/flash-attention-turing submodule status > results/submodules.txt
MAX_JOBS=2 python -m pip install --no-build-isolation --no-deps -v ./third_party/flash-attention-turing
export PYTHONPATH="$PWD/third_party/flash-attention-turing:${PYTHONPATH:-}"
python -m scripts.check_environment
```

The upstream revision is recorded locally for repeatability. Pin the recorded commit when repeating measurements. Keep the `PYTHONPATH` export when opening a new shell.

## Correctness evaluation

The input layout is `[batch, sequence, heads, head_dim]`. Q/K/V values are shared between backends. A FP32 dense reference is used for the CUDA path; the same upstream gradient is applied to each implementation.

```bash
# CPU-only mathematical reference tests
python -m unittest discover -s tests -v

# GPU smoke test and extended correctness suite
python -m scripts.check_correctness --include-tiled
python -m scripts.check_correctness --full
```

The full CUDA matrix covers B={1,2}, N={128,129,512,1024}, D={64,96,128}, Q heads=8, KV heads={8,2}, and causal/non-causal modes (96 input configurations). Each case records output, dQ, dK and dV metrics: max absolute error, MAE, RMSE, relative L2, finite values and a screening allclose tolerance. This tolerance is not a guarantee for every input distribution; investigate failed cases rather than silently discarding them.

## Benchmark

```bash
python -m scripts.benchmark_attention
python -m scripts.benchmark_attention --full --include-naive
```

The main benchmark fixes Q heads=KV heads=8, sweeps B={1,2,4}, N={128,256,512,1024,2048,4096}, D={64,96,128}, and evaluates causal/non-causal forward and backward separately (216 configurations). CUDA Events measure each invocation after 20 warm-ups, using 100 repetitions over three rounds by default. Mean, median and P95 are written to CSV; the speedup is the median latency of forced memory-efficient SDPA divided by the target backend's median latency. Unsupported backends and OOM cases are recorded as errors instead of silently switching the baseline. The backward-only timing reuses a prebuilt graph and excludes the forward pass. Its incremental memory metric also excludes the saved forward graph, so it is not a full training memory footprint.

## GPU profiling

```bash
# System timeline (use the same shape for each backend)
nsys profile --trace=cuda,nvtx,osrt --sample=none -o results/flash_timeline \
  python -m scripts.profile_attention --backend flash --repeat 10
nsys profile --trace=cuda,nvtx,osrt --sample=none -o results/sdpa_timeline \
  python -m scripts.profile_attention --backend sdpa --repeat 10
nsys stats --report cuda_gpu_kern_sum,cuda_api_sum results/flash_timeline.nsys-rep

# Kernel analysis (verify the actual kernel name in the timeline first)
ncu --section LaunchStats --section Occupancy --section SpeedOfLight \
  --section MemoryWorkloadAnalysis --section SchedulerStats --section WarpStateStats \
  --kernel-name 'regex:flash.*fwd' --launch-count 1 -o results/flash_forward \
  python -m scripts.profile_attention --backend flash --warmup 0

# Memory safety
compute-sanitizer --tool memcheck python -m scripts.profile_attention --warmup 0
```

Open `.nsys-rep` in Nsight Systems to inspect CPU launches, GPU stream activity and synchronization. Open `.ncu-rep` in Nsight Compute to inspect registers, shared memory, occupancy, memory traffic and warp scheduling. Hardware performance counters require appropriate driver permissions. Use uninstrumented CUDA Event runs for headline latency values, not the wall-clock duration of profiler replay.

## Repository layout

```text
attention_study/    Dense/tiled attention, upstream adapter, metrics
scripts/            Environment, correctness, benchmark, profiling, occupancy
tests/             CPU numerical and gradient reference tests
docs/              Kernel design and resource analysis
results/           Output conventions for local CSVs and profiler reports
```

## References and attribution

- [FlashAttention Turing — ssiu](https://github.com/ssiu/flash-attention-turing)
- [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691)
- [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass)
- [NVIDIA Turing Tuning Guide](https://docs.nvidia.com/cuda/turing-tuning-guide/)
- [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/)
- [Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

Upstream code and its licensing terms remain with their respective authors; upstream CUDA sources are retrieved separately and are not redistributed here.
