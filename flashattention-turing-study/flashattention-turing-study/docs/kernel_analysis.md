# SM75 kernel analysis

## Work partitioning and numerical precision

For the upstream head-dimension-64 forward path, study the 128-row query tile, 128-row key/value tile and 256-thread block (8 warps). The grid maps query tiles, batch elements and query heads. For B=1, N=2048, H=8 this gives 128 blocks. Each query block traverses the relevant KV tiles; causal masking skips fully masked tiles. The MMA and memory layout are implemented in the upstream CUDA/CUTLASS code, not in the PyTorch reference.

The reference recurrence maintains m (row maximum), l (exponential sum) and u (weighted value numerator). For a score tile S and matching V:

```
m_new = max(m, rowmax(S))
alpha = exp(m - m_new)
p = exp(S - m_new)
l = alpha * l + rowsum(p)
u = alpha * u + p @ V
m = m_new
O = u / l  # after all eligible KV tiles
```

The causal reference starts from the first KV tile so each query row has a valid key before processing later tiles. GQA expands the reference KV heads mathematically, while the upstream backend consumes grouped heads directly.

## Resource analysis

The upstream forward launcher requests 65,536 bytes of dynamic shared memory and launches 256 threads per block. Turing SM75 allows up to 32 resident warps and 64 KiB shared memory per SM. Ignoring allocation granularity and other constraints, the shared-memory limit therefore allows at most one block (8 warps), or a 25% theoretical occupancy upper bound. A 32 KiB request could permit two blocks and a 50% upper bound if all other resources allow. Neither bound is an achieved-occupancy measurement.

```bash
python -m scripts.analyze_kernel_config --smem-kib 64
python -m scripts.analyze_kernel_config --smem-kib 32
# Add --registers with the observed NCU value to include a simplified register limit.
```

Inspect upstream `csrc/flash_attn/src/flash_fwd_launch_template.h`, `flash_fwd_kernel.h`, and `kernel_traits.h` to trace shared-memory addresses, layouts, reuse lifetimes and synchronization. A smaller launch allocation is only a candidate if the actual maximum accessed address, padding, alignment and all temporary buffers fit. Do not reduce the launch allocation solely based on logical tile sizes. Tile-size candidates 128x64 and 64x64 also require review of MMA layouts, thread mappings, reductions and boundary handling; they are not guaranteed drop-in replacements.

## Optimization evaluation protocol

1. Record the upstream commit and baseline configuration; create a separate experimental branch.
2. Inspect the shared-memory footprint and candidate tile layout, restricting any modification to the intended kernel specialization.
3. Recompile and check with Compute Sanitizer (memcheck, racecheck and synccheck as applicable).
4. Compare outputs and gradients using the correctness suite, including boundary and causal cases.
5. Collect uninstrumented latency and profiler metrics for the same input shapes and hardware conditions.
6. Interpret occupancy together with eligible warps, issue-slot utilization, DRAM bytes, cache behavior, stalls and duration. Higher occupancy does not imply higher throughput.

No candidate allocation is assumed safe or faster by construction. Resource estimates and performance objectives are not hardware counter measurements.

## Profiling interpretation

- Nsight Systems: examine NVTX regions, GPU kernel durations, launch count and GPU idle intervals; distinguish CPU scheduling from GPU execution.
- Nsight Compute Launch Statistics / Occupancy: inspect the real launch configuration, register count and resource limits.
- Memory Workload Analysis: compare DRAM read/write traffic for all related kernels; examine cache and shared-memory conflicts.
- Scheduler Statistics / Warp State Statistics: inspect active/eligible/issued warps and stalls; assess whether additional resident warps could hide memory latency.

Source: [upstream forward launcher](https://github.com/ssiu/flash-attention-turing/blob/main/csrc/flash_attn/src/flash_fwd_launch_template.h) and [Turing tuning guide](https://docs.nvidia.com/cuda/turing-tuning-guide/).
