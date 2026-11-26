# Preemptive CPU -> Vulkan Handoff Benchmarks

Reproducible benchmark suite tracking the progression of single-source CPU -> Vulkan GPU preemptive handoff:

1. `bench_step1_dual_target.py`: Single-source `2048^3` GEMM throughput and accuracy comparison between CPU (`target="c"`) and Vulkan (`target="vulkan"`).
2. `bench_step2_preemptive_handoff.py`: Tile-granularity preemptive handoff split sweeps (`2048^3`, `G=1024` tiles) and live timer preemption overhead.
3. `bench_step3_kloop_uma_handoff.py`: Reduction-dimension (K-loop) mid-tile continuation, Vulkan UMA zero-copy vs staging buffers, and bursty interference tail-latency sweeps.
4. `bench_step4_adaptive_scheduler.py`: Native C++ monitor vs Python timer under GIL/CPU contention, adaptive online slowdown/SLA scheduling, break-even/small-op guards, and GPU-busy avoidance.

## Usage

```bash
source ./env.sh
python benchmark/handoff/bench_step1_dual_target.py
python benchmark/handoff/bench_step2_preemptive_handoff.py
python benchmark/handoff/bench_step3_kloop_uma_handoff.py
python benchmark/handoff/bench_step4_adaptive_scheduler.py
```

Set `TILELANG_DISABLE_CACHE=1` when benchmarking fresh IR/compiler changes.
