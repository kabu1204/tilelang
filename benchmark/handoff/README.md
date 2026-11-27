# Preemptive CPU -> Vulkan Handoff Benchmarks

Reproducible benchmark suite tracking the progression of single-source CPU -> Vulkan GPU preemptive handoff:

1. `bench_step1_dual_target.py`: Single-source `2048^3` GEMM throughput and accuracy comparison between CPU (`target="c"`) and Vulkan (`target="vulkan"`).
2. `bench_step2_preemptive_handoff.py`: Tile-granularity preemptive handoff split sweeps (`2048^3`, `G=1024` tiles) and live timer preemption overhead.
3. `bench_step3_kloop_uma_handoff.py`: Reduction-dimension (K-loop) mid-tile continuation, Vulkan UMA zero-copy vs staging buffers, and bursty interference tail-latency sweeps.
4. `bench_step4_adaptive_scheduler.py`: Native C++ monitor vs Python timer under GIL/CPU contention, adaptive online slowdown/SLA scheduling, break-even/small-op guards, and GPU-busy avoidance.
5. `bench_step5_multicore_handoff.py`: Multi-core CPU scaling (`1..P-cores`), outer-tile work-stealing handoff (`2048^3` UMA vs Staging), and multi-slot K-loop mid-tile preemption under P-core contention.
6. `bench_step6_low_latency_handoff.py`: Sub-0.05ms high-precision timer accuracy, zero-work Vulkan PSO warmup vs cold spike, and GIL-free atomic-stop-bit overlapped GPU continuation.
7. `bench_step7_pipeline_and_flashattn.py`: Multi-state FlashAttention K-loop continuation (`(acc_o, scores_max, logsum)`) and 17-op Transformer Block persistent UMA `HandoffPipeline` with cross-op sticky hysteresis and batched Vulkan submission.
8. `bench_step8_llm_decode_and_resident_monitor.py`: Resident C++ monitor pool overhead/precision, `head_dim=64/128` GQA FlashAttention (`fp32`/`fp16`), long-context LLM Decode (`Sq=1, 8`, `Skv=4096, 16384`) + GEMV/Skinny GEMM, and 4-layer Transformer Decode & Prefill pipelines under real OS CPU background load (P50/P95/P99).
9. `bench_step9_w4a16_llm_and_cpp_pipeline.py`: W4A16/W8A16 quantized GEMM/GEMV + mid-K-loop handoff, native C++ `HandoffPipeline` vs Python runner (`16`/`72`/`432` ops), 2-layer Qwen2.5-0.5B accuracy verification, full 24-layer Prefill TTFT & Decode TPOT/P95/P99 under real OS CPU load, and optional real `--gguf` inference via `gguf_loader.py`.
10. `bench_step10_w4a16_decode_opt_and_gguf.py`: Optimized register-unpack W4A16/W8A16 Decode GEMV kernels (`make_w4a16_gemv_kernel` / `make_w8a16_gemv_kernel`), fused Transformer ops (`llm_ops.py`, 217 ops/token), cross-pipeline zero-copy `shared_slots` UMA sharing across Prefill & Decode, and real `Qwen2.5-0.5B-Instruct-Q4_0.gguf` end-to-end generation (`--gguf` / `--download-qwen25-05b`).
11. `bench_step11_gpu_interference.py` (+ `gpu_interference.py`): Closed-loop CPU/GPU handoff under real concurrent cross-process GPU contention (`RealMPSGpuLoad` Metal/MPS, `RealVulkanGpuLoad` Vulkan compute) and dual OS CPU + GPU contention (`RealOSCpuLoad`): pipeline-level `vk_batch_scale`/`cpu_batch_scale` calibration validation, 5-phase live timeline (Idle -> OS CPU Load -> Real GPU Load -> Recovery + OS CPU Load -> Idle Return), dual-contention `gpu_fallback_mode="threshold"` vs `"cost_aware"` arbitration across Decode & Prefill, and dynamic-interference `Qwen2.5-0.5B-Instruct-Q4_0.gguf` generation.
12. `bench_step12_unified_llm_and_scaling.py` (+ `qwen2_runner.py`): Unified end-to-end LLM pipeline (`UnifiedHandoffQwen2Runner`) with contiguous-`N` loop-interchanged W8A16/W4A16 `lm_head` inside `HandoffPipeline`, two-stage Split-KV FlashDecoding (`make_split_kv_decode_attention_kernels`), multi-slot KV cache (`num_kv_slots`), real `Qwen2.5-0.5B-Instruct-Q4_0.gguf` unified throughput & dynamic interference (both lossless `W8A16` and `W4A16` `lm_head`), long-context scaling (`kv_len=128..4096`), model scale sweep (`0.5B / 1.5B / 3B`), and multi-request interleaved Prefill + Decode mixed arrival under live contention.

## Usage

```bash
source ./env.sh
python benchmark/handoff/bench_step1_dual_target.py
python benchmark/handoff/bench_step2_preemptive_handoff.py
python benchmark/handoff/bench_step3_kloop_uma_handoff.py
python benchmark/handoff/bench_step4_adaptive_scheduler.py
python benchmark/handoff/bench_step5_multicore_handoff.py
python benchmark/handoff/bench_step6_low_latency_handoff.py
python benchmark/handoff/bench_step7_pipeline_and_flashattn.py
python benchmark/handoff/bench_step8_llm_decode_and_resident_monitor.py
python benchmark/handoff/bench_step9_w4a16_llm_and_cpp_pipeline.py
python benchmark/handoff/bench_step10_w4a16_decode_opt_and_gguf.py
# Real Qwen2.5-0.5B-Instruct-Q4_0.gguf inference demo:
python benchmark/handoff/bench_step10_w4a16_decode_opt_and_gguf.py --download-qwen25-05b --max-new-tokens 48
# Closed-loop CPU/GPU handoff under real concurrent GPU & dual contention:
python benchmark/handoff/bench_step11_gpu_interference.py --download-qwen25-05b --max-new-tokens 64
# Unified LLM pipeline + long-context (kv=128..4096) + 0.5B/1.5B/3B scale sweep + multi-request mixed arrival:
python benchmark/handoff/bench_step12_unified_llm_and_scaling.py --download-qwen25-05b --max-new-tokens 64
```

Set `TILELANG_DISABLE_CACHE=1` when benchmarking fresh IR/compiler changes.
