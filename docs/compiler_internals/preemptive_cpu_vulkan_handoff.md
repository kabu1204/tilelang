# Preemptive CPU -> Vulkan Handoff

TileLang includes a single-source heterogeneous execution framework (`tilelang.handoff`) that starts `T.Kernel` execution on multi-core CPU and, upon preemption (contention, slowdown, stall, SLA risk, or explicit deadline), hands off remaining work mid-flight to a Vulkan GPU without dropping already-completed CPU work.

## Architecture Overview

```
@T.prim_func (single-source T.Kernel)
  │
  ├──► analysis.py          Inspect grid extents, disjoint output tile specs,
  │                         and serial K-reduction loop-carried states
  │
  ├──► transforms.py        Lower into:
  │                         1) Preemptible CPU PrimFunc (tile or mid-tile K-loop)
  │                         2) Offset-resumable Vulkan PrimFunc (tail + partial resume)
  │
  └──► executor.py / pipeline.py
         ├── CPU workers:  src/runtime/handoff_pool.cc (TLHandoffParallelFor, P-core QoS)
         ├── Watchdog:     src/runtime/handoff_monitor.cc (resident C++ thread pool,
         │                 hybrid sleep+spin timer, zero-GIL GPU overlap launch)
         ├── Zero-copy:    src/vulkan/uma_buffer.cc + uma.py (VkDeviceMemory CPU+GPU pair)
         ├── Staging DMA:  copyback.py (disjoint partial tile / band host copyback)
         └── Scheduler:    scheduler.py + pipeline.py (HandoffCostModel, Schmitt-trigger
                           HandoffRuntime hysteresis, HandoffPipeline batched UMA sync)
```

### Key Modules

| Layer | File | Responsibility |
| --- | --- | --- |
| AST Analysis | [`tilelang/handoff/analysis.py`](../../tilelang/handoff/analysis.py) | Extracts `KernelGridInfo`, `OutputTileSpec` (`row_major_2d`, `linear_1d`, `contiguous_slabs`, `full`), and multi-buffer `ReductionLoopInfo`. |
| IR Transforms | [`tilelang/handoff/transforms.py`](../../tilelang/handoff/transforms.py) | Generates single-core and multi-core work-stealing CPU (`tl_atomic_claim_tile_i32`) and offset-resumable Vulkan `PrimFunc`s. |
| Executor | [`tilelang/handoff/executor.py`](../../tilelang/handoff/executor.py) | `PreemptiveTileHandoffExecutor` and `compile_preemptive_tile_handoff`; caches parameter specs, CPU control scratchpads, `call_argv` entry pointers, and raw Vulkan FFI callables. |
| Quantized & RoPE | [`tilelang/handoff/quant.py`](../../tilelang/handoff/quant.py) | Single-source `W4A16` (`uint32` 8-nibble pack, group scales) and `W8A16` (`int8`) GEMM + contiguous-`N` loop-interchanged Decode GEMV kernels (including large-`N` `block_N=128` vocabulary schedules), `concat_w4a16_weights`, and half-split `RoPE` kernels plus packing/reference helpers. |
| Fused LLM Ops | [`tilelang/handoff/llm_ops.py`](../../tilelang/handoff/llm_ops.py) | Fused single-source Transformer kernels: tiled `RMSNorm`, `Residual+RMSNorm`, `SplitHeads+RoPE+KVAppend`, `SwiGLU`, early-skip GQA `Decode/Prefill` KV-cache FlashAttention, two-stage Split-KV FlashDecoding (`make_split_kv_decode_attention_kernels`), and multi-slot KV caching (`num_kv_slots` / `kv_slot`). |
| Staging Copyback | [`tilelang/handoff/copyback.py`](../../tilelang/handoff/copyback.py) | Disjoint tail and scattered resumed-tile host copyback for non-UMA staging modes (`prestaged` / `ondemand`). |
| Scheduler & Monitor | [`tilelang/handoff/scheduler.py`](../../tilelang/handoff/scheduler.py) | `HandoffCostModel`, `AdaptiveHandoffPolicy`, `HandoffMonitorHandle` (RAII context manager), and native pool/monitor FFI bindings. |
| Pipeline Runtime | [`tilelang/handoff/pipeline.py`](../../tilelang/handoff/pipeline.py) | `HandoffRuntime` (cross-op sticky GPU hysteresis + backoff) and `HandoffPipeline` (shared UMA slot graph via `shared_slots` / `export_uma_slots`, `calibrate(unique_executors=True)`, `calibrate_batch_scales`, aliases, C++ hot-path runner via `use_native_runner`, batched sync, dynamic scalars). |
| UMA Runtime | [`tilelang/handoff/uma.py`](../../tilelang/handoff/uma.py) & [`src/vulkan/uma_buffer.cc`](../../src/vulkan/uma_buffer.cc) | Shared `HOST_VISIBLE \| HOST_COHERENT` `VkDeviceMemory` wrapped as paired CPU `torch.Tensor` and Vulkan `TVMTensor` (`float16`/`float32`/`int8`/`uint8`/`int32`/`uint32`), plus `alloc_shared_uma_slots`. |
| Native Runtime | [`src/runtime/handoff_internal.h`](../../src/runtime/handoff_internal.h), [`src/runtime/handoff_monitor.cc`](../../src/runtime/handoff_monitor.cc), [`src/runtime/handoff_pipeline.cc`](../../src/runtime/handoff_pipeline.cc), [`src/runtime/handoff_pool.cc`](../../src/runtime/handoff_pool.cc) | Resident C++ monitor pool (`ResidentMonitorWorker`), microsecond-accurate deadline/adaptive polling, C++ `NativePipeline` hot-path runner (`call_argv` + direct Vulkan dispatch), and persistent CPU worker pool. |

---

## Execution & Preemption Modes

### 1. Outer-Tile vs. Multi-State K-Loop Continuation
- **Outer-tile handoff** (`enable_kloop_handoff=False`): Multi-core CPU workers atomically claim outer grid tiles via `tl_atomic_claim_tile_i32`. On preemption, the C++ monitor atomically sets the stop bit (`0x40000000`) on `next_tile[0]` to freeze the tail boundary `tail_start`, drains active CPU tiles, and dispatches `[tail_start, total_tiles)` to Vulkan.
- **K-loop mid-tile continuation** (`enable_kloop_handoff=True` or `"auto"`): When total grid tiles are small (e.g. decode GEMV or FlashAttention), workers checkpoint all loop-carried fragment states (such as GEMM accumulators or FlashAttention `(acc_o, scores_max, logsum)`) into per-worker partial state buffers and record `(pid, done_k)` in `worker_state`. Vulkan resumes the interrupted tiles from `k0 = done_k` alongside remaining tail tiles.

### 2. Buffer Modes (`uma`, `prestaged`, `ondemand`)
- **`use_uma=True` (Zero-Copy UMA)**: Inputs, outputs, and K-loop checkpoint buffers live in shared `UMABufferPair` memory; handoff executes without host-device DMA copies.
- **`use_prestaged=True`**: Inputs are uploaded once via `executor.prestage(...)` before CPU execution; only interrupted partial states and GPU-computed output regions are transferred.
- **Default (`ondemand`)**: Inputs are uploaded lazily only if preemption occurs (or overlapped by the C++ monitor thread on multi-core CPU runs).

### 3. GIL-Free C++ Overlap & Resident Monitor Pool
- `ResidentMonitorWorker` maintains up to `kMaxIdleMonitorWorkers = 4` warm C++ threads (`QOS_CLASS_USER_INTERACTIVE` on Apple) to eliminate per-operator `std::thread` spawn/join latency.
- On multi-core outer-tile handoff (`overlap_gpu=True`), as soon as the monitor sets the stop bit and freezes `frozen_tail`, the C++ monitor thread immediately launches the Vulkan continuation kernel on `cfg_.vk_fn` concurrently while CPU workers finish their in-flight tiles.

### 4. Cross-Op Sticky Hysteresis, Batch GPU Telemetry & Recovery (`HandoffRuntime` & `HandoffPipeline`)
- `HandoffRuntime` tracks `cpu_slowdown_ema` and `gpu_slowdown_ema` with symmetric state machines:
  - CPU state: `"cpu"` → `"gpu_sticky"` → `"cpu_probe"`
  - GPU health state: `"healthy"` → `"degraded"` → `"probe"` (with configurable `gpu_degraded_threshold`, `gpu_recovery_threshold`, exponential `gpu_cooldown_ms` → `max_gpu_cooldown_ms` backoff, `enable_gpu_recovery`, and `gpu_fallback_mode` `"threshold"` or `"cost_aware"`).
- Under sustained CPU contention, downstream operators start directly on Vulkan (`start_device="vulkan"`), deferring `sync_vulkan_uma` across consecutive UMA operators (`batch_vulkan_ops=True`) until a CPU boundary or pipeline end.
- **Batched UMA & Pipeline Calibration**: `PreemptiveTileHandoffExecutor.calibrate(..., use_uma=True)` uses tight batched Vulkan dispatch for sub-50ms UMA kernels to isolate per-op `vk_full_ms` from sync overhead, and `HandoffPipeline.calibrate(..., calibrate_batch_scales=True)` calibrates pipeline-level `vk_batch_scale` and `cpu_batch_scale` in C++ (`NativePipeline::BenchmarkBackends` / `tl.handoff.benchmark_pipeline_backends`) so multi-op batches predict true pipeline latency accurately.
- **Closed-Loop Batch GPU EMA & Bounded Probe Drain**: Both `HandoffRuntime` (Python) and `NativePipeline` (C++) accumulate expected variable GPU time across deferred Vulkan batches (`enable_batch_gpu_ema=True`) and update `gpu_slowdown_ema` at batch flush against `min_gpu_ema_vk_ms`—eliminating any oracle `gpu_busy` dependency under cross-process Metal/MPS or Vulkan contention. During `"probe"`, deferred batches flush as soon as accumulated expected GPU work reaches `min_gpu_ema_vk_ms`; under `gpu_fallback_mode="cost_aware"`, dual CPU+GPU contention only falls back when contended GPU latency exceeds contended CPU cost (`fixed + expected_var * gpu_slowdown_ema >= expected_cpu * cpu_slowdown_ema`).
- **Native Multi-Profile Health Isolation**: `HandoffRuntime` maintains independent per-profile CPU/GPU health state (`WorkloadProfileState`) across both Python and C++ `NativePipeline`. Workloads can bind explicit profile names (`HandoffPipeline(..., profile="prefill" | "decode")`, `add_op(..., profile=...)`, or `run(..., profile=...)`) or enable automatic compute-intensity bucketing (`HandoffRuntime(auto_profile=True, auto_profile_speedup_threshold=5.0, auto_profile_op_vk_ms_threshold=0.15)` / `profile="auto"`), preventing decode-triggered GPU degradation from poisoning compute-heavy prefill pipelines while sharing a single runtime and UMA command stream.
- `HandoffPipeline` compiles to a native C++ `NativePipeline` (`use_native_runner="auto"`) that dispatches `TLCPUSourceWrapper::call_argv`, monitors, and Vulkan FFI kernels across hundreds of operators with zero per-op Python loop overhead; pass `return_op_records=False` to skip per-op telemetry materialization on latency-sensitive LLM decode loops.
- `HandoffPipeline.run(..., scalars={...})` supports dynamic per-run scalar overrides (such as autoregressive decode `pos_offset` / `kv_pos` / `kv_len`) patched directly inside C++ without recompiling or rebinding UMA buffers.

---

## Usage Examples

### Single-Operator Preemptive Execution

```python
from tilelang.handoff import (
    AdaptiveHandoffPolicy,
    compile_preemptive_tile_handoff,
)

executor = compile_preemptive_tile_handoff(
    gemm_func,
    enable_kloop_handoff="auto",
    num_cpu_threads="auto",
)

uma_args = executor.prepare_uma(a_cpu, b_cpu)
policy = AdaptiveHandoffPolicy(mode="slowdown", slowdown_threshold=1.35)
executor.calibrate(*uma_args, use_uma=True)

res = executor.run(*uma_args, use_uma=True, policy=policy)
print(res.start_device, res.preempted, res.cpu_tiles, res.gpu_tiles, res.total_ms)
```

### Multi-Operator Persistent UMA Pipeline

```python
from tilelang.handoff import AdaptiveHandoffPolicy, HandoffPipeline, HandoffRuntime

runtime = HandoffRuntime(policy=AdaptiveHandoffPolicy(mode="slowdown"), batch_vulkan_ops=True)
pipe = HandoffPipeline(runtime, use_uma=True)
pipe.add_op("q_proj", ex_q, ["x", "wq"], ["q"])
pipe.add_op("attn", ex_attn, ["q", "k_cache", "v_cache"], ["attn_out"], scalars={"kv_len": 128})

pipe.prepare_uma({"x": x_cpu, "wq": wq_cpu, "k_cache": k_cpu, "v_cache": v_cpu})
pipe.calibrate(warmup=1, runs=2, scalars={"kv_len": 128})

res = pipe.run(outputs=["attn_out"], scalars={"kv_len": 129})
```

---

## Current Constraints

- **Static shapes & constant grid extents**: `inspect_kernel_grid` and buffer allocation require compile-time integer buffer shapes and constant `T.Kernel` grid extents.
- **Disjoint output tiles for partial staging**: Non-UMA partial CPU/GPU merge requires `OutputTileSpec.mode` to be `row_major_2d`, `linear_1d`, or `contiguous_slabs`; `"full"` buffers require `use_uma=True` or zero CPU tiles (`tile_split=0` / `start_device="vulkan"`).
- **K-loop structure**: Mid-tile K-loop continuation expects a pre-loop setup/state init (`T.clear` / `T.fill`), a single serial `T.Pipelined(..., num_stages=0)` or `T.serial` reduction loop, and an epilogue writing to global output buffers.
- **UMA memory flags**: `src/vulkan/uma_buffer.cc` currently requires `VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT` (non-coherent `HOST_CACHED` explicit flush/invalidate is not yet implemented).

---

## Tests and Benchmarks

```bash
source ./env.sh

# Run Vulkan codegen, preemptive handoff, and single-source CPU/Vulkan tests
python -m pytest \
  testing/python/vulkan/test_vulkan_codegen.py \
  testing/python/vulkan/test_vulkan_preemptive_handoff.py \
  testing/python/cpu/test_tilelang_cpu_dual_target.py -ra

# Run Step 1-12 reproducible handoff benchmarks (see benchmark/handoff/README.md)
python benchmark/handoff/bench_step8_llm_decode_and_resident_monitor.py
python benchmark/handoff/bench_step9_w4a16_llm_and_cpp_pipeline.py
python benchmark/handoff/bench_step10_w4a16_decode_opt_and_gguf.py
python benchmark/handoff/bench_step11_gpu_interference.py --download-qwen25-05b --max-new-tokens 64
python benchmark/handoff/bench_step12_unified_llm_and_scaling.py --download-qwen25-05b --max-new-tokens 64
```
