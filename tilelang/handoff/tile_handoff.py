"""Backwards-compatible re-export module for preemptive CPU -> Vulkan handoff."""

from __future__ import annotations

from .analysis import (
    KernelGridInfo,
    OutputTileSpec,
    ReductionLoopInfo,
    StateBufferSpec,
    TargetLike,
    inspect_kernel_grid,
    inspect_reduction_loop,
)
from .executor import (
    HandoffResult,
    PreemptiveTileHandoffExecutor,
    compile_preemptive_tile_handoff,
)
from .pipeline import (
    DevicePreference,
    HandoffPipeline,
    HandoffRuntime,
    PipelineOpRecord,
    PipelineOpSpec,
    PipelineResult,
    RuntimeSnapshot,
)
from .scheduler import (
    AdaptiveHandoffPolicy,
    HandoffCostModel,
    MonitorTelemetry,
    get_cpu_hardware_info,
    get_native_monitor_stats,
    has_native_handoff_monitor,
    has_native_handoff_pool,
    warmup_native_handoff_monitor,
)
from .transforms import (
    make_cpu_kloop_multicore_preemptible_prim_func,
    make_cpu_kloop_preemptible_prim_func,
    make_cpu_multicore_preemptible_prim_func,
    make_cpu_preemptible_prim_func,
    make_vulkan_kloop_multicore_prim_func,
    make_vulkan_kloop_offset_prim_func,
    make_vulkan_offset_prim_func,
)

__all__ = [
    "AdaptiveHandoffPolicy",
    "DevicePreference",
    "HandoffCostModel",
    "HandoffPipeline",
    "HandoffResult",
    "HandoffRuntime",
    "KernelGridInfo",
    "MonitorTelemetry",
    "OutputTileSpec",
    "PipelineOpRecord",
    "PipelineOpSpec",
    "PipelineResult",
    "PreemptiveTileHandoffExecutor",
    "ReductionLoopInfo",
    "RuntimeSnapshot",
    "StateBufferSpec",
    "TargetLike",
    "compile_preemptive_tile_handoff",
    "get_cpu_hardware_info",
    "get_native_monitor_stats",
    "has_native_handoff_monitor",
    "has_native_handoff_pool",
    "inspect_kernel_grid",
    "inspect_reduction_loop",
    "make_cpu_kloop_multicore_preemptible_prim_func",
    "make_cpu_kloop_preemptible_prim_func",
    "make_cpu_multicore_preemptible_prim_func",
    "make_cpu_preemptible_prim_func",
    "make_vulkan_kloop_multicore_prim_func",
    "make_vulkan_kloop_offset_prim_func",
    "make_vulkan_offset_prim_func",
    "warmup_native_handoff_monitor",
]
