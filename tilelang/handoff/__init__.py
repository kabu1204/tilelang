"""Preemptive tile-granularity, K-loop, UMA, and adaptive CPU -> Vulkan GPU handoff utilities."""

from .analysis import (
    KernelGridInfo,
    OutputTileSpec,
    ReductionLoopInfo,
    StateBufferSpec,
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
    HandoffMonitorHandle,
    MonitorTelemetry,
    get_cpu_hardware_info,
    has_native_handoff_monitor,
    has_native_handoff_pool,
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
from .uma import (
    UMABufferPair,
    alloc_uma_tensor_pair,
    query_vulkan_uma_support,
    sync_vulkan_uma,
    uma_from_cpu_tensor,
)

__all__ = [
    "AdaptiveHandoffPolicy",
    "DevicePreference",
    "HandoffCostModel",
    "HandoffMonitorHandle",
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
    "UMABufferPair",
    "alloc_uma_tensor_pair",
    "compile_preemptive_tile_handoff",
    "get_cpu_hardware_info",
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
    "query_vulkan_uma_support",
    "sync_vulkan_uma",
    "uma_from_cpu_tensor",
]
