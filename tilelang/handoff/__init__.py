"""Preemptive tile-granularity, K-loop, UMA, and adaptive CPU -> Vulkan GPU handoff utilities."""

from .analysis import (
    KernelGridInfo,
    OutputTileSpec,
    ReductionLoopInfo,
    inspect_kernel_grid,
    inspect_reduction_loop,
)
from .executor import (
    HandoffResult,
    PreemptiveTileHandoffExecutor,
    compile_preemptive_tile_handoff,
)
from .scheduler import (
    AdaptiveHandoffPolicy,
    HandoffCostModel,
    HandoffMonitorHandle,
    MonitorTelemetry,
    has_native_handoff_monitor,
)
from .transforms import (
    make_cpu_kloop_preemptible_prim_func,
    make_cpu_preemptible_prim_func,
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
    "HandoffCostModel",
    "HandoffMonitorHandle",
    "HandoffResult",
    "KernelGridInfo",
    "MonitorTelemetry",
    "OutputTileSpec",
    "PreemptiveTileHandoffExecutor",
    "ReductionLoopInfo",
    "UMABufferPair",
    "alloc_uma_tensor_pair",
    "compile_preemptive_tile_handoff",
    "has_native_handoff_monitor",
    "inspect_kernel_grid",
    "inspect_reduction_loop",
    "make_cpu_kloop_preemptible_prim_func",
    "make_cpu_preemptible_prim_func",
    "make_vulkan_kloop_offset_prim_func",
    "make_vulkan_offset_prim_func",
    "query_vulkan_uma_support",
    "sync_vulkan_uma",
    "uma_from_cpu_tensor",
]
