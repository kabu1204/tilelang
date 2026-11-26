"""Backwards-compatible re-export module for preemptive CPU -> Vulkan handoff."""

from __future__ import annotations

from .analysis import (
    KernelGridInfo,
    OutputTileSpec,
    ReductionLoopInfo,
    TargetLike,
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

__all__ = [
    "AdaptiveHandoffPolicy",
    "HandoffCostModel",
    "HandoffResult",
    "KernelGridInfo",
    "MonitorTelemetry",
    "OutputTileSpec",
    "PreemptiveTileHandoffExecutor",
    "ReductionLoopInfo",
    "TargetLike",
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
]
