"""Preemptive tile-granularity and K-loop CPU -> Vulkan GPU handoff utilities."""

from .tile_handoff import (
    HandoffResult,
    KernelGridInfo,
    OutputTileSpec,
    PreemptiveTileHandoffExecutor,
    ReductionLoopInfo,
    compile_preemptive_tile_handoff,
    inspect_kernel_grid,
    inspect_reduction_loop,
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
    "HandoffResult",
    "KernelGridInfo",
    "OutputTileSpec",
    "PreemptiveTileHandoffExecutor",
    "ReductionLoopInfo",
    "UMABufferPair",
    "alloc_uma_tensor_pair",
    "compile_preemptive_tile_handoff",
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
