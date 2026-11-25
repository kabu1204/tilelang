"""Preemptive tile-granularity CPU -> Vulkan GPU handoff utilities."""

from .tile_handoff import (
    HandoffResult,
    KernelGridInfo,
    OutputTileSpec,
    PreemptiveTileHandoffExecutor,
    compile_preemptive_tile_handoff,
    inspect_kernel_grid,
    make_cpu_preemptible_prim_func,
    make_vulkan_offset_prim_func,
)

__all__ = [
    "HandoffResult",
    "KernelGridInfo",
    "OutputTileSpec",
    "PreemptiveTileHandoffExecutor",
    "compile_preemptive_tile_handoff",
    "inspect_kernel_grid",
    "make_cpu_preemptible_prim_func",
    "make_vulkan_offset_prim_func",
]
