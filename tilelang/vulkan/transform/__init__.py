"""Vulkan-specific transformation frontends."""

from __future__ import annotations

from tilelang import tvm


def LowerSharedDyn():
    """Rewrite ``shared.dyn`` buffers and sync scopes to ``shared``.

    SPIR-V codegen represents workgroup shared variables as strongly-typed
    arrays, so it cannot byte-merge several allocations into a single
    ``uint8`` buffer addressed through handle aliases, and it only accepts
    ``tvm_storage_sync("shared")``. This pass gives every ``shared.dyn``
    allocation its own ``shared`` buffer var and rewrites the sync scope.

    Returns
    -------
    fpass : tvm.transform.Pass
        The result pass
    """
    return tvm.ffi.get_global_func("tl.vulkan.transform.LowerSharedDyn")()
