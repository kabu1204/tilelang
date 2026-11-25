"""CPU-specific transformation frontends."""

from .. import _ffi_api


def LowerCPUMemoryScopes():
    """Rewrite shared and fragment memory scopes to local and drop shared barriers.

    CPU targets have no SIMT threads or hardware shared memory, so single-source
    kernels allocating ``"shared"``, ``"shared.dyn"``, or ``"local.fragment"``
    buffers and synchronizing via ``tvm_storage_sync("shared")`` are lowered
    to stack-local allocations before layout inference and tile-op lowering.

    Returns
    -------
    fpass : tvm.transform.Pass
        The result pass
    """
    return _ffi_api.LowerCPUMemoryScopes()  # type: ignore


def LowerCPUAtomics():
    """Lower tl.atomic_*_elem_op intrinsics to serial read-modify-write.

    CPU targets only: the pass rewrites scalar-path atomic intrinsics into
    plain BufferLoad/BufferStore RMW so that both CPU codegens (`c` and
    `llvm`) can consume them. Tile-region atomics are lowered separately by
    the cpu.AtomicAdd/cpu.AtomicReduce impls inside LowerTileOp.

    Returns
    -------
    fpass : tvm.transform.Pass
        The result pass
    """
    return _ffi_api.LowerCPUAtomics()  # type: ignore
