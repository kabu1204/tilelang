"""CPU dialect of ``T.Kernel``: the common launch plus CPU launch annotations."""

from __future__ import annotations

from tvm import tirx

from tilelang.language.kernel import KernelLaunchFrame, kernel_launch_factory, launch_kernel

__all__ = ["Kernel"]


@kernel_launch_factory
def Kernel(
    *blocks: int | tirx.PrimExpr,
    threads: int | list[int] | tuple[int, ...] | None = None,
    prelude: str | None = None,
) -> KernelLaunchFrame:
    """Construct a kernel launch frame for CPU: a grid of tile programs.

    The grid becomes the outer loop nest of the generated function and each
    tile program runs as a plain serial body; ``T.Parallel`` loops are lowered
    to serial loops. ``threads`` is accepted as an optional launch hint for
    single-source portability with SIMT backends and ignored when CPU
    materializes the launch (``MaterializeKernelLaunch(lower_thread_binding=False)``),
    while referencing ``T.get_thread_binding()`` in the body remains rejected at
    compile time.

    Parameters
    ----------
    *blocks : int | PrimExpr
        Grid extent along each axis (1-3 dimensions). The launch yields one
        program index per axis.
    threads : int | list[int] | tuple[int, ...], optional
        Optional SIMT thread-block hint kept for single-source portability
        and ignored on CPU.
    prelude : str, optional
        C source injected before the generated kernel, e.g. ``#include`` lines
        or helper functions.

    Examples
    --------
    .. code-block:: python

        with T.Kernel(T.ceildiv(N, 128)) as bx:
            for i in T.Parallel(128):
                ...
    """
    return launch_kernel(blocks, threads=threads, prelude=prelude)
