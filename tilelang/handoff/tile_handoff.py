"""Tile-granularity preemptive CPU -> Vulkan GPU handoff transformation and executor.

Single-source ``@T.prim_func`` kernels written with ``T.Kernel(*grid, threads=...)``
are lowered into two cooperating kernels:

1. A preemptible CPU kernel that loops sequentially over ``pid in [tile_start, tile_end)``
   inside a ``tirx.While`` loop checking a volatile ``preempt_flag[0] == 0`` condition
   and recording each completed tile index in ``completed_tile[0]``.
2. An offset-resumable Vulkan kernel that binds ``blockIdx.x`` to ``remaining_tiles``
   (passed as a tiny push constant alongside ``tile_offset``), resuming seamlessly from
   global tile index ``k = completed_tile[0]`` so only ``G - k`` workgroups are
   dispatched.

On completion, only the GPU-computed suffix of each output tensor is transferred back
to host memory via ``TVMTensor._create_view`` + ``TVMTensorCopyToBytes``, preserving
CPU-completed tiles (including mid-row strips when ``k % Gx != 0``).
"""

from __future__ import annotations

import ctypes
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import tilelang
from tilelang import tvm
from tilelang.engine.lower import extrac_params
from tilelang.engine.param import KernelParam
from tilelang.jit.kernel import JITKernel
from tilelang.language.copy_op import copy as _tl_copy
from tvm import arith, ir, tirx
from tvm.target import Target

from .uma import UMABufferPair, alloc_uma_tensor_pair, sync_vulkan_uma

TargetLike = str | dict[str, object] | Target

_GRID_TAGS = ("blockIdx.x", "blockIdx.y", "blockIdx.z")
_GRID_TAG_TO_DIM = {tag: idx for idx, tag in enumerate(_GRID_TAGS)}

_DTYPE_ITEMSIZE = {
    "bool": 1,
    "int8": 1,
    "uint8": 1,
    "float8_e4m3fn": 1,
    "float8_e5m2": 1,
    "int16": 2,
    "uint16": 2,
    "float16": 2,
    "bfloat16": 2,
    "int32": 4,
    "uint32": 4,
    "float32": 4,
    "int64": 8,
    "uint64": 8,
    "float64": 8,
}


def _dtype_itemsize(dtype: str) -> int:
    key = str(dtype)
    if key in _DTYPE_ITEMSIZE:
        return _DTYPE_ITEMSIZE[key]
    return int(np.dtype(key).itemsize)


def _to_int_shape(shape: Sequence[tirx.PrimExpr]) -> tuple[int, ...]:
    dims: list[int] = []
    for dim in shape:
        if not isinstance(dim, tirx.IntImm):
            raise ValueError(f"Dynamic buffer shapes are not supported for handoff yet; got dimension {dim!r}")
        dims.append(int(dim.value))
    return tuple(dims)


@dataclass(frozen=True)
class OutputTileSpec:
    """Layout metadata describing how tiles map into a single output buffer."""

    param_idx: int
    name: str
    shape: tuple[int, ...]
    dtype: str
    itemsize: int
    total_bytes: int
    mode: Literal["row_major_2d", "linear_1d", "full"]
    tile_m: int | None
    tile_n: int | None
    gx: int
    gy: int


@dataclass(frozen=True)
class KernelGridInfo:
    """Grid and output-tile metadata extracted from a ``T.Kernel`` PrimFunc."""

    axes: tuple[str, ...]
    grid_extents: tuple[int, ...]
    total_tiles: int
    out_indices: tuple[int, ...]
    output_specs: tuple[OutputTileSpec, ...]


@dataclass(frozen=True)
class ReductionLoopInfo:
    """Metadata describing an interruptible inner serial K-reduction loop."""

    loop_var_name: str
    num_k_steps: int
    acc_name: str
    acc_shape: tuple[int, ...]
    acc_dtype: str
    acc_bytes: int


@dataclass
class HandoffResult:
    """Execution summary and outputs produced by :class:`PreemptiveTileHandoffExecutor`."""

    outputs: list[Any]
    cpu_tiles: int
    gpu_tiles: int
    total_tiles: int
    preempted: bool
    cpu_ms: float
    vk_upload_ms: float
    vk_kernel_ms: float
    vk_copyback_ms: float
    total_ms: float
    completed_k: int = 0
    total_k_steps: int = 1
    zero_copy_uma: bool = False

    @property
    def output(self) -> Any:
        """Return the sole output tensor directly, or a tuple for multi-output kernels."""
        if len(self.outputs) == 1:
            return self.outputs[0]
        return tuple(self.outputs)


@dataclass
class _GridAxis:
    dim: int
    tag: str
    loop_var: tirx.Var
    min_expr: tirx.PrimExpr
    extent: int


@dataclass
class _ParsedKernelAST:
    root_block: tirx.SBlock | None
    root_realize: tirx.SBlockRealize | None
    axes: list[_GridAxis]
    prelude_stmts: list[tirx.Stmt]
    tile_realize: tirx.SBlockRealize | None
    tile_body: tirx.Stmt


def _unwrap_kernel_ast(func: tirx.PrimFunc) -> _ParsedKernelAST:
    """Extract outer ``blockIdx.*`` loops, prelude thread-index binds, and the inner tile body."""
    body = func.body
    root_realize: tirx.SBlockRealize | None = None
    root_block: tirx.SBlock | None = None
    if isinstance(body, tirx.SBlockRealize) and body.block.name_hint == "root":
        root_realize = body
        root_block = body.block
        cur: tirx.Stmt = root_block.body
    else:
        cur = body

    axes: list[_GridAxis] = []
    seen_dims: set[int] = set()
    while isinstance(cur, tirx.For) and cur.kind == tirx.ForKind.THREAD_BINDING and cur.thread_binding is not None:
        tag = str(cur.thread_binding.thread_tag)
        if tag not in _GRID_TAG_TO_DIM:
            break
        dim = _GRID_TAG_TO_DIM[tag]
        if dim in seen_dims:
            raise ValueError(f"Duplicate grid axis {tag!r} in PrimFunc")
        if not isinstance(cur.extent, tirx.IntImm):
            raise ValueError(f"Preemptive tile handoff requires constant grid extents, got {cur.extent!r} on {tag}")
        extent_val = int(cur.extent.value)
        if extent_val <= 0:
            raise ValueError(f"Grid extent on {tag} must be positive, got {extent_val}")
        seen_dims.add(dim)
        axes.append(
            _GridAxis(
                dim=dim,
                tag=tag,
                loop_var=cur.loop_var,
                min_expr=cur.min,
                extent=extent_val,
            )
        )
        cur = cur.body

    if not axes:
        raise ValueError("PrimFunc does not contain outer blockIdx.* T.Kernel loops")

    # Expect contiguous axes starting from blockIdx.x (e.g. (x), (x, y), or (x, y, z)).
    axes_by_dim = sorted(axes, key=lambda ax: ax.dim)
    if [ax.dim for ax in axes_by_dim] != list(range(len(axes_by_dim))):
        raise ValueError(f"Expected contiguous grid axes starting at blockIdx.x, got {[ax.tag for ax in axes_by_dim]}")

    # Separate threadIdx setup binds before `tilelang_root` from the tile body itself.
    prelude_stmts: list[tirx.Stmt] = []
    tile_realize: tirx.SBlockRealize | None = None
    if isinstance(cur, tirx.SeqStmt):
        items = list(cur.seq)
        if items and isinstance(items[-1], tirx.SBlockRealize) and items[-1].block.name_hint == "tilelang_root":
            prelude_stmts = items[:-1]
            tile_realize = items[-1]
            tile_body = tile_realize.block.body
        else:
            tile_body = cur
    elif isinstance(cur, tirx.SBlockRealize) and cur.block.name_hint == "tilelang_root":
        tile_realize = cur
        tile_body = tile_realize.block.body
    else:
        tile_body = cur

    return _ParsedKernelAST(
        root_block=root_block,
        root_realize=root_realize,
        axes=axes_by_dim,
        prelude_stmts=prelude_stmts,
        tile_realize=tile_realize,
        tile_body=tile_body,
    )


def _infer_written_buffer_indices(func: tirx.PrimFunc) -> tuple[int, ...]:
    """Identify parameter indices of global buffers written inside ``func.body``."""
    data_to_param_idx: dict[Any, int] = {}
    for idx, param in enumerate(func.params):
        if param in func.buffer_map:
            data_to_param_idx[func.buffer_map[param].data] = idx

    written_idx: set[int] = set()

    def _visit(node: Any) -> None:
        if isinstance(node, tirx.BufferStore):
            idx = data_to_param_idx.get(node.buffer.data)
            if idx is not None:
                written_idx.add(idx)
        elif isinstance(node, tirx.Call) and hasattr(node.op, "name") and str(node.op.name) == "tl.region":
            if len(node.args) >= 2 and isinstance(node.args[0], tirx.BufferLoad):
                rw_mask = node.args[1]
                if isinstance(rw_mask, tirx.IntImm) and int(rw_mask.value) in (2, 3):
                    idx = data_to_param_idx.get(node.args[0].buffer.data)
                    if idx is not None:
                        written_idx.add(idx)

    tirx.stmt_functor.post_order_visit(func.body, _visit)
    return tuple(sorted(written_idx))


def _resolve_out_indices(func: tirx.PrimFunc, out_idx: Sequence[int] | int | None) -> tuple[int, ...]:
    """Resolve normalized output parameter indices from ``func.attrs['tilelang_out_idx']`` or ``out_idx``."""
    n_params = len(func.params)

    def _normalize(raw: Sequence[int] | int) -> tuple[int, ...]:
        seq = [raw] if isinstance(raw, int) else list(raw)
        norm: list[int] = []
        for idx in seq:
            i = int(idx)
            if i < 0:
                i += n_params
            if i < 0 or i >= n_params:
                raise ValueError(f"Output index {idx} out of range for {n_params} parameters")
            if func.params[i] not in func.buffer_map:
                raise ValueError(f"Output index {idx} refers to a scalar parameter, not a buffer")
            norm.append(i)
        return tuple(norm)

    attrs = func.attrs or {}
    if "tilelang_out_idx" in attrs:
        attr_out = _normalize([int(v) for v in attrs["tilelang_out_idx"]])
        if out_idx is not None:
            user_out = _normalize(out_idx)
            if user_out != attr_out:
                raise ValueError(f"out_idx={user_out} conflicts with PrimFunc tilelang_out_idx={attr_out}")
        return attr_out

    if out_idx is not None:
        return _normalize(out_idx)

    inferred = _infer_written_buffer_indices(func)
    if not inferred:
        raise ValueError("Could not determine output buffers; pass out_idx explicitly or return T.empty(...)")
    return inferred


def _collect_buffer_writes(
    stmt: tirx.Stmt,
    target_data: tirx.Var,
) -> list[tuple[list[tirx.PrimExpr], list[int] | None, dict[tirx.Var, tuple[int, int]]]]:
    """Collect ``(indices, region_extents_or_None, inner_loop_bounds)`` for writes to ``target_data``."""
    writes: list[tuple[list[tirx.PrimExpr], list[int] | None, dict[tirx.Var, tuple[int, int]]]] = []
    loop_bounds: dict[tirx.Var, tuple[int, int]] = {}

    def _walk(node: Any) -> None:
        if isinstance(node, tirx.For):
            if isinstance(node.min, tirx.IntImm) and isinstance(node.extent, tirx.IntImm):
                lo = int(node.min.value)
                hi = lo + int(node.extent.value) - 1
                loop_bounds[node.loop_var] = (lo, hi)
                try:
                    _walk(node.body)
                finally:
                    loop_bounds.pop(node.loop_var, None)
            else:
                _walk(node.body)
            return

        if isinstance(node, tirx.SBlockRealize):
            _walk(node.block.body)
            return

        if isinstance(node, tirx.SBlock):
            if node.init is not None:
                _walk(node.init)
            _walk(node.body)
            return

        if isinstance(node, tirx.SeqStmt):
            for child in node.seq:
                _walk(child)
            return

        if isinstance(node, tirx.IfThenElse):
            _walk(node.then_case)
            if node.else_case is not None:
                _walk(node.else_case)
            return

        if isinstance(node, tirx.While):
            _walk(node.body)
            return

        if isinstance(node, tirx.AttrStmt):
            _walk(node.body)
            return

        if isinstance(node, tirx.Bind):
            _visit_expr(node.value)
            return

        if isinstance(node, tirx.Evaluate):
            _visit_expr(node.value)
            return

        if isinstance(node, tirx.BufferStore):
            if node.buffer.data.same_as(target_data):
                writes.append((list(node.indices), None, dict(loop_bounds)))
            _visit_expr(node.value)
            return

    def _visit_expr(expr: tirx.PrimExpr) -> None:
        def _on_node(sub: Any) -> None:
            if (
                isinstance(sub, tirx.Call)
                and hasattr(sub.op, "name")
                and str(sub.op.name) == "tl.region"
                and len(sub.args) >= 2
                and isinstance(sub.args[0], tirx.BufferLoad)
            ):
                rw_mask = sub.args[1]
                if sub.args[0].buffer.data.same_as(target_data) and isinstance(rw_mask, tirx.IntImm) and int(rw_mask.value) in (2, 3):
                    extents: list[int] | None = []
                    for ext in sub.args[2:]:
                        if isinstance(ext, tirx.IntImm):
                            assert extents is not None
                            extents.append(int(ext.value))
                        else:
                            extents = None
                            break
                    writes.append((list(sub.args[0].indices), extents, dict(loop_bounds)))

        tirx.stmt_functor.post_order_visit(expr, _on_node)

    _walk(stmt)
    return writes


def _is_const_zero(expr: tirx.PrimExpr) -> bool:
    return isinstance(expr, tirx.IntImm) and int(expr.value) == 0


def _depends_on_var(expr: tirx.PrimExpr, var: tirx.Var) -> bool:
    found = False

    def _check(node: Any) -> None:
        nonlocal found
        if isinstance(node, tirx.Var) and node.same_as(var):
            found = True

    tirx.stmt_functor.post_order_visit(expr, _check)
    return found


def _analyze_affine_axis_step(
    analyzer: arith.Analyzer,
    expr: tirx.PrimExpr,
    axis_var: tirx.Var,
    other_grid_vars: list[tirx.Var],
    axis_extent: int,
    loop_bounds: dict[tirx.Var, tuple[int, int]],
    region_extent: int | None,
) -> tuple[bool, int | None]:
    """Check whether an output index shifts monotonically by a fixed tile step along ``axis_var``.

    Returns ``(ok, tile_step)`` where ``tile_step`` is either an integer tile size or ``None``
    when the grid axis has extent 1 and ``expr`` carries no variable dependency on ``axis_var``.
    """
    for ov in other_grid_vars:
        if _depends_on_var(expr, ov):
            return False, None

    if loop_bounds:
        # Ensure inner-loop offsets match at axis=0 and axis=1; differentiate at loop=0.
        zero_loops = {lv: tirx.IntImm(lv.dtype, 0) for lv in loop_bounds}
        base_expr = tirx.stmt_functor.substitute(expr, zero_loops)
    else:
        base_expr = expr

    val_at_0 = analyzer.simplify(tirx.stmt_functor.substitute(base_expr, {axis_var: tirx.IntImm(axis_var.dtype, 0)}))
    val_at_1 = analyzer.simplify(tirx.stmt_functor.substitute(base_expr, {axis_var: tirx.IntImm(axis_var.dtype, 1)}))
    diff = analyzer.simplify(val_at_1 - val_at_0)
    if not isinstance(diff, tirx.IntImm):
        return False, None
    step = int(diff.value)

    if step == 0:
        if axis_extent == 1:
            return True, region_extent
        return False, None
    if step < 0:
        return False, None

    # Verify linearity: f(g) == val_at_0 + g * step across g in [0, axis_extent).
    expected = val_at_0 + axis_var * tirx.IntImm(axis_var.dtype, step)
    if not _is_const_zero(analyzer.simplify(base_expr - expected)):
        return False, None

    # Verify intra-tile offset stays within [0, step).
    if region_extent is not None:
        if not _is_const_zero(val_at_0) or region_extent > step:
            return False, None
    elif loop_bounds:
        free_zero_grid = {axis_var: tirx.IntImm(axis_var.dtype, 0)}
        intra = analyzer.simplify(tirx.stmt_functor.substitute(expr, free_zero_grid))
        dom_map = {lv: arith.IntervalSet(tirx.IntImm(lv.dtype, lo), tirx.IntImm(lv.dtype, hi)) for lv, (lo, hi) in loop_bounds.items()}
        int_set = analyzer.int_set(intra, dom_map)
        min_val = int_set.min_value if hasattr(int_set, "min_value") else int_set.min()
        max_val = int_set.max_value if hasattr(int_set, "max_value") else int_set.max()
        if not isinstance(min_val, tirx.IntImm) or not isinstance(max_val, tirx.IntImm):
            return False, None
        if int(min_val.value) < 0 or int(max_val.value) >= step:
            return False, None
    else:
        if not _is_const_zero(val_at_0):
            return False, None

    return True, step


def _analyze_output_tile_spec(
    func: tirx.PrimFunc,
    param_idx: int,
    parsed: _ParsedKernelAST,
) -> OutputTileSpec:
    """Determine how tiles index an output buffer so partial DMA copyback can avoid overwriting CPU strips."""
    buf = func.buffer_map[func.params[param_idx]]
    shape = _to_int_shape(buf.shape)
    dtype = str(buf.dtype)
    itemsize = _dtype_itemsize(dtype)
    total_elems = 1
    for dim in shape:
        total_elems *= dim
    total_bytes = total_elems * itemsize

    gx = parsed.axes[0].extent if len(parsed.axes) >= 1 else 1
    gy = parsed.axes[1].extent if len(parsed.axes) >= 2 else 1

    writes = _collect_buffer_writes(parsed.tile_body, buf.data)
    analyzer = arith.Analyzer()

    if len(parsed.axes) == 1 and len(shape) == 1 and writes:
        bx_var = parsed.axes[0].loop_var
        detected_step: int | None = None
        all_ok = True
        for indices, extents, lbounds in writes:
            if len(indices) != 1:
                all_ok = False
                break
            reg_ext = extents[0] if extents is not None and len(extents) == 1 else None
            ok, step = _analyze_affine_axis_step(analyzer, indices[0], bx_var, [], gx, lbounds, reg_ext)
            if not ok or step is None:
                all_ok = False
                break
            if detected_step is None:
                detected_step = step
            elif detected_step != step:
                all_ok = False
                break
        if all_ok and detected_step is not None:
            return OutputTileSpec(
                param_idx=param_idx,
                name=str(buf.name),
                shape=shape,
                dtype=dtype,
                itemsize=itemsize,
                total_bytes=total_bytes,
                mode="linear_1d",
                tile_m=None,
                tile_n=detected_step,
                gx=gx,
                gy=1,
            )

    if len(parsed.axes) == 2 and len(shape) == 2 and writes:
        bx_var = parsed.axes[0].loop_var
        by_var = parsed.axes[1].loop_var
        detected_m: int | None = None
        detected_n: int | None = None
        all_ok = True
        for indices, extents, lbounds in writes:
            if len(indices) != 2:
                all_ok = False
                break
            reg_m = extents[0] if extents is not None and len(extents) == 2 else None
            reg_n = extents[1] if extents is not None and len(extents) == 2 else None
            ok_m, step_m = _analyze_affine_axis_step(analyzer, indices[0], by_var, [bx_var], gy, lbounds, reg_m)
            ok_n, step_n = _analyze_affine_axis_step(analyzer, indices[1], bx_var, [by_var], gx, lbounds, reg_n)
            if not ok_m or not ok_n:
                all_ok = False
                break
            if step_m is not None:
                if detected_m is None:
                    detected_m = step_m
                elif detected_m != step_m:
                    all_ok = False
                    break
            if step_n is not None:
                if detected_n is None:
                    detected_n = step_n
                elif detected_n != step_n:
                    all_ok = False
                    break
        if all_ok:
            if detected_m is None and gy == 1:
                detected_m = shape[0]
            if detected_n is None and gx == 1:
                detected_n = shape[1]
            if detected_m is not None and detected_n is not None and detected_m * gy >= shape[0] and detected_n * gx >= shape[1]:
                return OutputTileSpec(
                    param_idx=param_idx,
                    name=str(buf.name),
                    shape=shape,
                    dtype=dtype,
                    itemsize=itemsize,
                    total_bytes=total_bytes,
                    mode="row_major_2d",
                    tile_m=detected_m,
                    tile_n=detected_n,
                    gx=gx,
                    gy=gy,
                )

    return OutputTileSpec(
        param_idx=param_idx,
        name=str(buf.name),
        shape=shape,
        dtype=dtype,
        itemsize=itemsize,
        total_bytes=total_bytes,
        mode="full",
        tile_m=None,
        tile_n=None,
        gx=gx,
        gy=gy,
    )


def inspect_kernel_grid(
    func: tirx.PrimFunc,
    out_idx: Sequence[int] | int | None = None,
) -> KernelGridInfo:
    """Inspect a ``T.Kernel`` PrimFunc and return its grid and output-tile metadata."""
    parsed = _unwrap_kernel_ast(func)
    out_indices = _resolve_out_indices(func, out_idx)
    total_tiles = 1
    for ax in parsed.axes:
        total_tiles *= ax.extent
    output_specs = tuple(_analyze_output_tile_spec(func, idx, parsed) for idx in out_indices)
    return KernelGridInfo(
        axes=tuple(ax.tag for ax in parsed.axes),
        grid_extents=tuple(ax.extent for ax in parsed.axes),
        total_tiles=total_tiles,
        out_indices=out_indices,
        output_specs=output_specs,
    )


def _cast_if_needed(dtype: str, expr: tirx.PrimExpr) -> tirx.PrimExpr:
    return expr if str(expr.dtype) == str(dtype) else tirx.Cast(dtype, expr)


def _make_grid_coord_binds(
    axes: list[_GridAxis],
    pid_var: tirx.Var,
) -> tuple[list[tirx.Stmt], dict[tirx.Var, tirx.PrimExpr]]:
    """Create fresh tile coordinate ``Bind`` statements and variable substitution map for linear ``pid_var``."""
    coord_binds: list[tirx.Stmt] = []
    vmap: dict[tirx.Var, tirx.PrimExpr] = {}

    if len(axes) == 1:
        ax0 = axes[0]
        new_bx = tirx.Var(f"{ax0.loop_var.name}_tile", ax0.loop_var.dtype)
        expr_bx = pid_var if _is_const_zero(ax0.min_expr) else (pid_var + ax0.min_expr)
        coord_binds.append(tirx.Bind(new_bx, _cast_if_needed(ax0.loop_var.dtype, expr_bx)))
        vmap[ax0.loop_var] = new_bx
    elif len(axes) == 2:
        ax0, ax1 = axes
        gx = tirx.IntImm("int32", ax0.extent)
        new_by = tirx.Var(f"{ax1.loop_var.name}_tile", ax1.loop_var.dtype)
        new_bx = tirx.Var(f"{ax0.loop_var.name}_tile", ax0.loop_var.dtype)
        by_raw = tirx.floordiv(pid_var, gx)
        bx_raw = tirx.floormod(pid_var, gx)
        by_expr = by_raw if _is_const_zero(ax1.min_expr) else (by_raw + ax1.min_expr)
        bx_expr = bx_raw if _is_const_zero(ax0.min_expr) else (bx_raw + ax0.min_expr)
        coord_binds.append(tirx.Bind(new_by, _cast_if_needed(ax1.loop_var.dtype, by_expr)))
        coord_binds.append(tirx.Bind(new_bx, _cast_if_needed(ax0.loop_var.dtype, bx_expr)))
        vmap[ax0.loop_var] = new_bx
        vmap[ax1.loop_var] = new_by
    elif len(axes) == 3:
        ax0, ax1, ax2 = axes
        gx = tirx.IntImm("int32", ax0.extent)
        gy = tirx.IntImm("int32", ax1.extent)
        gxy = tirx.IntImm("int32", ax0.extent * ax1.extent)
        new_bz = tirx.Var(f"{ax2.loop_var.name}_tile", ax2.loop_var.dtype)
        new_by = tirx.Var(f"{ax1.loop_var.name}_tile", ax1.loop_var.dtype)
        new_bx = tirx.Var(f"{ax0.loop_var.name}_tile", ax0.loop_var.dtype)
        bz_raw = tirx.floordiv(pid_var, gxy)
        by_raw = tirx.floormod(tirx.floordiv(pid_var, gx), gy)
        bx_raw = tirx.floormod(pid_var, gx)
        coord_binds.append(
            tirx.Bind(new_bz, _cast_if_needed(ax2.loop_var.dtype, bz_raw if _is_const_zero(ax2.min_expr) else bz_raw + ax2.min_expr))
        )
        coord_binds.append(
            tirx.Bind(new_by, _cast_if_needed(ax1.loop_var.dtype, by_raw if _is_const_zero(ax1.min_expr) else by_raw + ax1.min_expr))
        )
        coord_binds.append(
            tirx.Bind(new_bx, _cast_if_needed(ax0.loop_var.dtype, bx_raw if _is_const_zero(ax0.min_expr) else bx_raw + ax0.min_expr))
        )
        vmap[ax0.loop_var] = new_bx
        vmap[ax1.loop_var] = new_by
        vmap[ax2.loop_var] = new_bz
    else:
        raise ValueError(f"Unsupported grid rank {len(axes)}")

    return coord_binds, vmap


def _build_guarded_linear_tile_stmt(
    parsed: _ParsedKernelAST,
    pid_var: tirx.Var,
    total_tiles: int,
) -> tirx.Stmt:
    """Substitute grid axes from linear ``pid_var`` (row-major ``pid = (bz * Gy + by) * Gx + bx``) inside a bounds guard."""
    coord_binds, vmap = _make_grid_coord_binds(parsed.axes, pid_var)
    substituted_body = tirx.stmt_functor.substitute(parsed.tile_body, vmap)
    guarded_inner = tirx.SeqStmt([*coord_binds, substituted_body])
    # Guard tile coordinates explicitly with an IfThenElse rather than T.assume so
    # SplitHostDevice accepts device-side bounds and T.copy omits inner condval branches.
    return tirx.IfThenElse(
        tirx.And(pid_var >= tirx.IntImm("int32", 0), pid_var < tirx.IntImm("int32", total_tiles)),
        guarded_inner,
        None,
    )


def _rebuild_prim_func(
    orig_func: tirx.PrimFunc,
    parsed: _ParsedKernelAST,
    new_params: list[tirx.Var],
    new_buffer_map: dict[tirx.Var, tirx.Buffer],
    outer_var: tirx.Var,
    outer_extent: tirx.PrimExpr,
    new_tile_body: tirx.Stmt,
    extra_alloc_buffers: list[tirx.Buffer],
    symbol_suffix: str,
) -> tirx.PrimFunc:
    """Reassemble outer ``blockIdx.x`` loop, ``tilelang_root`` block, and ``PrimFunc`` attributes."""
    if parsed.tile_realize is not None:
        orig_block = parsed.tile_realize.block
        new_block = tirx.SBlock(
            iter_vars=orig_block.iter_vars,
            reads=orig_block.reads,
            writes=orig_block.writes,
            name_hint=orig_block.name_hint,
            body=new_tile_body,
            init=orig_block.init,
            alloc_buffers=list(orig_block.alloc_buffers) + list(extra_alloc_buffers),
            match_buffers=orig_block.match_buffers,
            annotations=orig_block.annotations,
            span=getattr(orig_block, "span", None),
        )
        inner_core: tirx.Stmt = tirx.SBlockRealize(
            iter_values=parsed.tile_realize.iter_values,
            predicate=parsed.tile_realize.predicate,
            block=new_block,
            span=getattr(parsed.tile_realize, "span", None),
        )
    else:
        inner_core = new_tile_body

    if parsed.prelude_stmts:
        inner_body: tirx.Stmt = tirx.SeqStmt([*parsed.prelude_stmts, inner_core])
    else:
        inner_body = inner_core

    zero = tirx.IntImm("int32", 0)
    thread_iter = tirx.IterVar(
        dom=ir.Range.from_min_extent(zero, outer_extent),
        var=outer_var,
        iter_type=tirx.IterVar.ThreadIndex,
        thread_tag="blockIdx.x",
    )
    outer_for: tirx.Stmt = tirx.For(
        loop_var=outer_var,
        min=zero,
        extent=outer_extent,
        kind=tirx.ForKind.THREAD_BINDING,
        body=inner_body,
        thread_binding=thread_iter,
    )

    if parsed.root_block is not None and parsed.root_realize is not None:
        orig_root = parsed.root_block
        new_root_block = tirx.SBlock(
            iter_vars=orig_root.iter_vars,
            reads=orig_root.reads,
            writes=orig_root.writes,
            name_hint=orig_root.name_hint,
            body=outer_for,
            init=orig_root.init,
            alloc_buffers=orig_root.alloc_buffers,
            match_buffers=orig_root.match_buffers,
            annotations=orig_root.annotations,
            span=getattr(orig_root, "span", None),
        )
        new_func_body: tirx.Stmt = tirx.SBlockRealize(
            iter_values=parsed.root_realize.iter_values,
            predicate=parsed.root_realize.predicate,
            block=new_root_block,
            span=getattr(parsed.root_realize, "span", None),
        )
    else:
        new_func_body = outer_for

    orig_attrs = dict(orig_func.attrs) if orig_func.attrs is not None else {}
    orig_attrs.pop("tilelang_out_idx", None)
    orig_sym = str(orig_attrs.get("global_symbol", "kernel"))
    orig_attrs["global_symbol"] = f"{orig_sym}{symbol_suffix}"

    return tirx.PrimFunc(
        params=new_params,
        body=new_func_body,
        ret_type=orig_func.ret_type,
        buffer_map=new_buffer_map,
        attrs=ir.make_node("ir.DictAttrs", **orig_attrs) if orig_attrs else None,
        span=getattr(orig_func, "span", None),
    )


def make_cpu_preemptible_prim_func(func: tirx.PrimFunc) -> tirx.PrimFunc:
    """Transform a ``T.Kernel`` PrimFunc into a tile-preemptible CPU PrimFunc.

    Appends parameters ``(tile_start, tile_end, preempt_flag, completed_tile)`` and wraps
    the linearized tile loop in a ``tirx.While`` checking volatile ``preempt_flag[0] == 0``.
    """
    parsed = _unwrap_kernel_ast(func)
    total_tiles = 1
    for ax in parsed.axes:
        total_tiles *= ax.extent

    tile_start = tirx.Var("tile_start", "int32")
    tile_end = tirx.Var("tile_end", "int32")
    preempt_flag_handle = tirx.Var("preempt_flag_handle", "handle")
    completed_tile_handle = tirx.Var("completed_tile_handle", "handle")

    preempt_flag_buf = tirx.decl_buffer((1,), "int32", name="preempt_flag")
    completed_tile_buf = tirx.decl_buffer((1,), "int32", name="completed_tile")
    cur_tile_buf = tirx.decl_buffer((1,), "int32", name="cur_tile", scope="local")

    pid_var = tirx.Var("pid", "int32")
    guarded_tile_stmt = _build_guarded_linear_tile_stmt(parsed, pid_var, total_tiles)

    one = tirx.IntImm("int32", 1)
    zero = tirx.IntImm("int32", 0)
    while_body = tirx.SeqStmt(
        [
            tirx.Bind(pid_var, tirx.BufferLoad(cur_tile_buf, [zero])),
            guarded_tile_stmt,
            tirx.BufferStore(completed_tile_buf, pid_var + one, [zero]),
            tirx.BufferStore(cur_tile_buf, pid_var + one, [zero]),
        ]
    )
    while_cond = tirx.And(
        tirx.BufferLoad(cur_tile_buf, [zero]) < tile_end,
        tirx.BufferLoad(preempt_flag_buf, [zero]) == zero,
    )
    while_stmt = tirx.While(while_cond, while_body)

    loop_block = tirx.SeqStmt(
        [
            tirx.BufferStore(completed_tile_buf, tile_start, [zero]),
            tirx.BufferStore(cur_tile_buf, tile_start, [zero]),
            while_stmt,
        ]
    )
    vol_stmt: tirx.Stmt = tirx.AttrStmt(completed_tile_buf.data, "volatile_scope", one, loop_block)
    vol_stmt = tirx.AttrStmt(preempt_flag_buf.data, "volatile_scope", one, vol_stmt)

    new_params = list(func.params) + [tile_start, tile_end, preempt_flag_handle, completed_tile_handle]
    new_buffer_map = dict(func.buffer_map)
    new_buffer_map[preempt_flag_handle] = preempt_flag_buf
    new_buffer_map[completed_tile_handle] = completed_tile_buf

    launch_bx = tirx.Var("cpu_launch_bx", "int32")
    return _rebuild_prim_func(
        orig_func=func,
        parsed=parsed,
        new_params=new_params,
        new_buffer_map=new_buffer_map,
        outer_var=launch_bx,
        outer_extent=one,
        new_tile_body=vol_stmt,
        extra_alloc_buffers=[cur_tile_buf],
        symbol_suffix="_cpu_preemptible",
    )


def make_vulkan_offset_prim_func(func: tirx.PrimFunc) -> tirx.PrimFunc:
    """Transform a ``T.Kernel`` PrimFunc into a dynamic-offset Vulkan continuation PrimFunc.

    Appends scalar push-constant parameters ``(tile_offset, remaining_tiles)``, binding
    ``blockIdx.x`` to ``remaining_tiles`` so only ``G - k`` GPU workgroups are dispatched.
    """
    parsed = _unwrap_kernel_ast(func)
    total_tiles = 1
    for ax in parsed.axes:
        total_tiles *= ax.extent

    tile_offset = tirx.Var("tile_offset", "int32")
    remaining_tiles = tirx.Var("remaining_tiles", "int32")
    block_pid = tirx.Var("vk_block_pid", "int32")
    pid_var = tirx.Var("pid", "int32")

    guarded_tile_stmt = _build_guarded_linear_tile_stmt(parsed, pid_var, total_tiles)
    tile_body = tirx.SeqStmt([tirx.Bind(pid_var, block_pid + tile_offset), guarded_tile_stmt])

    new_params = list(func.params) + [tile_offset, remaining_tiles]
    new_buffer_map = dict(func.buffer_map)

    return _rebuild_prim_func(
        orig_func=func,
        parsed=parsed,
        new_params=new_params,
        new_buffer_map=new_buffer_map,
        outer_var=block_pid,
        outer_extent=remaining_tiles,
        new_tile_body=tile_body,
        extra_alloc_buffers=[],
        symbol_suffix="_vulkan_offset",
    )


@dataclass
class _ParsedReductionAST:
    info: ReductionLoopInfo
    acc_buf: tirx.Buffer
    pre_clear_stmts: list[tirx.Stmt]
    clear_stmt: tirx.Stmt
    mid_stmts: list[tirx.Stmt]
    k_for: tirx.For
    epilogue_stmts: list[tirx.Stmt]


def _is_zero_imm(expr: tirx.PrimExpr) -> bool:
    if isinstance(expr, tirx.IntImm):
        return int(expr.value) == 0
    if isinstance(expr, tirx.FloatImm):
        return float(expr.value) == 0.0
    return False


def _stmt_touches_buffer(stmt: tirx.Stmt, target_data: tirx.Var) -> tuple[bool, bool]:
    """Return ``(reads, writes)`` indicating how ``stmt`` accesses ``target_data``."""
    reads = False
    writes = False

    def _visit_node(node: Any) -> None:
        nonlocal reads, writes
        if isinstance(node, tirx.BufferStore):
            if node.buffer.data.same_as(target_data):
                writes = True
        elif isinstance(node, tirx.Call) and hasattr(node.op, "name") and str(node.op.name) == "tl.region":
            if len(node.args) >= 2 and isinstance(node.args[0], tirx.BufferLoad):
                load = node.args[0]
                if load.buffer.data.same_as(target_data) and isinstance(node.args[1], tirx.IntImm):
                    mask = int(node.args[1].value)
                    if mask in (1, 3):
                        reads = True
                    if mask in (2, 3):
                        writes = True
        elif isinstance(node, tirx.BufferLoad) and node.buffer.data.same_as(target_data):
            reads = True

    tirx.stmt_functor.post_order_visit(stmt, _visit_node)
    return reads, writes


def _stmt_depends_on_var(stmt: tirx.Stmt, var: tirx.Var) -> bool:
    found = False

    def _visit_node(node: Any) -> None:
        nonlocal found
        if isinstance(node, tirx.Var) and node.same_as(var):
            found = True

    tirx.stmt_functor.post_order_visit(stmt, _visit_node)
    return found


def _match_full_buffer_clear(stmt: tirx.Stmt, candidates: dict[Any, tirx.Buffer]) -> tirx.Buffer | None:
    """Match ``T.clear(acc_buf)`` lowering (``Evaluate(tl.tileop.fill(tl.region(acc[0, ...], 2, *shape), 0))``)."""
    if not isinstance(stmt, tirx.Evaluate) or not isinstance(stmt.value, tirx.Call):
        return None
    call = stmt.value
    if not hasattr(call.op, "name") or str(call.op.name) != "tl.tileop.fill" or len(call.args) != 2:
        return None
    if not _is_zero_imm(call.args[1]):
        return None
    reg = call.args[0]
    if not isinstance(reg, tirx.Call) or not hasattr(reg.op, "name") or str(reg.op.name) != "tl.region":
        return None
    if len(reg.args) < 2 or not isinstance(reg.args[0], tirx.BufferLoad):
        return None
    load = reg.args[0]
    rw_mask = reg.args[1]
    if not isinstance(rw_mask, tirx.IntImm) or int(rw_mask.value) != 2:
        return None
    buf = candidates.get(load.buffer.data)
    if buf is None or len(load.indices) != len(buf.shape) or len(reg.args) != 2 + len(buf.shape):
        return None
    if not all(_is_const_zero(idx) for idx in load.indices):
        return None
    for ext, dim in zip(reg.args[2:], buf.shape):
        if not isinstance(ext, tirx.IntImm) or not isinstance(dim, tirx.IntImm) or int(ext.value) != int(dim.value):
            return None
    return buf


def _parse_reduction_ast(parsed: _ParsedKernelAST) -> _ParsedReductionAST | None:
    """Locate ``T.clear(acc) -> serial K-loop -> epilogue`` inside ``parsed.tile_body``, or return ``None``."""
    if parsed.tile_realize is None or not isinstance(parsed.tile_body, tirx.SeqStmt):
        return None

    candidates: dict[Any, tirx.Buffer] = {}
    for buf in parsed.tile_realize.block.alloc_buffers:
        if buf.scope() in ("local.fragment", "local"):
            candidates[buf.data] = buf
    if not candidates:
        return None

    stmts = list(parsed.tile_body.seq)
    for clear_idx, stmt in enumerate(stmts):
        acc_buf = _match_full_buffer_clear(stmt, candidates)
        if acc_buf is None:
            continue

        k_loop_idx: int | None = None
        mid_mutated = False
        for idx in range(clear_idx + 1, len(stmts)):
            cand = stmts[idx]
            if (
                isinstance(cand, tirx.For)
                and cand.kind == tirx.ForKind.SERIAL
                and _is_const_zero(cand.min)
                and isinstance(cand.extent, tirx.IntImm)
                and int(cand.extent.value) > 1
            ):
                _reads, writes = _stmt_touches_buffer(cand.body, acc_buf.data)
                if writes:
                    k_loop_idx = idx
                    break
            _mid_reads, mid_writes = _stmt_touches_buffer(cand, acc_buf.data)
            if mid_writes:
                mid_mutated = True
                break

        if mid_mutated or k_loop_idx is None:
            continue

        k_for = stmts[k_loop_idx]
        assert isinstance(k_for, tirx.For)
        epilogue_stmts = stmts[k_loop_idx + 1 :]
        if not epilogue_stmts:
            continue

        epilogue_reads_acc = any(_stmt_touches_buffer(ep, acc_buf.data)[0] for ep in epilogue_stmts)
        epilogue_uses_k = any(_stmt_depends_on_var(ep, k_for.loop_var) for ep in epilogue_stmts)
        if not epilogue_reads_acc or epilogue_uses_k:
            continue

        acc_shape = _to_int_shape(acc_buf.shape)
        acc_dtype = str(acc_buf.dtype)
        acc_elems = 1
        for dim in acc_shape:
            acc_elems *= dim
        acc_bytes = acc_elems * _dtype_itemsize(acc_dtype)
        info = ReductionLoopInfo(
            loop_var_name=str(k_for.loop_var.name),
            num_k_steps=int(k_for.extent.value),
            acc_name=str(acc_buf.name),
            acc_shape=acc_shape,
            acc_dtype=acc_dtype,
            acc_bytes=acc_bytes,
        )
        return _ParsedReductionAST(
            info=info,
            acc_buf=acc_buf,
            pre_clear_stmts=stmts[:clear_idx],
            clear_stmt=stmt,
            mid_stmts=stmts[clear_idx + 1 : k_loop_idx],
            k_for=k_for,
            epilogue_stmts=epilogue_stmts,
        )

    return None


def inspect_reduction_loop(func: tirx.PrimFunc) -> ReductionLoopInfo | None:
    """Inspect a ``T.Kernel`` PrimFunc for an interruptible serial K-reduction loop."""
    parsed = _unwrap_kernel_ast(func)
    red = _parse_reduction_ast(parsed)
    return red.info if red is not None else None


def _sub_stmt_list(stmts: Sequence[tirx.Stmt], vmap: dict[tirx.Var, tirx.PrimExpr]) -> list[tirx.Stmt]:
    return [tirx.stmt_functor.substitute(s, vmap) for s in stmts]


def make_cpu_kloop_preemptible_prim_func(func: tirx.PrimFunc) -> tirx.PrimFunc:
    """Transform a reduction PrimFunc into a CPU PrimFunc preemptible mid-tile along K.

    Appends ``(partial_acc, tile_start, tile_end, k_split_tile, k_split_step, preempt_flag,
    completed_tile, completed_k)``. If preempted or stopped at ``k_split_step < Kt``, the
    active accumulator fragment is checkpointed into ``partial_acc`` for GPU continuation.
    """
    parsed = _unwrap_kernel_ast(func)
    red = _parse_reduction_ast(parsed)
    if red is None:
        raise ValueError("PrimFunc does not have an identifiable T.clear -> serial K-loop -> epilogue structure")

    total_tiles = 1
    for ax in parsed.axes:
        total_tiles *= ax.extent
    num_k = red.info.num_k_steps

    partial_acc_handle = tirx.Var("partial_acc_handle", "handle")
    tile_start = tirx.Var("tile_start", "int32")
    tile_end = tirx.Var("tile_end", "int32")
    k_split_tile = tirx.Var("k_split_tile", "int32")
    k_split_step = tirx.Var("k_split_step", "int32")
    preempt_flag_handle = tirx.Var("preempt_flag_handle", "handle")
    completed_tile_handle = tirx.Var("completed_tile_handle", "handle")
    completed_k_handle = tirx.Var("completed_k_handle", "handle")

    partial_acc_buf = tirx.decl_buffer(red.info.acc_shape, red.info.acc_dtype, name="partial_acc")
    preempt_flag_buf = tirx.decl_buffer((1,), "int32", name="preempt_flag")
    completed_tile_buf = tirx.decl_buffer((1,), "int32", name="completed_tile")
    completed_k_buf = tirx.decl_buffer((1,), "int32", name="completed_k")

    cur_tile_buf = tirx.decl_buffer((1,), "int32", name="cur_tile", scope="local")
    cur_k_buf = tirx.decl_buffer((1,), "int32", name="cur_k", scope="local")
    stop_loop_buf = tirx.decl_buffer((1,), "int32", name="stop_loop", scope="local")

    zero = tirx.IntImm("int32", 0)
    one = tirx.IntImm("int32", 1)
    kt_imm = tirx.IntImm("int32", num_k)
    gt_imm = tirx.IntImm("int32", total_tiles)

    pid_var = tirx.Var("pid", "int32")
    coord_binds, grid_vmap = _make_grid_coord_binds(parsed.axes, pid_var)

    max_k_var = tirx.Var("max_k", "int32")
    ko_var = tirx.Var("ko_tile", red.k_for.loop_var.dtype)
    k_vmap = {**grid_vmap, red.k_for.loop_var: _cast_if_needed(red.k_for.loop_var.dtype, ko_var)}
    k_body_sub = tirx.stmt_functor.substitute(red.k_for.body, k_vmap)
    guarded_k_body = tirx.IfThenElse(
        tirx.And(tirx.And(pid_var >= zero, pid_var < gt_imm), tirx.And(ko_var >= zero, ko_var < kt_imm)),
        k_body_sub,
        None,
    )
    k_while_body = tirx.SeqStmt(
        [
            tirx.Bind(ko_var, tirx.BufferLoad(cur_k_buf, [zero])),
            guarded_k_body,
            tirx.BufferStore(cur_k_buf, ko_var + one, [zero]),
        ]
    )
    k_while = tirx.While(
        tirx.And(tirx.BufferLoad(cur_k_buf, [zero]) < max_k_var, tirx.BufferLoad(preempt_flag_buf, [zero]) == zero),
        k_while_body,
    )

    done_k_var = tirx.Var("done_k", "int32")
    save_partial_stmt = tirx.Evaluate(_tl_copy(red.acc_buf, partial_acc_buf))
    finish_tile_branch = tirx.SeqStmt(
        [
            *_sub_stmt_list(red.epilogue_stmts, grid_vmap),
            tirx.BufferStore(completed_tile_buf, pid_var + one, [zero]),
            tirx.BufferStore(completed_k_buf, zero, [zero]),
            tirx.BufferStore(cur_tile_buf, pid_var + one, [zero]),
        ]
    )
    preempt_tile_branch = tirx.SeqStmt(
        [
            tirx.IfThenElse(done_k_var > zero, save_partial_stmt, None),
            tirx.BufferStore(completed_tile_buf, pid_var, [zero]),
            tirx.BufferStore(completed_k_buf, done_k_var, [zero]),
            tirx.BufferStore(stop_loop_buf, one, [zero]),
        ]
    )
    post_k_stmt = tirx.SeqStmt(
        [
            tirx.Bind(done_k_var, tirx.BufferLoad(cur_k_buf, [zero])),
            tirx.IfThenElse(done_k_var == kt_imm, finish_tile_branch, preempt_tile_branch),
        ]
    )

    active_tile_stmt = tirx.SeqStmt(
        [
            *coord_binds,
            *_sub_stmt_list(red.pre_clear_stmts, grid_vmap),
            tirx.stmt_functor.substitute(red.clear_stmt, grid_vmap),
            *_sub_stmt_list(red.mid_stmts, grid_vmap),
            tirx.BufferStore(cur_k_buf, zero, [zero]),
            tirx.Bind(max_k_var, tirx.Select(pid_var == k_split_tile, k_split_step, kt_imm)),
            k_while,
            post_k_stmt,
        ]
    )
    guarded_tile = tirx.IfThenElse(
        tirx.And(pid_var >= zero, pid_var < gt_imm),
        active_tile_stmt,
        tirx.BufferStore(cur_tile_buf, pid_var + one, [zero]),
    )

    outer_while_body = tirx.SeqStmt([tirx.Bind(pid_var, tirx.BufferLoad(cur_tile_buf, [zero])), guarded_tile])
    outer_while_cond = tirx.And(
        tirx.And(tirx.BufferLoad(cur_tile_buf, [zero]) < tile_end, tirx.BufferLoad(stop_loop_buf, [zero]) == zero),
        tirx.BufferLoad(preempt_flag_buf, [zero]) == zero,
    )
    outer_while = tirx.While(outer_while_cond, outer_while_body)

    loop_block = tirx.SeqStmt(
        [
            tirx.BufferStore(completed_tile_buf, tile_start, [zero]),
            tirx.BufferStore(completed_k_buf, zero, [zero]),
            tirx.BufferStore(cur_tile_buf, tile_start, [zero]),
            tirx.BufferStore(stop_loop_buf, zero, [zero]),
            outer_while,
        ]
    )
    vol_stmt: tirx.Stmt = tirx.AttrStmt(completed_k_buf.data, "volatile_scope", one, loop_block)
    vol_stmt = tirx.AttrStmt(completed_tile_buf.data, "volatile_scope", one, vol_stmt)
    vol_stmt = tirx.AttrStmt(preempt_flag_buf.data, "volatile_scope", one, vol_stmt)

    new_params = list(func.params) + [
        partial_acc_handle,
        tile_start,
        tile_end,
        k_split_tile,
        k_split_step,
        preempt_flag_handle,
        completed_tile_handle,
        completed_k_handle,
    ]
    new_buffer_map = dict(func.buffer_map)
    new_buffer_map[partial_acc_handle] = partial_acc_buf
    new_buffer_map[preempt_flag_handle] = preempt_flag_buf
    new_buffer_map[completed_tile_handle] = completed_tile_buf
    new_buffer_map[completed_k_handle] = completed_k_buf

    launch_bx = tirx.Var("cpu_launch_bx", "int32")
    return _rebuild_prim_func(
        orig_func=func,
        parsed=parsed,
        new_params=new_params,
        new_buffer_map=new_buffer_map,
        outer_var=launch_bx,
        outer_extent=one,
        new_tile_body=vol_stmt,
        extra_alloc_buffers=[cur_tile_buf, cur_k_buf, stop_loop_buf],
        symbol_suffix="_cpu_kloop_preemptible",
    )


def make_vulkan_kloop_offset_prim_func(func: tirx.PrimFunc) -> tirx.PrimFunc:
    """Transform a reduction PrimFunc into a Vulkan PrimFunc resumable from ``(tile_offset, k_start)``.

    Appends ``(partial_acc, tile_offset, remaining_tiles, k_start)``. For ``blockIdx.x == 0``
    when ``k_start > 0``, loads the partial accumulator fragment from ``partial_acc`` and resumes
    the reduction from step ``k_start`` instead of clearing to zero.
    """
    parsed = _unwrap_kernel_ast(func)
    red = _parse_reduction_ast(parsed)
    if red is None:
        raise ValueError("PrimFunc does not have an identifiable T.clear -> serial K-loop -> epilogue structure")

    total_tiles = 1
    for ax in parsed.axes:
        total_tiles *= ax.extent
    num_k = red.info.num_k_steps

    partial_acc_handle = tirx.Var("partial_acc_handle", "handle")
    tile_offset = tirx.Var("tile_offset", "int32")
    remaining_tiles = tirx.Var("remaining_tiles", "int32")
    k_start = tirx.Var("k_start", "int32")

    partial_acc_buf = tirx.decl_buffer(red.info.acc_shape, red.info.acc_dtype, name="partial_acc")

    block_pid = tirx.Var("vk_block_pid", "int32")
    pid_var = tirx.Var("pid", "int32")
    zero = tirx.IntImm("int32", 0)
    kt_imm = tirx.IntImm("int32", num_k)
    gt_imm = tirx.IntImm("int32", total_tiles)

    coord_binds, grid_vmap = _make_grid_coord_binds(parsed.axes, pid_var)
    load_partial_stmt = tirx.Evaluate(_tl_copy(partial_acc_buf, red.acc_buf))
    init_acc_stmt = tirx.IfThenElse(
        tirx.And(block_pid == zero, k_start > zero),
        load_partial_stmt,
        tirx.stmt_functor.substitute(red.clear_stmt, grid_vmap),
    )

    k0_var = tirx.Var("k0_start", "int32")
    ko_rel_var = tirx.Var("ko_rel", "int32")
    ko_var = tirx.Var("ko_tile", red.k_for.loop_var.dtype)
    k_vmap = {**grid_vmap, red.k_for.loop_var: _cast_if_needed(red.k_for.loop_var.dtype, ko_var)}
    k_body_sub = tirx.stmt_functor.substitute(red.k_for.body, k_vmap)
    k_for_body = tirx.SeqStmt(
        [
            tirx.Bind(ko_var, k0_var + ko_rel_var),
            tirx.IfThenElse(tirx.And(ko_var >= zero, ko_var < kt_imm), k_body_sub, None),
        ]
    )
    k_for = tirx.For(ko_rel_var, zero, kt_imm - k0_var, tirx.ForKind.SERIAL, k_for_body)

    active_tile_stmt = tirx.SeqStmt(
        [
            *coord_binds,
            *_sub_stmt_list(red.pre_clear_stmts, grid_vmap),
            init_acc_stmt,
            *_sub_stmt_list(red.mid_stmts, grid_vmap),
            tirx.Bind(k0_var, tirx.Select(block_pid == zero, k_start, zero)),
            k_for,
            *_sub_stmt_list(red.epilogue_stmts, grid_vmap),
        ]
    )
    guarded_tile = tirx.IfThenElse(
        tirx.And(pid_var >= zero, pid_var < gt_imm),
        active_tile_stmt,
        None,
    )
    tile_body = tirx.SeqStmt([tirx.Bind(pid_var, block_pid + tile_offset), guarded_tile])

    new_params = list(func.params) + [partial_acc_handle, tile_offset, remaining_tiles, k_start]
    new_buffer_map = dict(func.buffer_map)
    new_buffer_map[partial_acc_handle] = partial_acc_buf

    return _rebuild_prim_func(
        orig_func=func,
        parsed=parsed,
        new_params=new_params,
        new_buffer_map=new_buffer_map,
        outer_var=block_pid,
        outer_extent=remaining_tiles,
        new_tile_body=tile_body,
        extra_alloc_buffers=[],
        symbol_suffix="_vulkan_kloop_offset",
    )


class PreemptiveTileHandoffExecutor:
    """Runtime orchestrator that starts on CPU and hands off remaining tiles (and K-steps) to Vulkan."""

    def __init__(
        self,
        orig_func: tirx.PrimFunc,
        grid_info: KernelGridInfo,
        cpu_kernel: JITKernel,
        vulkan_kernel: JITKernel,
        vulkan_device_id: int = 0,
        reduction_info: ReductionLoopInfo | None = None,
        kloop_enabled: bool = False,
    ) -> None:
        self.orig_func = orig_func
        self.grid_info = grid_info
        self.cpu_kernel = cpu_kernel
        self.vulkan_kernel = vulkan_kernel
        self.vulkan_device_id = vulkan_device_id
        self.vulkan_device = tvm.vulkan(vulkan_device_id)
        self.reduction_info = reduction_info
        self.kloop_enabled = bool(kloop_enabled)
        if self.kloop_enabled and self.reduction_info is None:
            raise ValueError("kloop_enabled=True requires a non-None reduction_info")

        self._orig_params: list[KernelParam] = extrac_params(orig_func)
        self._out_idx_set: set[int] = set(grid_info.out_indices)
        self._out_spec_by_idx: dict[int, OutputTileSpec] = {spec.param_idx: spec for spec in grid_info.output_specs}
        self._vk_tensors: dict[int, Any] = {}
        self._band_staging: dict[tuple[tuple[int, ...], str], Any] = {}
        self._prestaged: bool = False
        self._partial_acc_cpu: Any = None
        self._partial_acc_vk: Any = None
        self._uma_pairs: dict[int, UMABufferPair] = {}
        self._uma_full_args: list[Any] | None = None
        self._partial_acc_uma: UMABufferPair | None = None
        self._uma_prepared: bool = False

    def _unpack_call_args(self, args: tuple[Any, ...]) -> tuple[list[Any], list[Any]]:
        """Accept either full params ``(inputs + outputs)`` or input-only arguments."""
        import torch

        n_total = len(self._orig_params)
        n_outs = len(self.grid_info.out_indices)
        n_inputs = n_total - n_outs

        if len(args) == n_total:
            full_args = list(args)
        elif len(args) == n_inputs:
            full_args = [None] * n_total
            in_cursor = 0
            for idx, _kparam in enumerate(self._orig_params):
                if idx in self._out_idx_set:
                    spec = self._out_spec_by_idx[idx]
                    torch_dtype = getattr(torch, spec.dtype)
                    full_args[idx] = torch.empty(spec.shape, dtype=torch_dtype, device="cpu")
                else:
                    full_args[idx] = args[in_cursor]
                    in_cursor += 1
        else:
            raise ValueError(f"Expected {n_inputs} input args (or {n_total} full args including outputs), got {len(args)}")

        for idx, kparam in enumerate(self._orig_params):
            if not kparam.is_scalar():
                tensor = full_args[idx]
                if not isinstance(tensor, torch.Tensor):
                    raise TypeError(f"Buffer argument at index {idx} must be a torch.Tensor, got {type(tensor)}")
                if tensor.device.type != "cpu":
                    raise ValueError(f"Expected CPU torch.Tensor at argument index {idx}, got device {tensor.device}")
                if not tensor.is_contiguous():
                    raise ValueError(f"Buffer argument at index {idx} must be contiguous")

        outputs = [full_args[idx] for idx in self.grid_info.out_indices]
        return full_args, outputs

    def _ensure_vk_tensors(self, full_args: Sequence[Any]) -> None:
        """Allocate persistent Vulkan ``TVMTensor`` buffers once per parameter layout."""
        for idx, kparam in enumerate(self._orig_params):
            if kparam.is_scalar():
                continue
            shape = _to_int_shape(self.orig_func.buffer_map[self.orig_func.params[idx]].shape)
            dtype = str(self.orig_func.buffer_map[self.orig_func.params[idx]].dtype)
            existing = self._vk_tensors.get(idx)
            if existing is not None and tuple(existing.shape) == shape and str(existing.dtype) == dtype:
                continue
            self._vk_tensors[idx] = tvm.runtime.empty(shape, dtype, self.vulkan_device)

    def _ensure_partial_acc_staging(self) -> None:
        """Allocate persistent host + Vulkan partial-accumulator scratchpad for K-loop staging handoff."""
        import torch

        if not self.kloop_enabled:
            return
        assert self.reduction_info is not None
        if self._partial_acc_cpu is None:
            torch_dtype = getattr(torch, self.reduction_info.acc_dtype)
            self._partial_acc_cpu = torch.empty(self.reduction_info.acc_shape, dtype=torch_dtype, device="cpu")
        if self._partial_acc_vk is None:
            self._partial_acc_vk = tvm.runtime.empty(
                self.reduction_info.acc_shape,
                self.reduction_info.acc_dtype,
                self.vulkan_device,
            )

    def _upload_inputs_to_vulkan(self, full_args: Sequence[Any]) -> float:
        """Upload all non-output tensor arguments from host memory to Vulkan device buffers."""
        t0 = time.perf_counter()
        self._ensure_vk_tensors(full_args)
        self._ensure_partial_acc_staging()
        for idx, kparam in enumerate(self._orig_params):
            if kparam.is_scalar() or idx in self._out_idx_set:
                continue
            cpu_tensor = full_args[idx]
            nbytes = int(cpu_tensor.numel() * cpu_tensor.element_size())
            if nbytes > 0:
                tvm.runtime._ffi_api.TVMTensorCopyFromBytes(
                    self._vk_tensors[idx],
                    ctypes.c_void_p(cpu_tensor.data_ptr()),
                    nbytes,
                )
        self.vulkan_device.sync()
        return (time.perf_counter() - t0) * 1000.0

    def prestage(self, *args: Any) -> float:
        """Pre-allocate Vulkan buffers and upload input tensors ahead of preemptive handoff."""
        if not self.vulkan_device.exist:
            raise RuntimeError("Vulkan device is not available for prestaging")
        full_args, _ = self._unpack_call_args(args)
        upload_ms = self._upload_inputs_to_vulkan(full_args)
        self._prestaged = True
        return upload_ms

    def prepare_uma(self, *args: Any) -> list[Any]:
        """Allocate zero-copy Vulkan UMA shared buffers and populate input tensors.

        Returns the full list of CPU-mapped ``torch.Tensor`` (and scalar) arguments backed
        directly by shared physical memory so subsequent ``executor.run(*uma_args, use_uma=True)``
        calls run with zero upload or copyback DMA.
        """
        if not self.vulkan_device.exist:
            raise RuntimeError(f"Vulkan device {self.vulkan_device_id} is not available for UMA allocation")
        full_args, _ = self._unpack_call_args(args)
        uma_full_args: list[Any] = [None] * len(self._orig_params)

        for idx, kparam in enumerate(self._orig_params):
            if kparam.is_scalar():
                uma_full_args[idx] = full_args[idx]
                continue
            buf = self.orig_func.buffer_map[self.orig_func.params[idx]]
            shape = _to_int_shape(buf.shape)
            dtype = str(buf.dtype)
            pair = self._uma_pairs.get(idx)
            if pair is None or pair.shape != shape or pair.dtype != dtype:
                pair = alloc_uma_tensor_pair(shape, dtype, device_id=self.vulkan_device_id)
                self._uma_pairs[idx] = pair
            if idx not in self._out_idx_set and pair.cpu_tensor.data_ptr() != full_args[idx].data_ptr():
                pair.cpu_tensor.copy_(full_args[idx])
            uma_full_args[idx] = pair.cpu_tensor

        if self.kloop_enabled and self._partial_acc_uma is None:
            assert self.reduction_info is not None
            self._partial_acc_uma = alloc_uma_tensor_pair(
                self.reduction_info.acc_shape,
                self.reduction_info.acc_dtype,
                device_id=self.vulkan_device_id,
            )

        self._uma_full_args = uma_full_args
        self._uma_prepared = True
        return list(uma_full_args)

    def _get_band_staging(self, shape: tuple[int, int], torch_dtype: Any) -> Any:
        import torch

        key = (shape, str(torch_dtype))
        buf = self._band_staging.get(key)
        if buf is None:
            buf = torch.empty(shape, dtype=torch_dtype, device="cpu")
            self._band_staging[key] = buf
        return buf

    def _copyback_output_tail(
        self,
        spec: OutputTileSpec,
        cpu_tensor: Any,
        vk_tensor: Any,
        k: int,
        total_tiles: int,
    ) -> None:
        """Copy only GPU-written regions ``[k, total_tiles)`` back to ``cpu_tensor``."""
        if k >= total_tiles or spec.total_bytes == 0:
            return

        if k <= 0 or spec.mode == "full":
            if 0 < k < total_tiles and spec.mode == "full":
                raise RuntimeError(
                    f"Output buffer {spec.name!r} uses non-disjoint or unsupported tile indexing ({spec.mode}); "
                    "cannot safely perform partial CPU/GPU merge without clobbering CPU-completed tiles"
                )
            tvm.runtime._ffi_api.TVMTensorCopyToBytes(
                vk_tensor,
                ctypes.c_void_p(cpu_tensor.data_ptr()),
                spec.total_bytes,
            )
            return

        if spec.mode == "linear_1d":
            assert spec.tile_n is not None
            elem_start = min(k * spec.tile_n, spec.shape[0])
            if elem_start >= spec.shape[0]:
                return
            byte_offset = elem_start * spec.itemsize
            nbytes = spec.total_bytes - byte_offset
            view = vk_tensor._create_view((spec.shape[0] - elem_start,), spec.dtype, byte_offset)
            tvm.runtime._ffi_api.TVMTensorCopyToBytes(
                view,
                ctypes.c_void_p(cpu_tensor.data_ptr() + byte_offset),
                nbytes,
            )
            return

        # spec.mode == "row_major_2d"
        assert spec.tile_m is not None and spec.tile_n is not None
        rows, cols = spec.shape
        gx = spec.gx
        r0 = k // gx
        c0 = k % gx
        row_start = min(r0 * spec.tile_m, rows)
        if row_start >= rows:
            return
        row_stride_bytes = cols * spec.itemsize

        if c0 == 0:
            tail_rows = rows - row_start
            byte_offset = row_start * row_stride_bytes
            nbytes = tail_rows * row_stride_bytes
            view = vk_tensor._create_view((tail_rows, cols), spec.dtype, byte_offset)
            tvm.runtime._ffi_api.TVMTensorCopyToBytes(
                view,
                ctypes.c_void_p(cpu_tensor.data_ptr() + byte_offset),
                nbytes,
            )
            return

        row_end = min((r0 + 1) * spec.tile_m, rows)
        band_rows = row_end - row_start
        col_start = c0 * spec.tile_n

        # Copy the split row-band once into a small host staging buffer and slice only
        # columns >= col_start so CPU-completed columns [0, col_start) remain intact.
        if band_rows > 0 and col_start < cols:
            band_offset = row_start * row_stride_bytes
            band_bytes = band_rows * row_stride_bytes
            band_view = vk_tensor._create_view((band_rows, cols), spec.dtype, band_offset)
            band_buf = self._get_band_staging((band_rows, cols), cpu_tensor.dtype)
            tvm.runtime._ffi_api.TVMTensorCopyToBytes(
                band_view,
                ctypes.c_void_p(band_buf.data_ptr()),
                band_bytes,
            )
            cpu_tensor[row_start:row_end, col_start:cols].copy_(band_buf[:, col_start:cols])

        if row_end < rows:
            tail_rows = rows - row_end
            tail_offset = row_end * row_stride_bytes
            tail_bytes = tail_rows * row_stride_bytes
            tail_view = vk_tensor._create_view((tail_rows, cols), spec.dtype, tail_offset)
            tvm.runtime._ffi_api.TVMTensorCopyToBytes(
                tail_view,
                ctypes.c_void_p(cpu_tensor.data_ptr() + tail_offset),
                tail_bytes,
            )

    def _resolve_kloop_schedule(
        self,
        total_tiles: int,
        tile_split: int | None,
        k_split: int | None,
    ) -> tuple[int, int, int]:
        """Resolve ``(cpu_tile_end, k_split_tile, k_split_step)`` for K-loop handoff."""
        assert self.reduction_info is not None
        num_k = self.reduction_info.num_k_steps
        if k_split is None:
            return (total_tiles if tile_split is None else int(tile_split)), -1, num_k

        k_val = int(k_split)
        if k_val < 0 or k_val > num_k:
            raise ValueError(f"k_split must be in [0, {num_k}], got {k_split}")

        split_tile = 0 if tile_split is None else int(tile_split)
        if k_val == 0:
            return split_tile, -1, num_k
        if k_val == num_k:
            return min(total_tiles, split_tile + 1), -1, num_k
        if split_tile >= total_tiles:
            raise ValueError(f"k_split={k_val} requires tile_split < {total_tiles}, got tile_split={split_tile}")
        return split_tile + 1, split_tile, k_val

    def _prepare_uma_run_args(self, args: tuple[Any, ...]) -> tuple[list[Any], list[Any], list[tuple[int, Any]]]:
        """Resolve UMA full arguments; only external non-UMA output buffers trigger host copyback."""
        if not args:
            if not self._uma_prepared or self._uma_full_args is None:
                raise RuntimeError("use_uma=True with no positional args requires calling prepare_uma(...) first")
            full_args = list(self._uma_full_args)
            outputs = [full_args[idx] for idx in self.grid_info.out_indices]
            return full_args, outputs, []

        caller_args, caller_outputs = self._unpack_call_args(args)
        uma_full_args = self.prepare_uma(*caller_args)
        external_outputs: list[tuple[int, Any]] = []
        for idx in self.grid_info.out_indices:
            if caller_args[idx].data_ptr() != uma_full_args[idx].data_ptr():
                external_outputs.append((idx, caller_args[idx]))
        outputs = caller_outputs if external_outputs else [uma_full_args[idx] for idx in self.grid_info.out_indices]
        return uma_full_args, outputs, external_outputs

    def run(
        self,
        *args: Any,
        tile_split: int | None = None,
        k_split: int | None = None,
        preempt_after_ms: float | None = None,
        preempt_flag: Any = None,
        use_prestaged: bool = False,
        use_uma: bool = False,
    ) -> HandoffResult:
        """Execute tiles ``[0, ...)`` on CPU until preempted or split, then finish remaining work on Vulkan."""
        import torch

        t_total0 = time.perf_counter()
        total_tiles = self.grid_info.total_tiles

        if use_uma and use_prestaged:
            raise ValueError("use_uma and use_prestaged are mutually exclusive")
        if k_split is not None and not self.kloop_enabled:
            raise ValueError("k_split requires enable_kloop_handoff=True during compile_preemptive_tile_handoff")
        if tile_split is not None and (tile_split < 0 or tile_split > total_tiles):
            raise ValueError(f"tile_split must be in [0, {total_tiles}], got {tile_split}")
        if use_prestaged and not self._prestaged:
            raise RuntimeError("use_prestaged=True requires calling executor.prestage(...) first")

        external_outputs: list[tuple[int, Any]] = []
        if use_uma:
            full_args, outputs, external_outputs = self._prepare_uma_run_args(args)
        else:
            full_args, outputs = self._unpack_call_args(args)

        if preempt_flag is not None:
            if not isinstance(preempt_flag, torch.Tensor) or preempt_flag.dtype != torch.int32 or preempt_flag.numel() < 1:
                raise ValueError("preempt_flag must be a CPU torch.int32 Tensor with at least 1 element")
            if preempt_flag.device.type != "cpu" or not preempt_flag.is_contiguous():
                raise ValueError("preempt_flag must be a contiguous CPU tensor")
            flag_tensor = preempt_flag
        else:
            flag_tensor = torch.zeros((1,), dtype=torch.int32, device="cpu")

        completed_tensor = torch.zeros((1,), dtype=torch.int32, device="cpu")
        if self.kloop_enabled:
            completed_k_tensor = torch.zeros((1,), dtype=torch.int32, device="cpu")
            cpu_tile_end, k_split_tile, k_split_step = self._resolve_kloop_schedule(total_tiles, tile_split, k_split)
            if use_uma:
                assert self._partial_acc_uma is not None
                partial_acc_cpu = self._partial_acc_uma.cpu_tensor
            else:
                self._ensure_partial_acc_staging()
                partial_acc_cpu = self._partial_acc_cpu
        else:
            completed_k_tensor = None
            cpu_tile_end = total_tiles if tile_split is None else int(tile_split)

        timer: threading.Timer | None = None

        def _trip_preempt() -> None:
            flag_tensor[0] = 1

        t_cpu0 = time.perf_counter()
        if cpu_tile_end > 0:
            if preempt_after_ms is not None and preempt_after_ms <= 0:
                flag_tensor[0] = 1
            elif preempt_after_ms is not None:
                timer = threading.Timer(preempt_after_ms / 1000.0, _trip_preempt)
                timer.daemon = True
                timer.start()
            try:
                if int(flag_tensor[0].item()) == 0:
                    if self.kloop_enabled:
                        self.cpu_kernel(
                            *full_args,
                            partial_acc_cpu,
                            0,
                            cpu_tile_end,
                            k_split_tile,
                            k_split_step,
                            flag_tensor,
                            completed_tensor,
                            completed_k_tensor,
                        )
                    else:
                        self.cpu_kernel(*full_args, 0, cpu_tile_end, flag_tensor, completed_tensor)
            finally:
                if timer is not None:
                    timer.cancel()
        t_cpu1 = time.perf_counter()
        cpu_ms = (t_cpu1 - t_cpu0) * 1000.0

        cpu_tiles = int(completed_tensor[0].item())
        completed_k = int(completed_k_tensor[0].item()) if completed_k_tensor is not None else 0
        total_k_steps = self.reduction_info.num_k_steps if self.kloop_enabled else 1
        gpu_tiles = max(0, total_tiles - cpu_tiles)
        preempted = cpu_tiles < total_tiles or completed_k > 0

        vk_upload_ms = 0.0
        vk_kernel_ms = 0.0
        vk_copyback_ms = 0.0

        if gpu_tiles > 0:
            if not self.vulkan_device.exist:
                raise RuntimeError(f"Vulkan device {self.vulkan_device_id} is not available for handoff of {gpu_tiles} remaining tiles")

            if use_uma:
                vk_call_args = [
                    full_args[idx] if kparam.is_scalar() else self._uma_pairs[idx].vk_tensor for idx, kparam in enumerate(self._orig_params)
                ]
                t_vk0 = time.perf_counter()
                if self.kloop_enabled:
                    assert self._partial_acc_uma is not None
                    self.vulkan_kernel(*vk_call_args, self._partial_acc_uma.vk_tensor, cpu_tiles, gpu_tiles, completed_k)
                else:
                    self.vulkan_kernel(*vk_call_args, cpu_tiles, gpu_tiles)
                sync_vulkan_uma(self.vulkan_device_id)
                t_vk1 = time.perf_counter()
                vk_kernel_ms = (t_vk1 - t_vk0) * 1000.0
            else:
                if not use_prestaged:
                    vk_upload_ms = self._upload_inputs_to_vulkan(full_args)
                else:
                    self._ensure_vk_tensors(full_args)
                    self._ensure_partial_acc_staging()

                if self.kloop_enabled and completed_k > 0:
                    assert self.reduction_info is not None
                    t_up0 = time.perf_counter()
                    tvm.runtime._ffi_api.TVMTensorCopyFromBytes(
                        self._partial_acc_vk,
                        ctypes.c_void_p(self._partial_acc_cpu.data_ptr()),
                        self.reduction_info.acc_bytes,
                    )
                    self.vulkan_device.sync()
                    vk_upload_ms += (time.perf_counter() - t_up0) * 1000.0

                vk_call_args = [
                    full_args[idx] if kparam.is_scalar() else self._vk_tensors[idx] for idx, kparam in enumerate(self._orig_params)
                ]

                t_vk0 = time.perf_counter()
                if self.kloop_enabled:
                    self.vulkan_kernel(*vk_call_args, self._partial_acc_vk, cpu_tiles, gpu_tiles, completed_k)
                else:
                    self.vulkan_kernel(*vk_call_args, cpu_tiles, gpu_tiles)
                self.vulkan_device.sync()
                t_vk1 = time.perf_counter()
                vk_kernel_ms = (t_vk1 - t_vk0) * 1000.0

                t_cb0 = time.perf_counter()
                for spec in self.grid_info.output_specs:
                    self._copyback_output_tail(
                        spec=spec,
                        cpu_tensor=full_args[spec.param_idx],
                        vk_tensor=self._vk_tensors[spec.param_idx],
                        k=cpu_tiles,
                        total_tiles=total_tiles,
                    )
                self.vulkan_device.sync()
                t_cb1 = time.perf_counter()
                vk_copyback_ms = (t_cb1 - t_cb0) * 1000.0

        for idx, ext_out in external_outputs:
            ext_out.copy_(full_args[idx])

        total_ms = (time.perf_counter() - t_total0) * 1000.0
        return HandoffResult(
            outputs=outputs,
            cpu_tiles=cpu_tiles,
            gpu_tiles=gpu_tiles,
            total_tiles=total_tiles,
            preempted=preempted,
            cpu_ms=cpu_ms,
            vk_upload_ms=vk_upload_ms,
            vk_kernel_ms=vk_kernel_ms,
            vk_copyback_ms=vk_copyback_ms,
            total_ms=total_ms,
            completed_k=completed_k,
            total_k_steps=total_k_steps,
            zero_copy_uma=bool(use_uma),
        )


def compile_preemptive_tile_handoff(
    func: tirx.PrimFunc,
    out_idx: Sequence[int] | int | None = None,
    cpu_target: TargetLike = "c",
    cpu_execution_backend: Literal["auto", "tvm_ffi", "cython"] = "cython",
    cpu_compile_flags: list[str] | str | None = None,
    vulkan_target: TargetLike = "vulkan",
    vulkan_pass_configs: dict[str, Any] | None = None,
    vulkan_device_id: int = 0,
    enable_kloop_handoff: bool | Literal["auto"] = False,
) -> PreemptiveTileHandoffExecutor:
    """Compile a single-source ``T.Kernel`` PrimFunc into a preemptible CPU + Vulkan handoff executor."""
    grid_info = inspect_kernel_grid(func, out_idx=out_idx)
    reduction_info = inspect_reduction_loop(func)

    if enable_kloop_handoff == "auto":
        use_kloop = reduction_info is not None and grid_info.total_tiles <= 64
    elif isinstance(enable_kloop_handoff, bool):
        use_kloop = enable_kloop_handoff
    else:
        raise ValueError(f"enable_kloop_handoff must be bool or 'auto', got {enable_kloop_handoff!r}")

    if use_kloop:
        if reduction_info is None:
            raise ValueError("enable_kloop_handoff=True requested, but no interruptible K-reduction loop was found")
        cpu_func = make_cpu_kloop_preemptible_prim_func(func)
        vk_func = make_vulkan_kloop_offset_prim_func(func)
    else:
        cpu_func = make_cpu_preemptible_prim_func(func)
        vk_func = make_vulkan_offset_prim_func(func)

    cpu_kernel = tilelang.compile(
        cpu_func,
        out_idx=None,
        target=cpu_target,
        execution_backend=cpu_execution_backend,
        compile_flags=cpu_compile_flags,
    )
    vk_kernel = tilelang.compile(
        vk_func,
        out_idx=None,
        target=vulkan_target,
        execution_backend="tvm_ffi",
        pass_configs=vulkan_pass_configs,
    )
    return PreemptiveTileHandoffExecutor(
        orig_func=func,
        grid_info=grid_info,
        cpu_kernel=cpu_kernel,
        vulkan_kernel=vk_kernel,
        vulkan_device_id=vulkan_device_id,
        reduction_info=reduction_info,
        kloop_enabled=use_kloop,
    )
