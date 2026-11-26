"""Grid, output-tile layout, and reduction-loop AST analysis for preemptive handoff."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any, Literal

import numpy as np
from tvm import arith, tirx
from tvm.target import Target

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
    mode: Literal["row_major_2d", "linear_1d", "contiguous_slabs", "full"]
    tile_m: int | None
    tile_n: int | None
    gx: int
    gy: int
    slab_dim_extent: int | None = None
    slab_inner_elems: int | None = None


@dataclass(frozen=True)
class KernelGridInfo:
    """Grid and output-tile metadata extracted from a ``T.Kernel`` PrimFunc."""

    axes: tuple[str, ...]
    grid_extents: tuple[int, ...]
    total_tiles: int
    out_indices: tuple[int, ...]
    output_specs: tuple[OutputTileSpec, ...]


@dataclass(frozen=True)
class StateBufferSpec:
    """Metadata describing a single loop-carried state buffer to checkpoint across handoff."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    itemsize: int
    nbytes: int


@dataclass(frozen=True)
class ReductionLoopInfo:
    """Metadata describing an interruptible inner serial K-reduction loop and its carried states."""

    loop_var_name: str
    num_k_steps: int
    acc_name: str
    acc_shape: tuple[int, ...]
    acc_dtype: str
    acc_bytes: int
    state_buffers: tuple[StateBufferSpec, ...] = ()

    def __post_init__(self) -> None:
        if not self.state_buffers:
            itemsize = _dtype_itemsize(self.acc_dtype)
            object.__setattr__(
                self,
                "state_buffers",
                (
                    StateBufferSpec(
                        name=self.acc_name,
                        shape=tuple(self.acc_shape),
                        dtype=self.acc_dtype,
                        itemsize=itemsize,
                        nbytes=self.acc_bytes,
                    ),
                ),
            )

    @property
    def num_state_buffers(self) -> int:
        return len(self.state_buffers)

    @property
    def total_state_bytes(self) -> int:
        return sum(spec.nbytes for spec in self.state_buffers)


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


@dataclass
class _ParsedReductionAST:
    info: ReductionLoopInfo
    state_bufs: list[tirx.Buffer]
    pre_loop_setup_stmts: list[tirx.Stmt]
    state_init_stmts: list[tirx.Stmt]
    k_for: tirx.For
    epilogue_stmts: list[tirx.Stmt]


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
    bindings: dict[tirx.Var, tirx.PrimExpr] = {}

    def _resolve(expr: tirx.PrimExpr) -> tirx.PrimExpr:
        return expr if not bindings else tirx.stmt_functor.substitute(expr, bindings)

    def _walk(node: Any) -> None:
        if isinstance(node, tirx.For):
            saved_bindings = dict(bindings)
            if isinstance(node.min, tirx.IntImm) and isinstance(node.extent, tirx.IntImm):
                lo = int(node.min.value)
                hi = lo + int(node.extent.value) - 1
                loop_bounds[node.loop_var] = (lo, hi)
                try:
                    _walk(node.body)
                finally:
                    loop_bounds.pop(node.loop_var, None)
                    bindings.clear()
                    bindings.update(saved_bindings)
            else:
                try:
                    _walk(node.body)
                finally:
                    bindings.clear()
                    bindings.update(saved_bindings)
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
            saved_bindings = dict(bindings)
            try:
                for child in node.seq:
                    _walk(child)
            finally:
                bindings.clear()
                bindings.update(saved_bindings)
            return

        if isinstance(node, tirx.IfThenElse):
            saved_bindings = dict(bindings)
            try:
                _walk(node.then_case)
            finally:
                bindings.clear()
                bindings.update(saved_bindings)
            if node.else_case is not None:
                saved_bindings = dict(bindings)
                try:
                    _walk(node.else_case)
                finally:
                    bindings.clear()
                    bindings.update(saved_bindings)
            return

        if isinstance(node, tirx.While):
            _walk(node.body)
            return

        if isinstance(node, tirx.AttrStmt):
            _walk(node.body)
            return

        if isinstance(node, tirx.Bind):
            _visit_expr(node.value)
            bindings[node.var] = _resolve(node.value)
            return

        let_stmt_cls = getattr(tirx, "LetStmt", None)
        if let_stmt_cls is not None and isinstance(node, let_stmt_cls):
            _visit_expr(node.value)
            saved_bindings = dict(bindings)
            bindings[node.var] = _resolve(node.value)
            try:
                _walk(node.body)
            finally:
                bindings.clear()
                bindings.update(saved_bindings)
            return

        if isinstance(node, tirx.Evaluate):
            _visit_expr(node.value)
            return

        if isinstance(node, tirx.BufferStore):
            if node.buffer.data.same_as(target_data):
                writes.append(([_resolve(idx) for idx in node.indices], None, dict(loop_bounds)))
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
                    writes.append(([_resolve(idx) for idx in sub.args[0].indices], extents, dict(loop_bounds)))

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

    if 1 <= len(parsed.axes) <= len(shape) and writes:
        g = len(parsed.axes)
        axes_rev = list(reversed(parsed.axes))
        all_grid_vars = [ax.loop_var for ax in axes_rev]
        all_ok = True
        detected_bx_step: int | None = None

        for indices, extents, lbounds in writes:
            if len(indices) != len(shape):
                all_ok = False
                break

            for k in range(g - 1):
                ax = axes_rev[k]
                if ax.extent != shape[k]:
                    all_ok = False
                    break
                others = [v for v in all_grid_vars if not v.same_as(ax.loop_var)]
                reg_ext = extents[k] if extents is not None and len(extents) == len(shape) else None
                ok_k, step_k = _analyze_affine_axis_step(analyzer, indices[k], ax.loop_var, others, ax.extent, lbounds, reg_ext)
                if not ok_k:
                    all_ok = False
                    break
                if step_k is None:
                    if ax.extent != 1 or (reg_ext is not None and reg_ext != 1):
                        all_ok = False
                        break
                elif step_k != 1:
                    all_ok = False
                    break
            if not all_ok:
                break

            bx_ax = axes_rev[g - 1]
            others_bx = [v for v in all_grid_vars if not v.same_as(bx_ax.loop_var)]
            reg_bx = extents[g - 1] if extents is not None and len(extents) == len(shape) else None
            ok_bx, step_bx = _analyze_affine_axis_step(analyzer, indices[g - 1], bx_ax.loop_var, others_bx, gx, lbounds, reg_bx)
            if not ok_bx:
                all_ok = False
                break
            if step_bx is None:
                if gx == 1:
                    step_bx = shape[g - 1]
                else:
                    all_ok = False
                    break
            if detected_bx_step is None:
                detected_bx_step = step_bx
            elif detected_bx_step != step_bx:
                all_ok = False
                break

            for d in range(g, len(shape)):
                if any(_depends_on_var(indices[d], gv) for gv in all_grid_vars):
                    all_ok = False
                    break
                if extents is not None and len(extents) == len(shape):
                    if not _is_const_zero(analyzer.simplify(indices[d])) or extents[d] != shape[d]:
                        all_ok = False
                        break
                elif lbounds:
                    dom_map = {
                        lv: arith.IntervalSet(tirx.IntImm(lv.dtype, lo), tirx.IntImm(lv.dtype, hi)) for lv, (lo, hi) in lbounds.items()
                    }
                    int_set = analyzer.int_set(indices[d], dom_map)
                    min_val = int_set.min_value if hasattr(int_set, "min_value") else int_set.min()
                    max_val = int_set.max_value if hasattr(int_set, "max_value") else int_set.max()
                    if (
                        not isinstance(min_val, tirx.IntImm)
                        or not isinstance(max_val, tirx.IntImm)
                        or int(min_val.value) != 0
                        or int(max_val.value) != shape[d] - 1
                    ):
                        all_ok = False
                        break
                elif shape[d] != 1 or not _is_const_zero(analyzer.simplify(indices[d])):
                    all_ok = False
                    break
            if not all_ok:
                break

        if all_ok and detected_bx_step is not None and detected_bx_step * gx >= shape[g - 1]:
            inner_elems = math.prod(shape[g:]) if g < len(shape) else 1
            return OutputTileSpec(
                param_idx=param_idx,
                name=str(buf.name),
                shape=shape,
                dtype=dtype,
                itemsize=itemsize,
                total_bytes=total_bytes,
                mode="contiguous_slabs",
                tile_m=None,
                tile_n=detected_bx_step,
                gx=gx,
                gy=gy,
                slab_dim_extent=shape[g - 1],
                slab_inner_elems=inner_elems,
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


def _collect_stmt_rw_buffers(stmt: tirx.Stmt) -> tuple[set[tirx.Var], set[tirx.Var]]:
    """Return ``(read_buffer_data_vars, write_buffer_data_vars)`` accessed inside ``stmt``."""
    reads: set[tirx.Var] = set()
    writes: set[tirx.Var] = set()

    def _visit_expr(expr: Any) -> None:
        if (
            isinstance(expr, tirx.Call)
            and hasattr(expr.op, "name")
            and str(expr.op.name) == "tl.region"
            and len(expr.args) >= 2
            and isinstance(expr.args[0], tirx.BufferLoad)
        ):
            load = expr.args[0]
            if isinstance(expr.args[1], tirx.IntImm):
                mask = int(expr.args[1].value)
                if mask in (1, 3):
                    reads.add(load.buffer.data)
                if mask in (2, 3):
                    writes.add(load.buffer.data)
            for idx_expr in load.indices:
                _visit_expr(idx_expr)
            for arg in expr.args[2:]:
                _visit_expr(arg)
            return
        if isinstance(expr, tirx.BufferLoad):
            reads.add(expr.buffer.data)
            for idx_expr in expr.indices:
                _visit_expr(idx_expr)
            if expr.predicate is not None:
                _visit_expr(expr.predicate)
            return
        if isinstance(expr, tirx.Call):
            for arg in expr.args:
                _visit_expr(arg)
            return
        if isinstance(expr, (tirx.Add, tirx.Sub, tirx.Mul, tirx.Div, tirx.Mod, tirx.FloorDiv, tirx.FloorMod, tirx.Min, tirx.Max)):
            _visit_expr(expr.a)
            _visit_expr(expr.b)
            return
        if isinstance(expr, (tirx.EQ, tirx.NE, tirx.LT, tirx.LE, tirx.GT, tirx.GE, tirx.And, tirx.Or)):
            _visit_expr(expr.a)
            _visit_expr(expr.b)
            return
        if isinstance(expr, (tirx.Not, tirx.Cast)):
            _visit_expr(expr.value if hasattr(expr, "value") else expr.a)
            return
        if isinstance(expr, tirx.Select):
            _visit_expr(expr.condition)
            _visit_expr(expr.true_value)
            _visit_expr(expr.false_value)
            return
        if isinstance(expr, tirx.Let):
            _visit_expr(expr.value)
            _visit_expr(expr.body)
            return
        if isinstance(expr, tirx.Broadcast):
            _visit_expr(expr.value)
            return
        if isinstance(expr, tirx.Ramp):
            _visit_expr(expr.base)
            _visit_expr(expr.stride)
            return
        if isinstance(expr, tirx.Shuffle):
            for v in expr.vectors:
                _visit_expr(v)
            for i in expr.indices:
                _visit_expr(i)
            return

    def _visit_stmt(node: Any) -> None:
        if isinstance(node, tirx.BufferStore):
            writes.add(node.buffer.data)
            _visit_expr(node.value)
            for idx_expr in node.indices:
                _visit_expr(idx_expr)
            if node.predicate is not None:
                _visit_expr(node.predicate)
        elif isinstance(node, (tirx.Evaluate, tirx.Bind)):
            _visit_expr(node.value)
        elif isinstance(node, tirx.SeqStmt):
            for child in node.seq:
                _visit_stmt(child)
        elif isinstance(node, tirx.IfThenElse):
            _visit_expr(node.condition)
            _visit_stmt(node.then_case)
            if node.else_case is not None:
                _visit_stmt(node.else_case)
        elif isinstance(node, tirx.For):
            _visit_expr(node.min)
            _visit_expr(node.extent)
            _visit_stmt(node.body)
        elif isinstance(node, tirx.While):
            _visit_expr(node.condition)
            _visit_stmt(node.body)
        elif isinstance(node, tirx.AttrStmt):
            _visit_expr(node.value)
            _visit_stmt(node.body)
        elif isinstance(node, tirx.SBlockRealize):
            for val in node.iter_values:
                _visit_expr(val)
            _visit_expr(node.predicate)
            _visit_stmt(node.block)
        elif isinstance(node, tirx.SBlock):
            if node.init is not None:
                _visit_stmt(node.init)
            _visit_stmt(node.body)

    _visit_stmt(stmt)
    return reads, writes


def _stmt_depends_on_var(stmt: tirx.Stmt, var: tirx.Var) -> bool:
    found = False

    def _visit_node(node: Any) -> None:
        nonlocal found
        if isinstance(node, tirx.Var) and node.same_as(var):
            found = True

    tirx.stmt_functor.post_order_visit(stmt, _visit_node)
    return found


def _parse_reduction_ast(parsed: _ParsedKernelAST) -> _ParsedReductionAST | None:
    """Locate ``pre-loop setup/init -> serial K-loop -> epilogue`` inside ``parsed.tile_body``, or return ``None``."""
    if parsed.tile_realize is None or not isinstance(parsed.tile_body, tirx.SeqStmt):
        return None

    local_allocs: list[tirx.Buffer] = []
    other_alloc_datas: set[tirx.Var] = set()
    for buf in parsed.tile_realize.block.alloc_buffers:
        if buf.scope() in ("local.fragment", "local"):
            local_allocs.append(buf)
        else:
            other_alloc_datas.add(buf.data)
    if not local_allocs:
        return None

    all_alloc_datas = {b.data for b in local_allocs} | other_alloc_datas
    stmts = list(parsed.tile_body.seq)

    for k_loop_idx, cand in enumerate(stmts):
        if not (
            isinstance(cand, tirx.For)
            and cand.kind == tirx.ForKind.SERIAL
            and _is_const_zero(cand.min)
            and isinstance(cand.extent, tirx.IntImm)
            and int(cand.extent.value) > 1
        ):
            continue

        pre_stmts = stmts[:k_loop_idx]
        epilogue_stmts = stmts[k_loop_idx + 1 :]
        if not pre_stmts or not epilogue_stmts:
            continue
        if any(_stmt_depends_on_var(ep, cand.loop_var) for ep in epilogue_stmts):
            continue

        loop_reads, loop_writes = _collect_stmt_rw_buffers(cand.body)
        # Reject loops that directly mutate non-allocated (e.g. global) buffers mid-loop.
        if loop_writes - all_alloc_datas:
            continue

        pre_rw = [_collect_stmt_rw_buffers(st) for st in pre_stmts]
        pre_writes: set[tirx.Var] = set()
        for _r, w in pre_rw:
            pre_writes |= w

        # Reject if a shared/non-local scratch buffer is both initialized before and written inside the loop.
        if other_alloc_datas & pre_writes & loop_writes:
            continue

        epi_reads: set[tirx.Var] = set()
        for ep in epilogue_stmts:
            er, _ew = _collect_stmt_rw_buffers(ep)
            epi_reads |= er

        state_bufs = [
            buf
            for buf in local_allocs
            if buf.data in pre_writes and buf.data in loop_writes and (buf.data in loop_reads or buf.data in epi_reads)
        ]
        if not state_bufs or not any(buf.data in epi_reads for buf in state_bufs):
            continue

        state_data_set = {buf.data for buf in state_bufs}
        pre_loop_setup_stmts: list[tirx.Stmt] = []
        state_init_stmts: list[tirx.Stmt] = []
        state_init_reads: set[tirx.Var] = set()
        valid_partition = True
        for st, (r_set, w_set) in zip(pre_stmts, pre_rw):
            if w_set & state_data_set:
                if (w_set - state_data_set) or isinstance(st, tirx.Bind):
                    valid_partition = False
                    break
                state_init_stmts.append(st)
                state_init_reads |= r_set - state_data_set
            else:
                if r_set & state_data_set:
                    valid_partition = False
                    break
                # Ensure a setup statement appearing after state_init does not write a buffer read by state_init.
                if state_init_stmts and (w_set & state_init_reads):
                    valid_partition = False
                    break
                pre_loop_setup_stmts.append(st)

        if not valid_partition or not state_init_stmts:
            continue

        try:
            state_specs: list[StateBufferSpec] = []
            for sbuf in state_bufs:
                s_shape = _to_int_shape(sbuf.shape)
                s_dtype = str(sbuf.dtype)
                s_itemsize = _dtype_itemsize(s_dtype)
                s_nbytes = math.prod(s_shape) * s_itemsize
                state_specs.append(
                    StateBufferSpec(
                        name=str(sbuf.name),
                        shape=s_shape,
                        dtype=s_dtype,
                        itemsize=s_itemsize,
                        nbytes=s_nbytes,
                    )
                )
        except ValueError:
            continue

        primary = state_specs[0]
        info = ReductionLoopInfo(
            loop_var_name=str(cand.loop_var.name),
            num_k_steps=int(cand.extent.value),
            acc_name=primary.name,
            acc_shape=primary.shape,
            acc_dtype=primary.dtype,
            acc_bytes=primary.nbytes,
            state_buffers=tuple(state_specs),
        )
        return _ParsedReductionAST(
            info=info,
            state_bufs=state_bufs,
            pre_loop_setup_stmts=pre_loop_setup_stmts,
            state_init_stmts=state_init_stmts,
            k_for=cand,
            epilogue_stmts=epilogue_stmts,
        )

    return None


def inspect_reduction_loop(func: tirx.PrimFunc) -> ReductionLoopInfo | None:
    """Inspect a ``T.Kernel`` PrimFunc for an interruptible serial K-reduction loop."""
    parsed = _unwrap_kernel_ast(func)
    red = _parse_reduction_ast(parsed)
    return red.info if red is not None else None
