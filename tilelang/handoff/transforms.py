"""TIR lowering transforms for preemptible CPU and offset-resumable Vulkan handoff kernels."""

from __future__ import annotations

from collections.abc import Sequence

from tilelang.language.copy_op import copy as _tl_copy
from tvm import ir, tirx

from .analysis import _GridAxis, _ParsedKernelAST, _ParsedReductionAST, _is_const_zero, _parse_reduction_ast, _unwrap_kernel_ast


def _cast_if_needed(dtype: str, expr: tirx.PrimExpr) -> tirx.PrimExpr:
    return expr if str(expr.dtype) == str(dtype) else tirx.Cast(dtype, expr)


def _sub_stmt_list(stmts: Sequence[tirx.Stmt], vmap: dict[tirx.Var, tirx.PrimExpr]) -> list[tirx.Stmt]:
    return [tirx.stmt_functor.substitute(s, vmap) for s in stmts]


def _seq_or_single(stmts: Sequence[tirx.Stmt]) -> tirx.Stmt:
    stmt_list = list(stmts)
    return stmt_list[0] if len(stmt_list) == 1 else tirx.SeqStmt(stmt_list)


def _make_partial_state_buffers(
    red: _ParsedReductionAST,
    num_slots: int | None = None,
) -> tuple[list[tirx.Var], list[tirx.Buffer]]:
    """Allocate handle parameters and global buffers for all loop-carried states."""
    handles: list[tirx.Var] = []
    bufs: list[tirx.Buffer] = []
    for idx, spec in enumerate(red.info.state_buffers):
        base = "partial_acc" if idx == 0 else f"partial_state_{idx}"
        shape = spec.shape if num_slots is None else (num_slots, *spec.shape)
        handles.append(tirx.Var(f"{base}_handle", "handle"))
        bufs.append(tirx.decl_buffer(shape, spec.dtype, name=base))
    return handles, bufs


def _address_of_elem0(buf: tirx.Buffer) -> tirx.PrimExpr:
    zero = tirx.IntImm("int32", 0)
    return tirx.call_intrin("handle", "tirx.address_of", tirx.BufferLoad(buf, [zero]))


def _atomic_fetch_add_i32(buf: tirx.Buffer, delta: tirx.PrimExpr) -> tirx.PrimExpr:
    return tirx.call_extern("int32", "tl_atomic_fetch_add_i32", _address_of_elem0(buf), _cast_if_needed("int32", delta))


def _atomic_fetch_add_i64(buf: tirx.Buffer, delta: tirx.PrimExpr) -> tirx.PrimExpr:
    return tirx.call_extern("int64", "tl_atomic_fetch_add_i64", _address_of_elem0(buf), _cast_if_needed("int64", delta))


def _atomic_load_i32(buf: tirx.Buffer) -> tirx.PrimExpr:
    return tirx.call_extern("int32", "tl_atomic_load_i32", _address_of_elem0(buf))


def _atomic_claim_tile_i32(buf: tirx.Buffer, tile_end: tirx.PrimExpr) -> tirx.PrimExpr:
    return tirx.call_extern("int32", "tl_atomic_claim_tile_i32", _address_of_elem0(buf), _cast_if_needed("int32", tile_end))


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
    extra_attrs: dict[str, object] | None = None,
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
    if extra_attrs:
        orig_attrs.update(extra_attrs)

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


def make_cpu_kloop_preemptible_prim_func(
    func: tirx.PrimFunc,
    *,
    k_check_stride: int = 1,
    progress_stride: int = 1,
) -> tirx.PrimFunc:
    """Transform a reduction PrimFunc into a CPU PrimFunc preemptible mid-tile along K.

    Appends ``(partial_acc, tile_start, tile_end, k_split_tile, k_split_step, preempt_flag,
    completed_tile, completed_k, progress_steps)``. While running, updates monotonic
    ``progress_steps[0]`` every ``progress_stride`` K-steps (and at tile/preempt boundaries)
    and polls volatile ``preempt_flag[0]`` every ``k_check_stride`` K-steps.
    """
    if k_check_stride < 1:
        raise ValueError(f"k_check_stride must be >= 1, got {k_check_stride}")
    if progress_stride < 1:
        raise ValueError(f"progress_stride must be >= 1, got {progress_stride}")

    parsed = _unwrap_kernel_ast(func)
    red = _parse_reduction_ast(parsed)
    if red is None:
        raise ValueError("PrimFunc does not have an identifiable T.clear -> serial K-loop -> epilogue structure")

    total_tiles = 1
    for ax in parsed.axes:
        total_tiles *= ax.extent
    num_k = red.info.num_k_steps

    partial_handles, partial_bufs = _make_partial_state_buffers(red, num_slots=None)
    tile_start = tirx.Var("tile_start", "int32")
    tile_end = tirx.Var("tile_end", "int32")
    k_split_tile = tirx.Var("k_split_tile", "int32")
    k_split_step = tirx.Var("k_split_step", "int32")
    preempt_flag_handle = tirx.Var("preempt_flag_handle", "handle")
    completed_tile_handle = tirx.Var("completed_tile_handle", "handle")
    completed_k_handle = tirx.Var("completed_k_handle", "handle")
    progress_steps_handle = tirx.Var("progress_steps_handle", "handle")

    preempt_flag_buf = tirx.decl_buffer((1,), "int32", name="preempt_flag")
    completed_tile_buf = tirx.decl_buffer((1,), "int32", name="completed_tile")
    completed_k_buf = tirx.decl_buffer((1,), "int32", name="completed_k")
    progress_steps_buf = tirx.decl_buffer((1,), "int64", name="progress_steps")

    cur_tile_buf = tirx.decl_buffer((1,), "int32", name="cur_tile", scope="local")
    cur_k_buf = tirx.decl_buffer((1,), "int32", name="cur_k", scope="local")
    stop_loop_buf = tirx.decl_buffer((1,), "int32", name="stop_loop", scope="local")

    zero = tirx.IntImm("int32", 0)
    one = tirx.IntImm("int32", 1)
    kt_imm = tirx.IntImm("int32", num_k)
    num_k_i64 = tirx.IntImm("int64", num_k)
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

    one_k = _cast_if_needed(red.k_for.loop_var.dtype, one)
    next_k_var = tirx.Var("next_k", "int32")
    next_k_bind = tirx.Bind(next_k_var, _cast_if_needed("int32", ko_var + one_k))
    step_i64 = tirx.Cast("int64", pid_var) * num_k_i64 + tirx.Cast("int64", next_k_var)
    progress_store = tirx.BufferStore(progress_steps_buf, step_i64, [zero])
    if progress_stride == 1:
        k_progress_stmt: tirx.Stmt = progress_store
    else:
        p_stride_imm = tirx.IntImm("int32", progress_stride)
        k_progress_stmt = tirx.IfThenElse(
            tirx.Or(tirx.truncmod(next_k_var, p_stride_imm) == zero, next_k_var == max_k_var),
            progress_store,
            None,
        )

    k_while_body = tirx.SeqStmt(
        [
            tirx.Bind(ko_var, tirx.BufferLoad(cur_k_buf, [zero])),
            guarded_k_body,
            next_k_bind,
            k_progress_stmt,
            tirx.BufferStore(cur_k_buf, next_k_var, [zero]),
        ]
    )

    cur_k_load = tirx.BufferLoad(cur_k_buf, [zero])
    if k_check_stride == 1:
        k_while_cond = tirx.And(cur_k_load < max_k_var, tirx.BufferLoad(preempt_flag_buf, [zero]) == zero)
    else:
        k_stride_imm = tirx.IntImm("int32", k_check_stride)
        k_while_cond = tirx.And(
            cur_k_load < max_k_var,
            tirx.Or(tirx.truncmod(cur_k_load, k_stride_imm) != zero, tirx.BufferLoad(preempt_flag_buf, [zero]) == zero),
        )
    k_while = tirx.While(k_while_cond, k_while_body)

    done_k_var = tirx.Var("done_k", "int32")
    save_partial_stmt = _seq_or_single([tirx.Evaluate(_tl_copy(sbuf, pbuf)) for sbuf, pbuf in zip(red.state_bufs, partial_bufs)])
    finish_tile_branch = tirx.SeqStmt(
        [
            *_sub_stmt_list(red.epilogue_stmts, grid_vmap),
            tirx.BufferStore(completed_tile_buf, pid_var + one, [zero]),
            tirx.BufferStore(completed_k_buf, zero, [zero]),
            tirx.BufferStore(progress_steps_buf, tirx.Cast("int64", pid_var + one) * num_k_i64, [zero]),
            tirx.BufferStore(cur_tile_buf, pid_var + one, [zero]),
        ]
    )
    preempt_tile_branch = tirx.SeqStmt(
        [
            tirx.IfThenElse(done_k_var > zero, save_partial_stmt, None),
            tirx.BufferStore(completed_tile_buf, pid_var, [zero]),
            tirx.BufferStore(completed_k_buf, done_k_var, [zero]),
            tirx.BufferStore(
                progress_steps_buf,
                tirx.Cast("int64", pid_var) * num_k_i64 + tirx.Cast("int64", done_k_var),
                [zero],
            ),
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
            *_sub_stmt_list(red.pre_loop_setup_stmts, grid_vmap),
            *_sub_stmt_list(red.state_init_stmts, grid_vmap),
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
            tirx.BufferStore(progress_steps_buf, tirx.Cast("int64", tile_start) * num_k_i64, [zero]),
            tirx.BufferStore(cur_tile_buf, tile_start, [zero]),
            tirx.BufferStore(stop_loop_buf, zero, [zero]),
            outer_while,
        ]
    )
    vol_stmt: tirx.Stmt = tirx.AttrStmt(progress_steps_buf.data, "volatile_scope", one, loop_block)
    vol_stmt = tirx.AttrStmt(completed_k_buf.data, "volatile_scope", one, vol_stmt)
    vol_stmt = tirx.AttrStmt(completed_tile_buf.data, "volatile_scope", one, vol_stmt)
    vol_stmt = tirx.AttrStmt(preempt_flag_buf.data, "volatile_scope", one, vol_stmt)

    new_params = list(func.params) + [
        *partial_handles,
        tile_start,
        tile_end,
        k_split_tile,
        k_split_step,
        preempt_flag_handle,
        completed_tile_handle,
        completed_k_handle,
        progress_steps_handle,
    ]
    new_buffer_map = dict(func.buffer_map)
    for ph, pb in zip(partial_handles, partial_bufs):
        new_buffer_map[ph] = pb
    new_buffer_map[preempt_flag_handle] = preempt_flag_buf
    new_buffer_map[completed_tile_handle] = completed_tile_buf
    new_buffer_map[completed_k_handle] = completed_k_buf
    new_buffer_map[progress_steps_handle] = progress_steps_buf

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

    Appends ``(*partial_states, tile_offset, remaining_tiles, k_start)``. For ``blockIdx.x == 0``
    when ``k_start > 0``, loads all loop-carried partial states and resumes the reduction from
    step ``k_start`` instead of re-initializing from scratch.
    """
    parsed = _unwrap_kernel_ast(func)
    red = _parse_reduction_ast(parsed)
    if red is None:
        raise ValueError("PrimFunc does not have an identifiable pre-loop init -> serial K-loop -> epilogue structure")

    total_tiles = 1
    for ax in parsed.axes:
        total_tiles *= ax.extent
    num_k = red.info.num_k_steps

    partial_handles, partial_bufs = _make_partial_state_buffers(red, num_slots=None)
    tile_offset = tirx.Var("tile_offset", "int32")
    remaining_tiles = tirx.Var("remaining_tiles", "int32")
    k_start = tirx.Var("k_start", "int32")

    block_pid = tirx.Var("vk_block_pid", "int32")
    pid_var = tirx.Var("pid", "int32")
    zero = tirx.IntImm("int32", 0)
    kt_imm = tirx.IntImm("int32", num_k)
    gt_imm = tirx.IntImm("int32", total_tiles)

    coord_binds, grid_vmap = _make_grid_coord_binds(parsed.axes, pid_var)
    load_partial_stmt = _seq_or_single([tirx.Evaluate(_tl_copy(pbuf, sbuf)) for sbuf, pbuf in zip(red.state_bufs, partial_bufs)])
    init_states_stmt = _seq_or_single(_sub_stmt_list(red.state_init_stmts, grid_vmap))
    init_acc_stmt = tirx.IfThenElse(
        tirx.And(block_pid == zero, k_start > zero),
        load_partial_stmt,
        init_states_stmt,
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
            *_sub_stmt_list(red.pre_loop_setup_stmts, grid_vmap),
            init_acc_stmt,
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

    new_params = list(func.params) + [*partial_handles, tile_offset, remaining_tiles, k_start]
    new_buffer_map = dict(func.buffer_map)
    for ph, pb in zip(partial_handles, partial_bufs):
        new_buffer_map[ph] = pb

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


def make_cpu_multicore_preemptible_prim_func(func: tirx.PrimFunc) -> tirx.PrimFunc:
    """Transform a ``T.Kernel`` PrimFunc into a work-stealing multi-core preemptible CPU PrimFunc.

    Appends ``(tile_end, next_tile, preempt_flag, completed_tile, worker_id, num_cpu_threads,
    parallel_for_ptr)`` and steals tiles atomically from ``next_tile[0]`` while
    ``preempt_flag[0] == 0``. Upon preemption each worker drains its in-flight tile, leaving
    a contiguous hole-free tail ``[min(next_tile[0], tile_end), total_tiles)`` for Vulkan.
    """
    parsed = _unwrap_kernel_ast(func)
    total_tiles = 1
    for ax in parsed.axes:
        total_tiles *= ax.extent

    tile_end = tirx.Var("tile_end", "int32")
    next_tile_handle = tirx.Var("next_tile_handle", "handle")
    preempt_flag_handle = tirx.Var("preempt_flag_handle", "handle")
    completed_tile_handle = tirx.Var("completed_tile_handle", "handle")
    worker_id = tirx.Var("worker_id", "int32")
    num_cpu_threads = tirx.Var("num_cpu_threads", "int32")
    parallel_for_ptr = tirx.Var("parallel_for_ptr", "int64")

    next_tile_buf = tirx.decl_buffer((1,), "int32", name="next_tile")
    preempt_flag_buf = tirx.decl_buffer((1,), "int32", name="preempt_flag")
    completed_tile_buf = tirx.decl_buffer((1,), "int32", name="completed_tile")

    stop_loop_buf = tirx.decl_buffer((1,), "int32", name="stop_loop", scope="local")
    pid_slot_buf = tirx.decl_buffer((1,), "int32", name="pid_slot", scope="local")

    zero = tirx.IntImm("int32", 0)
    one = tirx.IntImm("int32", 1)
    pid_var = tirx.Var("pid", "int32")
    guarded_tile_stmt = _build_guarded_linear_tile_stmt(parsed, pid_var, total_tiles)

    steal_and_run = tirx.IfThenElse(
        pid_var < zero,
        tirx.BufferStore(stop_loop_buf, one, [zero]),
        tirx.SeqStmt(
            [
                guarded_tile_stmt,
                tirx.Evaluate(_atomic_fetch_add_i32(completed_tile_buf, one)),
            ]
        ),
    )
    while_body = tirx.SeqStmt(
        [
            tirx.BufferStore(pid_slot_buf, _atomic_claim_tile_i32(next_tile_buf, tile_end), [zero]),
            tirx.Bind(pid_var, tirx.BufferLoad(pid_slot_buf, [zero])),
            steal_and_run,
        ]
    )
    while_cond = tirx.And(
        tirx.BufferLoad(stop_loop_buf, [zero]) == zero,
        _atomic_load_i32(preempt_flag_buf) == zero,
    )
    loop_block = tirx.SeqStmt(
        [
            tirx.BufferStore(stop_loop_buf, zero, [zero]),
            tirx.While(while_cond, while_body),
        ]
    )

    new_params = list(func.params) + [
        tile_end,
        next_tile_handle,
        preempt_flag_handle,
        completed_tile_handle,
        worker_id,
        num_cpu_threads,
        parallel_for_ptr,
    ]
    new_buffer_map = dict(func.buffer_map)
    new_buffer_map[next_tile_handle] = next_tile_buf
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
        new_tile_body=loop_block,
        extra_alloc_buffers=[stop_loop_buf, pid_slot_buf],
        symbol_suffix="_cpu_mc_preemptible",
        extra_attrs={"tl_cpu_parallel_launch": True},
    )


def make_cpu_kloop_multicore_preemptible_prim_func(
    func: tirx.PrimFunc,
    *,
    num_slots: int,
    k_check_stride: int = 1,
    progress_stride: int = 1,
) -> tirx.PrimFunc:
    """Transform a reduction PrimFunc into a multi-core CPU PrimFunc preemptible mid-tile along K.

    Appends ``(partial_acc, worker_state, tile_end, k_split_tile, k_split_step, next_tile,
    preempt_flag, progress_steps, worker_id, num_cpu_threads, parallel_for_ptr)``.
    Each worker ``worker_id`` checkpoints any interrupted tile into ``partial_acc[worker_id, ...]``
    and records ``(pid, done_k)`` in ``worker_state[worker_id, 0..1]``.
    """
    if num_slots < 1:
        raise ValueError(f"num_slots must be >= 1, got {num_slots}")
    if k_check_stride < 1:
        raise ValueError(f"k_check_stride must be >= 1, got {k_check_stride}")
    if progress_stride < 1:
        raise ValueError(f"progress_stride must be >= 1, got {progress_stride}")

    parsed = _unwrap_kernel_ast(func)
    red = _parse_reduction_ast(parsed)
    if red is None:
        raise ValueError("PrimFunc does not have an identifiable T.clear -> serial K-loop -> epilogue structure")

    total_tiles = 1
    for ax in parsed.axes:
        total_tiles *= ax.extent
    num_k = red.info.num_k_steps

    partial_handles, partial_bufs = _make_partial_state_buffers(red, num_slots=num_slots)
    worker_state_handle = tirx.Var("worker_state_handle", "handle")
    tile_end = tirx.Var("tile_end", "int32")
    k_split_tile = tirx.Var("k_split_tile", "int32")
    k_split_step = tirx.Var("k_split_step", "int32")
    next_tile_handle = tirx.Var("next_tile_handle", "handle")
    preempt_flag_handle = tirx.Var("preempt_flag_handle", "handle")
    progress_steps_handle = tirx.Var("progress_steps_handle", "handle")
    worker_id = tirx.Var("worker_id", "int32")
    num_cpu_threads = tirx.Var("num_cpu_threads", "int32")
    parallel_for_ptr = tirx.Var("parallel_for_ptr", "int64")

    worker_state_buf = tirx.decl_buffer((num_slots, 2), "int32", name="worker_state")
    next_tile_buf = tirx.decl_buffer((1,), "int32", name="next_tile")
    preempt_flag_buf = tirx.decl_buffer((1,), "int32", name="preempt_flag")
    progress_steps_buf = tirx.decl_buffer((1,), "int64", name="progress_steps")

    cur_k_buf = tirx.decl_buffer((1,), "int32", name="cur_k", scope="local")
    reported_k_buf = tirx.decl_buffer((1,), "int32", name="reported_k", scope="local")
    stop_loop_buf = tirx.decl_buffer((1,), "int32", name="stop_loop", scope="local")
    pid_slot_buf = tirx.decl_buffer((1,), "int32", name="pid_slot", scope="local")

    zero = tirx.IntImm("int32", 0)
    one = tirx.IntImm("int32", 1)
    neg_one = tirx.IntImm("int32", -1)
    neg_two = tirx.IntImm("int32", -2)
    kt_imm = tirx.IntImm("int32", num_k)
    gt_imm = tirx.IntImm("int32", total_tiles)
    slots_imm = tirx.IntImm("int32", num_slots)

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

    one_k = _cast_if_needed(red.k_for.loop_var.dtype, one)
    next_k_var = tirx.Var("next_k", "int32")
    next_k_bind = tirx.Bind(next_k_var, _cast_if_needed("int32", ko_var + one_k))
    if progress_stride == 1:
        k_progress_stmts: list[tirx.Stmt] = [
            tirx.Evaluate(_atomic_fetch_add_i64(progress_steps_buf, tirx.IntImm("int64", 1))),
            tirx.BufferStore(reported_k_buf, next_k_var, [zero]),
        ]
    else:
        p_stride_imm = tirx.IntImm("int32", progress_stride)
        delta_k = next_k_var - tirx.BufferLoad(reported_k_buf, [zero])
        k_progress_stmts = [
            tirx.IfThenElse(
                tirx.Or(tirx.truncmod(next_k_var, p_stride_imm) == zero, next_k_var == max_k_var),
                tirx.SeqStmt(
                    [
                        tirx.Evaluate(_atomic_fetch_add_i64(progress_steps_buf, delta_k)),
                        tirx.BufferStore(reported_k_buf, next_k_var, [zero]),
                    ]
                ),
                None,
            )
        ]

    k_while_body = tirx.SeqStmt(
        [
            tirx.Bind(ko_var, tirx.BufferLoad(cur_k_buf, [zero])),
            guarded_k_body,
            next_k_bind,
            *k_progress_stmts,
            tirx.BufferStore(cur_k_buf, next_k_var, [zero]),
        ]
    )

    cur_k_load = tirx.BufferLoad(cur_k_buf, [zero])
    if k_check_stride == 1:
        k_while_cond = tirx.And(cur_k_load < max_k_var, _atomic_load_i32(preempt_flag_buf) == zero)
    else:
        k_stride_imm = tirx.IntImm("int32", k_check_stride)
        k_while_cond = tirx.And(
            cur_k_load < max_k_var,
            tirx.Or(tirx.truncmod(cur_k_load, k_stride_imm) != zero, _atomic_load_i32(preempt_flag_buf) == zero),
        )
    k_while = tirx.While(k_while_cond, k_while_body)

    done_k_var = tirx.Var("done_k", "int32")
    unreported_var = tirx.Var("unreported_k", "int32")
    save_partial_stmt = _seq_or_single(
        [
            tirx.Evaluate(_tl_copy(sbuf, tirx.BufferLoad(pbuf, [worker_id] + [zero] * len(spec.shape))))
            for sbuf, pbuf, spec in zip(red.state_bufs, partial_bufs, red.info.state_buffers)
        ]
    )
    epilogue_sub = _sub_stmt_list(red.epilogue_stmts, grid_vmap)
    finish_tile_branch = _seq_or_single(epilogue_sub)
    preempt_tile_branch = tirx.SeqStmt(
        [
            tirx.IfThenElse(done_k_var > zero, save_partial_stmt, None),
            tirx.BufferStore(worker_state_buf, pid_var, [worker_id, zero]),
            tirx.BufferStore(worker_state_buf, done_k_var, [worker_id, one]),
            tirx.BufferStore(stop_loop_buf, one, [zero]),
        ]
    )
    post_k_stmt = tirx.SeqStmt(
        [
            tirx.Bind(done_k_var, tirx.BufferLoad(cur_k_buf, [zero])),
            tirx.Bind(unreported_var, done_k_var - tirx.BufferLoad(reported_k_buf, [zero])),
            tirx.IfThenElse(
                unreported_var > zero,
                tirx.Evaluate(_atomic_fetch_add_i64(progress_steps_buf, unreported_var)),
                None,
            ),
            tirx.IfThenElse(done_k_var == kt_imm, finish_tile_branch, preempt_tile_branch),
        ]
    )

    active_tile_stmt = tirx.SeqStmt(
        [
            *coord_binds,
            *_sub_stmt_list(red.pre_loop_setup_stmts, grid_vmap),
            *_sub_stmt_list(red.state_init_stmts, grid_vmap),
            tirx.BufferStore(cur_k_buf, zero, [zero]),
            tirx.BufferStore(reported_k_buf, zero, [zero]),
            tirx.Bind(max_k_var, tirx.Select(tirx.Or(pid_var == k_split_tile, k_split_tile == neg_two), k_split_step, kt_imm)),
            k_while,
            post_k_stmt,
        ]
    )
    steal_and_run = tirx.IfThenElse(
        tirx.Or(pid_var < zero, pid_var >= gt_imm),
        tirx.BufferStore(stop_loop_buf, one, [zero]),
        active_tile_stmt,
    )
    outer_while_body = tirx.SeqStmt(
        [
            tirx.BufferStore(pid_slot_buf, _atomic_claim_tile_i32(next_tile_buf, tile_end), [zero]),
            tirx.Bind(pid_var, tirx.BufferLoad(pid_slot_buf, [zero])),
            steal_and_run,
        ]
    )
    outer_while_cond = tirx.And(
        tirx.BufferLoad(stop_loop_buf, [zero]) == zero,
        _atomic_load_i32(preempt_flag_buf) == zero,
    )
    loop_block = tirx.IfThenElse(
        tirx.And(worker_id >= zero, worker_id < slots_imm),
        tirx.SeqStmt(
            [
                tirx.BufferStore(worker_state_buf, neg_one, [worker_id, zero]),
                tirx.BufferStore(worker_state_buf, zero, [worker_id, one]),
                tirx.BufferStore(stop_loop_buf, zero, [zero]),
                tirx.While(outer_while_cond, outer_while_body),
            ]
        ),
        None,
    )

    new_params = list(func.params) + [
        *partial_handles,
        worker_state_handle,
        tile_end,
        k_split_tile,
        k_split_step,
        next_tile_handle,
        preempt_flag_handle,
        progress_steps_handle,
        worker_id,
        num_cpu_threads,
        parallel_for_ptr,
    ]
    new_buffer_map = dict(func.buffer_map)
    for ph, pb in zip(partial_handles, partial_bufs):
        new_buffer_map[ph] = pb
    new_buffer_map[worker_state_handle] = worker_state_buf
    new_buffer_map[next_tile_handle] = next_tile_buf
    new_buffer_map[preempt_flag_handle] = preempt_flag_buf
    new_buffer_map[progress_steps_handle] = progress_steps_buf

    launch_bx = tirx.Var("cpu_launch_bx", "int32")
    return _rebuild_prim_func(
        orig_func=func,
        parsed=parsed,
        new_params=new_params,
        new_buffer_map=new_buffer_map,
        outer_var=launch_bx,
        outer_extent=one,
        new_tile_body=loop_block,
        extra_alloc_buffers=[cur_k_buf, reported_k_buf, stop_loop_buf, pid_slot_buf],
        symbol_suffix="_cpu_kloop_mc_preemptible",
        extra_attrs={"tl_cpu_parallel_launch": True},
    )


def make_vulkan_kloop_multicore_prim_func(func: tirx.PrimFunc, *, num_slots: int) -> tirx.PrimFunc:
    """Transform a reduction PrimFunc into a Vulkan PrimFunc resuming ``M`` partial tiles and a tail.

    Appends ``(*partial_states, resume_meta, num_resume, tail_offset, remaining_tiles)``.
    Workgroups with ``blockIdx.x < num_resume`` load ``(pid, k_start, slot_id) = resume_meta[blockIdx.x]``
    and resume from ``partial_state[slot_id]``; remaining workgroups compute fresh tail tiles starting
    at ``tail_offset + (blockIdx.x - num_resume)``.
    """
    if num_slots < 1:
        raise ValueError(f"num_slots must be >= 1, got {num_slots}")

    parsed = _unwrap_kernel_ast(func)
    red = _parse_reduction_ast(parsed)
    if red is None:
        raise ValueError("PrimFunc does not have an identifiable pre-loop init -> serial K-loop -> epilogue structure")

    total_tiles = 1
    for ax in parsed.axes:
        total_tiles *= ax.extent
    num_k = red.info.num_k_steps

    partial_handles, partial_bufs = _make_partial_state_buffers(red, num_slots=num_slots)
    resume_meta_handle = tirx.Var("resume_meta_handle", "handle")
    num_resume = tirx.Var("num_resume", "int32")
    tail_offset = tirx.Var("tail_offset", "int32")
    remaining_tiles = tirx.Var("remaining_tiles", "int32")

    resume_meta_buf = tirx.decl_buffer((num_slots, 3), "int32", name="resume_meta")

    block_pid = tirx.Var("vk_block_pid", "int32")
    safe_idx_var = tirx.Var("safe_resume_idx", "int32")
    pid_var = tirx.Var("pid", "int32")
    k0_var = tirx.Var("k0_start", "int32")
    slot_var = tirx.Var("partial_slot", "int32")

    zero = tirx.IntImm("int32", 0)
    one = tirx.IntImm("int32", 1)
    two = tirx.IntImm("int32", 2)
    kt_imm = tirx.IntImm("int32", num_k)
    gt_imm = tirx.IntImm("int32", total_tiles)

    coord_binds, grid_vmap = _make_grid_coord_binds(parsed.axes, pid_var)
    load_partial_stmt = _seq_or_single(
        [
            tirx.Evaluate(_tl_copy(tirx.BufferLoad(pbuf, [slot_var] + [zero] * len(spec.shape)), sbuf))
            for sbuf, pbuf, spec in zip(red.state_bufs, partial_bufs, red.info.state_buffers)
        ]
    )
    init_states_stmt = _seq_or_single(_sub_stmt_list(red.state_init_stmts, grid_vmap))
    init_acc_stmt = tirx.IfThenElse(
        k0_var > zero,
        load_partial_stmt,
        init_states_stmt,
    )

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
            *_sub_stmt_list(red.pre_loop_setup_stmts, grid_vmap),
            init_acc_stmt,
            k_for,
            *_sub_stmt_list(red.epilogue_stmts, grid_vmap),
        ]
    )
    guarded_tile = tirx.IfThenElse(
        tirx.And(pid_var >= zero, pid_var < gt_imm),
        active_tile_stmt,
        None,
    )
    tile_body = tirx.SeqStmt(
        [
            tirx.Bind(safe_idx_var, tirx.Select(block_pid < num_resume, block_pid, zero)),
            tirx.Bind(
                pid_var,
                tirx.Select(
                    block_pid < num_resume,
                    tirx.BufferLoad(resume_meta_buf, [safe_idx_var, zero]),
                    tail_offset + (block_pid - num_resume),
                ),
            ),
            tirx.Bind(
                k0_var,
                tirx.Select(
                    block_pid < num_resume,
                    tirx.BufferLoad(resume_meta_buf, [safe_idx_var, one]),
                    zero,
                ),
            ),
            tirx.Bind(
                slot_var,
                tirx.Select(
                    block_pid < num_resume,
                    tirx.BufferLoad(resume_meta_buf, [safe_idx_var, two]),
                    zero,
                ),
            ),
            guarded_tile,
        ]
    )

    new_params = list(func.params) + [*partial_handles, resume_meta_handle, num_resume, tail_offset, remaining_tiles]
    new_buffer_map = dict(func.buffer_map)
    for ph, pb in zip(partial_handles, partial_bufs):
        new_buffer_map[ph] = pb
    new_buffer_map[resume_meta_handle] = resume_meta_buf

    return _rebuild_prim_func(
        orig_func=func,
        parsed=parsed,
        new_params=new_params,
        new_buffer_map=new_buffer_map,
        outer_var=block_pid,
        outer_extent=remaining_tiles,
        new_tile_body=tile_body,
        extra_alloc_buffers=[],
        symbol_suffix="_vulkan_kloop_mc_offset",
    )
