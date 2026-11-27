"""Vulkan scalar FMA GEMM.

Vulkan targets have no tensor-core instruction lowering in TileLang, so every
GEMM lowers to ordinary scalar fused multiply-add instructions. Each thread
computes a strided subset of the output tile. Fragment operands are staged into
workgroup shared memory first, because the FMA loop lets every thread read the
whole operand tile.
"""

from __future__ import annotations

import math

from tilelang.tileop.gemm.gemm_base import GemmBase
from tilelang.utils.language import is_fragment, is_full_region
from tilelang import language as T
from tilelang.transform.simplify import _Simplify
from tvm.target import Target
from tvm.ir import Range
from tvm import tirx


GEMM_INST_VULKAN_FMA = "vulkan.fma"


def _canonical_threads_m(rows: int, thread_nums: int) -> int:
    """Choose a canonical M-axis thread count that depends only on ``(rows, thread_nums)``.

    Keeping ``threads_m`` invariant across different GEMM output widths ensures
    all 2D fragments of the same row extent ``M`` (e.g. FlashAttention ``acc_s``
    with width ``block_N`` and ``acc_o`` with width ``D``) induce identical 1D
    row-state layouts and avoid ``LayoutConflictException`` in ``T.Parallel``.
    """
    target_tm = thread_nums
    for d in range(1, thread_nums + 1):
        if thread_nums % d == 0 and d * d >= thread_nums:
            target_tm = d
            break

    g = math.gcd(rows, thread_nums)
    best_ge = None
    best_le = 1
    for d in range(1, g + 1):
        if g % d != 0:
            continue
        if d >= target_tm:
            best_ge = d
            break
        best_le = d
    return best_ge if best_ge is not None else best_le


def _tile2d_partition(rows: int, cols: int, thread_nums: int) -> tuple[int, int, int, int, int, int, int] | None:
    """Partition a 2D ``(rows, cols)`` tile across ``thread_nums`` threads.

    Returns ``(threads_m, threads_n, micro_m, micro_n, vec_n, reg_m, reg_rn)``
    when the tile divides evenly into a 2D thread grid ``(threads_m, threads_n)``
    with per-thread micro-tile ``(micro_m, micro_n)`` and contiguous column width
    ``vec_n``; otherwise returns ``None``.
    """
    rows, cols, thread_nums = int(rows), int(cols), int(thread_nums)
    if thread_nums <= 0 or (rows * cols) % thread_nums != 0:
        return None

    tm_canon = _canonical_threads_m(rows, thread_nums)
    tn_canon = thread_nums // tm_canon

    if cols % tn_canon == 0:
        threads_m, threads_n = tm_canon, tn_canon
    else:
        g = math.gcd(rows, thread_nums)
        candidates: list[tuple[int, int, int]] = []
        for d in range(1, g + 1):
            if g % d != 0:
                continue
            tn = thread_nums // d
            if cols % tn != 0:
                continue
            micro_n = cols // tn
            cand_vec_n = 4 if micro_n % 4 == 0 else (2 if micro_n % 2 == 0 else 1)
            candidates.append((d, tn, cand_vec_n))
        if not candidates:
            return None
        threads_m, threads_n, _ = min(candidates, key=lambda item: (abs(item[0] - tm_canon), -item[2], -item[0]))

    micro_m = rows // threads_m
    micro_n = cols // threads_n
    vec_n = 4 if micro_n % 4 == 0 else (2 if micro_n % 2 == 0 else 1)
    repeat_n = micro_n // vec_n

    best_reg = None
    best_score = None
    for reg_m in (8, 4, 2, 1):
        if micro_m % reg_m != 0:
            continue
        for reg_rn in (2, 1):
            if repeat_n % reg_rn != 0:
                continue
            reg_n = reg_rn * vec_n
            if reg_n > 8 or reg_m * reg_n > 32:
                continue
            score = (reg_m * reg_n, -(reg_m + reg_n), reg_rn)
            if best_score is None or score > best_score:
                best_score = score
                best_reg = (reg_m, reg_rn)
    if best_reg is None:
        return None
    reg_m, reg_rn = best_reg
    return (threads_m, threads_n, micro_m, micro_n, vec_n, reg_m, reg_rn)


def _linear_fragment(local_buf, thread_nums: int) -> T.Fragment:
    """Round-robin a multi-dim fragment across threads.

    The buffer is flattened in row-major order and each element ``flat`` is
    mapped to ``(flat % thread_nums, flat // thread_nums)``: thread id
    and per-thread local index. This is the simplest layout that gives every
    thread an equal share of the tile.
    """
    shape = list(local_buf.shape)
    strides = [1 for _ in shape]
    for idx in range(len(shape) - 2, -1, -1):
        strides[idx] = strides[idx + 1] * shape[idx + 1]

    def forward(*indices):
        flat = 0
        for index, stride in zip(indices, strides, strict=True):
            flat += index * stride
        return flat % thread_nums, flat // thread_nums

    return T.Fragment(shape, forward_fn=forward)


def _fragment_layout(local_buf, thread_nums: int) -> T.Fragment:
    """Assign a 2D thread-tile layout when divisible, else linear round-robin."""
    if all(isinstance(d, (int, tirx.IntImm)) for d in local_buf.shape) and isinstance(thread_nums, (int, tirx.IntImm)):
        shape = [int(d) for d in local_buf.shape]
        if len(shape) == 2:
            part = _tile2d_partition(shape[0], shape[1], int(thread_nums))
            if part is not None:
                _, threads_n, micro_m, micro_n, vec_n, _, _ = part
                repeat_n = micro_n // vec_n

                def forward(i, j):
                    tm = i // micro_m
                    rm = i % micro_m
                    j_vec = j // vec_n
                    vn = j % vec_n
                    tn = j_vec % threads_n
                    rn = j_vec // threads_n
                    return tm * threads_n + tn, (rm * repeat_n + rn) * vec_n + vn

                return T.Fragment(shape, forward_fn=forward)
    return _linear_fragment(local_buf, thread_nums)


class GemmVulkanFMA(GemmBase):
    """Vulkan scalar FMA GEMM for every operand/layout combination."""

    def infer_layout(self, target: Target, thread_nums: int):
        """Assign fragment layouts to any fragment operand."""
        layouts = {}
        if is_fragment(self.A):
            layouts[self.A] = _linear_fragment(self.A, thread_nums)
        if is_fragment(self.B):
            layouts[self.B] = _linear_fragment(self.B, thread_nums)
        if is_fragment(self.C):
            layouts[self.C] = _fragment_layout(self.C, thread_nums)
        return layouts

    def lower(
        self,
        layout_map: dict,
        target: Target,
        thread_bounds: Range,
        thread_index: tirx.PrimExpr,
        mbar_phase_expr: tirx.PrimExpr | None = None,
    ):
        """Emit the scalar FMA GEMM prim_func.

        When the output tile divides evenly across ``thread_bounds.extent``,
        each thread accumulates a 2D micro-tile using outer products in local
        registers (``k`` in the outer loop, ``a_reg``/``b_reg`` cached per step)
        to minimize shared-memory traffic; otherwise falls back to a 1D strided
        loop. Shared operands are read directly; fragment input operands are
        staged into ``shared`` memory first so all threads can read the full
        tile.
        """
        M, N, K = self.M, self.N, self.K
        A_region = self.ARegion
        B_region = self.BRegion
        C_region = self.CRegion

        A_buf = A_region.buffer
        B_buf = B_region.buffer
        C_buf = C_region.buffer

        assert len(A_region.region) >= 2, "FMA GEMM requires at least 2D A"
        assert len(B_region.region) >= 2, "FMA GEMM requires at least 2D B"
        assert len(C_region.region) >= 2, "FMA GEMM requires at least 2D C"
        if is_fragment(self.A):
            assert is_full_region(A_region), "Fragment input A must be a full region"
        if is_fragment(self.B):
            assert is_full_region(B_region), "Fragment input B must be a full region"
        if is_fragment(self.C):
            assert is_full_region(C_region), "Fragment output C must be a full region"

        stage_A = is_fragment(self.A)
        stage_B = is_fragment(self.B)
        a_rows = A_region.region[-2].extent
        a_cols = A_region.region[-1].extent
        b_rows = B_region.region[-2].extent
        b_cols = B_region.region[-1].extent
        A_other = [r.min for r in A_region.region[:-2]]
        B_other = [r.min for r in B_region.region[:-2]]
        C_other = [r.min for r in C_region.region[:-2]]
        a0 = A_region.region[-2].min
        a1 = A_region.region[-1].min
        b0 = B_region.region[-2].min
        b1 = B_region.region[-1].min
        c0 = C_region.region[-2].min
        c1 = C_region.region[-1].min

        trans_A = self.trans_A
        trans_B = self.trans_B
        clear_accum = self.clear_accum
        a_dtype = self.a_dtype
        b_dtype = self.b_dtype
        accum_dtype = self.accum_dtype
        thread_nums = thread_bounds.extent
        tid = thread_index - thread_bounds.min

        c_part = None
        if (
            len(C_region.region) == 2
            and isinstance(M, (int, tirx.IntImm))
            and isinstance(N, (int, tirx.IntImm))
            and isinstance(thread_nums, (int, tirx.IntImm))
        ):
            c_part = _tile2d_partition(int(M), int(N), int(thread_nums))

        if c_part is not None:
            _, threads_n, micro_m, micro_n, vec_n, reg_m, reg_rn = c_part
            repeat_n = micro_n // vec_n
            reg_n = reg_rn * vec_n
            outer_m = micro_m // reg_m
            outer_n = repeat_n // reg_rn
            a_vec = math.gcd(reg_m, 4)
            a_outer = reg_m // a_vec

            @T.prim_func
            def _gemm_fma() -> None:
                if stage_A:
                    A_stage = T.alloc_shared((a_rows, a_cols), a_dtype, scope="shared")
                    for a_flat in T.serial(tid, a_rows * a_cols, thread_nums):
                        ai = a_flat // a_cols
                        aj = a_flat % a_cols
                        A_stage[ai, aj] = A_buf[(*A_other, a0 + ai, a1 + aj)]
                if stage_B:
                    B_stage = T.alloc_shared((b_rows, b_cols), b_dtype, scope="shared")
                    for b_flat in T.serial(tid, b_rows * b_cols, thread_nums):
                        bi = b_flat // b_cols
                        bj = b_flat % b_cols
                        B_stage[bi, bj] = B_buf[(*B_other, b0 + bi, b1 + bj)]
                if stage_A or stage_B:
                    T.sync_threads()

                tm = tid // threads_n
                tn = tid % threads_n
                accum = T.alloc_local((reg_m, reg_n), accum_dtype)
                a_reg = T.alloc_local((reg_m,), accum_dtype)
                b_reg = T.alloc_local((reg_n,), accum_dtype)
                for om in T.serial(outer_m):
                    for on in T.serial(outer_n):
                        for rm in T.unroll(reg_m, explicit=True):
                            for rn in T.unroll(reg_rn, explicit=True):
                                for vn in T.unroll(vec_n, explicit=True):
                                    i = tm * micro_m + om * reg_m + rm
                                    j = ((on * reg_rn + rn) * threads_n + tn) * vec_n + vn
                                    if clear_accum:
                                        accum[rm, rn * vec_n + vn] = T.cast(0, accum_dtype)
                                    else:
                                        accum[rm, rn * vec_n + vn] = T.cast(C_buf[(*C_other, c0 + i, c1 + j)], accum_dtype)
                        for k in T.serial(K):
                            if trans_A:
                                for rm_o in T.unroll(a_outer, explicit=True):
                                    for rm_i in T.vectorized(a_vec):
                                        rm = rm_o * a_vec + rm_i
                                        i = tm * micro_m + om * reg_m + rm
                                        a_val = A_stage[k, i] if stage_A else A_buf[(*A_other, a0 + k, a1 + i)]
                                        a_reg[rm] = T.cast(a_val, accum_dtype)
                            else:
                                for rm in T.unroll(reg_m, explicit=True):
                                    i = tm * micro_m + om * reg_m + rm
                                    a_val = A_stage[i, k] if stage_A else A_buf[(*A_other, a0 + i, a1 + k)]
                                    a_reg[rm] = T.cast(a_val, accum_dtype)
                            if trans_B:
                                for rn in T.unroll(reg_rn, explicit=True):
                                    for vn in T.unroll(vec_n, explicit=True):
                                        j = ((on * reg_rn + rn) * threads_n + tn) * vec_n + vn
                                        b_val = B_stage[j, k] if stage_B else B_buf[(*B_other, b0 + j, b1 + k)]
                                        b_reg[rn * vec_n + vn] = T.cast(b_val, accum_dtype)
                            else:
                                for rn in T.unroll(reg_rn, explicit=True):
                                    for vn in T.vectorized(vec_n):
                                        j = ((on * reg_rn + rn) * threads_n + tn) * vec_n + vn
                                        b_val = B_stage[k, j] if stage_B else B_buf[(*B_other, b0 + k, b1 + j)]
                                        b_reg[rn * vec_n + vn] = T.cast(b_val, accum_dtype)
                            for rm in T.unroll(reg_m, explicit=True):
                                for col in T.unroll(reg_n, explicit=True):
                                    accum[rm, col] += a_reg[rm] * b_reg[col]
                        for rm in T.unroll(reg_m, explicit=True):
                            for rn in T.unroll(reg_rn, explicit=True):
                                for vn in T.unroll(vec_n, explicit=True):
                                    i = tm * micro_m + om * reg_m + rm
                                    j = ((on * reg_rn + rn) * threads_n + tn) * vec_n + vn
                                    C_buf[(*C_other, c0 + i, c1 + j)] = T.cast(accum[rm, rn * vec_n + vn], C_buf.dtype)

            return _Simplify(_gemm_fma, inline_let=True)

        @T.prim_func
        def _gemm_fma() -> None:
            accum = T.alloc_local((1,), accum_dtype)
            if stage_A:
                A_stage = T.alloc_shared((a_rows, a_cols), a_dtype, scope="shared")
                for a_flat in T.serial(tid, a_rows * a_cols, thread_nums):
                    ai = a_flat // a_cols
                    aj = a_flat % a_cols
                    A_stage[ai, aj] = A_buf[(*A_other, a0 + ai, a1 + aj)]
            if stage_B:
                B_stage = T.alloc_shared((b_rows, b_cols), b_dtype, scope="shared")
                for b_flat in T.serial(tid, b_rows * b_cols, thread_nums):
                    bi = b_flat // b_cols
                    bj = b_flat % b_cols
                    B_stage[bi, bj] = B_buf[(*B_other, b0 + bi, b1 + bj)]
            if stage_A or stage_B:
                T.sync_threads()

            for c_flat in T.serial(tid, M * N, thread_nums):
                i = c_flat // N
                j = c_flat % N
                if clear_accum:
                    accum[0] = T.cast(0, accum_dtype)
                else:
                    accum[0] = T.cast(C_buf[(*C_other, c0 + i, c1 + j)], accum_dtype)
                for k in T.serial(K):
                    a_i = k if trans_A else i
                    a_j = i if trans_A else k
                    b_i = j if trans_B else k
                    b_j = k if trans_B else j
                    a_val = A_stage[a_i, a_j] if stage_A else A_buf[(*A_other, a0 + a_i, a1 + a_j)]
                    b_val = B_stage[b_i, b_j] if stage_B else B_buf[(*B_other, b0 + b_i, b1 + b_j)]
                    accum[0] += T.cast(a_val, accum_dtype) * T.cast(b_val, accum_dtype)
                C_buf[(*C_other, c0 + i, c1 + j)] = T.cast(accum[0], C_buf.dtype)

        return _Simplify(_gemm_fma, inline_let=True)
