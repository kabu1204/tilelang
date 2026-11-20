"""Vulkan scalar FMA GEMM.

Vulkan targets have no tensor-core instruction lowering in TileLang, so every
GEMM lowers to ordinary scalar fused multiply-add instructions. Each thread
computes a strided subset of the output tile. Fragment operands are staged into
workgroup shared memory first, because the FMA loop lets every thread read the
whole operand tile.
"""

from __future__ import annotations

from tilelang.tileop.gemm.gemm_base import GemmBase
from tilelang.utils.language import is_fragment, is_full_region
from tilelang import language as T
from tilelang.transform.simplify import _Simplify
from tvm.target import Target
from tvm.ir import Range
from tvm import tirx


GEMM_INST_VULKAN_FMA = "vulkan.fma"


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


class GemmVulkanFMA(GemmBase):
    """Vulkan scalar FMA GEMM for every operand/layout combination."""

    def infer_layout(self, target: Target, thread_nums: int):
        """Assign the linear fragment layout to any fragment operand."""
        layouts = {}
        if is_fragment(self.A):
            layouts[self.A] = _linear_fragment(self.A, thread_nums)
        if is_fragment(self.B):
            layouts[self.B] = _linear_fragment(self.B, thread_nums)
        if is_fragment(self.C):
            layouts[self.C] = _linear_fragment(self.C, thread_nums)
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

        Each thread accumulates its assigned output elements with a scalar loop
        over ``K``. Shared operands are read directly; fragment operands are
        staged into ``shared`` memory first so all threads can read the full
        tile. Casts widen operands to ``accum_dtype`` before multiplication so
        narrow input dtypes stay numerically sound.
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

        @T.prim_func
        def _gemm_fma() -> None:
            accum = T.alloc_local((1,), accum_dtype)
            if stage_A:
                A_stage = T.alloc_shared((a_rows, a_cols), a_dtype, scope="shared")
                for a_flat in T.serial(thread_index, a_rows * a_cols, thread_nums):
                    ai = a_flat // a_cols
                    aj = a_flat % a_cols
                    A_stage[ai, aj] = A_buf[(*A_other, a0 + ai, a1 + aj)]
            if stage_B:
                B_stage = T.alloc_shared((b_rows, b_cols), b_dtype, scope="shared")
                for b_flat in T.serial(thread_index, b_rows * b_cols, thread_nums):
                    bi = b_flat // b_cols
                    bj = b_flat % b_cols
                    B_stage[bi, bj] = B_buf[(*B_other, b0 + bi, b1 + bj)]
            if stage_A or stage_B:
                T.sync_threads()

            for c_flat in T.serial(thread_index, M * N, thread_nums):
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
                C_buf[(*C_other, c0 + i, c1 + j)] = accum[0]

        return _Simplify(_gemm_fma, inline_let=True)
