from __future__ import annotations

from tilelang.tileop.gemm.gemm_base import GemmBase
from tilelang.transform.simplify import _Simplify
from tilelang import language as T
from tvm.target import Target
from tvm.ir import Range
from tvm import tirx


GEMM_INST_SCALAR = "cpu.scalar"


def _select_register_blocking(M: int, N: int, trans_B: bool) -> tuple[int, int, int]:
    """Choose ``(reg_m, reg_n, vec_n)`` register tile dimensions for CPU GEMM.

    Picks a vector lane width ``vec_n`` dividing ``N`` (up to 4 lanes, matching
    128-bit NEON registers), then chooses ``reg_n`` and ``reg_m`` so the
    accumulator micro-tile stays within ``<= 16`` vector registers without spills.
    """
    vec_n = 1
    for cand_vec in (4, 2, 1):
        if N % cand_vec == 0:
            vec_n = cand_vec
            break

    reg_n_candidates = (8, 4, 2, 1) if trans_B else (16, 8, 4, 2, 1)
    reg_n = vec_n
    for cand_n in reg_n_candidates:
        if N % cand_n == 0 and cand_n % vec_n == 0:
            reg_n = cand_n
            break

    num_vec = reg_n // vec_n
    reg_m = 1
    for cand_m in (4, 2, 1):
        if M % cand_m == 0 and cand_m * num_vec <= 16:
            reg_m = cand_m
            break

    return reg_m, reg_n, vec_n


class GemmScalar(GemmBase):
    """CPU scalar/SIMD GEMM with ``i -> k -> j`` register micro-tiling."""

    def infer_layout(self, target: Target, thread_nums: int):
        return {}

    def lower(
        self,
        layout_map: dict,
        target: Target,
        thread_bounds: Range,
        thread_index: tirx.PrimExpr,
        mbar_phase_expr: tirx.PrimExpr | None = None,
    ):
        M, N, K = self.M, self.N, self.K
        A_region = self.ARegion
        B_region = self.BRegion
        C_region = self.CRegion

        assert len(A_region.region) >= 2, "GemmScalar requires at least 2D A"
        assert len(B_region.region) >= 2, "GemmScalar requires at least 2D B"
        assert len(C_region.region) >= 2, "GemmScalar requires at least 2D C"

        A_buf = A_region.buffer
        B_buf = B_region.buffer
        C_buf = C_region.buffer
        trans_A = self.trans_A
        trans_B = self.trans_B
        clear_accum = self.clear_accum
        accum_dtype = self.accum_dtype

        # Region offsets for strided/subregion gemm (e.g. T.gemm(A[0:64, :], B, C[64:128, :]))
        A_other = [r.min for r in A_region.region[:-2]]
        B_other = [r.min for r in B_region.region[:-2]]
        C_other = [r.min for r in C_region.region[:-2]]
        a0 = A_region.region[-2].min
        a1 = A_region.region[-1].min
        b0 = B_region.region[-2].min
        b1 = B_region.region[-1].min
        c0 = C_region.region[-2].min
        c1 = C_region.region[-1].min

        clear_const: bool | None = None
        if isinstance(clear_accum, bool):
            clear_const = clear_accum
        elif isinstance(clear_accum, tirx.IntImm):
            clear_const = bool(clear_accum.value)

        if isinstance(M, (int, tirx.IntImm)) and isinstance(N, (int, tirx.IntImm)):
            M_int, N_int = int(M), int(N)
            reg_m, reg_n, vec_n = _select_register_blocking(M_int, N_int, bool(trans_B))
            outer_m = M_int // reg_m
            outer_n = N_int // reg_n
            num_vec = reg_n // vec_n
            vec_loop = (lambda: T.vectorized(vec_n)) if vec_n > 1 else (lambda: T.unroll(1, explicit=True))

            @T.prim_func
            def _gemm_scalar() -> None:
                accum = T.alloc_local((reg_m, reg_n), accum_dtype)
                a_reg = T.alloc_local((reg_m,), accum_dtype)
                b_reg = T.alloc_local((reg_n,), accum_dtype)
                for io in T.serial(outer_m):
                    for jo in T.serial(outer_n):
                        for rm in T.unroll(reg_m, explicit=True):
                            for rv in T.unroll(num_vec, explicit=True):
                                for vn in vec_loop():
                                    i = io * reg_m + rm
                                    j = jo * reg_n + rv * vec_n + vn
                                    if clear_const is True:
                                        accum[rm, rv * vec_n + vn] = T.cast(0, accum_dtype)
                                    elif clear_const is False:
                                        accum[rm, rv * vec_n + vn] = T.cast(C_buf[(*C_other, c0 + i, c1 + j)], accum_dtype)
                                    else:
                                        if clear_accum:
                                            accum[rm, rv * vec_n + vn] = T.cast(0, accum_dtype)
                                        else:
                                            accum[rm, rv * vec_n + vn] = T.cast(C_buf[(*C_other, c0 + i, c1 + j)], accum_dtype)

                        for k in T.serial(K):
                            for rm in T.unroll(reg_m, explicit=True):
                                i = io * reg_m + rm
                                a_val = A_buf[(*A_other, a0 + k, a1 + i)] if trans_A else A_buf[(*A_other, a0 + i, a1 + k)]
                                a_reg[rm] = T.cast(a_val, accum_dtype)

                            if trans_B:
                                for col in T.unroll(reg_n, explicit=True):
                                    j = jo * reg_n + col
                                    b_reg[col] = T.cast(B_buf[(*B_other, b0 + j, b1 + k)], accum_dtype)
                            else:
                                for rv in T.unroll(num_vec, explicit=True):
                                    for vn in vec_loop():
                                        j = jo * reg_n + rv * vec_n + vn
                                        b_reg[rv * vec_n + vn] = T.cast(B_buf[(*B_other, b0 + k, b1 + j)], accum_dtype)

                            for rm in T.unroll(reg_m, explicit=True):
                                for rv in T.unroll(num_vec, explicit=True):
                                    for vn in vec_loop():
                                        col = rv * vec_n + vn
                                        accum[rm, col] += a_reg[rm] * b_reg[col]

                        for rm in T.unroll(reg_m, explicit=True):
                            for rv in T.unroll(num_vec, explicit=True):
                                for vn in vec_loop():
                                    i = io * reg_m + rm
                                    j = jo * reg_n + rv * vec_n + vn
                                    C_buf[(*C_other, c0 + i, c1 + j)] = T.cast(accum[rm, rv * vec_n + vn], C_buf.dtype)

            return _Simplify(_gemm_scalar, inline_let=True)

        @T.prim_func
        def _gemm_scalar() -> None:
            if clear_const is True:
                for i, j in T.grid(M, N):
                    C_buf[(*C_other, c0 + i, c1 + j)] = T.cast(0, C_buf.dtype)
            elif clear_const is None:  # noqa: SIM102
                if clear_accum:
                    for i, j in T.grid(M, N):
                        C_buf[(*C_other, c0 + i, c1 + j)] = T.cast(0, C_buf.dtype)

            a_scalar = T.alloc_local((1,), accum_dtype)
            for i in T.serial(M):
                for k in T.serial(K):
                    a_val = A_buf[(*A_other, a0 + k, a1 + i)] if trans_A else A_buf[(*A_other, a0 + i, a1 + k)]
                    a_scalar[0] = T.cast(a_val, accum_dtype)
                    for j in T.serial(N):
                        b_val = B_buf[(*B_other, b0 + j, b1 + k)] if trans_B else B_buf[(*B_other, b0 + k, b1 + j)]
                        C_buf[(*C_other, c0 + i, c1 + j)] += T.cast(
                            a_scalar[0] * T.cast(b_val, accum_dtype),
                            C_buf.dtype,
                        )

        return _Simplify(_gemm_scalar, inline_let=True)
