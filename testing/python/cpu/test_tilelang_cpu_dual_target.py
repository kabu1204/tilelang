"""Tests for single-source CPU/Vulkan dual-target compilation and SIMD CPU GEMM."""

from __future__ import annotations

import pytest
import torch

import tilelang
import tilelang.cpu.language as Tcpu
import tilelang.language as T
import tilelang.testing
import tilelang.vulkan.language as Tvk
from tilelang import tvm


def _make_dual_target_gemm(dialect, M: int, N: int, K: int, block_M: int, block_N: int, block_K: int, dtype: str, accum_dtype: str):
    @dialect.prim_func
    def main(
        A: dialect.Tensor((M, K), dtype),
        B: dialect.Tensor((K, N), dtype),
        C: dialect.Tensor((M, N), dtype),
    ):
        with dialect.Kernel(dialect.ceildiv(N, block_N), dialect.ceildiv(M, block_M), threads=128) as (bx, by):
            A_shared = dialect.alloc_shared((block_M, block_K), dtype)
            B_shared = dialect.alloc_shared((block_K, block_N), dtype)
            C_local = dialect.alloc_fragment((block_M, block_N), accum_dtype)
            dialect.clear(C_local)
            for ko in dialect.Pipelined(dialect.ceildiv(K, block_K), num_stages=2):
                dialect.copy(A[by * block_M, ko * block_K], A_shared)
                dialect.copy(B[ko * block_K, bx * block_N], B_shared)
                dialect.sync_threads()
                dialect.gemm(A_shared, B_shared, C_local)
            dialect.copy(C_local, C[by * block_M, bx * block_N])

    return main


def _has_vulkan_runtime() -> bool:
    try:
        return bool(tvm.vulkan(0).exist)
    except Exception:
        return False


@pytest.mark.parametrize(
    ("dialect", "dtype", "accum_dtype", "bm", "bn", "bk"),
    [
        (T, "float32", "float32", 64, 64, 16),
        (Tvk, "float16", "float32", 64, 64, 32),
        (Tcpu, "float16", "float16", 64, 64, 32),
    ],
)
def test_single_source_gemm_cpu_and_vulkan(dialect, dtype: str, accum_dtype: str, bm: int, bn: int, bk: int):
    M, N, K = 128, 128, 64
    func = _make_dual_target_gemm(dialect, M, N, K, bm, bn, bk, dtype, accum_dtype)

    cpu_artifact = tilelang.lower(func, target="c")
    expected_vec_type = "float4" if accum_dtype == "float32" else "half4"
    assert expected_vec_type in cpu_artifact.kernel_source

    cpu_kernel = tilelang.compile(func, out_idx=[2], target="c", execution_backend="cython")
    torch_dtype = getattr(torch, dtype)
    a = torch.randn(M, K, dtype=torch_dtype)
    b = torch.randn(K, N, dtype=torch_dtype)
    c_cpu = cpu_kernel(a, b)
    c_ref = torch.matmul(a.float(), b.float()).to(torch_dtype)

    atol = 1e-4 if dtype == "float32" else (2e-2 if accum_dtype == "float32" else 5e-2)
    rtol = 1e-4 if dtype == "float32" else (2e-2 if accum_dtype == "float32" else 5e-2)
    torch.testing.assert_close(c_cpu, c_ref, rtol=rtol, atol=atol)

    if _has_vulkan_runtime():
        vk_kernel = tilelang.compile(func, out_idx=[2], target="vulkan")
        c_vk = vk_kernel(a, b)
        torch.testing.assert_close(c_vk, c_ref, rtol=rtol, atol=atol)
        torch.testing.assert_close(c_cpu, c_vk, rtol=rtol, atol=atol)


def test_single_source_shared_transpose_and_fragment_reduce_on_cpu():
    M, N = 16, 32

    @Tvk.prim_func
    def shared_transpose(A: Tvk.Tensor((16, 8), "float32"), B: Tvk.Tensor((8, 16), "float32")):
        with Tvk.Kernel(1, threads=32) as _:
            A_shared = Tvk.alloc_shared((16, 8), "float32")
            B_shared = Tvk.alloc_shared((8, 16), "float32")
            Tvk.copy(A, A_shared)
            Tvk.sync_threads()
            Tvk.transpose(A_shared, B_shared)
            Tvk.copy(B_shared, B)

    @Tvk.prim_func
    def fragment_reduce(A: Tvk.Tensor((M, N), "float32"), B: Tvk.Tensor((M,), "float32")):
        with Tvk.Kernel(1, threads=32) as _:
            A_frag = Tvk.alloc_fragment((M, N), "float32")
            B_frag = Tvk.alloc_fragment((M,), "float32")
            Tvk.copy(A, A_frag)
            Tvk.reduce_sum(A_frag, B_frag, dim=1)
            Tvk.copy(B_frag, B)

    @Tvk.prim_func
    def parallel_scale(A: Tvk.Tensor((N,), "float32"), B: Tvk.Tensor((N,), "float32")):
        with Tvk.Kernel(Tvk.ceildiv(N, 16), threads=16) as (bx,):
            for i in Tvk.Parallel(16):
                B[bx * 16 + i] = A[bx * 16 + i] * 2.0

    tr_cpu = tilelang.compile(shared_transpose, out_idx=[1], target="c")
    a_tr = torch.randn(16, 8, dtype=torch.float32)
    torch.testing.assert_close(tr_cpu(a_tr), a_tr.T, rtol=1e-5, atol=1e-5)

    red_cpu = tilelang.compile(fragment_reduce, out_idx=[1], target="c")
    a_red = torch.randn(M, N, dtype=torch.float32)
    torch.testing.assert_close(red_cpu(a_red), a_red.sum(dim=1), rtol=1e-4, atol=1e-4)

    par_cpu = tilelang.compile(parallel_scale, out_idx=[1], target="c")
    a_par = torch.randn(N, dtype=torch.float32)
    torch.testing.assert_close(par_cpu(a_par), a_par * 2.0, rtol=1e-5, atol=1e-5)


def _make_fp16_transpose_gemm(trans_A: bool, trans_B: bool):
    A_shape = (32, 64) if trans_A else (64, 32)
    B_shape = (64, 32) if trans_B else (32, 64)

    @Tcpu.prim_func
    def fp16_gemm(
        A_in: Tcpu.Tensor(A_shape, "float16"),
        B_in: Tcpu.Tensor(B_shape, "float16"),
        C_out: Tcpu.Tensor((64, 64), "float16"),
    ):
        with Tcpu.Kernel(1) as _:
            A_l = Tcpu.alloc_local(A_shape, "float16")
            B_l = Tcpu.alloc_local(B_shape, "float16")
            C_l = Tcpu.alloc_local((64, 64), "float32")
            Tcpu.clear(C_l)
            Tcpu.copy(A_in, A_l)
            Tcpu.copy(B_in, B_l)
            Tcpu.gemm(A_l, B_l, C_l, transpose_A=trans_A, transpose_B=trans_B)
            Tcpu.copy(C_l, C_out)

    return fp16_gemm, A_shape, B_shape


def test_cpu_gemm_subregion_and_mixed_precision():
    # Subregion clear_accum=True must only clear C[16:48, 16:48], preserving surrounding values.
    @Tcpu.prim_func
    def subregion_gemm(
        A: Tcpu.Tensor((32, 32), "float32"),
        B: Tcpu.Tensor((32, 32), "float32"),
        C: Tcpu.Tensor((64, 64), "float32"),
    ):
        with Tcpu.Kernel(1) as _:
            A_l = Tcpu.alloc_local((32, 32), "float32")
            B_l = Tcpu.alloc_local((32, 32), "float32")
            C_l = Tcpu.alloc_local((64, 64), "float32")
            Tcpu.fill(C_l, 7.0)
            Tcpu.copy(A[0:32, 0:16], A_l[0:32, 0:16])
            Tcpu.copy(A[0:32, 16:32], A_l[0:32, 16:32])
            Tcpu.copy(B[0:16, 0:32], B_l[0:16, 0:32])
            Tcpu.copy(B[16:32, 0:32], B_l[16:32, 0:32])
            Tcpu.gemm(A_l[0:32, 0:16], B_l[0:16, 0:32], C_l[16:48, 16:48], clear_accum=True)
            Tcpu.gemm(A_l[0:32, 16:32], B_l[16:32, 0:32], C_l[16:48, 16:48], clear_accum=False)
            Tcpu.copy(C_l, C)

    sub_kernel = tilelang.compile(subregion_gemm, out_idx=[2], target="c")
    a = torch.randn(32, 32, dtype=torch.float32)
    b = torch.randn(32, 32, dtype=torch.float32)
    c = sub_kernel(a, b)
    expected = torch.full((64, 64), 7.0, dtype=torch.float32)
    expected[16:48, 16:48] = a @ b
    torch.testing.assert_close(c, expected, rtol=1e-4, atol=1e-4)

    for trans_A in (False, True):
        for trans_B in (False, True):
            fp16_gemm, A_shape, B_shape = _make_fp16_transpose_gemm(trans_A, trans_B)
            k16 = tilelang.compile(fp16_gemm, out_idx=[2], target="c")
            a16 = torch.randn(A_shape, dtype=torch.float16)
            b16 = torch.randn(B_shape, dtype=torch.float16)
            a_ref = a16.T if trans_A else a16
            b_ref = b16.T if trans_B else b16
            ref16 = (a_ref.float() @ b_ref.float()).half()
            torch.testing.assert_close(k16(a16, b16), ref16, rtol=2e-2, atol=2e-2)


def test_single_source_flash_attention_cpu_and_vulkan():
    B, H, Sq, Skv, D = 1, 2, 64, 128, 32
    block_M, block_N = 32, 32
    scale = (1.0 / D) ** 0.5 * 1.44269504

    def _make_fa(dtype: str, is_causal: bool):
        @T.prim_func
        def flashattn(
            Q: T.Tensor((B, H, Sq, D), dtype),
            K: T.Tensor((B, H, Skv, D), dtype),
            V: T.Tensor((B, H, Skv, D), dtype),
            O: T.Tensor((B, H, Sq, D), dtype),
        ):
            with T.Kernel(T.ceildiv(Sq, block_M), H, B, threads=64) as (bx, by, bz):
                Q_shared = T.alloc_shared((block_M, D), dtype)
                K_shared = T.alloc_shared((block_N, D), dtype)
                V_shared = T.alloc_shared((block_N, D), dtype)
                P_shared = T.alloc_shared((block_M, block_N), dtype)
                acc_s = T.alloc_fragment((block_M, block_N), "float32")
                acc_o = T.alloc_fragment((block_M, D), "float32")
                scores_max = T.alloc_fragment((block_M,), "float32")
                scores_max_prev = T.alloc_fragment((block_M,), "float32")
                scores_scale = T.alloc_fragment((block_M,), "float32")
                scores_sum = T.alloc_fragment((block_M,), "float32")
                logsum = T.alloc_fragment((block_M,), "float32")

                T.copy(Q[bz, by, bx * block_M : (bx + 1) * block_M, :], Q_shared)
                T.fill(acc_o, 0)
                T.fill(logsum, 0)
                T.fill(scores_max, -T.infinity("float32"))

                for k in T.Pipelined(T.ceildiv(Skv, block_N), num_stages=0):
                    T.copy(K[bz, by, k * block_N : (k + 1) * block_N, :], K_shared)
                    T.clear(acc_s)
                    T.gemm(Q_shared, K_shared, acc_s, transpose_B=True)
                    if is_causal:
                        for i, j in T.Parallel(block_M, block_N):
                            q_idx = bx * block_M + i + (Skv - Sq)
                            k_idx = k * block_N + j
                            acc_s[i, j] = T.if_then_else(q_idx >= k_idx, acc_s[i, j], -1e9)

                    T.copy(scores_max, scores_max_prev)
                    T.fill(scores_max, -T.infinity("float32"))
                    T.reduce_max(acc_s, scores_max, dim=1, clear=False)
                    for i in T.Parallel(block_M):
                        scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
                    for i in T.Parallel(block_M):
                        scores_scale[i] = T.exp2(scores_max_prev[i] * scale - scores_max[i] * scale)
                    for i, j in T.Parallel(block_M, block_N):
                        acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
                    T.reduce_sum(acc_s, scores_sum, dim=1)
                    for i in T.Parallel(block_M):
                        logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
                    for i, j in T.Parallel(block_M, D):
                        acc_o[i, j] *= scores_scale[i]

                    T.copy(acc_s, P_shared)
                    T.copy(V[bz, by, k * block_N : (k + 1) * block_N, :], V_shared)
                    T.gemm(P_shared, V_shared, acc_o)

                for i, j in T.Parallel(block_M, D):
                    acc_o[i, j] /= logsum[i]
                T.copy(acc_o, O[bz, by, bx * block_M : (bx + 1) * block_M, :])

        return flashattn

    torch.manual_seed(0)
    for dtype, rtol, atol in [("float32", 1e-4, 1e-4), ("float16", 1e-2, 1e-2)]:
        tdt = getattr(torch, dtype)
        Q = torch.randn((B, H, Sq, D), dtype=tdt)
        K = torch.randn((B, H, Skv, D), dtype=tdt)
        V = torch.randn((B, H, Skv, D), dtype=tdt)
        for is_causal in (False, True):
            scores = torch.einsum("bhqd,bhkd->bhqk", Q.float(), K.float()) / (D**0.5)
            if is_causal:
                mask = torch.tril(torch.ones((Sq, Skv), dtype=torch.bool), diagonal=Skv - Sq)
                scores = scores.masked_fill(~mask, float("-inf"))
            ref = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(scores, dim=-1), V.float()).to(tdt)

            func = _make_fa(dtype, is_causal)
            cpu_kernel = tilelang.compile(func, out_idx=[3], target="c", execution_backend="cython")
            out_cpu = cpu_kernel(Q, K, V)
            torch.testing.assert_close(out_cpu, ref, rtol=rtol, atol=atol)

            if _has_vulkan_runtime():
                vk_kernel = tilelang.compile(func, out_idx=[3], target="vulkan", execution_backend="tvm_ffi")
                out_vk = vk_kernel(Q, K, V)
                torch.testing.assert_close(out_vk, ref, rtol=rtol, atol=atol)
                torch.testing.assert_close(out_cpu, out_vk, rtol=rtol, atol=atol)


def test_single_source_rmsnorm_and_swiglu_cpu_and_vulkan():
    M, D = 64, 64
    block_M = 16

    @T.prim_func
    def rmsnorm(X: T.Tensor((M, D), "float32"), W: T.Tensor((D,), "float32"), Y: T.Tensor((M, D), "float32")):
        with T.Kernel(T.ceildiv(M, block_M), threads=64) as (bx,):
            x_frag = T.alloc_fragment((block_M, D), "float32")
            sq_frag = T.alloc_fragment((block_M, D), "float32")
            sum_frag = T.alloc_fragment((block_M,), "float32")
            w_shared = T.alloc_shared((D,), "float32")
            T.copy(X[bx * block_M : (bx + 1) * block_M, :], x_frag)
            T.copy(W, w_shared)
            for i, j in T.Parallel(block_M, D):
                sq_frag[i, j] = x_frag[i, j] * x_frag[i, j]
            T.reduce_sum(sq_frag, sum_frag, dim=1)
            for i, j in T.Parallel(block_M, D):
                x_frag[i, j] = x_frag[i, j] * T.rsqrt(sum_frag[i] / float(D) + 1e-6) * w_shared[j]
            T.copy(x_frag, Y[bx * block_M : (bx + 1) * block_M, :])

    @T.prim_func
    def swiglu(Gate: T.Tensor((M, D), "float32"), Up: T.Tensor((M, D), "float32"), Out: T.Tensor((M, D), "float32")):
        with T.Kernel(T.ceildiv(M, block_M), threads=64) as (bx,):
            g_frag = T.alloc_fragment((block_M, D), "float32")
            u_frag = T.alloc_fragment((block_M, D), "float32")
            T.copy(Gate[bx * block_M : (bx + 1) * block_M, :], g_frag)
            T.copy(Up[bx * block_M : (bx + 1) * block_M, :], u_frag)
            for i, j in T.Parallel(block_M, D):
                g = g_frag[i, j]
                g_frag[i, j] = (g / (1.0 + T.exp(-g))) * u_frag[i, j]
            T.copy(g_frag, Out[bx * block_M : (bx + 1) * block_M, :])

    torch.manual_seed(0)
    X = torch.randn((M, D), dtype=torch.float32)
    W = torch.randn((D,), dtype=torch.float32)
    rms_ref = X * torch.rsqrt((X * X).mean(dim=-1, keepdim=True) + 1e-6) * W

    G = torch.randn((M, D), dtype=torch.float32)
    U = torch.randn((M, D), dtype=torch.float32)
    swi_ref = torch.nn.functional.silu(G) * U

    rms_cpu = tilelang.compile(rmsnorm, out_idx=[2], target="c", execution_backend="cython")
    swi_cpu = tilelang.compile(swiglu, out_idx=[2], target="c", execution_backend="cython")
    torch.testing.assert_close(rms_cpu(X, W), rms_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(swi_cpu(G, U), swi_ref, rtol=1e-4, atol=1e-4)

    if _has_vulkan_runtime():
        rms_vk = tilelang.compile(rmsnorm, out_idx=[2], target="vulkan", execution_backend="tvm_ffi")
        swi_vk = tilelang.compile(swiglu, out_idx=[2], target="vulkan", execution_backend="tvm_ffi")
        torch.testing.assert_close(rms_vk(X, W), rms_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(swi_vk(G, U), swi_ref, rtol=1e-4, atol=1e-4)


def test_single_source_flash_attention_gqa_d64_d128_and_decode_cpu_vulkan():
    B, Hq, Hkv = 1, 8, 2
    torch.manual_seed(0)

    def _make_gqa_fa(Sq: int, Skv: int, D: int, bm: int, bn: int, is_causal: bool):
        scale = (1.0 / D) ** 0.5 * 1.44269504

        @T.prim_func
        def fa(
            Q: T.Tensor((B, Hq, Sq, D), "float16"),
            K: T.Tensor((B, Hkv, Skv, D), "float16"),
            V: T.Tensor((B, Hkv, Skv, D), "float16"),
            O: T.Tensor((B, Hq, Sq, D), "float16"),
        ):
            with T.Kernel(T.ceildiv(Sq, bm), Hq, B, threads=64) as (bx, by, bz):
                Q_s = T.alloc_shared((bm, D), "float16")
                KV_s = T.alloc_shared((bn, D), "float16")
                P_s = T.alloc_shared((bm, bn), "float16")
                acc_s = T.alloc_fragment((bm, bn), "float32")
                acc_o = T.alloc_fragment((bm, D), "float32")
                scores_max = T.alloc_fragment((bm,), "float32")
                scores_max_prev = T.alloc_fragment((bm,), "float32")
                scores_scale = T.alloc_fragment((bm,), "float32")
                scores_sum = T.alloc_fragment((bm,), "float32")
                logsum = T.alloc_fragment((bm,), "float32")

                T.copy(Q[bz, by, bx * bm : (bx + 1) * bm, :], Q_s)
                T.fill(acc_o, 0)
                T.fill(logsum, 0)
                T.fill(scores_max, -T.infinity("float32"))

                for k in T.Pipelined(T.ceildiv(Skv, bn), num_stages=0):
                    T.copy(K[bz, by // (Hq // Hkv), k * bn : (k + 1) * bn, :], KV_s)
                    T.clear(acc_s)
                    T.gemm(Q_s, KV_s, acc_s, transpose_B=True)
                    if is_causal:
                        for i, j in T.Parallel(bm, bn):
                            q_idx = bx * bm + i + (Skv - Sq)
                            k_idx = k * bn + j
                            acc_s[i, j] = T.if_then_else(q_idx >= k_idx, acc_s[i, j], -1e9)
                    T.copy(scores_max, scores_max_prev)
                    T.fill(scores_max, -T.infinity("float32"))
                    T.reduce_max(acc_s, scores_max, dim=1, clear=False)
                    for i in T.Parallel(bm):
                        scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
                    for i in T.Parallel(bm):
                        scores_scale[i] = T.exp2(scores_max_prev[i] * scale - scores_max[i] * scale)
                    for i, j in T.Parallel(bm, bn):
                        acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
                    T.reduce_sum(acc_s, scores_sum, dim=1)
                    for i in T.Parallel(bm):
                        logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
                    for i, j in T.Parallel(bm, D):
                        acc_o[i, j] *= scores_scale[i]
                    T.copy(acc_s, P_s)
                    T.copy(V[bz, by // (Hq // Hkv), k * bn : (k + 1) * bn, :], KV_s)
                    T.gemm(P_s, KV_s, acc_o)

                for i, j in T.Parallel(bm, D):
                    acc_o[i, j] /= logsum[i]
                T.copy(acc_o, O[bz, by, bx * bm : (bx + 1) * bm, :])

        return fa

    for Sq, Skv, D, bm, bn, causal in [
        (64, 128, 64, 32, 32, True),
        (64, 128, 128, 32, 32, True),
        (1, 256, 128, 1, 64, False),
    ]:
        Q = torch.randn((B, Hq, Sq, D), dtype=torch.float16)
        K = torch.randn((B, Hkv, Skv, D), dtype=torch.float16)
        V = torch.randn((B, Hkv, Skv, D), dtype=torch.float16)
        Kg = K.repeat_interleave(Hq // Hkv, dim=1)
        Vg = V.repeat_interleave(Hq // Hkv, dim=1)
        scores = torch.einsum("bhqd,bhkd->bhqk", Q.float(), Kg.float()) / (D**0.5)
        if causal:
            mask = torch.tril(torch.ones((Sq, Skv), dtype=torch.bool), diagonal=Skv - Sq)
            scores = scores.masked_fill(~mask, float("-inf"))
        ref = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(scores, dim=-1), Vg.float()).half()

        func = _make_gqa_fa(Sq, Skv, D, bm, bn, causal)
        cpu_k = tilelang.compile(func, out_idx=[3], target="c", execution_backend="cython")
        out_cpu = cpu_k(Q, K, V)
        torch.testing.assert_close(out_cpu, ref, rtol=1e-2, atol=1e-2)
        if _has_vulkan_runtime():
            vk_k = tilelang.compile(func, out_idx=[3], target="vulkan", execution_backend="tvm_ffi")
            out_vk = vk_k(Q, K, V)
            torch.testing.assert_close(out_vk, ref, rtol=1e-2, atol=1e-2)

    # Decode M=1 GEMV (fp16 -> fp32 -> fp16)
    M, N, K_dim = 1, 128, 256

    @T.prim_func
    def decode_gemv(A: T.Tensor((M, K_dim), "float16"), W: T.Tensor((K_dim, N), "float16"), C: T.Tensor((M, N), "float16")):
        with T.Kernel(T.ceildiv(N, 64), 1, threads=64) as (bx, by):
            A_s = T.alloc_shared((M, 32), "float16")
            W_s = T.alloc_shared((32, 64), "float16")
            C_l = T.alloc_fragment((M, 64), "float32")
            T.clear(C_l)
            for ko in T.Pipelined(T.ceildiv(K_dim, 32), num_stages=0):
                T.copy(A[by * M, ko * 32], A_s)
                T.copy(W[ko * 32, bx * 64], W_s)
                T.gemm(A_s, W_s, C_l)
            T.copy(C_l, C[by * M, bx * 64])

    A_gemv = torch.randn((M, K_dim), dtype=torch.float16) * 0.1
    W_gemv = torch.randn((K_dim, N), dtype=torch.float16) * 0.1
    gemv_ref = (A_gemv.float() @ W_gemv.float()).half()
    gemv_cpu = tilelang.compile(decode_gemv, out_idx=[2], target="c", execution_backend="cython")
    torch.testing.assert_close(gemv_cpu(A_gemv, W_gemv), gemv_ref, rtol=2e-2, atol=2e-2)
    if _has_vulkan_runtime():
        gemv_vk = tilelang.compile(decode_gemv, out_idx=[2], target="vulkan", execution_backend="tvm_ffi")
        torch.testing.assert_close(gemv_vk(A_gemv, W_gemv), gemv_ref, rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    tilelang.testing.main()
