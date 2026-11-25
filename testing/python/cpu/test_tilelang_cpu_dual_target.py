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


if __name__ == "__main__":
    tilelang.testing.main()
