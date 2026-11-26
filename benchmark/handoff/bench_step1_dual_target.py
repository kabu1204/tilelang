"""Benchmark single-source 2048x2048x2048 T.gemm on CPU (target='c') vs Vulkan (target='vulkan')."""

from __future__ import annotations

import math
import time
import torch
import tilelang
import tilelang.vulkan.language as T
from tilelang import tvm


def make_gemm(M: int, N: int, K: int, bm: int, bn: int, bk: int, dtype: str, accum_dtype: str):
    @T.prim_func
    def main(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(T.ceildiv(N, bn), T.ceildiv(M, bm), threads=128) as (bx, by):
            A_shared = T.alloc_shared((bm, bk), dtype)
            B_shared = T.alloc_shared((bk, bn), dtype)
            C_local = T.alloc_fragment((bm, bn), accum_dtype)
            T.clear(C_local)
            for ko in T.Pipelined(T.ceildiv(K, bk), num_stages=0):
                T.copy(A[by * bm, ko * bk], A_shared)
                T.copy(B[ko * bk, bx * bn], B_shared)
                T.sync_threads()
                T.gemm(A_shared, B_shared, C_local)
            T.copy(C_local, C[by * bm, bx * bn])

    return main


def bench_cpu(kernel, a: torch.Tensor, b: torch.Tensor, warmup: int = 1, iters: int = 3) -> tuple[torch.Tensor, float]:
    out = None
    for _ in range(warmup):
        out = kernel(a, b)
    t0 = time.perf_counter()
    for _ in range(iters):
        out = kernel(a, b)
    dt = (time.perf_counter() - t0) / iters
    return out, dt


def bench_vulkan(kernel, a: torch.Tensor, b: torch.Tensor, warmup: int = 3, iters: int = 10) -> tuple[torch.Tensor, float]:
    dev = tvm.vulkan(0)
    a_vk = tvm.runtime.tensor(a.numpy(), dev)
    b_vk = tvm.runtime.tensor(b.numpy(), dev)
    c_vk = tvm.runtime.empty(a.shape[:-1] + b.shape[-1:], dtype=str(a.dtype).replace("torch.", ""), device=dev)
    for _ in range(warmup):
        kernel(a_vk, b_vk, c_vk)
    dev.sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        kernel(a_vk, b_vk, c_vk)
    dev.sync()
    dt = (time.perf_counter() - t0) / iters
    return torch.from_numpy(c_vk.numpy()), dt


def main() -> None:
    M = N = K = 2048
    flops = 2.0 * M * N * K
    scale = 1.0 / math.sqrt(K)

    configs = [
        ("float16", "float32", 64, 64, 32),
        ("float16", "float16", 64, 64, 32),
        ("float32", "float32", 64, 64, 16),
    ]

    for dtype, accum_dtype, bm, bn, bk in configs:
        torch_dtype = getattr(torch, dtype)
        torch.manual_seed(0)
        a = (torch.randn(M, K, dtype=torch.float32) * scale).to(torch_dtype)
        b = (torch.randn(K, N, dtype=torch.float32) * scale).to(torch_dtype)
        ref = torch.matmul(a.float(), b.float()).to(torch_dtype)

        func = make_gemm(M, N, K, bm, bn, bk, dtype, accum_dtype)
        cpu_kernel = tilelang.compile(func, out_idx=[2], target="c")
        c_cpu, dt_cpu = bench_cpu(cpu_kernel, a, b)
        err_cpu = (c_cpu.float() - ref.float()).abs().max().item()
        tol = 1e-3 if dtype == "float32" else (5e-3 if accum_dtype == "float32" else 5e-2)
        ok_cpu = "OK" if err_cpu <= tol else f"FAIL({err_cpu})"
        print(
            f"[CPU ] dtype={dtype} accum={accum_dtype} tile=({bm},{bn},{bk}) | "
            f"{dt_cpu * 1e3:8.3f} ms | {flops / dt_cpu / 1e9:7.2f} GFLOPS | "
            f"max_abs_err={err_cpu:.5f} | verify={ok_cpu}"
        )

        vk_kernel = tilelang.compile(func, target="vulkan")
        c_vk, dt_vk = bench_vulkan(vk_kernel, a, b)
        err_vk = (c_vk.float() - ref.float()).abs().max().item()
        cpu_vs_vk = (c_cpu.float() - c_vk.float()).abs().max().item()
        ok_vk = "OK" if err_vk <= tol else f"FAIL({err_vk})"
        print(
            f"[VULK] dtype={dtype} accum={accum_dtype} tile=({bm},{bn},{bk}) | "
            f"{dt_vk * 1e3:8.3f} ms | {flops / dt_vk / 1e12:7.3f} TFLOPS | "
            f"max_abs_err={err_vk:.5f} | cpu_vs_vk_max_err={cpu_vs_vk:.5f} | verify={ok_vk}"
        )


if __name__ == "__main__":
    main()
