import gc
import itertools
import os
from time import perf_counter

import numpy as np

import tilelang
import tilelang.language as T
from tilelang import tvm


def get_vulkan_target():
    dev = tvm.vulkan(0)
    if not dev.exist:
        raise RuntimeError("Vulkan device 0 is not available.")
    attrs = {
        "kind": "vulkan",
        "from_device": 0,
        "supports_float16": True,
        "supports_16bit_buffer": True,
        "supports_float32": True,
        "supports_int32": True,
        "max_threads_per_block": int(dev.max_threads_per_block),
        "max_num_threads": int(dev.max_threads_per_block),
        "max_shared_memory_per_block": int(dev.max_shared_memory_per_block),
        "thread_warp_size": 32,
    }
    return tvm.target.Target(attrs)


VULKAN_TARGET = get_vulkan_target()
SIZES = [int(s) for s in os.environ.get("TL_VULKAN_GEMM_SIZES", "2048").split(",")]
DTYPES = [s.strip() for s in os.environ.get("TL_VULKAN_GEMM_DTYPES", "float32,float16").split(",")]
BLOCK_SIZES = [8, 16, 32, 64]
THREADS_PER_BLOCK = 128
COALESCED_WIDTH = 2


def make_gemm(M, N, K, block_M, block_N, block_K, dtype, accum_dtype="float32"):
    @T.prim_func
    def gemm(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=THREADS_PER_BLOCK) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype, scope="shared")
            B_shared = T.alloc_shared((block_K, block_N), dtype, scope="shared")
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_local)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=0):
                T.copy(A[by * block_M, ko * block_K], A_shared, coalesced_width=COALESCED_WIDTH)
                T.copy(B[ko * block_K, bx * block_N], B_shared, coalesced_width=COALESCED_WIDTH)
                for i, j in T.Parallel(block_M, block_N):
                    for kk in T.Serial(block_K):
                        C_local[i, j] += A_shared[i, kk] * B_shared[kk, j]
            T.copy(C_local, C[by * block_M, bx * block_N], coalesced_width=COALESCED_WIDTH)

    return gemm


def get_invalid_config_reason(block_M, block_N, block_K):
    required_lanes = THREADS_PER_BLOCK * COALESCED_WIDTH
    copy_tiles = {
        "A->shared": block_M * block_K,
        "B->shared": block_K * block_N,
        "accum->C": block_M * block_N,
    }
    for copy_name, tile_elems in copy_tiles.items():
        if tile_elems % required_lanes != 0:
            return (
                f"{copy_name} tile has {tile_elems} elements; "
                f"needs to be divisible by {required_lanes} "
                f"(threads={THREADS_PER_BLOCK}, coalesced_width={COALESCED_WIDTH})"
            )
    return None


def bench_vulkan(fn, dev, warmup_ms=25, rep_ms=100):
    start = perf_counter()
    for _ in range(5):
        fn()
    dev.sync()
    estimate_ms = max(((perf_counter() - start) * 1000.0) / 5, 1e-6)

    n_warmup = max(1, int(warmup_ms / estimate_ms))
    n_repeat = max(1, int(rep_ms / estimate_ms))

    for _ in range(n_warmup):
        fn()
    dev.sync()

    times = []
    for _ in range(n_repeat):
        t0 = perf_counter()
        fn()
        dev.sync()
        times.append((perf_counter() - t0) * 1000.0)

    return float(np.mean(times))


def make_vulkan_tensor(array, dev):
    return tvm.runtime.tensor(np.ascontiguousarray(array), dev)


def assert_close(actual, expected, dtype):
    tol = 1e-5 if dtype == "float32" else 1e-2
    np.testing.assert_allclose(actual, expected, atol=tol, rtol=tol)


def print_table(rows):
    if not rows:
        return
    columns = [
        ("M", lambda r: str(r["M"])),
        ("N", lambda r: str(r["N"])),
        ("K", lambda r: str(r["K"])),
        ("dtype", lambda r: r["dtype"]),
        ("block_M", lambda r: str(r["block_M"])),
        ("block_N", lambda r: str(r["block_N"])),
        ("block_K", lambda r: str(r["block_K"])),
        ("latency_ms", lambda r: f"{r['latency_ms']:.4f}"),
        ("TFLOPS", lambda r: f"{r['tflops']:.3f}"),
    ]
    widths = [len(h) for h, _ in columns]
    rendered = [[fmt(r) for _, fmt in columns] for r in rows]
    for row in rendered:
        widths = [max(w, len(v)) for w, v in zip(widths, row)]

    sep = "-+-".join("-" * w for w in widths)
    fmt_row = lambda vals: " | ".join(v.ljust(w) for v, w in zip(vals, widths))
    print(fmt_row([h for h, _ in columns]))
    print(sep)
    for row in rendered:
        print(fmt_row(row))


def sweep():
    gc.disable()
    try:
        _sweep_impl()
    finally:
        gc.enable()


def _sweep_impl():
    dev = tvm.vulkan(0)
    rng = np.random.default_rng(0)
    all_results = []

    for size, dtype in itertools.product(SIZES, DTYPES):
        m = n = k = size
        print(f"\n=== M=N=K={size} dtype={dtype} ===")
        results = []

        for bM, bN, bK in itertools.product(BLOCK_SIZES, repeat=3):
            invalid_reason = get_invalid_config_reason(bM, bN, bK)
            if invalid_reason is not None:
                print(f"  bM={bM:2d} bN={bN:2d} bK={bK:2d}  SKIP ({invalid_reason})", flush=True)
                continue
            try:
                kernel = tilelang.compile(
                    make_gemm(m, n, k, bM, bN, bK, dtype),
                    out_idx=[2],
                    target=VULKAN_TARGET,
                    execution_backend="tvm_ffi",
                )
                dtype_np = np.dtype(dtype)
                a_np = rng.standard_normal((m, k)).astype(np.float32).astype(dtype_np)
                b_np = rng.standard_normal((k, n)).astype(np.float32).astype(dtype_np)
                a = make_vulkan_tensor(a_np, dev)
                b = make_vulkan_tensor(b_np, dev)

                ms = bench_vulkan(lambda: kernel(a, b), dev)
                tflops = 2.0 * m * n * k / (ms * 1e-3) / 1e12
                results.append({
                    "M": m, "N": n, "K": k, "dtype": dtype,
                    "block_M": bM, "block_N": bN, "block_K": bK,
                    "latency_ms": ms, "tflops": tflops,
                    "kernel": kernel,
                })
                print(f"  bM={bM:2d} bN={bN:2d} bK={bK:2d}  {ms:.3f}ms  {tflops:.3f} TFLOPS", flush=True)
            except Exception as e:
                print(f"  bM={bM:2d} bN={bN:2d} bK={bK:2d}  SKIP ({e})", flush=True)

        if results:
            results.sort(key=lambda r: r["tflops"], reverse=True)
            best = results[0]
            kernel = best["kernel"]
            a_np = rng.standard_normal((m, k)).astype(np.float32).astype(np.dtype(dtype))
            b_np = rng.standard_normal((k, n)).astype(np.float32).astype(np.dtype(dtype))
            a = make_vulkan_tensor(a_np, dev)
            b = make_vulkan_tensor(b_np, dev)
            c = kernel(a, b)
            dev.sync()
            expected = (a_np.astype(np.float32) @ b_np.astype(np.float32)).astype(np.dtype(dtype))
            assert_close(c.copyto(tvm.cpu()).numpy(), expected, dtype)
            print(f"  correctness OK (best: bM={best['block_M']} bN={best['block_N']} bK={best['block_K']})")

        all_results.extend(results)

    print("\n=== Full sweep results (sorted by TFLOPS) ===")
    all_results.sort(key=lambda r: r["tflops"], reverse=True)
    print_table(all_results)


if __name__ == "__main__":
    sweep()
