"""Step 8 benchmark (Option A): head_dim=64/128 FlashAttention, resident C++ monitor, and LLM Decode KV-Cache."""

import math
import multiprocessing
import os
import statistics
import threading
import time

import torch

from tilelang.handoff import (
    AdaptiveHandoffPolicy,
    HandoffMonitorHandle,
    HandoffPipeline,
    HandoffRuntime,
    compile_preemptive_tile_handoff,
    get_native_monitor_stats,
    warmup_native_handoff_monitor,
)
import tilelang.language as T


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return ordered[lo]
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _cpu_interference_worker(stop_evt, burst_evt, dim: int) -> None:
    torch.set_num_threads(1)
    a = torch.randn((dim, dim), dtype=torch.float32)
    b = torch.randn((dim, dim), dtype=torch.float32)
    c = torch.empty((dim, dim), dtype=torch.float32)
    while not stop_evt.is_set():
        if burst_evt.is_set():
            torch.mm(a, b, out=c)
        else:
            burst_evt.wait(timeout=0.005)


class _BurstyOSCpuLoad:
    """Real multi-process OS CPU background load generator with periodic burst/idle phases."""

    def __init__(self, num_workers: int | None = None, dim: int = 384, burst_on_ms: float = 20.0, burst_off_ms: float = 10.0) -> None:
        self.num_workers = max(1, int(num_workers or os.cpu_count() or 4))
        self.dim = int(dim)
        self.burst_on_ms = float(burst_on_ms)
        self.burst_off_ms = float(burst_off_ms)
        self._ctx = multiprocessing.get_context("spawn")
        self._stop_evt = self._ctx.Event()
        self._burst_evt = self._ctx.Event()
        self._procs: list[multiprocessing.Process] = []
        self._ctrl_stop = threading.Event()
        self._ctrl_thread: threading.Thread | None = None

    def __enter__(self) -> "_BurstyOSCpuLoad":
        self._burst_evt.set()
        for _ in range(self.num_workers):
            p = self._ctx.Process(
                target=_cpu_interference_worker,
                args=(self._stop_evt, self._burst_evt, self.dim),
                daemon=True,
            )
            p.start()
            self._procs.append(p)
        if self.burst_off_ms > 0.0:
            self._ctrl_thread = threading.Thread(target=self._burst_loop, daemon=True)
            self._ctrl_thread.start()
        # Let worker processes finish spawn + warm up matmul loops before timing.
        time.sleep(0.25)
        return self

    def _burst_loop(self) -> None:
        while not self._ctrl_stop.is_set():
            self._burst_evt.set()
            if self._ctrl_stop.wait(timeout=self.burst_on_ms / 1000.0):
                break
            self._burst_evt.clear()
            if self._ctrl_stop.wait(timeout=self.burst_off_ms / 1000.0):
                break

    def __exit__(self, *_exc: object) -> None:
        self._ctrl_stop.set()
        self._burst_evt.set()
        if self._ctrl_thread is not None:
            self._ctrl_thread.join(timeout=2.0)
        self._stop_evt.set()
        for p in self._procs:
            p.join(timeout=2.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=1.0)


def make_gqa_flash_attention(
    B: int,
    Hq: int,
    Hkv: int,
    Sq: int,
    Skv: int,
    D: int,
    block_M: int = 32,
    block_N: int = 32,
    dtype: str = "float16",
    is_causal: bool = True,
    threads: int = 64,
):
    scale = (1.0 / D) ** 0.5 * 1.44269504
    group = Hq // Hkv

    @T.prim_func
    def flashattn(
        Q: T.Tensor((B, Hq, Sq, D), dtype),
        K: T.Tensor((B, Hkv, Skv, D), dtype),
        V: T.Tensor((B, Hkv, Skv, D), dtype),
    ):
        O = T.empty((B, Hq, Sq, D), dtype)
        with T.Kernel(T.ceildiv(Sq, block_M), Hq, B, threads=threads) as (bx, by, bz):
            Q_shared = T.alloc_shared((block_M, D), dtype)
            KV_shared = T.alloc_shared((block_N, D), dtype)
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
                T.copy(K[bz, by // group, k * block_N : (k + 1) * block_N, :], KV_shared)
                T.clear(acc_s)
                T.gemm(Q_shared, KV_shared, acc_s, transpose_B=True)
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
                T.copy(V[bz, by // group, k * block_N : (k + 1) * block_N, :], KV_shared)
                T.gemm(P_shared, KV_shared, acc_o)

            for i, j in T.Parallel(block_M, D):
                acc_o[i, j] /= logsum[i]
            T.copy(acc_o, O[bz, by, bx * block_M : (bx + 1) * block_M, :])
        return O

    return flashattn


def make_decode_kv_attention(
    B: int,
    Hq: int,
    Hkv: int,
    Sq: int,
    MaxSkv: int,
    D: int,
    block_M: int = 1,
    block_N: int = 64,
    dtype: str = "float16",
    threads: int = 64,
):
    scale = (1.0 / D) ** 0.5 * 1.44269504
    group = Hq // Hkv

    @T.prim_func
    def decode_attn(
        Q: T.Tensor((B, Hq, Sq, D), dtype),
        K_cache: T.Tensor((B, Hkv, MaxSkv, D), dtype),
        V_cache: T.Tensor((B, Hkv, MaxSkv, D), dtype),
        kv_len: T.int32,
    ):
        O = T.empty((B, Hq, Sq, D), dtype)
        with T.Kernel(T.ceildiv(Sq, block_M), Hq, B, threads=threads) as (bx, by, bz):
            Q_shared = T.alloc_shared((block_M, D), dtype)
            KV_shared = T.alloc_shared((block_N, D), dtype)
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

            for k in T.Pipelined(T.ceildiv(MaxSkv, block_N), num_stages=0):
                T.copy(K_cache[bz, by // group, k * block_N : (k + 1) * block_N, :], KV_shared)
                T.clear(acc_s)
                T.gemm(Q_shared, KV_shared, acc_s, transpose_B=True)
                for i, j in T.Parallel(block_M, block_N):
                    q_pos = kv_len - Sq + bx * block_M + i
                    k_idx = k * block_N + j
                    acc_s[i, j] = T.if_then_else(k_idx <= q_pos, acc_s[i, j], -1e9)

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
                T.copy(V_cache[bz, by // group, k * block_N : (k + 1) * block_N, :], KV_shared)
                T.gemm(P_shared, KV_shared, acc_o)

            for i, j in T.Parallel(block_M, D):
                acc_o[i, j] /= logsum[i]
            T.copy(acc_o, O[bz, by, bx * block_M : (bx + 1) * block_M, :])
        return O

    return decode_attn


def make_kv_append(B: int, Hkv: int, Sq: int, MaxSkv: int, D: int, dtype: str = "float16", threads: int = 64):
    @T.prim_func
    def kv_append(
        K_new: T.Tensor((B, Hkv, Sq, D), dtype),
        V_new: T.Tensor((B, Hkv, Sq, D), dtype),
        K_cache: T.Tensor((B, Hkv, MaxSkv, D), dtype),
        V_cache: T.Tensor((B, Hkv, MaxSkv, D), dtype),
        kv_pos: T.int32,
    ):
        with T.Kernel(Sq, Hkv, B, threads=threads) as (bx, by, bz):
            for j in T.Parallel(D):
                K_cache[bz, by, kv_pos + bx, j] = K_new[bz, by, bx, j]
                V_cache[bz, by, kv_pos + bx, j] = V_new[bz, by, bx, j]

    return kv_append


def make_gemm_f16(m: int, n: int, k: int, bm: int, bn: int, bk: int, threads: int = 64):
    @T.prim_func
    def gemm(A: T.Tensor((m, k), "float16"), W: T.Tensor((k, n), "float16")):
        C = T.empty((m, n), "float16")
        with T.Kernel(T.ceildiv(n, bn), T.ceildiv(m, bm), threads=threads) as (bx, by):
            A_s = T.alloc_shared((bm, bk), "float16")
            W_s = T.alloc_shared((bk, bn), "float16")
            C_l = T.alloc_fragment((bm, bn), "float32")
            T.clear(C_l)
            for ko in T.Pipelined(T.ceildiv(k, bk), num_stages=0):
                T.copy(A[by * bm, ko * bk], A_s)
                T.copy(W[ko * bk, bx * bn], W_s)
                T.gemm(A_s, W_s, C_l)
            T.copy(C_l, C[by * bm, bx * bn])
        return C

    return gemm


def make_rmsnorm_f16(M: int, D: int, bm: int = 1, threads: int = 64):
    @T.prim_func
    def rmsnorm(X: T.Tensor((M, D), "float16"), W: T.Tensor((D,), "float16")):
        Y = T.empty((M, D), "float16")
        with T.Kernel(T.ceildiv(M, bm), threads=threads) as (bx,):
            x_f = T.alloc_fragment((bm, D), "float32")
            sq_f = T.alloc_fragment((bm, D), "float32")
            sum_f = T.alloc_fragment((bm,), "float32")
            w_s = T.alloc_shared((D,), "float16")
            T.copy(X[bx * bm : (bx + 1) * bm, :], x_f)
            T.copy(W, w_s)
            for i, j in T.Parallel(bm, D):
                sq_f[i, j] = x_f[i, j] * x_f[i, j]
            T.reduce_sum(sq_f, sum_f, dim=1)
            for i, j in T.Parallel(bm, D):
                x_f[i, j] = x_f[i, j] * T.rsqrt(sum_f[i] / float(D) + 1e-6) * T.cast(w_s[j], "float32")
            T.copy(x_f, Y[bx * bm : (bx + 1) * bm, :])
        return Y

    return rmsnorm


def make_swiglu_f16(M: int, D: int, bm: int = 1, threads: int = 64):
    @T.prim_func
    def swiglu(Gate: T.Tensor((M, D), "float16"), Up: T.Tensor((M, D), "float16")):
        Out = T.empty((M, D), "float16")
        with T.Kernel(T.ceildiv(M, bm), threads=threads) as (bx,):
            g_f = T.alloc_fragment((bm, D), "float32")
            u_f = T.alloc_fragment((bm, D), "float32")
            T.copy(Gate[bx * bm : (bx + 1) * bm, :], g_f)
            T.copy(Up[bx * bm : (bx + 1) * bm, :], u_f)
            for i, j in T.Parallel(bm, D):
                g = g_f[i, j]
                g_f[i, j] = (g / (1.0 + T.exp(-g))) * u_f[i, j]
            T.copy(g_f, Out[bx * bm : (bx + 1) * bm, :])
        return Out

    return swiglu


def make_res_add_f16(M: int, D: int, bm: int = 1, threads: int = 64):
    @T.prim_func
    def res_add(A: T.Tensor((M, D), "float16"), B_in: T.Tensor((M, D), "float16")):
        C = T.empty((M, D), "float16")
        with T.Kernel(T.ceildiv(M, bm), threads=threads) as (bx,):
            for i, j in T.Parallel(bm, D):
                C[bx * bm + i, j] = A[bx * bm + i, j] + B_in[bx * bm + i, j]
        return C

    return res_add


def make_split_heads_f16(B: int, H: int, S: int, D: int, bm: int = 1, threads: int = 64):
    @T.prim_func
    def split_heads(X: T.Tensor((B * S, H * D), "float16")):
        Y = T.empty((B, H, S, D), "float16")
        with T.Kernel(T.ceildiv(S, bm), H, B, threads=threads) as (bx, by, bz):
            for i, j in T.Parallel(bm, D):
                Y[bz, by, bx * bm + i, j] = X[bz * S + bx * bm + i, by * D + j]
        return Y

    return split_heads


def make_merge_heads_f16(B: int, H: int, S: int, D: int, bm: int = 1, threads: int = 64):
    @T.prim_func
    def merge_heads(X: T.Tensor((B, H, S, D), "float16")):
        Y = T.empty((B * S, H * D), "float16")
        with T.Kernel(T.ceildiv(B * S, bm), threads=threads) as (bx,):
            for h in T.serial(H):
                for i, j in T.Parallel(bm, D):
                    row = bx * bm + i
                    Y[row, h * D + j] = X[row // S, h, row % S, j]
        return Y

    return merge_heads


def scenario1_resident_monitor():
    warmup_native_handoff_monitor(1)
    s0 = get_native_monitor_stats()
    flag = torch.zeros((1,), dtype=torch.int32, device="cpu")
    policy = AdaptiveHandoffPolicy(mode="deadline", deadline_ms=50.0, use_native_monitor=True)

    # Warm JIT/Python path
    for _ in range(10):
        flag[0] = 0
        HandoffMonitorHandle(flag, None, None, policy, None, 1, 1).stop()

    s_start = get_native_monitor_stats()
    lat_us: list[float] = []
    n_iters = 500
    for _ in range(n_iters):
        flag[0] = 0
        t0 = time.perf_counter()
        h = HandoffMonitorHandle(flag, None, None, policy, None, 1, 1)
        h.stop()
        lat_us.append((time.perf_counter() - t0) * 1e6)
    s_end = get_native_monitor_stats()

    assert s_end["total_spawns"] == s_start["total_spawns"] == s0["total_spawns"]
    assert s_end["total_reuses"] >= s_start["total_reuses"] + n_iters

    print("\n=== 1. Resident C++ Monitor Thread Start/Stop Overhead & Precision ===")
    print(
        f"  500x start+stop: P50={_percentile(lat_us, 50):.2f} us | "
        f"P95={_percentile(lat_us, 95):.2f} us | P99={_percentile(lat_us, 99):.2f} us | "
        f"new_spawns={s_end['total_spawns'] - s_start['total_spawns']} | reuses={s_end['total_reuses'] - s_start['total_reuses']}"
    )
    print(f"  {'Deadline (ms)':>14} {'Median Fire (ms)':>17} {'Median Err (ms)':>16} {'Max Err (ms)':>14}")
    for d in (0.5, 1.0, 2.0):
        times = []
        dp = AdaptiveHandoffPolicy(mode="deadline", deadline_ms=d, use_native_monitor=True)
        for _ in range(10):
            flag[0] = 0
            h = HandoffMonitorHandle(flag, None, None, dp, None, 1, 1)
            while int(flag[0].item()) == 0:
                pass
            times.append(h.stop().trigger_time_ms)
        errs = [t - d for t in times]
        print(f"  {d:14.2f} {statistics.median(times):17.3f} {statistics.median(errs):+16.3f} {max(errs):+14.3f}")


def scenario2_head_dim_64_128_flash_attention():
    B, Hq, Hkv, Sq, Skv = 1, 8, 2, 64, 4096
    torch.manual_seed(0)

    print(f"\n=== 2. FlashAttention D=64/128 GQA (Hq={Hq}, Hkv={Hkv}, Sq={Sq}, Skv={Skv}, 4T UMA) ===")
    for D, dtype, tol in [(64, "float32", 1e-3), (128, "float16", 5e-2)]:
        tdt = getattr(torch, dtype)
        Q = torch.randn((B, Hq, Sq, D), dtype=tdt)
        K = torch.randn((B, Hkv, Skv, D), dtype=tdt)
        V = torch.randn((B, Hkv, Skv, D), dtype=tdt)
        Kg = K.repeat_interleave(Hq // Hkv, dim=1)
        Vg = V.repeat_interleave(Hq // Hkv, dim=1)
        sc = torch.einsum("bhqd,bhkd->bhqk", Q.float(), Kg.float()) / math.sqrt(D)
        mask = torch.tril(torch.ones((Sq, Skv), dtype=torch.bool), diagonal=Skv - Sq)
        ref = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(sc.masked_fill(~mask, float("-inf")), dim=-1), Vg.float()).to(tdt)

        fa = make_gqa_flash_attention(B, Hq, Hkv, Sq, Skv, D, block_M=32, block_N=32, dtype=dtype, is_causal=True)
        ex = compile_preemptive_tile_handoff(fa, enable_kloop_handoff=True, num_cpu_threads=4, k_check_stride=2, progress_stride=2)
        uma_args = ex.prepare_uma(Q, K, V)
        num_k = ex.reduction_info.num_k_steps
        tot_tiles = ex.grid_info.total_tiles

        print(f"  -- D={D}, dtype={dtype}, tiles={tot_tiles}, k_steps={num_k} --")
        print(f"  {'Case':>22} {'cpu_t':>6} {'k_done':>7} {'gpu_t':>6} {'cpu_ms':>8} {'vk_ms':>8} {'total_ms':>9} {'max_err':>10}")
        for label, kwargs in [
            ("0% CPU (Full Vulkan)", {"start_device": "vulkan"}),
            ("25% K-Split", {"tile_split": 0, "k_split": num_k // 4}),
            ("50% K-Split", {"tile_split": 0, "k_split": num_k // 2}),
            ("75% K-Split", {"tile_split": 0, "k_split": (3 * num_k) // 4}),
            ("100% CPU (Full CPU)", {"tile_split": tot_tiles}),
            ("Live Preempt 0.6ms", {"preempt_after_ms": 0.6}),
        ]:
            ex.run(*uma_args, use_uma=True, **kwargs)
            rs = [ex.run(*uma_args, use_uma=True, **kwargs) for _ in range(3)]
            cpu_t = int(statistics.median(r.cpu_tiles for r in rs))
            k_done = int(statistics.median(r.completed_k for r in rs))
            gpu_t = int(statistics.median(r.gpu_tiles for r in rs))
            cpu_m = statistics.median(r.cpu_ms for r in rs)
            vk_m = statistics.median(r.vk_kernel_ms for r in rs)
            tot = statistics.median(r.total_ms for r in rs)
            err = max((r.output.float() - ref.float()).abs().max().item() for r in rs)
            assert err < tol, f"Accuracy error {err} exceeded tol {tol} on D={D} {label}"
            print(f"  {label:>22} {cpu_t:6d} {k_done:7d} {gpu_t:6d} {cpu_m:8.3f} {vk_m:8.3f} {tot:9.3f} {err:10.3e}")


def scenario3_llm_decode_and_gemv():
    B, Hq, Hkv = 1, 8, 2
    torch.manual_seed(0)
    print("\n=== 3. LLM Decode Attention (Long KV-Cache) & GEMV / Skinny GEMM (fp16, 4T UMA) ===")
    print(f"  {'Workload':>30} {'Mode':>18} {'cpu_t':>6} {'k_done':>7} {'gpu_t':>6} {'total_ms':>9} {'max_err':>10}")

    for Sq, Skv, D, bm, bn, preempt_ms in [
        (1, 4096, 128, 1, 64, 0.3),
        (1, 16384, 128, 1, 64, 0.5),
        (8, 4096, 64, 8, 32, 0.4),
        (8, 4096, 128, 8, 32, 0.5),
    ]:
        Q = torch.randn((B, Hq, Sq, D), dtype=torch.float16)
        K = torch.randn((B, Hkv, Skv, D), dtype=torch.float16)
        V = torch.randn((B, Hkv, Skv, D), dtype=torch.float16)
        Kg = K.repeat_interleave(Hq // Hkv, dim=1)
        Vg = V.repeat_interleave(Hq // Hkv, dim=1)
        sc = torch.einsum("bhqd,bhkd->bhqk", Q.float(), Kg.float()) / math.sqrt(D)
        if Sq > 1:
            mask = torch.tril(torch.ones((Sq, Skv), dtype=torch.bool), diagonal=Skv - Sq)
            sc = sc.masked_fill(~mask, float("-inf"))
        ref = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(sc, dim=-1), Vg.float()).half()

        ex = compile_preemptive_tile_handoff(
            make_decode_kv_attention(B, Hq, Hkv, Sq, Skv, D, block_M=bm, block_N=bn, dtype="float16"),
            enable_kloop_handoff=True,
            num_cpu_threads=4,
            k_check_stride=2,
            progress_stride=2,
        )
        uma_args = ex.prepare_uma(Q, K, V, Skv)
        num_k = ex.reduction_info.num_k_steps
        tot_tiles = ex.grid_info.total_tiles
        wlabel = f"DecAttn Sq={Sq} Skv={Skv} D={D}"
        for mlabel, kwargs in [
            ("Full Vulkan", {"start_device": "vulkan"}),
            ("50% K-Split", {"tile_split": 0, "k_split": num_k // 2}),
            ("Full CPU", {"tile_split": tot_tiles}),
            (f"Preempt {preempt_ms}ms", {"preempt_after_ms": preempt_ms}),
        ]:
            ex.run(*uma_args, use_uma=True, **kwargs)
            rs = [ex.run(*uma_args, use_uma=True, **kwargs) for _ in range(3)]
            cpu_t = int(statistics.median(r.cpu_tiles for r in rs))
            k_done = int(statistics.median(r.completed_k for r in rs))
            gpu_t = int(statistics.median(r.gpu_tiles for r in rs))
            tot = statistics.median(r.total_ms for r in rs)
            err = max((r.output.float() - ref.float()).abs().max().item() for r in rs)
            assert err < 5e-2, f"Decode attn error {err} exceeded 5e-2 for {wlabel} {mlabel}"
            print(f"  {wlabel:>30} {mlabel:>18} {cpu_t:6d} {k_done:7d} {gpu_t:6d} {tot:9.3f} {err:10.3e}")

    # Decode GEMV (M=1) and Skinny GEMM (M=8)
    for M_dim, preempt_ms in [(1, 0.25), (8, 0.35)]:
        N_dim, K_dim = 2048, 2048
        A = (torch.randn((M_dim, K_dim), dtype=torch.float32) * (1.0 / math.sqrt(K_dim))).half()
        W = (torch.randn((K_dim, N_dim), dtype=torch.float32) * (1.0 / math.sqrt(K_dim))).half()
        ref_g = (A.float() @ W.float()).half()
        ex_g = compile_preemptive_tile_handoff(
            make_gemm_f16(M_dim, N_dim, K_dim, bm=M_dim, bn=64, bk=32),
            enable_kloop_handoff=True,
            num_cpu_threads=4,
            k_check_stride=4,
            progress_stride=4,
        )
        uma_g = ex_g.prepare_uma(A, W)
        num_k = ex_g.reduction_info.num_k_steps
        tot_tiles = ex_g.grid_info.total_tiles
        wlabel = f"{'GEMV' if M_dim == 1 else 'Skinny'} {M_dim}x{N_dim}x{K_dim}"
        for mlabel, kwargs in [
            ("Full Vulkan", {"start_device": "vulkan"}),
            ("50% K-Split", {"tile_split": 0, "k_split": num_k // 2}),
            ("Full CPU", {"tile_split": tot_tiles}),
            (f"Preempt {preempt_ms}ms", {"preempt_after_ms": preempt_ms}),
        ]:
            ex_g.run(*uma_g, use_uma=True, **kwargs)
            rs = [ex_g.run(*uma_g, use_uma=True, **kwargs) for _ in range(3)]
            cpu_t = int(statistics.median(r.cpu_tiles for r in rs))
            k_done = int(statistics.median(r.completed_k for r in rs))
            gpu_t = int(statistics.median(r.gpu_tiles for r in rs))
            tot = statistics.median(r.total_ms for r in rs)
            err = max((r.output.float() - ref_g.float()).abs().max().item() for r in rs)
            assert err < 5e-2, f"GEMV/Skinny error {err} exceeded 5e-2 for {wlabel} {mlabel}"
            print(f"  {wlabel:>30} {mlabel:>18} {cpu_t:6d} {k_done:7d} {gpu_t:6d} {tot:9.3f} {err:10.3e}")


def _build_4layer_decode_pipeline(
    runtime: HandoffRuntime,
    *,
    B: int = 1,
    Hq: int = 8,
    Hkv: int = 2,
    MaxSkv: int = 4096,
    D: int = 128,
    mlp_dim: int = 512,
    num_layers: int = 4,
) -> HandoffPipeline:
    q_hidden = Hq * D
    kv_hidden = Hkv * D
    ex_rms = compile_preemptive_tile_handoff(make_rmsnorm_f16(1, q_hidden, bm=1), num_cpu_threads=1)
    ex_q = compile_preemptive_tile_handoff(make_gemm_f16(1, q_hidden, q_hidden, bm=1, bn=64, bk=32), num_cpu_threads=4)
    ex_k = compile_preemptive_tile_handoff(make_gemm_f16(1, kv_hidden, q_hidden, bm=1, bn=64, bk=32), num_cpu_threads=4)
    ex_v = compile_preemptive_tile_handoff(make_gemm_f16(1, kv_hidden, q_hidden, bm=1, bn=64, bk=32), num_cpu_threads=4)
    ex_sq = compile_preemptive_tile_handoff(make_split_heads_f16(B, Hq, 1, D, bm=1), num_cpu_threads=4)
    ex_sk = compile_preemptive_tile_handoff(make_split_heads_f16(B, Hkv, 1, D, bm=1), num_cpu_threads=2)
    ex_sv = compile_preemptive_tile_handoff(make_split_heads_f16(B, Hkv, 1, D, bm=1), num_cpu_threads=2)
    ex_kv = compile_preemptive_tile_handoff(make_kv_append(B, Hkv, 1, MaxSkv, D), num_cpu_threads=2)
    ex_attn = compile_preemptive_tile_handoff(
        make_decode_kv_attention(B, Hq, Hkv, 1, MaxSkv, D, block_M=1, block_N=64, dtype="float16"),
        enable_kloop_handoff=True,
        num_cpu_threads=4,
        k_check_stride=2,
        progress_stride=2,
    )
    ex_mh = compile_preemptive_tile_handoff(make_merge_heads_f16(B, Hq, 1, D, bm=1), num_cpu_threads=1)
    ex_o = compile_preemptive_tile_handoff(make_gemm_f16(1, q_hidden, q_hidden, bm=1, bn=64, bk=32), num_cpu_threads=4)
    ex_res = compile_preemptive_tile_handoff(make_res_add_f16(1, q_hidden, bm=1), num_cpu_threads=1)
    ex_gate = compile_preemptive_tile_handoff(make_gemm_f16(1, mlp_dim, q_hidden, bm=1, bn=64, bk=32), num_cpu_threads=4)
    ex_up = compile_preemptive_tile_handoff(make_gemm_f16(1, mlp_dim, q_hidden, bm=1, bn=64, bk=32), num_cpu_threads=4)
    ex_swi = compile_preemptive_tile_handoff(make_swiglu_f16(1, mlp_dim, bm=1), num_cpu_threads=1)
    ex_dn = compile_preemptive_tile_handoff(make_gemm_f16(1, q_hidden, mlp_dim, bm=1, bn=64, bk=32), num_cpu_threads=4)

    pipe = HandoffPipeline(runtime=runtime, use_uma=True)
    cur_x = "x_flat"
    for layer in range(num_layers):
        p = f"l{layer}"
        n1 = f"{p}_n1"
        q_flat = f"{p}_q_flat"
        k_flat = f"{p}_k_flat"
        v_flat = f"{p}_v_flat"
        q_4d = f"{p}_q_4d"
        k_new = f"{p}_k_new"
        v_new = f"{p}_v_new"
        k_cache = f"{p}_k_cache"
        v_cache = f"{p}_v_cache"
        attn_4d = f"{p}_attn_4d"
        attn_flat = f"{p}_attn_flat"
        o_flat = f"{p}_o_flat"
        h1 = f"{p}_h1"
        n2 = f"{p}_n2"
        gate_h = f"{p}_gate_h"
        up_h = f"{p}_up_h"
        mlp_act = f"{p}_mlp_act"
        mlp_out = f"{p}_mlp_out"
        next_x = "out_flat" if layer == num_layers - 1 else f"{p}_out"

        pipe.add_op(f"{p}_rms1", ex_rms, [cur_x, f"{p}_w_norm1"], [n1])
        pipe.add_op(f"{p}_q_proj", ex_q, [n1, f"{p}_wq"], [q_flat])
        pipe.add_op(f"{p}_k_proj", ex_k, [n1, f"{p}_wk"], [k_flat])
        pipe.add_op(f"{p}_v_proj", ex_v, [n1, f"{p}_wv"], [v_flat])
        pipe.add_op(f"{p}_split_q", ex_sq, [q_flat], [q_4d])
        pipe.add_op(f"{p}_split_k", ex_sk, [k_flat], [k_new])
        pipe.add_op(f"{p}_split_v", ex_sv, [v_flat], [v_new])
        pipe.add_op(f"{p}_kv_append", ex_kv, [k_new, v_new], [k_cache, v_cache])
        pipe.add_op(f"{p}_decode_attn", ex_attn, [q_4d, k_cache, v_cache], [attn_4d])
        pipe.add_op(f"{p}_merge", ex_mh, [attn_4d], [attn_flat])
        pipe.add_op(f"{p}_o_proj", ex_o, [attn_flat, f"{p}_wo"], [o_flat])
        pipe.add_op(f"{p}_res1", ex_res, [cur_x, o_flat], [h1])
        pipe.add_op(f"{p}_rms2", ex_rms, [h1, f"{p}_w_norm2"], [n2])
        pipe.add_op(f"{p}_gate", ex_gate, [n2, f"{p}_w_gate"], [gate_h])
        pipe.add_op(f"{p}_up", ex_up, [n2, f"{p}_w_up"], [up_h])
        pipe.add_op(f"{p}_swiglu", ex_swi, [gate_h, up_h], [mlp_act])
        pipe.add_op(f"{p}_down", ex_dn, [mlp_act, f"{p}_w_down"], [mlp_out])
        pipe.add_op(f"{p}_res2", ex_res, [h1, mlp_out], [next_x])
        cur_x = next_x

    pipe.alias("x_3d", "x_flat", (B, 1, q_hidden))
    pipe.alias("out_3d", "out_flat", (B, 1, q_hidden))
    return pipe


def _build_4layer_prefill_pipeline(
    runtime: HandoffRuntime,
    *,
    B: int = 1,
    Hq: int = 4,
    Hkv: int = 2,
    S: int = 64,
    D: int = 64,
    mlp_dim: int = 256,
    num_layers: int = 4,
) -> HandoffPipeline:
    M = B * S
    q_hidden = Hq * D
    kv_hidden = Hkv * D
    ex_rms = compile_preemptive_tile_handoff(make_rmsnorm_f16(M, q_hidden, bm=16), num_cpu_threads=4)
    ex_q = compile_preemptive_tile_handoff(make_gemm_f16(M, q_hidden, q_hidden, bm=32, bn=32, bk=32), num_cpu_threads=4)
    ex_k = compile_preemptive_tile_handoff(make_gemm_f16(M, kv_hidden, q_hidden, bm=32, bn=32, bk=32), num_cpu_threads=4)
    ex_v = compile_preemptive_tile_handoff(make_gemm_f16(M, kv_hidden, q_hidden, bm=32, bn=32, bk=32), num_cpu_threads=4)
    ex_sq = compile_preemptive_tile_handoff(make_split_heads_f16(B, Hq, S, D, bm=32), num_cpu_threads=4)
    ex_sk = compile_preemptive_tile_handoff(make_split_heads_f16(B, Hkv, S, D, bm=32), num_cpu_threads=4)
    ex_sv = compile_preemptive_tile_handoff(make_split_heads_f16(B, Hkv, S, D, bm=32), num_cpu_threads=4)
    ex_fa = compile_preemptive_tile_handoff(
        make_gqa_flash_attention(B, Hq, Hkv, S, S, D, block_M=32, block_N=32, dtype="float16", is_causal=True),
        enable_kloop_handoff=True,
        num_cpu_threads=4,
        k_check_stride=1,
        progress_stride=1,
    )
    ex_mh = compile_preemptive_tile_handoff(make_merge_heads_f16(B, Hq, S, D, bm=16), num_cpu_threads=4)
    ex_o = compile_preemptive_tile_handoff(make_gemm_f16(M, q_hidden, q_hidden, bm=32, bn=32, bk=32), num_cpu_threads=4)
    ex_res = compile_preemptive_tile_handoff(make_res_add_f16(M, q_hidden, bm=16), num_cpu_threads=4)
    ex_gate = compile_preemptive_tile_handoff(make_gemm_f16(M, mlp_dim, q_hidden, bm=32, bn=32, bk=32), num_cpu_threads=4)
    ex_up = compile_preemptive_tile_handoff(make_gemm_f16(M, mlp_dim, q_hidden, bm=32, bn=32, bk=32), num_cpu_threads=4)
    ex_swi = compile_preemptive_tile_handoff(make_swiglu_f16(M, mlp_dim, bm=16), num_cpu_threads=4)
    ex_dn = compile_preemptive_tile_handoff(make_gemm_f16(M, q_hidden, mlp_dim, bm=32, bn=32, bk=32), num_cpu_threads=4)

    pipe = HandoffPipeline(runtime=runtime, use_uma=True)
    cur_x = "x_flat"
    for layer in range(num_layers):
        p = f"l{layer}"
        n1 = f"{p}_n1"
        q_flat = f"{p}_q_flat"
        k_flat = f"{p}_k_flat"
        v_flat = f"{p}_v_flat"
        q_4d = f"{p}_q_4d"
        k_4d = f"{p}_k_4d"
        v_4d = f"{p}_v_4d"
        attn_4d = f"{p}_attn_4d"
        attn_flat = f"{p}_attn_flat"
        o_flat = f"{p}_o_flat"
        h1 = f"{p}_h1"
        n2 = f"{p}_n2"
        gate_h = f"{p}_gate_h"
        up_h = f"{p}_up_h"
        mlp_act = f"{p}_mlp_act"
        mlp_out = f"{p}_mlp_out"
        next_x = "out_flat" if layer == num_layers - 1 else f"{p}_out"

        pipe.add_op(f"{p}_rms1", ex_rms, [cur_x, f"{p}_w_norm1"], [n1])
        pipe.add_op(f"{p}_q_proj", ex_q, [n1, f"{p}_wq"], [q_flat])
        pipe.add_op(f"{p}_k_proj", ex_k, [n1, f"{p}_wk"], [k_flat])
        pipe.add_op(f"{p}_v_proj", ex_v, [n1, f"{p}_wv"], [v_flat])
        pipe.add_op(f"{p}_split_q", ex_sq, [q_flat], [q_4d])
        pipe.add_op(f"{p}_split_k", ex_sk, [k_flat], [k_4d])
        pipe.add_op(f"{p}_split_v", ex_sv, [v_flat], [v_4d])
        pipe.add_op(f"{p}_flashattn", ex_fa, [q_4d, k_4d, v_4d], [attn_4d])
        pipe.add_op(f"{p}_merge", ex_mh, [attn_4d], [attn_flat])
        pipe.add_op(f"{p}_o_proj", ex_o, [attn_flat, f"{p}_wo"], [o_flat])
        pipe.add_op(f"{p}_res1", ex_res, [cur_x, o_flat], [h1])
        pipe.add_op(f"{p}_rms2", ex_rms, [h1, f"{p}_w_norm2"], [n2])
        pipe.add_op(f"{p}_gate", ex_gate, [n2, f"{p}_w_gate"], [gate_h])
        pipe.add_op(f"{p}_up", ex_up, [n2, f"{p}_w_up"], [up_h])
        pipe.add_op(f"{p}_swiglu", ex_swi, [gate_h, up_h], [mlp_act])
        pipe.add_op(f"{p}_down", ex_dn, [mlp_act, f"{p}_w_down"], [mlp_out])
        pipe.add_op(f"{p}_res2", ex_res, [h1, mlp_out], [next_x])
        cur_x = next_x

    pipe.alias("x_3d", "x_flat", (B, S, q_hidden))
    pipe.alias("out_3d", "out_flat", (B, S, q_hidden))
    return pipe


def _make_layer_weights(num_layers: int, q_hidden: int, kv_hidden: int, mlp_dim: int) -> dict[str, torch.Tensor]:
    weights: dict[str, torch.Tensor] = {}
    for layer in range(num_layers):
        p = f"l{layer}"
        weights[f"{p}_w_norm1"] = torch.randn((q_hidden,), dtype=torch.float16) * 0.2
        weights[f"{p}_w_norm2"] = torch.randn((q_hidden,), dtype=torch.float16) * 0.2
        weights[f"{p}_wq"] = (torch.randn((q_hidden, q_hidden), dtype=torch.float32) * (1.0 / math.sqrt(q_hidden))).half()
        weights[f"{p}_wk"] = (torch.randn((q_hidden, kv_hidden), dtype=torch.float32) * (1.0 / math.sqrt(q_hidden))).half()
        weights[f"{p}_wv"] = (torch.randn((q_hidden, kv_hidden), dtype=torch.float32) * (1.0 / math.sqrt(q_hidden))).half()
        weights[f"{p}_wo"] = (torch.randn((q_hidden, q_hidden), dtype=torch.float32) * (1.0 / math.sqrt(q_hidden))).half()
        weights[f"{p}_w_gate"] = (torch.randn((q_hidden, mlp_dim), dtype=torch.float32) * (1.0 / math.sqrt(q_hidden))).half()
        weights[f"{p}_w_up"] = (torch.randn((q_hidden, mlp_dim), dtype=torch.float32) * (1.0 / math.sqrt(q_hidden))).half()
        weights[f"{p}_w_down"] = (torch.randn((mlp_dim, q_hidden), dtype=torch.float32) * (1.0 / math.sqrt(mlp_dim))).half()
    return weights


def scenario4_multilayer_real_cpu_load():
    torch.manual_seed(0)
    n_iters = 20

    # 4A: 4-Layer Decode (72 ops) with persistent UMA KV-Cache Skv=4096, D=128, GQA Hq=8/Hkv=2, fp16
    B, Hq, Hkv, MaxSkv, D, mlp_dim, num_layers = 1, 8, 2, 4096, 128, 512, 4
    q_hidden = Hq * D
    kv_hidden = Hkv * D
    base_len = MaxSkv - n_iters
    decode_weights = _make_layer_weights(num_layers, q_hidden, kv_hidden, mlp_dim)
    decode_x = [torch.randn((B, 1, q_hidden), dtype=torch.float16) * 0.2 for _ in range(n_iters)]

    k_init = {l: torch.randn((B, Hkv, MaxSkv, D), dtype=torch.float16) * 0.1 for l in range(num_layers)}
    v_init = {l: torch.randn((B, Hkv, MaxSkv, D), dtype=torch.float16) * 0.1 for l in range(num_layers)}
    for l in range(num_layers):
        k_init[l][:, :, base_len:, :] = 0
        v_init[l][:, :, base_len:, :] = 0

    decode_policy = AdaptiveHandoffPolicy(
        mode="slowdown",
        slowdown_threshold=1.35,
        consecutive_slow_polls=1,
        warmup_observe_ms=0.20,
        poll_interval_ms=0.20,
        min_savings_ms=0.0,
        min_cpu_ms_for_handoff=0.25,
    )
    rt_dec = HandoffRuntime(
        policy=decode_policy,
        sticky_enter_preemptions=1,
        sticky_enter_slowdown=1.35,
        sticky_exit_slowdown=1.20,
        sticky_enter_slow_ops=4,
        min_sticky_ops=18,
        sticky_cooldown_ms=50.0,
        max_sticky_cooldown_ms=200.0,
        batch_vulkan_ops=True,
    )
    pipe_dec = _build_4layer_decode_pipeline(rt_dec, B=B, Hq=Hq, Hkv=Hkv, MaxSkv=MaxSkv, D=D, mlp_dim=mlp_dim, num_layers=num_layers)
    pipe_dec.prepare_uma(decode_weights)
    pipe_dec.calibrate(warmup=1, runs=2, scalars={"kv_pos": 0, "kv_len": MaxSkv})

    def _reset_decode_kv():
        for l in range(num_layers):
            pipe_dec.get_tensor(f"l{l}_k_cache").cpu_tensor.copy_(k_init[l])
            pipe_dec.get_tensor(f"l{l}_v_cache").cpu_tensor.copy_(v_init[l])

    cpu_ov_dec = {op.name: {"tile_split": op.executor.grid_info.total_tiles} for op in pipe_dec._ops}
    vk_ov_dec = {
        op.name: {"start_device": "vulkan", "defer_vulkan_sync": idx < len(pipe_dec._ops) - 1} for idx, op in enumerate(pipe_dec._ops)
    }

    # Uncontended Pure CPU (also captures exact reference outputs per token)
    _reset_decode_kv()
    pipe_dec.run({"x_3d": decode_x[0]}, outputs=["out_3d"], scalars={"kv_pos": base_len, "kv_len": base_len + 1}, op_overrides=cpu_ov_dec)
    _reset_decode_kv()
    cpu_clean_ms: list[float] = []
    cpu_refs: list[torch.Tensor] = []
    for step in range(n_iters):
        pos = base_len + step
        res = pipe_dec.run(
            {"x_3d": decode_x[step]}, outputs=["out_3d"], scalars={"kv_pos": pos, "kv_len": pos + 1}, op_overrides=cpu_ov_dec
        )
        cpu_clean_ms.append(res.total_ms)
        cpu_refs.append(res.outputs["out_3d"].clone())

    # Pure Vulkan (batched UMA)
    _reset_decode_kv()
    pipe_dec.run({"x_3d": decode_x[0]}, outputs=["out_3d"], scalars={"kv_pos": base_len, "kv_len": base_len + 1}, op_overrides=vk_ov_dec)
    _reset_decode_kv()
    vk_clean_ms: list[float] = []
    vk_max_err = 0.0
    for step in range(n_iters):
        pos = base_len + step
        res = pipe_dec.run({"x_3d": decode_x[step]}, outputs=["out_3d"], scalars={"kv_pos": pos, "kv_len": pos + 1}, op_overrides=vk_ov_dec)
        vk_clean_ms.append(res.total_ms)
        vk_max_err = max(vk_max_err, (res.outputs["out_3d"].float() - cpu_refs[step].float()).abs().max().item())

    # Real OS CPU background load (Decode)
    with _BurstyOSCpuLoad(burst_on_ms=25.0, burst_off_ms=10.0):
        _reset_decode_kv()
        cpu_load_ms: list[float] = []
        for step in range(n_iters):
            pos = base_len + step
            res = pipe_dec.run(
                {"x_3d": decode_x[step]}, outputs=["out_3d"], scalars={"kv_pos": pos, "kv_len": pos + 1}, op_overrides=cpu_ov_dec
            )
            cpu_load_ms.append(res.total_ms)

        _reset_decode_kv()
        rt_dec.reset()
        mon_s0 = get_native_monitor_stats()
        adapt_ms: list[float] = []
        adapt_err = 0.0
        tot_cpu_ops = tot_preempt = tot_sticky = 0
        for step in range(n_iters):
            pos = base_len + step
            res = pipe_dec.run({"x_3d": decode_x[step]}, outputs=["out_3d"], scalars={"kv_pos": pos, "kv_len": pos + 1})
            adapt_ms.append(res.total_ms)
            tot_cpu_ops += res.num_cpu_only_ops
            tot_preempt += res.num_preempted_ops
            tot_sticky += res.num_gpu_sticky_ops
            adapt_err = max(adapt_err, (res.outputs["out_3d"].float() - cpu_refs[step].float()).abs().max().item())
        mon_s1 = get_native_monitor_stats()

    assert max(vk_max_err, adapt_err) < 5e-2
    assert mon_s1["total_spawns"] == mon_s0["total_spawns"]

    print(
        f"\n=== 4A. 4-Layer Decode Pipeline ({len(pipe_dec._ops)} ops, Skv={MaxSkv}, D={D}, fp16) under REAL OS CPU Load ({n_iters} steps) ==="
    )
    print(f"  {'Mode':>36} {'P50(ms)':>8} {'P95(ms)':>8} {'P99(ms)':>8} {'cpu':>6} {'pre':>5} {'stk_vk':>7} {'max_err':>9}")
    print(
        f"  {'Pure CPU (uncontended)':>36} {_percentile(cpu_clean_ms, 50):8.3f} {_percentile(cpu_clean_ms, 95):8.3f} "
        f"{_percentile(cpu_clean_ms, 99):8.3f} {n_iters * len(pipe_dec._ops):6d} {0:5d} {0:7d} {0.0:9.2e}"
    )
    print(
        f"  {'Pure CPU (real OS CPU load)':>36} {_percentile(cpu_load_ms, 50):8.3f} {_percentile(cpu_load_ms, 95):8.3f} "
        f"{_percentile(cpu_load_ms, 99):8.3f} {n_iters * len(pipe_dec._ops):6d} {0:5d} {0:7d} {0.0:9.2e}"
    )
    print(
        f"  {'Pure Vulkan (batched UMA)':>36} {_percentile(vk_clean_ms, 50):8.3f} {_percentile(vk_clean_ms, 95):8.3f} "
        f"{_percentile(vk_clean_ms, 99):8.3f} {0:6d} {0:5d} {n_iters * len(pipe_dec._ops):7d} {vk_max_err:9.2e}"
    )
    print(
        f"  {'Adaptive Sticky+UMA (real OS load)':>36} {_percentile(adapt_ms, 50):8.3f} {_percentile(adapt_ms, 95):8.3f} "
        f"{_percentile(adapt_ms, 99):8.3f} {tot_cpu_ops:6d} {tot_preempt:5d} {tot_sticky:7d} {adapt_err:9.2e}"
    )
    print(
        f"  Monitor pool delta: new_spawns={mon_s1['total_spawns'] - mon_s0['total_spawns']}, "
        f"reuses={mon_s1['total_reuses'] - mon_s0['total_reuses']}"
    )

    # 4B: 4-Layer Prefill (68 ops, S=128, D=64, GQA Hq=4/Hkv=2, fp16) under REAL OS CPU background load
    Bp, Hqp, Hkvp, Sp, Dp, mlpp = 1, 4, 2, 128, 64, 256
    qp_hidden, kvp_hidden = Hqp * Dp, Hkvp * Dp
    prefill_weights = _make_layer_weights(num_layers, qp_hidden, kvp_hidden, mlpp)
    x_prefill = torch.randn((Bp, Sp, qp_hidden), dtype=torch.float16) * 0.2

    prefill_policy = AdaptiveHandoffPolicy(
        mode="slowdown",
        slowdown_threshold=1.35,
        consecutive_slow_polls=1,
        warmup_observe_ms=0.20,
        poll_interval_ms=0.20,
        min_savings_ms=0.0,
        min_cpu_ms_for_handoff=0.25,
    )
    rt_pre = HandoffRuntime(
        policy=prefill_policy,
        sticky_enter_preemptions=1,
        sticky_enter_slowdown=1.35,
        sticky_exit_slowdown=1.20,
        sticky_enter_slow_ops=4,
        min_sticky_ops=17,
        sticky_cooldown_ms=50.0,
        max_sticky_cooldown_ms=200.0,
        batch_vulkan_ops=True,
    )
    pipe_pre = _build_4layer_prefill_pipeline(rt_pre, B=Bp, Hq=Hqp, Hkv=Hkvp, S=Sp, D=Dp, mlp_dim=mlpp, num_layers=num_layers)
    pipe_pre.prepare_uma(prefill_weights)
    pipe_pre.calibrate(warmup=1, runs=2)

    cpu_ov_pre = {op.name: {"tile_split": op.executor.grid_info.total_tiles} for op in pipe_pre._ops}
    vk_ov_pre = {
        op.name: {"start_device": "vulkan", "defer_vulkan_sync": idx < len(pipe_pre._ops) - 1} for idx, op in enumerate(pipe_pre._ops)
    }

    ref_pre = pipe_pre.run({"x_3d": x_prefill}, outputs=["out_3d"], op_overrides=cpu_ov_pre).outputs["out_3d"].clone()
    pre_cpu_clean = [pipe_pre.run({"x_3d": x_prefill}, outputs=["out_3d"], op_overrides=cpu_ov_pre).total_ms for _ in range(n_iters)]
    pipe_pre.run({"x_3d": x_prefill}, outputs=["out_3d"], op_overrides=vk_ov_pre)
    pre_vk_runs = [pipe_pre.run({"x_3d": x_prefill}, outputs=["out_3d"], op_overrides=vk_ov_pre) for _ in range(n_iters)]
    pre_vk_clean = [r.total_ms for r in pre_vk_runs]
    pre_vk_err = max((r.outputs["out_3d"].float() - ref_pre.float()).abs().max().item() for r in pre_vk_runs)

    with _BurstyOSCpuLoad(burst_on_ms=25.0, burst_off_ms=10.0):
        pre_cpu_load = [pipe_pre.run({"x_3d": x_prefill}, outputs=["out_3d"], op_overrides=cpu_ov_pre).total_ms for _ in range(n_iters)]
        rt_pre.reset()
        mon_p0 = get_native_monitor_stats()
        pre_adapt: list[float] = []
        pre_adapt_err = 0.0
        p_cpu_ops = p_preempt = p_sticky = 0
        for _ in range(n_iters):
            res = pipe_pre.run({"x_3d": x_prefill}, outputs=["out_3d"])
            pre_adapt.append(res.total_ms)
            p_cpu_ops += res.num_cpu_only_ops
            p_preempt += res.num_preempted_ops
            p_sticky += res.num_gpu_sticky_ops
            pre_adapt_err = max(pre_adapt_err, (res.outputs["out_3d"].float() - ref_pre.float()).abs().max().item())
        mon_p1 = get_native_monitor_stats()

    assert max(pre_vk_err, pre_adapt_err) < 5e-2
    assert mon_p1["total_spawns"] == mon_p0["total_spawns"]

    print(
        f"\n=== 4B. 4-Layer Prefill Pipeline ({len(pipe_pre._ops)} ops, S={Sp}, D={Dp}, fp16) under REAL OS CPU Load ({n_iters} runs) ==="
    )
    print(f"  {'Mode':>36} {'P50(ms)':>8} {'P95(ms)':>8} {'P99(ms)':>8} {'cpu':>6} {'pre':>5} {'stk_vk':>7} {'max_err':>9}")
    print(
        f"  {'Pure CPU (uncontended)':>36} {_percentile(pre_cpu_clean, 50):8.3f} {_percentile(pre_cpu_clean, 95):8.3f} "
        f"{_percentile(pre_cpu_clean, 99):8.3f} {n_iters * len(pipe_pre._ops):6d} {0:5d} {0:7d} {0.0:9.2e}"
    )
    print(
        f"  {'Pure CPU (real OS CPU load)':>36} {_percentile(pre_cpu_load, 50):8.3f} {_percentile(pre_cpu_load, 95):8.3f} "
        f"{_percentile(pre_cpu_load, 99):8.3f} {n_iters * len(pipe_pre._ops):6d} {0:5d} {0:7d} {0.0:9.2e}"
    )
    print(
        f"  {'Pure Vulkan (batched UMA)':>36} {_percentile(pre_vk_clean, 50):8.3f} {_percentile(pre_vk_clean, 95):8.3f} "
        f"{_percentile(pre_vk_clean, 99):8.3f} {0:6d} {0:5d} {n_iters * len(pipe_pre._ops):7d} {pre_vk_err:9.2e}"
    )
    print(
        f"  {'Adaptive Sticky+UMA (real OS load)':>36} {_percentile(pre_adapt, 50):8.3f} {_percentile(pre_adapt, 95):8.3f} "
        f"{_percentile(pre_adapt, 99):8.3f} {p_cpu_ops:6d} {p_preempt:5d} {p_sticky:7d} {pre_adapt_err:9.2e}"
    )
    print(
        f"  Monitor pool delta: new_spawns={mon_p1['total_spawns'] - mon_p0['total_spawns']}, "
        f"reuses={mon_p1['total_reuses'] - mon_p0['total_reuses']}"
    )


def main():
    scenario1_resident_monitor()
    scenario2_head_dim_64_128_flash_attention()
    scenario3_llm_decode_and_gemv()
    scenario4_multilayer_real_cpu_load()


if __name__ == "__main__":
    main()
