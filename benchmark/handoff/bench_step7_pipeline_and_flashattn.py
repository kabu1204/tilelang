"""Step 7 benchmark (Option A): FlashAttention multi-state continuation & Transformer Block pipeline."""

from __future__ import annotations

import math
import statistics

import torch

from tilelang.handoff import (
    AdaptiveHandoffPolicy,
    HandoffCostModel,
    HandoffPipeline,
    HandoffRuntime,
    compile_preemptive_tile_handoff,
)
import tilelang.language as T


def make_flash_attention(B: int, H: int, Sq: int, Skv: int, D: int, block_M: int = 32, block_N: int = 32, is_causal: bool = True):
    scale = (1.0 / D) ** 0.5 * 1.44269504

    @T.prim_func
    def flashattn(
        Q: T.Tensor((B, H, Sq, D), "float32"),
        K: T.Tensor((B, H, Skv, D), "float32"),
        V: T.Tensor((B, H, Skv, D), "float32"),
    ):
        O = T.empty((B, H, Sq, D), "float32")
        with T.Kernel(T.ceildiv(Sq, block_M), H, B, threads=64) as (bx, by, bz):
            Q_shared = T.alloc_shared((block_M, D), "float32")
            K_shared = T.alloc_shared((block_N, D), "float32")
            V_shared = T.alloc_shared((block_N, D), "float32")
            P_shared = T.alloc_shared((block_M, block_N), "float32")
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
        return O

    return flashattn


def make_gemm(m: int, n: int, k: int, bm: int = 32, bn: int = 32, bk: int = 32):
    @T.prim_func
    def gemm(A: T.Tensor((m, k), "float32"), W: T.Tensor((k, n), "float32")):
        C = T.empty((m, n), "float32")
        with T.Kernel(T.ceildiv(n, bn), T.ceildiv(m, bm), threads=64) as (bx, by):
            A_s = T.alloc_shared((bm, bk), "float32")
            W_s = T.alloc_shared((bk, bn), "float32")
            C_l = T.alloc_fragment((bm, bn), "float32")
            T.clear(C_l)
            for ko in T.Pipelined(T.ceildiv(k, bk), num_stages=0):
                T.copy(A[by * bm, ko * bk], A_s)
                T.copy(W[ko * bk, bx * bn], W_s)
                T.gemm(A_s, W_s, C_l)
            T.copy(C_l, C[by * bm, bx * bn])
        return C

    return gemm


def make_rmsnorm(M: int, D: int, block_M: int = 16):
    @T.prim_func
    def rmsnorm(X: T.Tensor((M, D), "float32"), W: T.Tensor((D,), "float32")):
        Y = T.empty((M, D), "float32")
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
        return Y

    return rmsnorm


def make_swiglu(M: int, D: int, block_M: int = 16):
    @T.prim_func
    def swiglu(Gate: T.Tensor((M, D), "float32"), Up: T.Tensor((M, D), "float32")):
        Out = T.empty((M, D), "float32")
        with T.Kernel(T.ceildiv(M, block_M), threads=64) as (bx,):
            g_frag = T.alloc_fragment((block_M, D), "float32")
            u_frag = T.alloc_fragment((block_M, D), "float32")
            T.copy(Gate[bx * block_M : (bx + 1) * block_M, :], g_frag)
            T.copy(Up[bx * block_M : (bx + 1) * block_M, :], u_frag)
            for i, j in T.Parallel(block_M, D):
                g = g_frag[i, j]
                g_frag[i, j] = (g / (1.0 + T.exp(-g))) * u_frag[i, j]
            T.copy(g_frag, Out[bx * block_M : (bx + 1) * block_M, :])
        return Out

    return swiglu


def make_res_add(M: int, D: int, block_M: int = 16):
    @T.prim_func
    def res_add(A: T.Tensor((M, D), "float32"), B: T.Tensor((M, D), "float32")):
        C = T.empty((M, D), "float32")
        with T.Kernel(T.ceildiv(M, block_M), threads=64) as (bx,):
            for i, j in T.Parallel(block_M, D):
                C[bx * block_M + i, j] = A[bx * block_M + i, j] + B[bx * block_M + i, j]
        return C

    return res_add


def make_split_heads(B: int, H: int, S: int, D: int, block_M: int = 32):
    @T.prim_func
    def split_heads(X: T.Tensor((B * S, H * D), "float32")):
        Y = T.empty((B, H, S, D), "float32")
        with T.Kernel(T.ceildiv(S, block_M), H, B, threads=64) as (bx, by, bz):
            for i, j in T.Parallel(block_M, D):
                Y[bz, by, bx * block_M + i, j] = X[bz * S + bx * block_M + i, by * D + j]
        return Y

    return split_heads


def make_merge_heads(B: int, H: int, S: int, D: int, block_M: int = 16):
    @T.prim_func
    def merge_heads(X: T.Tensor((B, H, S, D), "float32")):
        Y = T.empty((B * S, H * D), "float32")
        with T.Kernel(T.ceildiv(B * S, block_M), threads=64) as (bx,):
            for h in T.serial(H):
                for i, j in T.Parallel(block_M, D):
                    row = bx * block_M + i
                    Y[row, h * D + j] = X[row // S, h, row % S, j]
        return Y

    return merge_heads


def scenario1_flash_attention_multistate():
    B, H, Sq, Skv, D = 1, 2, 64, 4096, 32
    torch.manual_seed(0)
    Q = torch.randn((B, H, Sq, D), dtype=torch.float32)
    K = torch.randn((B, H, Skv, D), dtype=torch.float32)
    V = torch.randn((B, H, Skv, D), dtype=torch.float32)
    scores = torch.einsum("bhqd,bhkd->bhqk", Q, K) / math.sqrt(D)
    mask = torch.tril(torch.ones((Sq, Skv), dtype=torch.bool), diagonal=Skv - Sq)
    ref = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1), V)

    fa = make_flash_attention(B, H, Sq, Skv, D, block_M=32, block_N=32, is_causal=True)
    ex = compile_preemptive_tile_handoff(fa, enable_kloop_handoff=True, num_cpu_threads=4, k_check_stride=2, progress_stride=2)
    uma_args = ex.prepare_uma(Q, K, V)
    num_k = ex.reduction_info.num_k_steps

    print(
        f"\n=== 1. FlashAttention Multi-State (acc_o, scores_max, logsum) K-Loop Continuation (B={B}, H={H}, Sq={Sq}, Skv={Skv}, D={D}, 4T UMA) ==="
    )
    print(f"{'Case':>22} {'cpu_t':>6} {'k_done':>7} {'gpu_t':>6} {'cpu_ms':>8} {'vk_ms':>8} {'total_ms':>9} {'max_err':>10}")

    for label, kwargs in [
        ("0% CPU (Full Vulkan)", {"start_device": "vulkan"}),
        ("25% K-Split", {"tile_split": 0, "k_split": num_k // 4}),
        ("50% K-Split", {"tile_split": 0, "k_split": num_k // 2}),
        ("75% K-Split", {"tile_split": 0, "k_split": (3 * num_k) // 4}),
        ("100% CPU (Full CPU)", {"tile_split": 4}),
        ("Live Preempt 0.8ms", {"preempt_after_ms": 0.8}),
    ]:
        ex.run(*uma_args, use_uma=True, **kwargs)
        rs = [ex.run(*uma_args, use_uma=True, **kwargs) for _ in range(3)]
        cpu_t = int(statistics.median(r.cpu_tiles for r in rs))
        k_done = int(statistics.median(r.completed_k for r in rs))
        gpu_t = int(statistics.median(r.gpu_tiles for r in rs))
        cpu_m = statistics.median(r.cpu_ms for r in rs)
        vk_m = statistics.median(r.vk_kernel_ms for r in rs)
        tot = statistics.median(r.total_ms for r in rs)
        err = max((r.output - ref).abs().max().item() for r in rs)
        print(f"{label:>22} {cpu_t:6d} {k_done:7d} {gpu_t:6d} {cpu_m:8.3f} {vk_m:8.3f} {tot:9.3f} {err:10.3e}")


def scenario2_transformer_block_pipeline():
    B, H, S, D = 1, 8, 512, 32
    M = B * S
    hidden = H * D
    mlp_dim = 512
    torch.manual_seed(0)

    def _build_pipeline(runtime: HandoffRuntime) -> HandoffPipeline:
        ex_rms1 = compile_preemptive_tile_handoff(make_rmsnorm(M, hidden), num_cpu_threads=4)
        ex_q = compile_preemptive_tile_handoff(make_gemm(M, hidden, hidden), num_cpu_threads=4)
        ex_k = compile_preemptive_tile_handoff(make_gemm(M, hidden, hidden), num_cpu_threads=4)
        ex_v = compile_preemptive_tile_handoff(make_gemm(M, hidden, hidden), num_cpu_threads=4)
        ex_sq = compile_preemptive_tile_handoff(make_split_heads(B, H, S, D), num_cpu_threads=4)
        ex_sk = compile_preemptive_tile_handoff(make_split_heads(B, H, S, D), num_cpu_threads=4)
        ex_sv = compile_preemptive_tile_handoff(make_split_heads(B, H, S, D), num_cpu_threads=4)
        ex_fa = compile_preemptive_tile_handoff(
            make_flash_attention(B, H, S, S, D, block_M=32, block_N=32, is_causal=True),
            enable_kloop_handoff=True,
            num_cpu_threads=4,
            k_check_stride=2,
            progress_stride=2,
        )
        ex_mh = compile_preemptive_tile_handoff(make_merge_heads(B, H, S, D), num_cpu_threads=4)
        ex_op = compile_preemptive_tile_handoff(make_gemm(M, hidden, hidden), num_cpu_threads=4)
        ex_r1 = compile_preemptive_tile_handoff(make_res_add(M, hidden), num_cpu_threads=4)
        ex_rms2 = compile_preemptive_tile_handoff(make_rmsnorm(M, hidden), num_cpu_threads=4)
        ex_gt = compile_preemptive_tile_handoff(make_gemm(M, mlp_dim, hidden), num_cpu_threads=4)
        ex_up = compile_preemptive_tile_handoff(make_gemm(M, mlp_dim, hidden), num_cpu_threads=4)
        ex_sw = compile_preemptive_tile_handoff(make_swiglu(M, mlp_dim, block_M=8), num_cpu_threads=4)
        ex_dn = compile_preemptive_tile_handoff(make_gemm(M, hidden, mlp_dim), num_cpu_threads=4)
        ex_r2 = compile_preemptive_tile_handoff(make_res_add(M, hidden), num_cpu_threads=4)

        pipe = HandoffPipeline(runtime=runtime, use_uma=True)
        pipe.add_op("rmsnorm1", ex_rms1, ["x_flat", "w_norm1"], ["n1"])
        pipe.add_op("q_proj", ex_q, ["n1", "wq"], ["q_flat"])
        pipe.add_op("k_proj", ex_k, ["n1", "wk"], ["k_flat"])
        pipe.add_op("v_proj", ex_v, ["n1", "wv"], ["v_flat"])
        pipe.add_op("split_q", ex_sq, ["q_flat"], ["q_4d"])
        pipe.add_op("split_k", ex_sk, ["k_flat"], ["k_4d"])
        pipe.add_op("split_v", ex_sv, ["v_flat"], ["v_4d"])
        pipe.add_op("flashattn", ex_fa, ["q_4d", "k_4d", "v_4d"], ["attn_4d"])
        pipe.add_op("merge_heads", ex_mh, ["attn_4d"], ["attn_flat"])
        pipe.add_op("o_proj", ex_op, ["attn_flat", "wo"], ["o_flat"])
        pipe.add_op("res1", ex_r1, ["x_flat", "o_flat"], ["h1"])
        pipe.add_op("rmsnorm2", ex_rms2, ["h1", "w_norm2"], ["n2"])
        pipe.add_op("gate_proj", ex_gt, ["n2", "w_gate"], ["gate_h"])
        pipe.add_op("up_proj", ex_up, ["n2", "w_up"], ["up_h"])
        pipe.add_op("swiglu", ex_sw, ["gate_h", "up_h"], ["mlp_act"])
        pipe.add_op("down_proj", ex_dn, ["mlp_act", "w_down"], ["mlp_out"])
        pipe.add_op("res2", ex_r2, ["h1", "mlp_out"], ["out_flat"])
        pipe.alias("x_3d", "x_flat", (B, S, hidden))
        pipe.alias("out_3d", "out_flat", (B, S, hidden))
        return pipe

    x_3d = torch.randn((B, S, hidden), dtype=torch.float32) * 0.5
    weights = {
        "w_norm1": torch.randn((hidden,), dtype=torch.float32),
        "w_norm2": torch.randn((hidden,), dtype=torch.float32),
        "wq": torch.randn((hidden, hidden), dtype=torch.float32) * (1.0 / math.sqrt(hidden)),
        "wk": torch.randn((hidden, hidden), dtype=torch.float32) * (1.0 / math.sqrt(hidden)),
        "wv": torch.randn((hidden, hidden), dtype=torch.float32) * (1.0 / math.sqrt(hidden)),
        "wo": torch.randn((hidden, hidden), dtype=torch.float32) * (1.0 / math.sqrt(hidden)),
        "w_gate": torch.randn((hidden, mlp_dim), dtype=torch.float32) * (1.0 / math.sqrt(hidden)),
        "w_up": torch.randn((hidden, mlp_dim), dtype=torch.float32) * (1.0 / math.sqrt(hidden)),
        "w_down": torch.randn((mlp_dim, hidden), dtype=torch.float32) * (1.0 / math.sqrt(mlp_dim)),
    }

    now_sec = [0.0]
    rt_sticky = HandoffRuntime(
        sticky_enter_preemptions=1,
        sticky_enter_slowdown=2.0,
        sticky_exit_slowdown=1.5,
        min_sticky_ops=4,
        sticky_cooldown_ms=30.0,
        batch_vulkan_ops=True,
        sticky_on_deadline=True,
        clock=lambda: now_sec[0],
    )
    pipe = _build_pipeline(rt_sticky)
    pipe.prepare_uma(weights)
    models = pipe.calibrate(warmup=2, runs=3)

    # Pure CPU baseline
    cpu_only_ov = {op.name: {"tile_split": op.executor.grid_info.total_tiles} for op in pipe._ops}
    ref_out = pipe.run({"x_3d": x_3d}, outputs=["out_3d"], op_overrides=cpu_only_ov).outputs["out_3d"].clone()
    cpu_ms = statistics.median(pipe.run({"x_3d": x_3d}, outputs=["out_3d"], op_overrides=cpu_only_ov).total_ms for _ in range(3))

    # Pure Vulkan (per-op sync vs batched)
    vk_sync_ov = {op.name: {"start_device": "vulkan", "defer_vulkan_sync": False} for op in pipe._ops}
    vk_batch_ov = {op.name: {"start_device": "vulkan", "defer_vulkan_sync": idx < len(pipe._ops) - 1} for idx, op in enumerate(pipe._ops)}
    pipe.run({"x_3d": x_3d}, outputs=["out_3d"], op_overrides=vk_sync_ov)
    vk_sync_ms = statistics.median(pipe.run({"x_3d": x_3d}, outputs=["out_3d"], op_overrides=vk_sync_ov).total_ms for _ in range(3))
    pipe.run({"x_3d": x_3d}, outputs=["out_3d"], op_overrides=vk_batch_ov)
    vk_batch_runs = [pipe.run({"x_3d": x_3d}, outputs=["out_3d"], op_overrides=vk_batch_ov) for _ in range(3)]
    vk_batch_ms = statistics.median(r.total_ms for r in vk_batch_runs)
    err_vk = (vk_batch_runs[-1].outputs["out_3d"] - ref_out).abs().max().item()

    # Simulate an uncontended vs contended CPU baseline by scaling cpu_base_ms down on every op
    # (equivalent to 4x CPU slowdown interference across the whole block).
    contended_models = {
        name: HandoffCostModel(
            total_steps=m.total_steps,
            cpu_base_ms=max(0.05, m.cpu_base_ms / 4.0),
            vk_fixed_ms=m.vk_fixed_ms,
            vk_full_ms=m.vk_full_ms,
            mode=m.mode,
        )
        for name, m in models.items()
    }
    slow_policy = AdaptiveHandoffPolicy(
        mode="slowdown",
        slowdown_threshold=1.35,
        consecutive_slow_polls=1,
        warmup_observe_ms=0.15,
        poll_interval_ms=0.15,
        min_savings_ms=0.0,
        min_cpu_ms_for_handoff=0.2,
    )

    # Naive per-op handoff (no cross-op sticky memory: sticky_enter_preemptions=999)
    rt_naive = HandoffRuntime(policy=slow_policy, sticky_enter_preemptions=999, batch_vulkan_ops=False)
    pipe_naive = _build_pipeline(rt_naive)
    pipe_naive.prepare_uma(weights)
    naive_ov = {name: {"cost_model": m} for name, m in contended_models.items()}
    pipe_naive.run({"x_3d": x_3d}, outputs=["out_3d"], op_overrides=naive_ov)
    naive_runs = [pipe_naive.run({"x_3d": x_3d}, outputs=["out_3d"], op_overrides=naive_ov) for _ in range(3)]
    naive_ms = statistics.median(r.total_ms for r in naive_runs)
    naive_res = naive_runs[-1]
    err_naive = (naive_res.outputs["out_3d"] - ref_out).abs().max().item()

    # Cross-op sticky + batched Vulkan command buffer (Block 1: mid-block preemption -> sticky tail)
    sticky_ov = {name: {"cost_model": m, "policy": slow_policy} for name, m in contended_models.items()}
    sticky_ov["q_proj"] = {**sticky_ov["q_proj"], "preempt_after_ms": 0.0}
    rt_sticky.reset()
    now_sec[0] = 0.0
    pipe.run({"x_3d": x_3d}, outputs=["out_3d"], op_overrides=sticky_ov)
    sticky_runs = []
    for _ in range(3):
        rt_sticky.reset()
        now_sec[0] = 0.0
        sticky_runs.append(pipe.run({"x_3d": x_3d}, outputs=["out_3d"], op_overrides=sticky_ov))
    sticky_ms = statistics.median(r.total_ms for r in sticky_runs)
    sticky_res = sticky_runs[-1]
    err_sticky = (sticky_res.outputs["out_3d"] - ref_out).abs().max().item()

    # Cross-op sticky + batched Vulkan command buffer (Block 2: steady-state 17/17 Vulkan sticky)
    sticky_ov_b2 = {name: {"cost_model": m, "policy": slow_policy} for name, m in contended_models.items()}
    b2_runs = [pipe.run({"x_3d": x_3d}, outputs=["out_3d"], op_overrides=sticky_ov_b2) for _ in range(3)]
    b2_ms = statistics.median(r.total_ms for r in b2_runs)
    b2_res = b2_runs[-1]
    err_b2 = (b2_res.outputs["out_3d"] - ref_out).abs().max().item()

    # Recovery after cooldown
    now_sec[0] += 0.050
    healthy_ov = {name: {"cost_model": m, "policy": slow_policy} for name, m in models.items()}
    rec_res = pipe.run({"x_3d": x_3d}, outputs=["out_3d"], op_overrides=healthy_ov)
    err_rec = (rec_res.outputs["out_3d"] - ref_out).abs().max().item()

    print(f"\n=== 2. 17-Op Transformer Block Persistent UMA Pipeline (B={B}, H={H}, S={S}, D={D}, MLP={mlp_dim}) ===")
    print(f"{'Mode':>36} {'total_ms':>9} {'cpu_ops':>8} {'preempt':>8} {'sticky_vk':>10} {'max_err':>10}")
    print(f"{'Pure CPU (4 threads)':>36} {cpu_ms:9.3f} {17:8d} {0:8d} {0:10d} {0.0:10.3e}")
    print(f"{'Pure Vulkan (per-op sync)':>36} {vk_sync_ms:9.3f} {0:8d} {0:8d} {17:10d} {err_vk:10.3e}")
    print(f"{'Pure Vulkan (batched command buf)':>36} {vk_batch_ms:9.3f} {0:8d} {0:8d} {17:10d} {err_vk:10.3e}")
    print(
        f"{'Naive per-op adaptive (no memory)':>36} {naive_ms:9.3f} "
        f"{naive_res.num_cpu_only_ops:8d} {naive_res.num_preempted_ops:8d} {naive_res.num_gpu_sticky_ops:10d} {err_naive:10.3e}"
    )
    print(
        f"{'Sticky + batched UMA (Block 1)':>36} {sticky_ms:9.3f} "
        f"{sticky_res.num_cpu_only_ops:8d} {sticky_res.num_preempted_ops:8d} {sticky_res.num_gpu_sticky_ops:10d} {err_sticky:10.3e}"
    )
    print(
        f"{'Sticky + batched UMA (Block 2)':>36} {b2_ms:9.3f} "
        f"{b2_res.num_cpu_only_ops:8d} {b2_res.num_preempted_ops:8d} {b2_res.num_gpu_sticky_ops:10d} {err_b2:10.3e}"
    )
    print(
        f"{'Post-cooldown CPU recovery':>36} {rec_res.total_ms:9.3f} "
        f"{rec_res.num_cpu_only_ops:8d} {rec_res.num_preempted_ops:8d} {rec_res.num_gpu_sticky_ops:10d} {err_rec:10.3e}"
    )
    assert max(err_vk, err_naive, err_sticky, err_b2, err_rec) < 1e-3
    assert sticky_res.num_preempted_ops == 1 and sticky_res.num_gpu_sticky_ops == 15
    assert b2_res.num_gpu_sticky_ops == 17
    assert rec_res.final_runtime_state == "cpu" and rec_res.num_cpu_only_ops == 17 and rec_res.num_gpu_sticky_ops == 0


def main():
    scenario1_flash_attention_multistate()
    scenario2_transformer_block_pipeline()


if __name__ == "__main__":
    main()
