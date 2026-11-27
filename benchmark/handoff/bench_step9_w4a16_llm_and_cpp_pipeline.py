"""Step 9 benchmark (Direction A): W4A16/W8A16 quantization, C++ pipeline runner, and Qwen2.5-0.5B inference."""

import argparse
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import torch

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from bench_step8_llm_decode_and_resident_monitor import (  # noqa: E402
    _BurstyOSCpuLoad,
    _percentile,
    make_decode_kv_attention,
    make_gemm_f16,
    make_gqa_flash_attention,
    make_kv_append,
    make_merge_heads_f16,
    make_res_add_f16,
    make_split_heads_f16,
)
from gguf_loader import GGUFFile, SimpleBPETokenizer  # noqa: E402
from tilelang.handoff import (  # noqa: E402
    AdaptiveHandoffPolicy,
    HandoffPipeline,
    HandoffRuntime,
    apply_rope_reference,
    compile_preemptive_tile_handoff,
    dequant_w4a16_reference,
    dequant_w8a16_reference,
    get_native_monitor_stats,
    has_native_handoff_pipeline,
    make_rope_kernel,
    make_w4a16_gemm_kernel,
    make_w8a16_gemm_kernel,
    pack_w4a16_weights,
    pack_w8a16_weights,
    precompute_rope_tables,
)
import tilelang.language as T  # noqa: E402

QWEN25_05B_CFG = {
    "hidden_size": 896,
    "intermediate_size": 4864,
    "num_hidden_layers": 24,
    "num_attention_heads": 14,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "group_size": 32,
}


def _calibrate_unique_executors(
    pipe: HandoffPipeline,
    *,
    warmup: int = 1,
    runs: int = 2,
    scalars: dict[str, Any] | None = None,
) -> None:
    """Calibrate each unique executor object once (from its last bound op) for fast startup."""
    seen: set[int] = set()
    for idx in range(len(pipe._ops) - 1, -1, -1):
        op = pipe._ops[idx]
        ex = op.executor
        eid = id(ex)
        if eid in seen:
            continue
        seen.add(eid)
        call_args = pipe._prepared_uma_args[idx]
        if scalars:
            ov = pipe._resolve_op_scalar_overrides(op, scalars, None)
            if ov:
                call_args = list(call_args)
                for s_idx, s_val in ov.items():
                    call_args[s_idx] = s_val
        ex.calibrate(*call_args, use_uma=True, warmup=warmup, runs=runs)


def _cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().to("cpu", dtype=torch.float32).flatten()
    bf = b.detach().to("cpu", dtype=torch.float32).flatten()
    denom = float(af.norm().item() * bf.norm().item())
    if denom <= 1e-12:
        return 1.0 if float((af - bf).abs().max().item()) < 1e-3 else 0.0
    return float(torch.dot(af, bf).item() / denom)


def _generate_synthetic_qwen2_weights(
    num_layers: int,
    *,
    hidden_size: int = 896,
    intermediate_size: int = 4864,
    num_heads: int = 14,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    group_size: int = 32,
    include_fp_ref: bool = False,
) -> tuple[dict[str, torch.Tensor], list[dict[str, torch.Tensor]]]:
    """Generate deterministic packed W4A16 weights for ``num_layers`` Qwen2.5-0.5B layers."""
    kv_hidden = num_kv_heads * head_dim
    assert num_heads * head_dim == hidden_size
    uma_weights: dict[str, torch.Tensor] = {}
    ref_layers: list[dict[str, torch.Tensor]] = []
    inv_h = 1.0 / math.sqrt(hidden_size)
    inv_mlp = 1.0 / math.sqrt(intermediate_size)

    def _pack_proj(name: str, rows_k: int, cols_n: int, scale: float, layer_ref: dict[str, torch.Tensor], ref_key: str) -> None:
        w = (torch.randn((rows_k, cols_n), dtype=torch.float32) * scale).half()
        qw, sc = pack_w4a16_weights(w, group_size=group_size)
        uma_weights[f"{name}_qw"] = qw
        uma_weights[f"{name}_sc"] = sc
        if include_fp_ref:
            layer_ref[ref_key] = dequant_w4a16_reference(qw, sc, group_size=group_size)

    for layer in range(num_layers):
        p = f"l{layer}"
        layer_ref: dict[str, torch.Tensor] = {}
        n1 = torch.ones((hidden_size,), dtype=torch.float16) + torch.randn((hidden_size,), dtype=torch.float16) * 0.05
        n2 = torch.ones((hidden_size,), dtype=torch.float16) + torch.randn((hidden_size,), dtype=torch.float16) * 0.05
        bq = (torch.randn((hidden_size,), dtype=torch.float32) * 0.02).half()
        bk = (torch.randn((kv_hidden,), dtype=torch.float32) * 0.02).half()
        bv = (torch.randn((kv_hidden,), dtype=torch.float32) * 0.02).half()

        uma_weights[f"{p}_norm1"] = n1
        uma_weights[f"{p}_norm2"] = n2
        uma_weights[f"{p}_bq"] = bq
        uma_weights[f"{p}_bk"] = bk
        uma_weights[f"{p}_bv"] = bv
        if include_fp_ref:
            layer_ref["norm1"] = n1
            layer_ref["norm2"] = n2
            layer_ref["bq"] = bq
            layer_ref["bk"] = bk
            layer_ref["bv"] = bv

        _pack_proj(f"{p}_q", hidden_size, hidden_size, inv_h, layer_ref, "wq")
        _pack_proj(f"{p}_k", hidden_size, kv_hidden, inv_h, layer_ref, "wk")
        _pack_proj(f"{p}_v", hidden_size, kv_hidden, inv_h, layer_ref, "wv")
        _pack_proj(f"{p}_o", hidden_size, hidden_size, inv_h, layer_ref, "wo")
        _pack_proj(f"{p}_gate", hidden_size, intermediate_size, inv_h, layer_ref, "wg")
        _pack_proj(f"{p}_up", hidden_size, intermediate_size, inv_h, layer_ref, "wu")
        _pack_proj(f"{p}_down", intermediate_size, hidden_size, inv_mlp, layer_ref, "wd")
        if include_fp_ref:
            ref_layers.append(layer_ref)

    final_norm = torch.ones((hidden_size,), dtype=torch.float16) + torch.randn((hidden_size,), dtype=torch.float16) * 0.05
    uma_weights["final_norm_w"] = final_norm
    if include_fp_ref:
        ref_layers.append({"final_norm_w": final_norm})
    return uma_weights, ref_layers


def _pytorch_qwen2_reference(
    x_seq: torch.Tensor,
    ref_layers: list[dict[str, torch.Tensor]],
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_caches: list[torch.Tensor],
    v_caches: list[torch.Tensor],
    *,
    num_layers: int,
    num_heads: int = 14,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    pos_offset: int = 0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact FP16/FP32 PyTorch Transformer reference matching single-source kernels."""
    S = int(x_seq.shape[0])
    h = x_seq.clone()
    gqa_group = num_heads // num_kv_heads
    scale = 1.0 / math.sqrt(head_dim)

    def _rmsnorm(t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        tf = t.float()
        rms = torch.rsqrt(tf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (tf * rms * w.float()).half()

    for layer in range(num_layers):
        ld = ref_layers[layer]
        n1 = _rmsnorm(h, ld["norm1"])
        q = (n1.float() @ ld["wq"].float() + ld["bq"].float()).half().view(1, S, num_heads, head_dim).transpose(1, 2).contiguous()
        k = (n1.float() @ ld["wk"].float() + ld["bk"].float()).half().view(1, S, num_kv_heads, head_dim).transpose(1, 2).contiguous()
        v = (n1.float() @ ld["wv"].float() + ld["bv"].float()).half().view(1, S, num_kv_heads, head_dim).transpose(1, 2).contiguous()

        q_rot = apply_rope_reference(q, cos, sin, pos_offset=pos_offset)
        k_rot = apply_rope_reference(k, cos, sin, pos_offset=pos_offset)

        k_caches[layer][:, :, pos_offset : pos_offset + S, :] = k_rot
        v_caches[layer][:, :, pos_offset : pos_offset + S, :] = v

        kv_len = pos_offset + S
        k_slice = k_caches[layer][:, :, :kv_len, :].repeat_interleave(gqa_group, dim=1)
        v_slice = v_caches[layer][:, :, :kv_len, :].repeat_interleave(gqa_group, dim=1)
        scores = torch.einsum("bhqd,bhkd->bhqk", q_rot.float(), k_slice.float()) * scale
        if S > 1:
            q_pos = torch.arange(pos_offset, pos_offset + S)[:, None]
            k_pos = torch.arange(0, kv_len)[None, :]
            scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        attn = torch.einsum("bhqk,bhkd->bhqd", probs, v_slice.float()).half()
        attn_flat = attn.transpose(1, 2).contiguous().view(S, num_heads * head_dim)
        o_flat = (attn_flat.float() @ ld["wo"].float()).half()
        h1 = (h.float() + o_flat.float()).half()

        n2 = _rmsnorm(h1, ld["norm2"])
        gate = (n2.float() @ ld["wg"].float()).half()
        up = (n2.float() @ ld["wu"].float()).half()
        mlp_act = (torch.nn.functional.silu(gate.float()) * up.float()).half()
        mlp_out = (mlp_act.float() @ ld["wd"].float()).half()
        h = (h1.float() + mlp_out.float()).half()

    final_w = ref_layers[-1]["final_norm_w"]
    return _rmsnorm(h, final_w)


def _make_rmsnorm_tiled(M: int, D: int, threads: int = 64):
    chunk = 64 if D % 64 == 0 else D
    num_chunks = D // chunk

    @T.prim_func
    def rmsnorm(X: T.Tensor((M, D), "float16"), W: T.Tensor((D,), "float16")):
        Y = T.empty((M, D), "float16")
        with T.Kernel(M, threads=threads) as (bx,):
            sq = T.alloc_fragment((chunk,), "float32")
            sum_f = T.alloc_fragment((1,), "float32")
            acc = T.alloc_fragment((1,), "float32")
            T.fill(acc, 0.0)
            for c in T.serial(num_chunks):
                for j in T.Parallel(chunk):
                    v = T.cast(X[bx, c * chunk + j], "float32")
                    sq[j] = v * v
                T.reduce_sum(sq, sum_f, dim=0)
                acc[0] += sum_f[0]
            inv_rms = T.rsqrt(acc[0] / float(D) + 1e-6)
            for c in T.serial(num_chunks):
                for j in T.Parallel(chunk):
                    idx = c * chunk + j
                    Y[bx, idx] = T.cast(T.cast(X[bx, idx], "float32") * inv_rms * T.cast(W[idx], "float32"), "float16")
        return Y

    return rmsnorm


def _make_swiglu_tiled(M: int, D: int, bm: int = 1, bn: int = 64, threads: int = 64):
    @T.prim_func
    def swiglu(Gate: T.Tensor((M, D), "float16"), Up: T.Tensor((M, D), "float16")):
        Out = T.empty((M, D), "float16")
        with T.Kernel(T.ceildiv(D, bn), T.ceildiv(M, bm), threads=threads) as (bx, by):
            for i, j in T.Parallel(bm, bn):
                r = by * bm + i
                c = bx * bn + j
                g = T.cast(Gate[r, c], "float32")
                u = T.cast(Up[r, c], "float32")
                Out[r, c] = T.cast((g / (1.0 + T.exp(-g))) * u, "float16")
        return Out

    return swiglu


class HandoffQwen2Runner:
    """Reusable W4A16 Qwen2.5 Transformer pipeline runner with shared intermediate UMA slots."""

    def __init__(
        self,
        *,
        num_layers: int = 24,
        hidden_size: int = 896,
        intermediate_size: int = 4864,
        num_heads: int = 14,
        num_kv_heads: int = 2,
        head_dim: int = 64,
        group_size: int = 32,
        max_seq_len: int = 512,
        rope_theta: float = 1000000.0,
    ) -> None:
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.group_size = group_size
        self.max_seq_len = max_seq_len
        self.kv_hidden = num_kv_heads * head_dim
        self.cos_t, self.sin_t = precompute_rope_tables(max_seq_len, head_dim, rope_theta=rope_theta, dtype="float32")

    def build_pipeline(
        self,
        runtime: HandoffRuntime,
        *,
        seq_len: int,
        is_decode: bool,
        use_native_runner: bool | str = "auto",
    ) -> HandoffPipeline:
        M = seq_len
        H = self.hidden_size
        I = self.intermediate_size
        Hq = self.num_heads
        Hkv = self.num_kv_heads
        D = self.head_dim
        KVH = self.kv_hidden
        g = self.group_size
        bm_lin = 1 if is_decode else min(32, M)
        bm_ew = 1 if is_decode else min(16, M)
        threads_ew = 1 if is_decode else 4
        threads_lin = 4

        # Compile each unique operator shape once and reuse across all layers.
        ex_rms = compile_preemptive_tile_handoff(_make_rmsnorm_tiled(M, H), num_cpu_threads=threads_ew)
        ex_q = compile_preemptive_tile_handoff(
            make_w4a16_gemm_kernel(M, H, H, block_M=bm_lin, block_N=64, block_K=32, group_size=g, has_bias=True),
            enable_kloop_handoff=True,
            num_cpu_threads=threads_lin,
            k_check_stride=2,
            progress_stride=2,
        )
        ex_kv_proj = compile_preemptive_tile_handoff(
            make_w4a16_gemm_kernel(M, KVH, H, block_M=bm_lin, block_N=64, block_K=32, group_size=g, has_bias=True),
            enable_kloop_handoff=is_decode,
            num_cpu_threads=threads_lin,
            k_check_stride=2,
            progress_stride=2,
        )
        ex_split_q = compile_preemptive_tile_handoff(make_split_heads_f16(1, Hq, seq_len, D, bm=bm_lin), num_cpu_threads=threads_lin)
        ex_split_k = compile_preemptive_tile_handoff(
            make_split_heads_f16(1, Hkv, seq_len, D, bm=bm_lin), num_cpu_threads=1 if is_decode else 2
        )
        ex_rope_q = compile_preemptive_tile_handoff(
            make_rope_kernel(1, Hq, seq_len, D, self.max_seq_len),
            num_cpu_threads=2 if is_decode else 4,
        )
        ex_rope_k = compile_preemptive_tile_handoff(
            make_rope_kernel(1, Hkv, seq_len, D, self.max_seq_len),
            num_cpu_threads=1 if is_decode else 2,
        )
        ex_kv_app = compile_preemptive_tile_handoff(
            make_kv_append(1, Hkv, seq_len, self.max_seq_len, D),
            num_cpu_threads=1 if is_decode else 2,
        )
        if is_decode:
            ex_attn = compile_preemptive_tile_handoff(
                make_decode_kv_attention(1, Hq, Hkv, 1, self.max_seq_len, D, block_M=1, block_N=64, dtype="float16"),
                enable_kloop_handoff="auto",
                num_cpu_threads=4,
                k_check_stride=2,
                progress_stride=2,
            )
        else:
            ex_attn = compile_preemptive_tile_handoff(
                make_gqa_flash_attention(
                    1, Hq, Hkv, seq_len, seq_len, D, block_M=min(32, seq_len), block_N=min(32, seq_len), dtype="float16", is_causal=True
                ),
                enable_kloop_handoff="auto",
                num_cpu_threads=4,
                k_check_stride=1,
                progress_stride=1,
            )
        ex_merge = compile_preemptive_tile_handoff(make_merge_heads_f16(1, Hq, seq_len, D, bm=bm_ew), num_cpu_threads=threads_ew)
        ex_o = compile_preemptive_tile_handoff(
            make_w4a16_gemm_kernel(M, H, H, block_M=bm_lin, block_N=64, block_K=32, group_size=g, has_bias=False),
            enable_kloop_handoff=True,
            num_cpu_threads=threads_lin,
            k_check_stride=2,
            progress_stride=2,
        )
        ex_res = compile_preemptive_tile_handoff(make_res_add_f16(M, H, bm=bm_ew), num_cpu_threads=threads_ew)
        ex_gate_up = compile_preemptive_tile_handoff(
            make_w4a16_gemm_kernel(M, I, H, block_M=bm_lin, block_N=64, block_K=32, group_size=g, has_bias=False),
            enable_kloop_handoff=is_decode,
            num_cpu_threads=threads_lin,
            k_check_stride=2,
            progress_stride=2,
        )
        ex_swi = compile_preemptive_tile_handoff(_make_swiglu_tiled(M, I, bm=bm_ew, bn=64), num_cpu_threads=threads_ew)
        ex_down = compile_preemptive_tile_handoff(
            make_w4a16_gemm_kernel(M, H, I, block_M=bm_lin, block_N=64, block_K=32, group_size=g, has_bias=False),
            enable_kloop_handoff=True,
            num_cpu_threads=threads_lin,
            k_check_stride=4,
            progress_stride=4,
        )

        pipe = HandoffPipeline(runtime=runtime, use_uma=True, use_native_runner=use_native_runner)
        for layer in range(self.num_layers):
            p = f"l{layer}"
            x_in = "x_in" if layer == 0 else ("act_a" if layer % 2 == 0 else "act_b")
            x_out = "final_norm_in" if layer == self.num_layers - 1 else ("act_b" if layer % 2 == 0 else "act_a")

            pipe.add_op(f"{p}_rms1", ex_rms, [x_in, f"{p}_norm1"], ["norm_buf"])
            pipe.add_op(f"{p}_q_proj", ex_q, ["norm_buf", f"{p}_q_qw", f"{p}_q_sc", f"{p}_bq"], ["q_flat"])
            pipe.add_op(f"{p}_k_proj", ex_kv_proj, ["norm_buf", f"{p}_k_qw", f"{p}_k_sc", f"{p}_bk"], ["k_flat"])
            pipe.add_op(f"{p}_v_proj", ex_kv_proj, ["norm_buf", f"{p}_v_qw", f"{p}_v_sc", f"{p}_bv"], ["v_flat"])
            pipe.add_op(f"{p}_split_q", ex_split_q, ["q_flat"], ["q_4d"])
            pipe.add_op(f"{p}_split_k", ex_split_k, ["k_flat"], ["k_4d"])
            pipe.add_op(f"{p}_split_v", ex_split_k, ["v_flat"], ["v_4d"])
            pipe.add_op(f"{p}_rope_q", ex_rope_q, ["q_4d", "rope_cos", "rope_sin"], ["q_rot"], scalars={"pos_offset": 0})
            pipe.add_op(f"{p}_rope_k", ex_rope_k, ["k_4d", "rope_cos", "rope_sin"], ["k_rot"], scalars={"pos_offset": 0})
            pipe.add_op(
                f"{p}_kv_append",
                ex_kv_app,
                ["k_rot", "v_4d"],
                [f"{p}_k_cache", f"{p}_v_cache"],
                scalars={"kv_pos": 0},
            )
            if is_decode:
                pipe.add_op(
                    f"{p}_attn",
                    ex_attn,
                    ["q_rot", f"{p}_k_cache", f"{p}_v_cache"],
                    ["attn_4d"],
                    scalars={"kv_len": 1},
                )
            else:
                pipe.add_op(f"{p}_attn", ex_attn, ["q_rot", "k_rot", "v_4d"], ["attn_4d"])
            pipe.add_op(f"{p}_merge", ex_merge, ["attn_4d"], ["attn_flat"])
            pipe.add_op(f"{p}_o_proj", ex_o, ["attn_flat", f"{p}_o_qw", f"{p}_o_sc"], ["o_flat"])
            pipe.add_op(f"{p}_res1", ex_res, [x_in, "o_flat"], ["res_h"])
            pipe.add_op(f"{p}_rms2", ex_rms, ["res_h", f"{p}_norm2"], ["norm_buf"])
            pipe.add_op(f"{p}_gate", ex_gate_up, ["norm_buf", f"{p}_gate_qw", f"{p}_gate_sc"], ["gate_h"])
            pipe.add_op(f"{p}_up", ex_gate_up, ["norm_buf", f"{p}_up_qw", f"{p}_up_sc"], ["up_h"])
            pipe.add_op(f"{p}_swiglu", ex_swi, ["gate_h", "up_h"], ["mlp_act"])
            pipe.add_op(f"{p}_down", ex_down, ["mlp_act", f"{p}_down_qw", f"{p}_down_sc"], ["mlp_out"])
            pipe.add_op(f"{p}_res2", ex_res, ["res_h", "mlp_out"], [x_out])

        pipe.add_op("final_norm", ex_rms, ["final_norm_in", "final_norm_w"], ["out_flat"])
        return pipe


def scenario1_quantized_gemm_and_kloop():
    torch.manual_seed(0)
    print("\n=== 1. W4A16 & W8A16 Single-Source Quantized GEMM/GEMV + Mid-K-Loop Handoff (4T UMA) ===")
    print(f"  {'Workload':>36} {'Mode':>18} {'cpu_t':>6} {'k_done':>7} {'gpu_t':>6} {'ms':>8} {'max_err':>10}")

    configs = [
        ("W4A16 Prefill Gate 64x4864x896", "w4", 64, 4864, 896, 32, 64, 32, False, 0.8),
        ("W4A16 Prefill Q-Bias 64x896x896", "w4", 64, 896, 896, 32, 64, 32, True, 0.35),
        ("W4A16 Decode Down 1x896x4864", "w4", 1, 896, 4864, 1, 64, 32, False, 0.25),
        ("W8A16 Prefill Gate 64x4864x896", "w8", 64, 4864, 896, 32, 64, 32, False, 0.8),
        ("FP16 Prefill Gate 64x4864x896", "fp16", 64, 4864, 896, 32, 64, 32, False, 0.8),
    ]

    for label, kind, M, N, K, bm, bn, bk, has_bias, preempt_ms in configs:
        A = (torch.randn((M, K), dtype=torch.float32) / math.sqrt(K)).half()
        W_raw = torch.randn((K, N), dtype=torch.float16) * 0.5
        bias = (torch.randn((N,), dtype=torch.float16) * 0.05) if has_bias else None

        if kind == "w4":
            qw, sc = pack_w4a16_weights(W_raw, group_size=32)
            ref = (A.float() @ dequant_w4a16_reference(qw, sc, 32).float() + (bias.float() if has_bias else 0.0)).half()
            prim = make_w4a16_gemm_kernel(M, N, K, block_M=bm, block_N=bn, block_K=bk, group_size=32, has_bias=has_bias)
            in_tensors = (A, qw, sc, bias) if has_bias else (A, qw, sc)
        elif kind == "w8":
            qw, sc = pack_w8a16_weights(W_raw, group_size=32)
            ref = (A.float() @ dequant_w8a16_reference(qw, sc, 32).float() + (bias.float() if has_bias else 0.0)).half()
            prim = make_w8a16_gemm_kernel(M, N, K, block_M=bm, block_N=bn, block_K=bk, group_size=32, has_bias=has_bias)
            in_tensors = (A, qw, sc, bias) if has_bias else (A, qw, sc)
        else:
            ref = (A.float() @ W_raw.float()).half()
            prim = make_gemm_f16(M, N, K, bm=bm, bn=bn, bk=bk)
            in_tensors = (A, W_raw)

        ex = compile_preemptive_tile_handoff(prim, enable_kloop_handoff=True, num_cpu_threads=4, k_check_stride=2, progress_stride=2)
        uma_args = ex.prepare_uma(*in_tensors)
        tot_tiles = ex.grid_info.total_tiles
        num_k = ex.reduction_info.num_k_steps

        for mode_label, kw in [
            ("Full Vulkan", {"start_device": "vulkan"}),
            ("50% K-Split", {"tile_split": 0, "k_split": num_k // 2}),
            ("Full CPU", {"tile_split": tot_tiles}),
            (f"Preempt {preempt_ms:.2f}ms", {"preempt_after_ms": preempt_ms}),
        ]:
            ex.run(*uma_args, use_uma=True, **kw)
            rs = [ex.run(*uma_args, use_uma=True, **kw) for _ in range(3)]
            cpu_t = int(statistics.median(r.cpu_tiles for r in rs))
            k_done = int(statistics.median(r.completed_k for r in rs))
            gpu_t = int(statistics.median(r.gpu_tiles for r in rs))
            ms = statistics.median(r.total_ms for r in rs)
            err = max((r.output.float() - ref.float()).abs().max().item() for r in rs)
            assert err < 5e-2, f"Accuracy error {err} exceeded 5e-2 on {label} {mode_label}"
            print(f"  {label:>36} {mode_label:>18} {cpu_t:6d} {k_done:7d} {gpu_t:6d} {ms:8.3f} {err:10.3e}")


def scenario2_cpp_pipeline_vs_python():
    assert has_native_handoff_pipeline(), "Native C++ HandoffPipeline runner is required for Scenario 2"
    torch.manual_seed(0)
    M, D = 1, 896

    @T.prim_func
    def scaled_res_add(X: T.Tensor((M, D), "float16"), W: T.Tensor((M, D), "float16"), pos_offset: T.int32):
        Y = T.empty((M, D), "float16")
        with T.Kernel(1, threads=64) as (_bx,):
            for j in T.Parallel(D):
                Y[0, j] = X[0, j] + W[0, j] * T.cast(1.0 + T.cast(pos_offset, "float32") * 0.0, "float16")
        return Y

    shared_ex = compile_preemptive_tile_handoff(scaled_res_add, num_cpu_threads=1)
    x0 = torch.randn((M, D), dtype=torch.float16) * 0.25
    w_step = torch.randn((M, D), dtype=torch.float16) * 0.01

    print("\n=== 2. Native C++ HandoffPipeline Runner vs Python Dispatch (M=1, D=896 UMA) ===")
    print(f"  {'Depth':>7} {'Mode':>14} {'Runner':>24} {'ms/call':>9} {'us/op':>9} {'Speedup':>9}")

    for n_ops in (16, 72, 432):
        init_tensors = {"x0": x0, "w": w_step}
        ref = x0.clone()
        for _ in range(n_ops):
            ref = (ref.float() + w_step.float()).half()

        results_by_mode: dict[str, dict[str, float]] = {"cpu": {}, "sticky_vk": {}}
        for runner_label, native_flag, ret_rec in [
            ("Python", False, True),
            ("C++ (records=True)", True, True),
            ("C++ (records=False)", True, False),
        ]:
            rt = HandoffRuntime(batch_vulkan_ops=True, min_sticky_ops=10000, sticky_cooldown_ms=1e6, max_sticky_cooldown_ms=1e6)
            pipe = HandoffPipeline(rt, use_uma=True, use_native_runner=native_flag)
            for i in range(n_ops):
                pipe.add_op(
                    f"op_{i}",
                    shared_ex,
                    ["x0" if i == 0 else ("a" if i % 2 == 0 else "b"), "w"],
                    ["out" if i == n_ops - 1 else ("b" if i % 2 == 0 else "a")],
                )
            pipe.prepare_uma(init_tensors)
            _calibrate_unique_executors(pipe, warmup=1, runs=2, scalars={"pos_offset": 1})

            for mkey, mlabel, rt_state in [("cpu", "CPU-only", "cpu"), ("sticky_vk", "StickyVK-batch", "gpu_sticky")]:
                rt.reset()
                if rt_state == "gpu_sticky":
                    rt._enter_gpu_sticky(increment_backoff=False)
                # Warmup
                for step in range(3):
                    res = pipe.run(outputs=["out"], scalars={"pos_offset": step + 1}, return_op_records=ret_rec)
                times = []
                for step in range(12):
                    if rt_state == "gpu_sticky":
                        rt._sticky_ops_done = 0
                        rt._sticky_enter_ts = time.perf_counter()
                    res = pipe.run(outputs=["out"], scalars={"pos_offset": step + 1}, return_op_records=ret_rec)
                    times.append(res.total_ms)
                    err = (res.outputs["out"].float() - ref.float()).abs().max().item()
                    assert err < 2e-2, f"Pipeline error {err} exceeded 2e-2 ({runner_label}, {mlabel}, {n_ops} ops)"
                med_ms = statistics.median(times)
                results_by_mode[mkey][runner_label] = med_ms
                us_op = (med_ms * 1000.0) / n_ops
                base_ms = results_by_mode[mkey]["Python"]
                sp = base_ms / max(med_ms, 1e-6)
                sp_str = f"{sp:6.2f}x" if runner_label != "Python" else "  1.00x"
                print(f"  {n_ops:7d} {mlabel:>14} {runner_label:>24} {med_ms:9.3f} {us_op:9.2f} {sp_str:>9}")
            pipe.close()


def _verify_2layer_accuracy() -> None:
    torch.manual_seed(0)
    num_layers = 2
    S_pre = 32
    n_dec = 4
    MaxSkv = 128
    runner = HandoffQwen2Runner(num_layers=num_layers, max_seq_len=MaxSkv)
    uma_weights, ref_layers = _generate_synthetic_qwen2_weights(num_layers, include_fp_ref=True)
    x_pre = torch.randn((S_pre, runner.hidden_size), dtype=torch.float16) * 0.25
    x_decs = [torch.randn((1, runner.hidden_size), dtype=torch.float16) * 0.25 for _ in range(n_dec)]

    k_ref = [torch.zeros((1, runner.num_kv_heads, MaxSkv, runner.head_dim), dtype=torch.float16) for _ in range(num_layers)]
    v_ref = [torch.zeros((1, runner.num_kv_heads, MaxSkv, runner.head_dim), dtype=torch.float16) for _ in range(num_layers)]
    ref_pre = _pytorch_qwen2_reference(x_pre, ref_layers, runner.cos_t, runner.sin_t, k_ref, v_ref, num_layers=num_layers, pos_offset=0)
    ref_decs = [
        _pytorch_qwen2_reference(
            x_decs[s], ref_layers, runner.cos_t, runner.sin_t, k_ref, v_ref, num_layers=num_layers, pos_offset=S_pre + s
        )
        for s in range(n_dec)
    ]

    rt = HandoffRuntime(
        policy=AdaptiveHandoffPolicy(mode="slowdown", slowdown_threshold=1.35, min_cpu_ms_for_handoff=0.25),
        batch_vulkan_ops=True,
    )
    pipe_pre = runner.build_pipeline(rt, seq_len=S_pre, is_decode=False, use_native_runner=True)
    pipe_dec = runner.build_pipeline(rt, seq_len=1, is_decode=True, use_native_runner=True)

    init_pre = dict(uma_weights)
    init_pre["rope_cos"] = runner.cos_t
    init_pre["rope_sin"] = runner.sin_t
    pipe_pre.prepare_uma(init_pre)
    pipe_dec.prepare_uma(init_pre)
    _calibrate_unique_executors(pipe_pre, warmup=1, runs=2, scalars={"pos_offset": 0, "kv_pos": 0})
    _calibrate_unique_executors(pipe_dec, warmup=1, runs=2, scalars={"pos_offset": 0, "kv_pos": 0, "kv_len": 1})

    print("\n=== 3A. 2-Layer Qwen2.5-0.5B W4A16 Prefill + Decode End-to-End Accuracy vs PyTorch Reference ===")
    for mode_label, force_vk in [("CPU-first", False), ("Sticky-Vulkan", True)]:
        rt.reset()
        pipe_pre.close()
        pipe_dec.close()
        if force_vk:
            rt._enter_gpu_sticky(increment_backoff=False)
            rt.min_sticky_ops = 10000
            rt.sticky_cooldown_ms = 1e6
            rt.max_sticky_cooldown_ms = 1e6
        else:
            rt.min_sticky_ops = 2
            rt.sticky_cooldown_ms = 15.0
            rt.max_sticky_cooldown_ms = 100.0

        for l in range(num_layers):
            pipe_pre.get_tensor(f"l{l}_k_cache").cpu_tensor.zero_()
            pipe_pre.get_tensor(f"l{l}_v_cache").cpu_tensor.zero_()
            pipe_dec.get_tensor(f"l{l}_k_cache").cpu_tensor.zero_()
            pipe_dec.get_tensor(f"l{l}_v_cache").cpu_tensor.zero_()

        res_pre = pipe_pre.run({"x_in": x_pre}, outputs=["out_flat"], scalars={"pos_offset": 0, "kv_pos": 0}, return_op_records=False)
        pre_out = res_pre.outputs["out_flat"]
        pre_err = (pre_out.float() - ref_pre.float()).abs().max().item()
        pre_cos = _cosine_similarity(pre_out, ref_pre)
        assert pre_err < 5e-2 and pre_cos > 0.999, f"Prefill accuracy failed: err={pre_err}, cos={pre_cos}"

        # Seed Decode KV-cache from Prefill KV-cache UMA buffers.
        for l in range(num_layers):
            pipe_dec.get_tensor(f"l{l}_k_cache").cpu_tensor[:, :, :S_pre, :].copy_(
                pipe_pre.get_tensor(f"l{l}_k_cache").cpu_tensor[:, :, :S_pre, :]
            )
            pipe_dec.get_tensor(f"l{l}_v_cache").cpu_tensor[:, :, :S_pre, :].copy_(
                pipe_pre.get_tensor(f"l{l}_v_cache").cpu_tensor[:, :, :S_pre, :]
            )

        dec_max_err = 0.0
        dec_min_cos = 1.0
        for s in range(n_dec):
            pos = S_pre + s
            if force_vk:
                rt._sticky_ops_done = 0
                rt._sticky_enter_ts = time.perf_counter()
            res_d = pipe_dec.run(
                {"x_in": x_decs[s]},
                outputs=["out_flat"],
                scalars={"pos_offset": pos, "kv_pos": pos, "kv_len": pos + 1},
                return_op_records=False,
            )
            dec_out = res_d.outputs["out_flat"]
            dec_max_err = max(dec_max_err, (dec_out.float() - ref_decs[s].float()).abs().max().item())
            dec_min_cos = min(dec_min_cos, _cosine_similarity(dec_out, ref_decs[s]))

        assert dec_max_err < 5e-2 and dec_min_cos > 0.999, f"Decode accuracy failed: err={dec_max_err}, cos={dec_min_cos}"
        print(
            f"  {mode_label:>16} | Prefill(S={S_pre}) max_err={pre_err:.3e}, cos={pre_cos:.6f} | "
            f"Decode({n_dec} tok) max_err={dec_max_err:.3e}, cos={dec_min_cos:.6f}"
        )

    pipe_pre.close()
    pipe_dec.close()


def _benchmark_24layer_qwen2() -> None:
    torch.manual_seed(0)
    num_layers = 24
    S_pre = 64
    MaxSkv = 512
    base_len = 128
    n_dec_tokens = 32
    runner = HandoffQwen2Runner(num_layers=num_layers, max_seq_len=MaxSkv)
    uma_weights, _ = _generate_synthetic_qwen2_weights(num_layers, include_fp_ref=False)
    x_pre = torch.randn((S_pre, runner.hidden_size), dtype=torch.float16) * 0.25
    x_decs = [torch.randn((1, runner.hidden_size), dtype=torch.float16) * 0.25 for _ in range(n_dec_tokens)]

    policy = AdaptiveHandoffPolicy(
        mode="slowdown",
        slowdown_threshold=1.35,
        consecutive_slow_polls=1,
        warmup_observe_ms=0.20,
        poll_interval_ms=0.20,
        min_savings_ms=0.0,
        min_cpu_ms_for_handoff=0.25,
    )
    rt = HandoffRuntime(
        policy=policy,
        sticky_enter_preemptions=1,
        sticky_enter_slowdown=1.35,
        sticky_exit_slowdown=1.20,
        sticky_enter_slow_ops=4,
        min_sticky_ops=24,
        sticky_cooldown_ms=60.0,
        max_sticky_cooldown_ms=250.0,
        batch_vulkan_ops=True,
    )
    pipe_pre = runner.build_pipeline(rt, seq_len=S_pre, is_decode=False, use_native_runner=True)
    pipe_dec = runner.build_pipeline(rt, seq_len=1, is_decode=True, use_native_runner=True)

    init_data = dict(uma_weights)
    init_data["rope_cos"] = runner.cos_t
    init_data["rope_sin"] = runner.sin_t
    pipe_pre.prepare_uma(init_data)
    _calibrate_unique_executors(pipe_pre, warmup=1, runs=2, scalars={"pos_offset": 0, "kv_pos": 0})

    cpu_ov_pre = {op.name: {"tile_split": op.executor.grid_info.total_tiles} for op in pipe_pre._ops}
    vk_ov_pre = {op.name: {"start_device": "vulkan", "defer_vulkan_sync": i < len(pipe_pre._ops) - 1} for i, op in enumerate(pipe_pre._ops)}

    # Warmup & Idle Prefill TTFT (24 layers = 481 ops)
    pipe_pre.run(
        {"x_in": x_pre}, outputs=["out_flat"], scalars={"pos_offset": 0, "kv_pos": 0}, op_overrides=cpu_ov_pre, return_op_records=False
    )
    pre_cpu_clean = [
        pipe_pre.run(
            {"x_in": x_pre}, outputs=["out_flat"], scalars={"pos_offset": 0, "kv_pos": 0}, op_overrides=cpu_ov_pre, return_op_records=False
        ).total_ms
        for _ in range(5)
    ]
    pipe_pre.run(
        {"x_in": x_pre}, outputs=["out_flat"], scalars={"pos_offset": 0, "kv_pos": 0}, op_overrides=vk_ov_pre, return_op_records=False
    )
    pre_vk_clean = [
        pipe_pre.run(
            {"x_in": x_pre}, outputs=["out_flat"], scalars={"pos_offset": 0, "kv_pos": 0}, op_overrides=vk_ov_pre, return_op_records=False
        ).total_ms
        for _ in range(5)
    ]

    with _BurstyOSCpuLoad(burst_on_ms=25.0, burst_off_ms=10.0):
        pre_cpu_load = [
            pipe_pre.run(
                {"x_in": x_pre},
                outputs=["out_flat"],
                scalars={"pos_offset": 0, "kv_pos": 0},
                op_overrides=cpu_ov_pre,
                return_op_records=False,
            ).total_ms
            for _ in range(5)
        ]
        rt.reset()
        pre_adapt: list[float] = []
        p_cpu = p_pre = p_stk = 0
        for _ in range(5):
            r = pipe_pre.run({"x_in": x_pre}, outputs=["out_flat"], scalars={"pos_offset": 0, "kv_pos": 0}, return_op_records=False)
            pre_adapt.append(r.total_ms)
            p_cpu += r.num_cpu_only_ops
            p_pre += r.num_preempted_ops
            p_stk += r.num_gpu_sticky_ops

    print(f"\n=== 3B. Full 24-Layer Qwen2.5-0.5B W4A16 Prefill TTFT ({len(pipe_pre._ops)} ops, S={S_pre}, group=32) ===")
    print(f"  {'Mode':>36} {'Median(ms)':>11} {'P95(ms)':>9} {'cpu':>6} {'pre':>5} {'stk_vk':>7}")
    print(
        f"  {'Pure CPU (uncontended)':>36} {statistics.median(pre_cpu_clean):11.2f} {_percentile(pre_cpu_clean, 95):9.2f} {5 * len(pipe_pre._ops):6d} {0:5d} {0:7d}"
    )
    print(
        f"  {'Pure CPU (real OS CPU load)':>36} {statistics.median(pre_cpu_load):11.2f} {_percentile(pre_cpu_load, 95):9.2f} {5 * len(pipe_pre._ops):6d} {0:5d} {0:7d}"
    )
    print(
        f"  {'Pure Vulkan (batched UMA)':>36} {statistics.median(pre_vk_clean):11.2f} {_percentile(pre_vk_clean, 95):9.2f} {0:6d} {0:5d} {5 * len(pipe_pre._ops):7d}"
    )
    print(
        f"  {'Adaptive C++ Handoff (OS load)':>36} {statistics.median(pre_adapt):11.2f} {_percentile(pre_adapt, 95):9.2f} {p_cpu:6d} {p_pre:5d} {p_stk:7d}"
    )

    # Release Prefill pipeline UMA memory before allocating Decode 24-layer UMA buffers.
    pipe_pre.close()
    del pipe_pre

    rt.reset()
    pipe_dec.prepare_uma(init_data)
    _calibrate_unique_executors(pipe_dec, warmup=1, runs=2, scalars={"pos_offset": base_len, "kv_pos": base_len, "kv_len": base_len + 1})

    cpu_ov_dec = {op.name: {"tile_split": op.executor.grid_info.total_tiles} for op in pipe_dec._ops}
    vk_ov_dec = {op.name: {"start_device": "vulkan", "defer_vulkan_sync": i < len(pipe_dec._ops) - 1} for i, op in enumerate(pipe_dec._ops)}

    # Warmup & Idle Decode TPOT
    pipe_dec.run(
        {"x_in": x_decs[0]},
        outputs=["out_flat"],
        scalars={"pos_offset": base_len, "kv_pos": base_len, "kv_len": base_len + 1},
        op_overrides=cpu_ov_dec,
        return_op_records=False,
    )
    dec_cpu_clean = [
        pipe_dec.run(
            {"x_in": x_decs[s]},
            outputs=["out_flat"],
            scalars={"pos_offset": base_len + s, "kv_pos": base_len + s, "kv_len": base_len + s + 1},
            op_overrides=cpu_ov_dec,
            return_op_records=False,
        ).total_ms
        for s in range(n_dec_tokens)
    ]
    pipe_dec.run(
        {"x_in": x_decs[0]},
        outputs=["out_flat"],
        scalars={"pos_offset": base_len, "kv_pos": base_len, "kv_len": base_len + 1},
        op_overrides=vk_ov_dec,
        return_op_records=False,
    )
    dec_vk_clean = [
        pipe_dec.run(
            {"x_in": x_decs[s]},
            outputs=["out_flat"],
            scalars={"pos_offset": base_len + s, "kv_pos": base_len + s, "kv_len": base_len + s + 1},
            op_overrides=vk_ov_dec,
            return_op_records=False,
        ).total_ms
        for s in range(n_dec_tokens)
    ]

    with _BurstyOSCpuLoad(burst_on_ms=25.0, burst_off_ms=10.0):
        dec_cpu_load = [
            pipe_dec.run(
                {"x_in": x_decs[s]},
                outputs=["out_flat"],
                scalars={"pos_offset": base_len + s, "kv_pos": base_len + s, "kv_len": base_len + s + 1},
                op_overrides=cpu_ov_dec,
                return_op_records=False,
            ).total_ms
            for s in range(n_dec_tokens)
        ]
        rt.reset()
        mon0 = get_native_monitor_stats()
        dec_adapt: list[float] = []
        d_cpu = d_pre = d_stk = 0
        for s in range(n_dec_tokens):
            r = pipe_dec.run(
                {"x_in": x_decs[s]},
                outputs=["out_flat"],
                scalars={"pos_offset": base_len + s, "kv_pos": base_len + s, "kv_len": base_len + s + 1},
                return_op_records=False,
            )
            dec_adapt.append(r.total_ms)
            d_cpu += r.num_cpu_only_ops
            d_pre += r.num_preempted_ops
            d_stk += r.num_gpu_sticky_ops
        mon1 = get_native_monitor_stats()

    assert mon1["total_spawns"] == mon0["total_spawns"]
    print(f"\n=== 3C. Full 24-Layer Qwen2.5-0.5B W4A16 Decode TPOT ({len(pipe_dec._ops)} ops, {n_dec_tokens} tok, MaxSkv={MaxSkv}) ===")
    print(f"  {'Mode':>36} {'P50(ms)':>8} {'P95(ms)':>8} {'P99(ms)':>8} {'tok/s':>7} {'cpu':>6} {'pre':>5} {'stk_vk':>7}")
    for mlabel, ts, c_cnt, p_cnt, s_cnt in [
        ("Pure CPU (uncontended)", dec_cpu_clean, n_dec_tokens * len(pipe_dec._ops), 0, 0),
        ("Pure CPU (real OS CPU load)", dec_cpu_load, n_dec_tokens * len(pipe_dec._ops), 0, 0),
        ("Pure Vulkan (batched UMA)", dec_vk_clean, 0, 0, n_dec_tokens * len(pipe_dec._ops)),
        ("Adaptive C++ Handoff (OS load)", dec_adapt, d_cpu, d_pre, d_stk),
    ]:
        p50 = _percentile(ts, 50)
        print(
            f"  {mlabel:>36} {p50:8.2f} {_percentile(ts, 95):8.2f} {_percentile(ts, 99):8.2f} "
            f"{1000.0 / max(p50, 1e-3):7.2f} {c_cnt:6d} {p_cnt:5d} {s_cnt:7d}"
        )
    print(
        f"  Monitor pool delta: new_spawns={mon1['total_spawns'] - mon0['total_spawns']}, reuses={mon1['total_reuses'] - mon0['total_reuses']}"
    )
    pipe_dec.close()


def run_gguf_inference(gguf_path: str, prompt: str, max_new_tokens: int) -> None:
    """Optional real Qwen2 GGUF inference mode via TileLang single-source W4A16 C++ HandoffPipeline."""
    with GGUFFile(gguf_path) as gguf:
        cfg = gguf.extract_model_config()
        tok = SimpleBPETokenizer.from_gguf(gguf)
        num_layers = int(cfg["num_hidden_layers"])
        H = int(cfg["hidden_size"])
        I = int(cfg["intermediate_size"])
        Hq = int(cfg["num_attention_heads"])
        Hkv = int(cfg["num_key_value_heads"])
        D = int(cfg["head_dim"])
        MaxSkv = min(1024, int(cfg["max_position_embeddings"]))

        runner = HandoffQwen2Runner(
            num_layers=num_layers,
            hidden_size=H,
            intermediate_size=I,
            num_heads=Hq,
            num_kv_heads=Hkv,
            head_dim=D,
            group_size=32,
            max_seq_len=MaxSkv,
            rope_theta=float(cfg["rope_theta"]),
        )
        uma_init: dict[str, torch.Tensor] = {"rope_cos": runner.cos_t, "rope_sin": runner.sin_t}
        for l in range(num_layers):
            bp = f"blk.{l}"
            p = f"l{l}"
            uma_init[f"{p}_norm1"] = gguf.load_tensor_f16(f"{bp}.attn_norm.weight")
            uma_init[f"{p}_norm2"] = gguf.load_tensor_f16(f"{bp}.ffn_norm.weight")
            uma_init[f"{p}_q_qw"], uma_init[f"{p}_q_sc"] = gguf.load_linear_w4a16(f"{bp}.attn_q.weight")
            uma_init[f"{p}_k_qw"], uma_init[f"{p}_k_sc"] = gguf.load_linear_w4a16(f"{bp}.attn_k.weight")
            uma_init[f"{p}_v_qw"], uma_init[f"{p}_v_sc"] = gguf.load_linear_w4a16(f"{bp}.attn_v.weight")
            uma_init[f"{p}_o_qw"], uma_init[f"{p}_o_sc"] = gguf.load_linear_w4a16(f"{bp}.attn_output.weight")
            uma_init[f"{p}_gate_qw"], uma_init[f"{p}_gate_sc"] = gguf.load_linear_w4a16(f"{bp}.ffn_gate.weight")
            uma_init[f"{p}_up_qw"], uma_init[f"{p}_up_sc"] = gguf.load_linear_w4a16(f"{bp}.ffn_up.weight")
            uma_init[f"{p}_down_qw"], uma_init[f"{p}_down_sc"] = gguf.load_linear_w4a16(f"{bp}.ffn_down.weight")
            uma_init[f"{p}_bq"] = (
                gguf.load_tensor_f16(f"{bp}.attn_q.bias") if f"{bp}.attn_q.bias" in gguf.tensors else torch.zeros((H,), dtype=torch.float16)
            )
            uma_init[f"{p}_bk"] = (
                gguf.load_tensor_f16(f"{bp}.attn_k.bias")
                if f"{bp}.attn_k.bias" in gguf.tensors
                else torch.zeros((Hkv * D,), dtype=torch.float16)
            )
            uma_init[f"{p}_bv"] = (
                gguf.load_tensor_f16(f"{bp}.attn_v.bias")
                if f"{bp}.attn_v.bias" in gguf.tensors
                else torch.zeros((Hkv * D,), dtype=torch.float16)
            )
        uma_init["final_norm_w"] = gguf.load_tensor_f16("output_norm.weight")
        emb = gguf.load_tensor_f32("token_embd.weight")
        lm_head = gguf.load_tensor_f32("output.weight") if "output.weight" in gguf.tensors else emb

    rt = HandoffRuntime(policy=AdaptiveHandoffPolicy(mode="slowdown", slowdown_threshold=1.35), batch_vulkan_ops=True)
    pipe_dec = runner.build_pipeline(rt, seq_len=1, is_decode=True, use_native_runner=True)
    pipe_dec.prepare_uma(uma_init)
    _calibrate_unique_executors(pipe_dec, warmup=1, runs=2, scalars={"pos_offset": 0, "kv_pos": 0, "kv_len": 1})

    prompt_ids = tok.encode(prompt, add_bos=False)
    generated: list[int] = []
    pos = 0
    for tid in prompt_ids:
        x_tok = emb[tid : tid + 1].half()
        res = pipe_dec.run(
            {"x_in": x_tok}, outputs=["out_flat"], scalars={"pos_offset": pos, "kv_pos": pos, "kv_len": pos + 1}, return_op_records=False
        )
        pos += 1
        last_hidden = res.outputs["out_flat"]

    t_gen0 = time.perf_counter()
    for _ in range(max_new_tokens):
        logits = lm_head @ last_hidden.squeeze(0).float()
        next_id = int(torch.argmax(logits).item())
        generated.append(next_id)
        if tok.eos_id is not None and next_id == tok.eos_id:
            break
        x_tok = emb[next_id : next_id + 1].half()
        res = pipe_dec.run(
            {"x_in": x_tok}, outputs=["out_flat"], scalars={"pos_offset": pos, "kv_pos": pos, "kv_len": pos + 1}, return_op_records=False
        )
        pos += 1
        last_hidden = res.outputs["out_flat"]
    gen_ms = (time.perf_counter() - t_gen0) * 1000.0
    pipe_dec.close()

    print(f"\n=== Real GGUF Generation ({Path(gguf_path).name}) ===")
    print(f"Prompt ({len(prompt_ids)} tok): {prompt!r}")
    print(f"Generated ({len(generated)} tok, {gen_ms / max(len(generated), 1):.2f} ms/tok): {tok.decode(generated)!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 9 W4A16/W8A16 & C++ HandoffPipeline benchmark")
    parser.add_argument("--gguf", type=str, default=None, help="Optional path to a local Qwen2.5 GGUF file")
    parser.add_argument("--prompt", type=str, default="Hello! Two plus two equals", help="Prompt text for --gguf mode")
    parser.add_argument("--max-new-tokens", type=int, default=16, help="Tokens to generate in --gguf mode")
    args = parser.parse_args()

    if args.gguf:
        run_gguf_inference(args.gguf, args.prompt, args.max_new_tokens)
        return

    scenario1_quantized_gemm_and_kloop()
    scenario2_cpp_pipeline_vs_python()
    _verify_2layer_accuracy()
    _benchmark_24layer_qwen2()


if __name__ == "__main__":
    main()
