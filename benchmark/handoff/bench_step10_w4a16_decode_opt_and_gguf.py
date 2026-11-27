"""Step 10 benchmark: W4A16 Decode GEMV optimization, fused LLM ops, cross-pipeline shared UMA, and real GGUF inference."""

import argparse
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any
import urllib.request

import torch

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from bench_step8_llm_decode_and_resident_monitor import (  # noqa: E402
    _BurstyOSCpuLoad,
    _percentile,
    make_merge_heads_f16,
)
from bench_step9_w4a16_llm_and_cpp_pipeline import (  # noqa: E402
    _cosine_similarity,
    _pytorch_qwen2_reference,
)
from gguf_loader import GGUFFile, SimpleBPETokenizer  # noqa: E402
from tilelang.handoff import (  # noqa: E402
    AdaptiveHandoffPolicy,
    HandoffPipeline,
    HandoffRuntime,
    UMABufferPair,
    alloc_shared_uma_slots,
    compile_preemptive_tile_handoff,
    concat_w4a16_weights,
    dequant_w4a16_reference,
    get_native_monitor_stats,
    has_native_handoff_pipeline,
    make_decode_kv_attention_kernel,
    make_fused_qkv_rope_kv_append_kernel,
    make_fused_res_rmsnorm_kernel,
    make_fused_swiglu_kernel,
    make_rmsnorm_kernel,
    make_w4a16_gemm_kernel,
    make_w4a16_gemv_kernel,
    make_w8a16_gemv_kernel,
    pack_w4a16_weights,
    precompute_rope_tables,
)

_DEFAULT_QWEN25_05B_CACHE = (
    Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen2.5-0.5B-Instruct-GGUF" / "qwen2.5-0.5b-instruct-q4_0.gguf"
)
_QWEN25_05B_URLS = (
    "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf",
    "https://hf-mirror.com/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf",
)


def _generate_fused_qwen2_weights(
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
    """Generate deterministic fused QKV & GateUp packed W4A16 weights for ``num_layers`` Qwen2.5-0.5B layers."""
    kv_hidden = num_kv_heads * head_dim
    assert num_heads * head_dim == hidden_size
    weights: dict[str, torch.Tensor] = {}
    ref_layers: list[dict[str, torch.Tensor]] = []
    inv_h = 1.0 / math.sqrt(hidden_size)
    inv_mlp = 1.0 / math.sqrt(intermediate_size)

    def _pack(rows_k: int, cols_n: int, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
        w = (torch.randn((rows_k, cols_n), dtype=torch.float32) * scale).half()
        return pack_w4a16_weights(w, group_size=group_size)

    for layer in range(num_layers):
        p = f"l{layer}"
        layer_ref: dict[str, torch.Tensor] = {}
        n1 = torch.ones((hidden_size,), dtype=torch.float16) + torch.randn((hidden_size,), dtype=torch.float16) * 0.05
        n2 = torch.ones((hidden_size,), dtype=torch.float16) + torch.randn((hidden_size,), dtype=torch.float16) * 0.05
        bq = (torch.randn((hidden_size,), dtype=torch.float32) * 0.02).half()
        bk = (torch.randn((kv_hidden,), dtype=torch.float32) * 0.02).half()
        bv = (torch.randn((kv_hidden,), dtype=torch.float32) * 0.02).half()

        qw_q, sc_q = _pack(hidden_size, hidden_size, inv_h)
        qw_k, sc_k = _pack(hidden_size, kv_hidden, inv_h)
        qw_v, sc_v = _pack(hidden_size, kv_hidden, inv_h)
        qw_qkv, sc_qkv = concat_w4a16_weights([(qw_q, sc_q), (qw_k, sc_k), (qw_v, sc_v)])
        bqkv = torch.cat([bq, bk, bv], dim=0).contiguous()

        qw_o, sc_o = _pack(hidden_size, hidden_size, inv_h)
        qw_g, sc_g = _pack(hidden_size, intermediate_size, inv_h)
        qw_u, sc_u = _pack(hidden_size, intermediate_size, inv_h)
        qw_gu, sc_gu = concat_w4a16_weights([(qw_g, sc_g), (qw_u, sc_u)])
        qw_d, sc_d = _pack(intermediate_size, hidden_size, inv_mlp)

        weights[f"{p}_norm1"] = n1
        weights[f"{p}_norm2"] = n2
        weights[f"{p}_qkv_qw"] = qw_qkv
        weights[f"{p}_qkv_sc"] = sc_qkv
        weights[f"{p}_bqkv"] = bqkv
        weights[f"{p}_o_qw"] = qw_o
        weights[f"{p}_o_sc"] = sc_o
        weights[f"{p}_gu_qw"] = qw_gu
        weights[f"{p}_gu_sc"] = sc_gu
        weights[f"{p}_down_qw"] = qw_d
        weights[f"{p}_down_sc"] = sc_d

        if include_fp_ref:
            layer_ref["norm1"] = n1
            layer_ref["norm2"] = n2
            layer_ref["bq"] = bq
            layer_ref["bk"] = bk
            layer_ref["bv"] = bv
            layer_ref["wq"] = dequant_w4a16_reference(qw_q, sc_q, group_size=group_size)
            layer_ref["wk"] = dequant_w4a16_reference(qw_k, sc_k, group_size=group_size)
            layer_ref["wv"] = dequant_w4a16_reference(qw_v, sc_v, group_size=group_size)
            layer_ref["wo"] = dequant_w4a16_reference(qw_o, sc_o, group_size=group_size)
            layer_ref["wg"] = dequant_w4a16_reference(qw_g, sc_g, group_size=group_size)
            layer_ref["wu"] = dequant_w4a16_reference(qw_u, sc_u, group_size=group_size)
            layer_ref["wd"] = dequant_w4a16_reference(qw_d, sc_d, group_size=group_size)
            ref_layers.append(layer_ref)

    final_norm = torch.ones((hidden_size,), dtype=torch.float16) + torch.randn((hidden_size,), dtype=torch.float16) * 0.05
    weights["final_norm_w"] = final_norm
    if include_fp_ref:
        ref_layers.append({"final_norm_w": final_norm})
    return weights, ref_layers


class OptimizedHandoffQwen2Runner:
    """Fused W4A16 Qwen2.5 Transformer pipeline builder with cross-pipeline shared UMA weights and KV cache."""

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
        rms_norm_eps: float = 1e-6,
    ) -> None:
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.group_size = group_size
        self.max_seq_len = max_seq_len
        self.rms_norm_eps = rms_norm_eps
        self.kv_hidden = num_kv_heads * head_dim
        self.qkv_hidden = hidden_size + 2 * self.kv_hidden
        self.cos_t, self.sin_t = precompute_rope_tables(max_seq_len, head_dim, rope_theta=rope_theta, dtype="float32")

    def alloc_shared_pool(self, fused_weights: dict[str, torch.Tensor]) -> dict[str, UMABufferPair]:
        """Allocate ONE shared UMA pool containing fused weights, norms, RoPE tables, and all-layer KV caches."""
        raw_slots: dict[str, Any] = dict(fused_weights)
        raw_slots["rope_cos"] = self.cos_t
        raw_slots["rope_sin"] = self.sin_t
        kv_shape = (1, self.num_kv_heads, self.max_seq_len, self.head_dim)
        for layer in range(self.num_layers):
            raw_slots[f"l{layer}_k_cache"] = torch.zeros(kv_shape, dtype=torch.float16)
            raw_slots[f"l{layer}_v_cache"] = torch.zeros(kv_shape, dtype=torch.float16)
        return alloc_shared_uma_slots(raw_slots)

    @staticmethod
    def zero_kv_caches(shared_pool: dict[str, UMABufferPair], num_layers: int) -> None:
        for layer in range(num_layers):
            shared_pool[f"l{layer}_k_cache"].cpu_tensor.zero_()
            shared_pool[f"l{layer}_v_cache"].cpu_tensor.zero_()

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
        QKV_D = self.qkv_hidden
        g = self.group_size

        if is_decode:
            if M != 1:
                raise ValueError(f"Decode pipeline expects seq_len=1, got {M}")
            ex_rms = compile_preemptive_tile_handoff(make_rmsnorm_kernel(1, H, eps=self.rms_norm_eps), num_cpu_threads=1)
            ex_qkv = compile_preemptive_tile_handoff(
                make_w4a16_gemv_kernel(QKV_D, H, group_size=g, has_bias=True),
                enable_kloop_handoff=True,
                num_cpu_threads=4,
                k_check_stride=1,
                progress_stride=1,
            )
            ex_qkv_rope_kv = compile_preemptive_tile_handoff(
                make_fused_qkv_rope_kv_append_kernel(1, Hq, Hkv, 1, self.max_seq_len, D),
                num_cpu_threads=2,
            )
            ex_attn = compile_preemptive_tile_handoff(
                make_decode_kv_attention_kernel(1, Hq, Hkv, 1, self.max_seq_len, D, block_M=1, block_N=64, dtype="float16"),
                enable_kloop_handoff="auto",
                num_cpu_threads=4,
                k_check_stride=2,
                progress_stride=2,
            )
            ex_o = compile_preemptive_tile_handoff(
                make_w4a16_gemv_kernel(H, H, group_size=g, has_bias=False),
                enable_kloop_handoff=True,
                num_cpu_threads=4,
                k_check_stride=1,
                progress_stride=1,
            )
            ex_res_rms = compile_preemptive_tile_handoff(
                make_fused_res_rmsnorm_kernel(1, H, eps=self.rms_norm_eps),
                num_cpu_threads=1,
            )
            ex_gu = compile_preemptive_tile_handoff(
                make_w4a16_gemv_kernel(2 * I, H, group_size=g, has_bias=False),
                enable_kloop_handoff=True,
                num_cpu_threads=4,
                k_check_stride=1,
                progress_stride=1,
            )
            ex_swi = compile_preemptive_tile_handoff(make_fused_swiglu_kernel(1, I, bm=1, bn=64), num_cpu_threads=1)
            ex_down = compile_preemptive_tile_handoff(
                make_w4a16_gemv_kernel(H, I, group_size=g, has_bias=False),
                enable_kloop_handoff=True,
                num_cpu_threads=4,
                k_check_stride=2,
                progress_stride=2,
            )
            ex_merge = None
        else:
            bm_lin = min(32, M)
            bm_ew = min(16, M)
            ex_rms = compile_preemptive_tile_handoff(make_rmsnorm_kernel(M, H, eps=self.rms_norm_eps), num_cpu_threads=4)
            ex_qkv = compile_preemptive_tile_handoff(
                make_w4a16_gemm_kernel(M, QKV_D, H, block_M=bm_lin, block_N=64, block_K=32, group_size=g, has_bias=True),
                enable_kloop_handoff=False,
                num_cpu_threads=4,
            )
            ex_qkv_rope_kv = compile_preemptive_tile_handoff(
                make_fused_qkv_rope_kv_append_kernel(1, Hq, Hkv, M, self.max_seq_len, D),
                num_cpu_threads=4,
            )
            ex_attn = compile_preemptive_tile_handoff(
                make_decode_kv_attention_kernel(
                    1, Hq, Hkv, M, self.max_seq_len, D, block_M=min(32, M), block_N=min(32, M), dtype="float16"
                ),
                enable_kloop_handoff="auto",
                num_cpu_threads=4,
                k_check_stride=1,
                progress_stride=1,
            )
            ex_merge = compile_preemptive_tile_handoff(make_merge_heads_f16(1, Hq, M, D, bm=bm_ew), num_cpu_threads=4)
            ex_o = compile_preemptive_tile_handoff(
                make_w4a16_gemm_kernel(M, H, H, block_M=bm_lin, block_N=64, block_K=32, group_size=g, has_bias=False),
                enable_kloop_handoff=False,
                num_cpu_threads=4,
            )
            ex_res_rms = compile_preemptive_tile_handoff(
                make_fused_res_rmsnorm_kernel(M, H, eps=self.rms_norm_eps),
                num_cpu_threads=4,
            )
            ex_gu = compile_preemptive_tile_handoff(
                make_w4a16_gemm_kernel(M, 2 * I, H, block_M=bm_lin, block_N=64, block_K=32, group_size=g, has_bias=False),
                enable_kloop_handoff=False,
                num_cpu_threads=4,
            )
            ex_swi = compile_preemptive_tile_handoff(make_fused_swiglu_kernel(M, I, bm=bm_ew, bn=64), num_cpu_threads=4)
            ex_down = compile_preemptive_tile_handoff(
                make_w4a16_gemm_kernel(M, H, I, block_M=bm_lin, block_N=64, block_K=32, group_size=g, has_bias=False),
                enable_kloop_handoff=True,
                num_cpu_threads=4,
                k_check_stride=4,
                progress_stride=4,
            )

        pipe = HandoffPipeline(runtime=runtime, use_uma=True, use_native_runner=use_native_runner)
        for layer in range(self.num_layers):
            p = f"l{layer}"
            if layer == 0:
                pipe.add_op("l0_rms1", ex_rms, ["x_in", "l0_norm1"], ["norm_buf"])
            res_in = "x_in" if layer == 0 else ("act_a" if layer % 2 == 0 else "act_b")
            x_next = "act_b" if layer % 2 == 0 else "act_a"

            pipe.add_op(f"{p}_qkv_proj", ex_qkv, ["norm_buf", f"{p}_qkv_qw", f"{p}_qkv_sc", f"{p}_bqkv"], ["qkv_flat"])
            pipe.add_op(
                f"{p}_qkv_rope_kv",
                ex_qkv_rope_kv,
                ["qkv_flat", "rope_cos", "rope_sin"],
                ["q_rot", f"{p}_k_cache", f"{p}_v_cache"],
                scalars={"pos_offset": 0},
            )
            pipe.add_op(
                f"{p}_attn",
                ex_attn,
                ["q_rot", f"{p}_k_cache", f"{p}_v_cache"],
                ["attn_4d"],
                scalars={"kv_len": M},
            )
            if is_decode:
                if layer == 0:
                    pipe.alias("attn_flat", "attn_4d", (1, H))
            else:
                assert ex_merge is not None
                pipe.add_op(f"{p}_merge", ex_merge, ["attn_4d"], ["attn_flat"])
            pipe.add_op(f"{p}_o_proj", ex_o, ["attn_flat", f"{p}_o_qw", f"{p}_o_sc"], ["o_flat"])
            pipe.add_op(f"{p}_res1_rms2", ex_res_rms, [res_in, "o_flat", f"{p}_norm2"], ["res_h", "norm_buf"])
            pipe.add_op(f"{p}_gate_up", ex_gu, ["norm_buf", f"{p}_gu_qw", f"{p}_gu_sc"], ["gu_h"])
            pipe.add_op(f"{p}_swiglu", ex_swi, ["gu_h"], ["mlp_act"])
            pipe.add_op(f"{p}_down", ex_down, ["mlp_act", f"{p}_down_qw", f"{p}_down_sc"], ["mlp_out"])
            if layer < self.num_layers - 1:
                pipe.add_op(
                    f"{p}_res2_rms1",
                    ex_res_rms,
                    ["res_h", "mlp_out", f"l{layer + 1}_norm1"],
                    [x_next, "norm_buf"],
                )
            else:
                pipe.add_op(
                    f"{p}_res2_final_rms",
                    ex_res_rms,
                    ["res_h", "mlp_out", "final_norm_w"],
                    ["final_res", "out_flat"],
                )
        return pipe

    def prefill_sequence(
        self,
        bucket_pipes: dict[int, HandoffPipeline],
        prompt_embs: torch.Tensor,
        *,
        start_pos: int = 0,
        mode: str = "adaptive",
    ) -> tuple[torch.Tensor, float, int]:
        """Run greedy chunked prefill across bucketed pipelines sharing one UMA KV cache."""
        buckets = sorted(bucket_pipes.keys(), reverse=True)
        if 1 not in bucket_pipes:
            raise ValueError("bucket_pipes must include decode bucket seq_len=1")

        pos = int(start_pos)
        total_seq = int(prompt_embs.shape[0])
        consumed = 0
        last_hidden = torch.empty((1, self.hidden_size), dtype=torch.float16)
        t0 = time.perf_counter()

        overrides_cache: dict[int, dict[str, dict[str, Any]] | None] = {}
        for b, pipe in bucket_pipes.items():
            if mode == "cpu":
                overrides_cache[b] = {op.name: {"tile_split": op.executor.grid_info.total_tiles} for op in pipe._ops}
            elif mode == "vulkan":
                overrides_cache[b] = {
                    op.name: {"start_device": "vulkan", "defer_vulkan_sync": i < len(pipe._ops) - 1} for i, op in enumerate(pipe._ops)
                }
            else:
                overrides_cache[b] = None

        while consumed < total_seq:
            rem = total_seq - consumed
            b = next(bsz for bsz in buckets if bsz <= rem)
            pipe = bucket_pipes[b]
            chunk = prompt_embs[consumed : consumed + b].contiguous()
            res = pipe.run(
                {"x_in": chunk},
                outputs=["out_flat"],
                scalars={"pos_offset": pos, "kv_len": pos + b},
                op_overrides=overrides_cache[b],
                return_op_records=False,
            )
            last_hidden = res.outputs["out_flat"][-1:].clone()
            consumed += b
            pos += b

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return last_hidden, elapsed_ms, pos


def scenario1_w4a16_gemv_before_after() -> None:
    torch.manual_seed(0)
    print("\n=== 1. W4A16 Decode GEMV Before (T.gemm M=1) vs After (Register-Unpack GEMV) ===")
    print(f"  {'Shape':>24} {'Variant':>14} {'CPU(ms)':>9} {'VK(ms)':>9} {'VK_bat(ms)':>11} {'50%KS(ms)':>10} {'max_err':>10}")

    shapes = [
        ("QKV (1x1152x896)", 1152, 896, True),
        ("O (1x896x896)", 896, 896, False),
        ("GateUp (1x9728x896)", 9728, 896, False),
        ("Down (1x896x4864)", 896, 4864, False),
    ]

    for label, N, K, has_bias in shapes:
        A = (torch.randn((1, K), dtype=torch.float32) / math.sqrt(K)).half()
        W = torch.randn((K, N), dtype=torch.float16) * 0.5
        bias = (torch.randn((N,), dtype=torch.float16) * 0.05) if has_bias else None
        qw, sc = pack_w4a16_weights(W, group_size=32)
        ref = (A.float() @ dequant_w4a16_reference(qw, sc, 32).float() + (bias.float() if has_bias else 0.0)).half()
        in_tensors = (A, qw, sc, bias) if has_bias else (A, qw, sc)

        prim_old = make_w4a16_gemm_kernel(1, N, K, block_M=1, block_N=64, block_K=32, group_size=32, has_bias=has_bias)
        prim_new = make_w4a16_gemv_kernel(N, K, group_size=32, has_bias=has_bias)

        vk_bat_results: dict[str, float] = {}
        for var_name, prim in [("Old GEMM M=1", prim_old), ("New GEMV", prim_new)]:
            ex = compile_preemptive_tile_handoff(prim, enable_kloop_handoff=True, num_cpu_threads=4, k_check_stride=2, progress_stride=2)
            uma = ex.prepare_uma(*in_tensors)
            tot_tiles = ex.grid_info.total_tiles
            ks_half = max(1, ex.reduction_info.num_k_steps // 2)

            ex.run(*uma, use_uma=True, tile_split=tot_tiles)
            cpu_ms = statistics.median(ex.run(*uma, use_uma=True, tile_split=tot_tiles).total_ms for _ in range(5))

            ex.run(*uma, use_uma=True, start_device="vulkan")
            vk_ms = statistics.median(ex.run(*uma, use_uma=True, start_device="vulkan").total_ms for _ in range(5))

            t0 = time.perf_counter()
            for i in range(16):
                ex.run(*uma, use_uma=True, start_device="vulkan", defer_sync=(i < 15))
            vk_bat = (time.perf_counter() - t0) * 1000.0 / 16.0
            vk_bat_results[var_name] = vk_bat

            ex.run(*uma, use_uma=True, tile_split=0, k_split=ks_half)
            ks_ms = statistics.median(ex.run(*uma, use_uma=True, tile_split=0, k_split=ks_half).total_ms for _ in range(5))

            r_check = ex.run(*uma, use_uma=True, tile_split=0, k_split=ks_half)
            err = (r_check.output.float() - ref.float()).abs().max().item()
            assert err < 3e-2, f"GEMV error {err} on {label} {var_name}"
            print(f"  {label:>24} {var_name:>14} {cpu_ms:9.3f} {vk_ms:9.3f} {vk_bat:11.3f} {ks_ms:10.3f} {err:10.3e}")

        speedup = vk_bat_results["Old GEMM M=1"] / max(vk_bat_results["New GEMV"], 1e-6)
        print(f"  {'':>24} {'VK Batch Speedup':>14}: {speedup:6.2f}x")


def scenario2_shared_uma_multibucket_accuracy() -> None:
    assert has_native_handoff_pipeline(), "Native C++ HandoffPipeline runner is required"
    torch.manual_seed(0)
    num_layers = 2
    S_prompt = 48  # Exercises S=32 bucket + 16 decode-bucket prefill steps without KV-cache copies!
    n_dec = 4
    MaxSkv = 128

    runner = OptimizedHandoffQwen2Runner(num_layers=num_layers, max_seq_len=MaxSkv)
    fused_weights, ref_layers = _generate_fused_qwen2_weights(num_layers, include_fp_ref=True)
    x_prompt = torch.randn((S_prompt, runner.hidden_size), dtype=torch.float16) * 0.25
    x_decs = [torch.randn((1, runner.hidden_size), dtype=torch.float16) * 0.25 for _ in range(n_dec)]

    k_ref = [torch.zeros((1, runner.num_kv_heads, MaxSkv, runner.head_dim), dtype=torch.float16) for _ in range(num_layers)]
    v_ref = [torch.zeros((1, runner.num_kv_heads, MaxSkv, runner.head_dim), dtype=torch.float16) for _ in range(num_layers)]
    ref_pre = _pytorch_qwen2_reference(x_prompt, ref_layers, runner.cos_t, runner.sin_t, k_ref, v_ref, num_layers=num_layers, pos_offset=0)
    ref_decs = [
        _pytorch_qwen2_reference(
            x_decs[s], ref_layers, runner.cos_t, runner.sin_t, k_ref, v_ref, num_layers=num_layers, pos_offset=S_prompt + s
        )
        for s in range(n_dec)
    ]

    rt = HandoffRuntime(
        policy=AdaptiveHandoffPolicy(mode="slowdown", slowdown_threshold=1.35, min_cpu_ms_for_handoff=0.15),
        batch_vulkan_ops=True,
    )
    shared_pool = runner.alloc_shared_pool(fused_weights)
    pipe_p64 = runner.build_pipeline(rt, seq_len=64, is_decode=False, use_native_runner=True)
    pipe_p32 = runner.build_pipeline(rt, seq_len=32, is_decode=False, use_native_runner=True)
    pipe_dec = runner.build_pipeline(rt, seq_len=1, is_decode=True, use_native_runner=True)

    bucket_pipes = {64: pipe_p64, 32: pipe_p32, 1: pipe_dec}
    for b, pipe in bucket_pipes.items():
        pipe.prepare_uma(shared_slots=shared_pool, ignore_unused_shared=True)
        pipe.calibrate(warmup=1, runs=2, scalars={"pos_offset": 0, "kv_len": b}, unique_executors=True)

    # Verify zero-copy pointer sharing across all 3 pipelines for weights and KV caches.
    assert pipe_p64.get_tensor("l0_qkv_qw").cpu_tensor.data_ptr() == pipe_dec.get_tensor("l0_qkv_qw").cpu_tensor.data_ptr()
    assert pipe_p32.get_tensor("l1_k_cache").cpu_tensor.data_ptr() == pipe_dec.get_tensor("l1_k_cache").cpu_tensor.data_ptr()
    assert pipe_p64.get_tensor("rope_cos").cpu_tensor.data_ptr() == pipe_dec.get_tensor("rope_cos").cpu_tensor.data_ptr()

    print("\n=== 2. 2-Layer Fused Multi-Bucket (S=64/32 + S=1) Shared-UMA End-to-End Accuracy ===")
    for mode_label, run_mode in [("CPU-first", "cpu"), ("Sticky-Vulkan", "vulkan")]:
        rt.reset()
        for pipe in bucket_pipes.values():
            pipe.close()
        if run_mode == "vulkan":
            rt._enter_gpu_sticky(increment_backoff=False)
            rt.min_sticky_ops = 10000
            rt.sticky_cooldown_ms = 1e6
            rt.max_sticky_cooldown_ms = 1e6
        else:
            rt.min_sticky_ops = 2
            rt.sticky_cooldown_ms = 15.0
            rt.max_sticky_cooldown_ms = 100.0

        runner.zero_kv_caches(shared_pool, num_layers)
        last_h, _, next_pos = runner.prefill_sequence(bucket_pipes, x_prompt, start_pos=0, mode=run_mode)
        assert next_pos == S_prompt
        pre_err = (last_h.float() - ref_pre[-1:].float()).abs().max().item()
        pre_cos = _cosine_similarity(last_h, ref_pre[-1:])
        assert pre_err < 5e-2 and pre_cos > 0.999, f"Prefill accuracy failed: err={pre_err}, cos={pre_cos}"

        vk_ov_dec = {
            op.name: {"start_device": "vulkan", "defer_vulkan_sync": i < len(pipe_dec._ops) - 1} for i, op in enumerate(pipe_dec._ops)
        }
        cpu_ov_dec = {op.name: {"tile_split": op.executor.grid_info.total_tiles} for op in pipe_dec._ops}
        dec_max_err = 0.0
        dec_min_cos = 1.0
        for s in range(n_dec):
            pos = S_prompt + s
            res_d = pipe_dec.run(
                {"x_in": x_decs[s]},
                outputs=["out_flat"],
                scalars={"pos_offset": pos, "kv_len": pos + 1},
                op_overrides=vk_ov_dec if run_mode == "vulkan" else cpu_ov_dec,
                return_op_records=False,
            )
            dec_out = res_d.outputs["out_flat"]
            dec_max_err = max(dec_max_err, (dec_out.float() - ref_decs[s].float()).abs().max().item())
            dec_min_cos = min(dec_min_cos, _cosine_similarity(dec_out, ref_decs[s]))

        assert dec_max_err < 5e-2 and dec_min_cos > 0.999, f"Decode accuracy failed: err={dec_max_err}, cos={dec_min_cos}"
        print(
            f"  {mode_label:>16} | Chunked Prefill(S={S_prompt}=32+16x1) err={pre_err:.3e}, cos={pre_cos:.6f} | "
            f"Decode({n_dec} tok) err={dec_max_err:.3e}, cos={dec_min_cos:.6f}"
        )

    for pipe in bucket_pipes.values():
        pipe.close()


def scenario3_benchmark_24layer_shared_uma() -> None:
    torch.manual_seed(0)
    num_layers = 24
    S_pre = 64
    MaxSkv = 512
    base_len = 128
    n_dec_tokens = 32

    runner = OptimizedHandoffQwen2Runner(num_layers=num_layers, max_seq_len=MaxSkv)
    fused_weights, _ = _generate_fused_qwen2_weights(num_layers, include_fp_ref=False)
    shared_pool = runner.alloc_shared_pool(fused_weights)
    x_pre = torch.randn((S_pre, runner.hidden_size), dtype=torch.float16) * 0.25
    x_decs = [torch.randn((1, runner.hidden_size), dtype=torch.float16) * 0.25 for _ in range(n_dec_tokens)]

    policy = AdaptiveHandoffPolicy(
        mode="slowdown",
        slowdown_threshold=1.35,
        consecutive_slow_polls=1,
        warmup_observe_ms=0.15,
        poll_interval_ms=0.15,
        min_savings_ms=0.0,
        min_cpu_ms_for_handoff=0.15,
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

    # Bind both Prefill and Decode simultaneously onto ONE shared UMA weight + KV-cache pool!
    pipe_pre.prepare_uma(shared_slots=shared_pool, ignore_unused_shared=True)
    pipe_dec.prepare_uma(shared_slots=shared_pool, ignore_unused_shared=True)
    assert pipe_pre.get_tensor("l0_qkv_qw").cpu_tensor.data_ptr() == pipe_dec.get_tensor("l0_qkv_qw").cpu_tensor.data_ptr()
    assert pipe_pre.get_tensor("l23_k_cache").cpu_tensor.data_ptr() == pipe_dec.get_tensor("l23_k_cache").cpu_tensor.data_ptr()

    pipe_pre.calibrate(warmup=1, runs=2, scalars={"pos_offset": 0, "kv_len": S_pre}, unique_executors=True)
    pipe_dec.calibrate(warmup=1, runs=2, scalars={"pos_offset": base_len, "kv_len": base_len + 1}, unique_executors=True)

    cpu_ov_pre = {op.name: {"tile_split": op.executor.grid_info.total_tiles} for op in pipe_pre._ops}
    vk_ov_pre = {op.name: {"start_device": "vulkan", "defer_vulkan_sync": i < len(pipe_pre._ops) - 1} for i, op in enumerate(pipe_pre._ops)}
    cpu_ov_dec = {op.name: {"tile_split": op.executor.grid_info.total_tiles} for op in pipe_dec._ops}
    vk_ov_dec = {op.name: {"start_device": "vulkan", "defer_vulkan_sync": i < len(pipe_dec._ops) - 1} for i, op in enumerate(pipe_dec._ops)}

    # Warmup & Idle Prefill TTFT
    pipe_pre.run(
        {"x_in": x_pre}, outputs=["out_flat"], scalars={"pos_offset": 0, "kv_len": S_pre}, op_overrides=cpu_ov_pre, return_op_records=False
    )
    pre_cpu_clean = [
        pipe_pre.run(
            {"x_in": x_pre},
            outputs=["out_flat"],
            scalars={"pos_offset": 0, "kv_len": S_pre},
            op_overrides=cpu_ov_pre,
            return_op_records=False,
        ).total_ms
        for _ in range(5)
    ]
    pipe_pre.run(
        {"x_in": x_pre}, outputs=["out_flat"], scalars={"pos_offset": 0, "kv_len": S_pre}, op_overrides=vk_ov_pre, return_op_records=False
    )
    pre_vk_clean = [
        pipe_pre.run(
            {"x_in": x_pre},
            outputs=["out_flat"],
            scalars={"pos_offset": 0, "kv_len": S_pre},
            op_overrides=vk_ov_pre,
            return_op_records=False,
        ).total_ms
        for _ in range(5)
    ]

    with _BurstyOSCpuLoad(burst_on_ms=25.0, burst_off_ms=10.0):
        pre_cpu_load = [
            pipe_pre.run(
                {"x_in": x_pre},
                outputs=["out_flat"],
                scalars={"pos_offset": 0, "kv_len": S_pre},
                op_overrides=cpu_ov_pre,
                return_op_records=False,
            ).total_ms
            for _ in range(5)
        ]
        rt.reset()
        pre_adapt: list[float] = []
        p_cpu = p_pre = p_stk = 0
        for _ in range(5):
            r = pipe_pre.run({"x_in": x_pre}, outputs=["out_flat"], scalars={"pos_offset": 0, "kv_len": S_pre}, return_op_records=False)
            pre_adapt.append(r.total_ms)
            p_cpu += r.num_cpu_only_ops
            p_pre += r.num_preempted_ops
            p_stk += r.num_gpu_sticky_ops

    print(f"\n=== 3A. Full 24-Layer Qwen2.5-0.5B Fused Prefill TTFT ({len(pipe_pre._ops)} ops, S={S_pre}, Shared UMA) ===")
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

    # Decode benchmark runs immediately on the same shared UMA pool!
    rt.reset()
    pipe_dec.run(
        {"x_in": x_decs[0]},
        outputs=["out_flat"],
        scalars={"pos_offset": base_len, "kv_len": base_len + 1},
        op_overrides=cpu_ov_dec,
        return_op_records=False,
    )
    dec_cpu_clean = [
        pipe_dec.run(
            {"x_in": x_decs[s]},
            outputs=["out_flat"],
            scalars={"pos_offset": base_len + s, "kv_len": base_len + s + 1},
            op_overrides=cpu_ov_dec,
            return_op_records=False,
        ).total_ms
        for s in range(n_dec_tokens)
    ]
    pipe_dec.run(
        {"x_in": x_decs[0]},
        outputs=["out_flat"],
        scalars={"pos_offset": base_len, "kv_len": base_len + 1},
        op_overrides=vk_ov_dec,
        return_op_records=False,
    )
    dec_vk_clean = [
        pipe_dec.run(
            {"x_in": x_decs[s]},
            outputs=["out_flat"],
            scalars={"pos_offset": base_len + s, "kv_len": base_len + s + 1},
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
                scalars={"pos_offset": base_len + s, "kv_len": base_len + s + 1},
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
                scalars={"pos_offset": base_len + s, "kv_len": base_len + s + 1},
                return_op_records=False,
            )
            dec_adapt.append(r.total_ms)
            d_cpu += r.num_cpu_only_ops
            d_pre += r.num_preempted_ops
            d_stk += r.num_gpu_sticky_ops
        mon1 = get_native_monitor_stats()

    assert mon1["total_spawns"] == mon0["total_spawns"]
    print(f"\n=== 3B. Full 24-Layer Qwen2.5-0.5B Fused W4A16 Decode TPOT ({len(pipe_dec._ops)} ops, {n_dec_tokens} tok, Shared UMA) ===")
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
    pipe_pre.close()
    pipe_dec.close()


def download_qwen25_05b_gguf(dest_path: Path = _DEFAULT_QWEN25_05B_CACHE) -> Path:
    """Download ``qwen2.5-0.5b-instruct-q4_0.gguf`` into the HuggingFace cache if not already present."""
    if dest_path.exists() and dest_path.stat().st_size > 300_000_000:
        return dest_path
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(".gguf.part")
    last_err: Exception | None = None
    for url in _QWEN25_05B_URLS:
        try:
            print(f"Downloading {dest_path.name} from {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "tilelang-handoff/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_path, "wb") as out_f:
                total = int(resp.headers.get("Content-Length") or 0)
                downloaded = 0
                next_report = 25 * 1024 * 1024
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    downloaded += len(chunk)
                    if downloaded >= next_report:
                        pct = f" ({100.0 * downloaded / total:.1f}%)" if total > 0 else ""
                        print(f"  downloaded {downloaded / (1024 * 1024):.1f} MB{pct}")
                        next_report += 25 * 1024 * 1024
            tmp_path.replace(dest_path)
            print(f"Saved GGUF model to {dest_path} ({dest_path.stat().st_size / (1024 * 1024):.1f} MB)")
            return dest_path
        except Exception as exc:
            last_err = exc
            if tmp_path.exists():
                tmp_path.unlink()
    raise RuntimeError(f"Failed to download {dest_path.name} from all mirrors: {last_err}") from last_err


def _format_chatml_prompt(prompt: str, tok: SimpleBPETokenizer, raw_prompt: bool) -> str:
    if raw_prompt or "<|im_start|>" not in tok.token_to_id:
        return prompt
    return (
        "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def run_gguf_inference_demo(
    gguf_path: str | Path,
    prompt: str,
    max_new_tokens: int,
    *,
    raw_prompt: bool = False,
) -> None:
    """Run real Qwen2.5 GGUF end-to-end inference across CPU, Vulkan, and Adaptive OS-load Handoff."""
    gguf_file = Path(gguf_path)
    t_load0 = time.perf_counter()
    with GGUFFile(gguf_file) as gguf:
        cfg = gguf.extract_model_config()
        tok = SimpleBPETokenizer.from_gguf(gguf)
        num_layers = int(cfg["num_hidden_layers"])
        H = int(cfg["hidden_size"])
        I = int(cfg["intermediate_size"])
        Hq = int(cfg["num_attention_heads"])
        Hkv = int(cfg["num_key_value_heads"])
        D = int(cfg["head_dim"])
        KVH = Hkv * D
        MaxSkv = min(1024, int(cfg["max_position_embeddings"]))
        vocab_size = int(cfg["vocab_size"])

        runner = OptimizedHandoffQwen2Runner(
            num_layers=num_layers,
            hidden_size=H,
            intermediate_size=I,
            num_heads=Hq,
            num_kv_heads=Hkv,
            head_dim=D,
            group_size=32,
            max_seq_len=MaxSkv,
            rope_theta=float(cfg["rope_theta"]),
            rms_norm_eps=float(cfg["rms_norm_eps"]),
        )
        fused_weights: dict[str, torch.Tensor] = {}
        for layer in range(num_layers):
            bp = f"blk.{layer}"
            p = f"l{layer}"
            fused_weights[f"{p}_norm1"] = gguf.load_tensor_f16(f"{bp}.attn_norm.weight")
            fused_weights[f"{p}_norm2"] = gguf.load_tensor_f16(f"{bp}.ffn_norm.weight")
            q_pair = gguf.load_linear_w4a16(f"{bp}.attn_q.weight")
            k_pair = gguf.load_linear_w4a16(f"{bp}.attn_k.weight")
            v_pair = gguf.load_linear_w4a16(f"{bp}.attn_v.weight")
            fused_weights[f"{p}_qkv_qw"], fused_weights[f"{p}_qkv_sc"] = concat_w4a16_weights([q_pair, k_pair, v_pair])

            bq = (
                gguf.load_tensor_f16(f"{bp}.attn_q.bias") if f"{bp}.attn_q.bias" in gguf.tensors else torch.zeros((H,), dtype=torch.float16)
            )
            bk = (
                gguf.load_tensor_f16(f"{bp}.attn_k.bias")
                if f"{bp}.attn_k.bias" in gguf.tensors
                else torch.zeros((KVH,), dtype=torch.float16)
            )
            bv = (
                gguf.load_tensor_f16(f"{bp}.attn_v.bias")
                if f"{bp}.attn_v.bias" in gguf.tensors
                else torch.zeros((KVH,), dtype=torch.float16)
            )
            fused_weights[f"{p}_bqkv"] = torch.cat([bq, bk, bv], dim=0).contiguous()

            fused_weights[f"{p}_o_qw"], fused_weights[f"{p}_o_sc"] = gguf.load_linear_w4a16(f"{bp}.attn_output.weight")
            g_pair = gguf.load_linear_w4a16(f"{bp}.ffn_gate.weight")
            u_pair = gguf.load_linear_w4a16(f"{bp}.ffn_up.weight")
            fused_weights[f"{p}_gu_qw"], fused_weights[f"{p}_gu_sc"] = concat_w4a16_weights([g_pair, u_pair])
            fused_weights[f"{p}_down_qw"], fused_weights[f"{p}_down_sc"] = gguf.load_linear_w4a16(f"{bp}.ffn_down.weight")

        fused_weights["final_norm_w"] = gguf.load_tensor_f16("output_norm.weight")
        lm_name = "output.weight" if "output.weight" in gguf.tensors else "token_embd.weight"
        lm_qw, lm_sc = gguf.load_linear_w8a16(lm_name, group_size=32)

        formatted_prompt = _format_chatml_prompt(prompt, tok, raw_prompt)
        prompt_ids = tok.encode(formatted_prompt, add_bos=False)
        prompt_embs = gguf.lookup_embedding_f16(prompt_ids, "token_embd.weight")

        load_ms = (time.perf_counter() - t_load0) * 1000.0

        policy = AdaptiveHandoffPolicy(
            mode="slowdown",
            slowdown_threshold=1.35,
            consecutive_slow_polls=1,
            warmup_observe_ms=0.15,
            poll_interval_ms=0.15,
            min_savings_ms=0.0,
            min_cpu_ms_for_handoff=0.15,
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

        shared_pool = runner.alloc_shared_pool(fused_weights)
        lm_pool = alloc_shared_uma_slots({"lm_qw": lm_qw, "lm_sc": lm_sc})
        ex_lm = compile_preemptive_tile_handoff(
            make_w8a16_gemv_kernel(vocab_size, H, group_size=32, out_dtype="float32"),
            enable_kloop_handoff=True,
            num_cpu_threads=4,
            k_check_stride=2,
            progress_stride=2,
        )

        pipe_p32 = runner.build_pipeline(rt, seq_len=32, is_decode=False, use_native_runner=True)
        pipe_dec = runner.build_pipeline(rt, seq_len=1, is_decode=True, use_native_runner=True)
        bucket_pipes = {32: pipe_p32, 1: pipe_dec}
        for b, pipe in bucket_pipes.items():
            pipe.prepare_uma(shared_slots=shared_pool, ignore_unused_shared=True)
            pipe.calibrate(warmup=1, runs=2, scalars={"pos_offset": 0, "kv_len": b}, unique_executors=True)

        lm_uma_args = ex_lm.prepare_uma(pipe_dec.get_tensor("out_flat"), lm_pool["lm_qw"], lm_pool["lm_sc"])
        ex_lm.calibrate(*lm_uma_args, use_uma=True, warmup=1, runs=2)

        vk_ov_dec = {
            op.name: {"start_device": "vulkan", "defer_vulkan_sync": i < len(pipe_dec._ops) - 1} for i, op in enumerate(pipe_dec._ops)
        }
        cpu_ov_dec = {op.name: {"tile_split": op.executor.grid_info.total_tiles} for op in pipe_dec._ops}
        stop_ids = tok.stop_token_ids

        def _run_generation(mode: str) -> dict[str, Any]:
            rt.reset()
            runner.zero_kv_caches(shared_pool, num_layers)
            last_h, prefill_ms, pos = runner.prefill_sequence(bucket_pipes, prompt_embs, start_pos=0, mode=mode)
            pipe_dec.get_tensor("out_flat").cpu_tensor.copy_(last_h)
            gen_ids: list[int] = []
            step_layer_ms: list[float] = []
            step_total_ms: list[float] = []

            for step in range(max_new_tokens):
                t_step0 = time.perf_counter()
                if mode == "cpu":
                    lm_res = ex_lm.run(*lm_uma_args, use_uma=True, tile_split=ex_lm.grid_info.total_tiles)
                elif mode == "vulkan":
                    lm_res = ex_lm.run(*lm_uma_args, use_uma=True, start_device="vulkan")
                else:
                    lm_res = rt.run_op("lm_head", ex_lm, *lm_uma_args, use_uma=True).result
                next_id = int(torch.argmax(lm_res.output).item())
                if next_id in stop_ids:
                    step_total_ms.append((time.perf_counter() - t_step0) * 1000.0)
                    break
                gen_ids.append(next_id)
                if step + 1 >= max_new_tokens:
                    step_total_ms.append((time.perf_counter() - t_step0) * 1000.0)
                    break

                x_tok = gguf.lookup_embedding_f16([next_id], "token_embd.weight")
                res_d = pipe_dec.run(
                    {"x_in": x_tok},
                    outputs=["out_flat"],
                    scalars={"pos_offset": pos, "kv_len": pos + 1},
                    op_overrides=cpu_ov_dec if mode == "cpu" else (vk_ov_dec if mode == "vulkan" else None),
                    return_op_records=False,
                )
                pos += 1
                step_layer_ms.append(res_d.total_ms)
                step_total_ms.append((time.perf_counter() - t_step0) * 1000.0)

            return {
                "ids": gen_ids,
                "text": tok.decode(gen_ids, skip_special_tokens=True),
                "prefill_ms": prefill_ms,
                "layer_ms": step_layer_ms,
                "e2e_ms": step_total_ms,
            }

        print(
            f"\n=== 4. Real GGUF End-to-End Inference ({gguf_file.name}, H={H}, L={num_layers}, V={vocab_size}, load={load_ms:.0f}ms) ==="
        )
        print(f"Prompt ({len(prompt_ids)} tok): {prompt!r}")
        cpu_clean_res = _run_generation("cpu")
        vk_clean_res = _run_generation("vulkan")
        with _BurstyOSCpuLoad(burst_on_ms=25.0, burst_off_ms=10.0):
            cpu_load_res = _run_generation("cpu")
            adapt_load_res = _run_generation("adaptive")
        runs_summary: list[tuple[str, dict[str, Any]]] = [
            ("Pure CPU (uncontended)", cpu_clean_res),
            ("Pure Vulkan (batched UMA)", vk_clean_res),
            ("Pure CPU (OS CPU load)", cpu_load_res),
            ("Adaptive C++ Handoff (OS load)", adapt_load_res),
        ]

        print(f"  {'Mode':>34} {'TTFT(ms)':>9} {'24L P50':>8} {'E2E P50':>8} {'E2E P95':>8} {'E2E tok/s':>10} {'24L tok/s':>10}")
        for mlabel, info in runs_summary:
            l_p50 = _percentile(info["layer_ms"], 50)
            e_p50 = _percentile(info["e2e_ms"], 50)
            e_p95 = _percentile(info["e2e_ms"], 95)
            print(
                f"  {mlabel:>34} {info['prefill_ms']:9.2f} {l_p50:8.2f} {e_p50:8.2f} {e_p95:8.2f} "
                f"{1000.0 / max(e_p50, 1e-3):10.2f} {1000.0 / max(l_p50, 1e-3):10.2f}"
            )
        ref_ids = runs_summary[0][1]["ids"]
        vk_ids = runs_summary[1][1]["ids"]
        ad_ids = runs_summary[3][1]["ids"]
        print(f"\nGenerated ({len(vk_ids)} tok, Vulkan): {runs_summary[1][1]['text']!r}")
        print(
            f"Token prefix match: CPU==VK ({sum(a == b for a, b in zip(ref_ids, vk_ids))}/{min(len(ref_ids), len(vk_ids))}), "
            f"Adaptive==VK ({sum(a == b for a, b in zip(ad_ids, vk_ids))}/{min(len(ad_ids), len(vk_ids))})"
        )

        for pipe in bucket_pipes.values():
            pipe.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 10 W4A16 Decode optimization, shared UMA, and real GGUF inference")
    parser.add_argument("--gguf", type=str, default=None, help="Path to a local Qwen2.5 GGUF model file")
    parser.add_argument(
        "--download-qwen25-05b",
        action="store_true",
        help="Download Qwen2.5-0.5B-Instruct-Q4_0.gguf to the local HF cache and run end-to-end inference",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="What is 17 + 25? Answer concisely in one sentence.",
        help="User prompt for --gguf / --download-qwen25-05b mode",
    )
    parser.add_argument("--max-new-tokens", type=int, default=48, help="Maximum tokens to generate in GGUF mode")
    parser.add_argument("--raw-prompt", action="store_true", help="Skip ChatML template wrapping and feed raw prompt text")
    args = parser.parse_args()

    if args.download_qwen25_05b:
        gguf_path = download_qwen25_05b_gguf()
        run_gguf_inference_demo(gguf_path, args.prompt, args.max_new_tokens, raw_prompt=args.raw_prompt)
        return

    if args.gguf:
        run_gguf_inference_demo(args.gguf, args.prompt, args.max_new_tokens, raw_prompt=args.raw_prompt)
        return

    scenario1_w4a16_gemv_before_after()
    scenario2_shared_uma_multibucket_accuracy()
    scenario3_benchmark_24layer_shared_uma()


if __name__ == "__main__":
    main()
