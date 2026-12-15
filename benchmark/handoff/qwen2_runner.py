"""Unified end-to-end Qwen2.5 handoff runner with in-pipeline lm_head, Split-KV, and multi-slot KV cache."""

from __future__ import annotations

from collections.abc import Mapping
import math
from pathlib import Path
import sys
import time
from typing import Any, Literal

import torch

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from bench_step8_llm_decode_and_resident_monitor import make_merge_heads_f16  # noqa: E402
from gguf_loader import GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGUFFile  # noqa: E402
from tilelang.handoff import (  # noqa: E402
    HandoffPipeline,
    HandoffRuntime,
    PreemptiveTileHandoffExecutor,
    UMABufferPair,
    alloc_shared_uma_slots,
    compile_preemptive_tile_handoff,
    concat_w4a16_weights,
    dequant_w4a16_reference,
    dequant_w8a16_reference,
    get_cpu_hardware_info,
    inspect_kernel_grid,
    make_decode_kv_attention_kernel,
    make_fused_qkv_rope_kv_append_kernel,
    make_fused_res_rmsnorm_kernel,
    make_fused_swiglu_kernel,
    make_rmsnorm_kernel,
    make_split_kv_decode_attention_kernels,
    make_w4a16_gemm_kernel,
    make_w4a16_gemv_kernel,
    make_w8a16_gemv_kernel,
    pack_w4a16_weights,
    pack_w8a16_weights,
    precompute_rope_tables,
)

QWEN25_MODEL_CONFIGS: dict[str, dict[str, int]] = {
    "0.5b": {
        "num_layers": 24,
        "hidden_size": 896,
        "intermediate_size": 4864,
        "num_heads": 14,
        "num_kv_heads": 2,
        "head_dim": 64,
        "vocab_size": 151936,
    },
    "1.5b": {
        "num_layers": 28,
        "hidden_size": 1536,
        "intermediate_size": 8960,
        "num_heads": 12,
        "num_kv_heads": 2,
        "head_dim": 128,
        "vocab_size": 151936,
    },
    "3b": {
        "num_layers": 36,
        "hidden_size": 2048,
        "intermediate_size": 11008,
        "num_heads": 16,
        "num_kv_heads": 2,
        "head_dim": 128,
        "vocab_size": 151936,
    },
}


def generate_synthetic_qwen2_weights(
    num_layers: int,
    *,
    hidden_size: int = 896,
    intermediate_size: int = 4864,
    num_heads: int = 14,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    vocab_size: int = 151936,
    group_size: int = 32,
    lm_head_quant: Literal["w8a16", "w4a16"] = "w8a16",
    include_lm_head: bool = True,
    include_fp_ref: bool = False,
) -> tuple[dict[str, torch.Tensor], list[dict[str, torch.Tensor]]]:
    """Synthesize fused Qwen2.5 W4A16 layer weights and optional ``lm_head`` weights.

    When ``include_fp_ref=False``, packed weights are generated directly without
    allocating large intermediate float32 matrices so 1.5B/3B models initialize fast
    and within tight memory budgets.
    """
    kv_hidden = num_kv_heads * head_dim
    if num_heads * head_dim != hidden_size:
        raise ValueError(f"num_heads * head_dim ({num_heads * head_dim}) != hidden_size ({hidden_size})")
    if lm_head_quant not in ("w8a16", "w4a16"):
        raise ValueError(f"Unsupported lm_head_quant={lm_head_quant!r}")

    weights: dict[str, torch.Tensor] = {}
    ref_layers: list[dict[str, torch.Tensor]] = []
    inv_h = 1.0 / math.sqrt(hidden_size)
    inv_mlp = 1.0 / math.sqrt(intermediate_size)

    def _make_w4(rows_k: int, cols_n: int, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
        if include_fp_ref:
            w = (torch.randn((rows_k, cols_n), dtype=torch.float32) * scale).half()
            return pack_w4a16_weights(w, group_size=group_size)
        qw = torch.randint(-(1 << 31), (1 << 31) - 1, (rows_k // 8, cols_n), dtype=torch.int32).to(torch.uint32)
        sc = (torch.rand((rows_k // group_size, cols_n), dtype=torch.float16) * (scale / 7.0)).contiguous()
        return qw, sc

    def _make_w8(rows_k: int, cols_n: int, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
        if include_fp_ref:
            w = (torch.randn((rows_k, cols_n), dtype=torch.float32) * scale).half()
            return pack_w8a16_weights(w, group_size=group_size)
        qw = torch.randint(-64, 64, (rows_k, cols_n), dtype=torch.int8).contiguous()
        sc = (torch.rand((rows_k // group_size, cols_n), dtype=torch.float16) * (scale / 64.0)).contiguous()
        return qw, sc

    for layer in range(num_layers):
        p = f"l{layer}"
        layer_ref: dict[str, torch.Tensor] = {}
        n1 = torch.ones((hidden_size,), dtype=torch.float16) + torch.randn((hidden_size,), dtype=torch.float16) * 0.05
        n2 = torch.ones((hidden_size,), dtype=torch.float16) + torch.randn((hidden_size,), dtype=torch.float16) * 0.05
        bq = (torch.randn((hidden_size,), dtype=torch.float32) * 0.02).half()
        bk = (torch.randn((kv_hidden,), dtype=torch.float32) * 0.02).half()
        bv = (torch.randn((kv_hidden,), dtype=torch.float32) * 0.02).half()

        qw_q, sc_q = _make_w4(hidden_size, hidden_size, inv_h)
        qw_k, sc_k = _make_w4(hidden_size, kv_hidden, inv_h)
        qw_v, sc_v = _make_w4(hidden_size, kv_hidden, inv_h)
        qw_qkv, sc_qkv = concat_w4a16_weights([(qw_q, sc_q), (qw_k, sc_k), (qw_v, sc_v)])
        bqkv = torch.cat([bq, bk, bv], dim=0).contiguous()

        qw_o, sc_o = _make_w4(hidden_size, hidden_size, inv_h)
        qw_g, sc_g = _make_w4(hidden_size, intermediate_size, inv_h)
        qw_u, sc_u = _make_w4(hidden_size, intermediate_size, inv_h)
        qw_gu, sc_gu = concat_w4a16_weights([(qw_g, sc_g), (qw_u, sc_u)])
        qw_d, sc_d = _make_w4(intermediate_size, hidden_size, inv_mlp)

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

    tail_ref: dict[str, torch.Tensor] = {"final_norm_w": final_norm}
    if include_lm_head:
        if lm_head_quant == "w4a16":
            lm_qw, lm_sc = _make_w4(hidden_size, vocab_size, inv_h)
            if include_fp_ref:
                tail_ref["lm_head_w"] = dequant_w4a16_reference(lm_qw, lm_sc, group_size=group_size)
        else:
            lm_qw, lm_sc = _make_w8(hidden_size, vocab_size, inv_h)
            if include_fp_ref:
                tail_ref["lm_head_w"] = dequant_w8a16_reference(lm_qw, lm_sc, group_size=group_size)
        weights["lm_qw"] = lm_qw
        weights["lm_sc"] = lm_sc

    if include_fp_ref:
        ref_layers.append(tail_ref)
    return weights, ref_layers


def load_qwen2_weights_from_gguf(
    gguf: GGUFFile,
    *,
    lm_head_quant: Literal["auto", "w8a16", "w4a16"] = "auto",
    group_size: int = 32,
) -> tuple[dict[str, torch.Tensor], Literal["w8a16", "w4a16"], dict[str, Any]]:
    """Load fused Qwen2.5 weights (including ``lm_qw`` / ``lm_sc``) from an open :class:`GGUFFile`."""
    cfg = gguf.extract_model_config()
    num_layers = int(cfg["num_hidden_layers"])
    H = int(cfg["hidden_size"])
    Hkv = int(cfg["num_key_value_heads"])
    D = int(cfg["head_dim"])
    KVH = Hkv * D

    weights: dict[str, torch.Tensor] = {}
    for layer in range(num_layers):
        bp = f"blk.{layer}"
        p = f"l{layer}"
        weights[f"{p}_norm1"] = gguf.load_tensor_f16(f"{bp}.attn_norm.weight")
        weights[f"{p}_norm2"] = gguf.load_tensor_f16(f"{bp}.ffn_norm.weight")
        q_pair = gguf.load_linear_w4a16(f"{bp}.attn_q.weight", group_size=group_size)
        k_pair = gguf.load_linear_w4a16(f"{bp}.attn_k.weight", group_size=group_size)
        v_pair = gguf.load_linear_w4a16(f"{bp}.attn_v.weight", group_size=group_size)
        weights[f"{p}_qkv_qw"], weights[f"{p}_qkv_sc"] = concat_w4a16_weights([q_pair, k_pair, v_pair])

        bq = gguf.load_tensor_f16(f"{bp}.attn_q.bias") if f"{bp}.attn_q.bias" in gguf.tensors else torch.zeros((H,), dtype=torch.float16)
        bk = gguf.load_tensor_f16(f"{bp}.attn_k.bias") if f"{bp}.attn_k.bias" in gguf.tensors else torch.zeros((KVH,), dtype=torch.float16)
        bv = gguf.load_tensor_f16(f"{bp}.attn_v.bias") if f"{bp}.attn_v.bias" in gguf.tensors else torch.zeros((KVH,), dtype=torch.float16)
        weights[f"{p}_bqkv"] = torch.cat([bq, bk, bv], dim=0).contiguous()

        weights[f"{p}_o_qw"], weights[f"{p}_o_sc"] = gguf.load_linear_w4a16(f"{bp}.attn_output.weight", group_size=group_size)
        g_pair = gguf.load_linear_w4a16(f"{bp}.ffn_gate.weight", group_size=group_size)
        u_pair = gguf.load_linear_w4a16(f"{bp}.ffn_up.weight", group_size=group_size)
        weights[f"{p}_gu_qw"], weights[f"{p}_gu_sc"] = concat_w4a16_weights([g_pair, u_pair])
        weights[f"{p}_down_qw"], weights[f"{p}_down_sc"] = gguf.load_linear_w4a16(f"{bp}.ffn_down.weight", group_size=group_size)

    weights["final_norm_w"] = gguf.load_tensor_f16("output_norm.weight")
    lm_name = "output.weight" if "output.weight" in gguf.tensors else "token_embd.weight"
    if lm_head_quant == "auto":
        resolved_lm: Literal["w8a16", "w4a16"] = "w4a16" if gguf.tensors[lm_name].ggml_type in (GGML_TYPE_Q4_0, GGML_TYPE_Q4_K) else "w8a16"
    elif lm_head_quant in ("w8a16", "w4a16"):
        resolved_lm = lm_head_quant
    else:
        raise ValueError(f"Unsupported lm_head_quant={lm_head_quant!r}")

    if resolved_lm == "w4a16":
        weights["lm_qw"], weights["lm_sc"] = gguf.load_linear_w4a16(lm_name, group_size=group_size)
    else:
        weights["lm_qw"], weights["lm_sc"] = gguf.load_linear_w8a16(lm_name, group_size=group_size)
    return weights, resolved_lm, cfg


def _clone_executor_shell(ex: PreemptiveTileHandoffExecutor) -> PreemptiveTileHandoffExecutor:
    """Create a fresh executor shell sharing compiled kernels so UMA bindings stay isolated."""
    return PreemptiveTileHandoffExecutor(
        ex.orig_func,
        ex.grid_info,
        ex.cpu_kernel,
        ex.vulkan_kernel,
        vulkan_device_id=ex.vulkan_device_id,
        reduction_info=ex.reduction_info,
        kloop_enabled=ex.kloop_enabled,
        k_check_stride=ex.k_check_stride,
        progress_stride=ex.progress_stride,
        num_cpu_threads=ex.num_cpu_threads,
    )


class UnifiedHandoffQwen2Runner:
    """Unified single-pipeline Qwen2.5 runner supporting in-pipeline ``lm_head``, Split-KV, and multi-slot KV cache."""

    def __init__(
        self,
        *,
        num_layers: int = 24,
        hidden_size: int = 896,
        intermediate_size: int = 4864,
        num_heads: int = 14,
        num_kv_heads: int = 2,
        head_dim: int = 64,
        vocab_size: int = 151936,
        group_size: int = 32,
        max_seq_len: int = 1024,
        rope_theta: float = 1000000.0,
        rms_norm_eps: float = 1e-6,
        lm_head_quant: Literal["w8a16", "w4a16"] = "w8a16",
        use_split_kv: bool = True,
        split_kv_splits: int = 8,
        num_kv_slots: int = 1,
        num_cpu_threads: int | Literal["auto"] = "auto",
    ) -> None:
        if lm_head_quant not in ("w8a16", "w4a16"):
            raise ValueError(f"lm_head_quant must be 'w8a16' or 'w4a16', got {lm_head_quant!r}")
        if num_kv_slots < 1:
            raise ValueError(f"num_kv_slots must be >= 1, got {num_kv_slots}")
        if use_split_kv and max_seq_len % 64 != 0:
            raise ValueError(f"use_split_kv=True requires max_seq_len divisible by 64, got {max_seq_len}")
        self.num_layers = int(num_layers)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.vocab_size = int(vocab_size)
        self.group_size = int(group_size)
        self.max_seq_len = int(max_seq_len)
        self.rms_norm_eps = float(rms_norm_eps)
        self.lm_head_quant: Literal["w8a16", "w4a16"] = lm_head_quant
        self.use_split_kv = bool(use_split_kv)
        self.split_kv_splits = int(split_kv_splits)
        self.num_kv_slots = int(num_kv_slots)
        self.num_cpu_threads = num_cpu_threads
        self.kv_hidden = self.num_kv_heads * self.head_dim
        self.qkv_hidden = self.hidden_size + 2 * self.kv_hidden
        self.cos_t, self.sin_t = precompute_rope_tables(self.max_seq_len, self.head_dim, rope_theta=rope_theta, dtype="float32")
        self._cached_ex_lm: PreemptiveTileHandoffExecutor | None = None

    def _resolve_threads(self, kind: str) -> int:
        if isinstance(self.num_cpu_threads, int) and not isinstance(self.num_cpu_threads, bool):
            return max(1, int(self.num_cpu_threads))
        p_cores = max(1, int(get_cpu_hardware_info().get("p_cores", 4)))
        if kind == "prefill":
            return min(8, p_cores)
        if kind == "lm_head":
            if self.lm_head_quant == "w4a16" or self.hidden_size > 1024:
                return min(8, p_cores)
            return min(4, p_cores)
        if kind == "gemv":
            return min(4, p_cores) if self.hidden_size <= 1024 else min(8, p_cores)
        if kind == "split_kv":
            return min(8, p_cores)
        return min(4, p_cores)

    def _get_or_build_lm_executor(self) -> PreemptiveTileHandoffExecutor:
        if self._cached_ex_lm is not None:
            return _clone_executor_shell(self._cached_ex_lm)
        H = self.hidden_size
        V = self.vocab_size
        g = self.group_size
        if self.lm_head_quant == "w4a16":
            lm_prim = make_w4a16_gemv_kernel(V, H, group_size=g, out_dtype="float32")
        else:
            lm_prim = make_w8a16_gemv_kernel(V, H, group_size=g, out_dtype="float32")
        total_tiles = inspect_kernel_grid(lm_prim).total_tiles
        ex_lm = compile_preemptive_tile_handoff(
            lm_prim,
            enable_kloop_handoff=(total_tiles < 512),
            num_cpu_threads=self._resolve_threads("lm_head"),
            k_check_stride=2,
            progress_stride=2,
        )
        self._cached_ex_lm = ex_lm
        return _clone_executor_shell(ex_lm)

    def alloc_shared_pool(self, weights: Mapping[str, torch.Tensor]) -> dict[str, UMABufferPair]:
        """Allocate ONE shared UMA pool containing layer weights, ``lm_head``, RoPE tables, and KV caches."""
        raw_slots: dict[str, Any] = dict(weights)
        raw_slots["rope_cos"] = self.cos_t
        raw_slots["rope_sin"] = self.sin_t
        kv_lead = self.num_kv_slots if self.num_kv_slots > 1 else 1
        kv_shape = (kv_lead, self.num_kv_heads, self.max_seq_len, self.head_dim)
        for layer in range(self.num_layers):
            raw_slots[f"l{layer}_k_cache"] = torch.zeros(kv_shape, dtype=torch.float16)
            raw_slots[f"l{layer}_v_cache"] = torch.zeros(kv_shape, dtype=torch.float16)
        return alloc_shared_uma_slots(raw_slots)

    @staticmethod
    def zero_kv_caches(shared_pool: dict[str, UMABufferPair], num_layers: int, *, kv_slot: int | None = None) -> None:
        for layer in range(num_layers):
            kc = shared_pool[f"l{layer}_k_cache"].cpu_tensor
            vc = shared_pool[f"l{layer}_v_cache"].cpu_tensor
            if kv_slot is None:
                kc.zero_()
                vc.zero_()
            else:
                kc[int(kv_slot)].zero_()
                vc[int(kv_slot)].zero_()

    def build_pipeline(
        self,
        runtime: HandoffRuntime,
        *,
        seq_len: int,
        is_decode: bool,
        include_lm_head: bool | None = None,
        use_native_runner: bool | str = "auto",
        profile: str | None = None,
    ) -> HandoffPipeline:
        """Build a unified Prefill or Decode :class:`HandoffPipeline` (including optional in-pipeline ``lm_head``)."""
        M = int(seq_len)
        H = self.hidden_size
        I = self.intermediate_size
        Hq = self.num_heads
        Hkv = self.num_kv_heads
        D = self.head_dim
        QKV_D = self.qkv_hidden
        g = self.group_size
        want_lm = bool(is_decode) if include_lm_head is None else bool(include_lm_head)
        if want_lm and M != 1:
            raise ValueError(f"include_lm_head=True currently requires seq_len=1, got {M}")

        if is_decode:
            if M != 1:
                raise ValueError(f"Decode pipeline expects seq_len=1, got {M}")
            gemv_threads = self._resolve_threads("gemv")
            ex_rms = compile_preemptive_tile_handoff(make_rmsnorm_kernel(1, H, eps=self.rms_norm_eps), num_cpu_threads=1)
            ex_qkv = compile_preemptive_tile_handoff(
                make_w4a16_gemv_kernel(QKV_D, H, group_size=g, has_bias=True),
                enable_kloop_handoff=True,
                num_cpu_threads=gemv_threads,
                k_check_stride=1,
                progress_stride=1,
            )
            ex_qkv_rope_kv = compile_preemptive_tile_handoff(
                make_fused_qkv_rope_kv_append_kernel(1, Hq, Hkv, 1, self.max_seq_len, D, num_kv_slots=self.num_kv_slots),
                num_cpu_threads=2,
            )
            if self.use_split_kv:
                s1_fn, s2_fn = make_split_kv_decode_attention_kernels(
                    1,
                    Hq,
                    Hkv,
                    self.max_seq_len,
                    D,
                    num_splits=self.split_kv_splits,
                    block_N=64,
                    dtype="float16",
                    num_kv_slots=self.num_kv_slots,
                )
                ex_attn_s1 = compile_preemptive_tile_handoff(
                    s1_fn,
                    enable_kloop_handoff=False,
                    num_cpu_threads=self._resolve_threads("split_kv"),
                )
                ex_attn_s2 = compile_preemptive_tile_handoff(s2_fn, enable_kloop_handoff=False, num_cpu_threads=2)
                ex_attn = None
            else:
                ex_attn = compile_preemptive_tile_handoff(
                    make_decode_kv_attention_kernel(
                        1,
                        Hq,
                        Hkv,
                        1,
                        self.max_seq_len,
                        D,
                        block_M=1,
                        block_N=64,
                        dtype="float16",
                        num_kv_slots=self.num_kv_slots,
                    ),
                    enable_kloop_handoff="auto",
                    num_cpu_threads=gemv_threads,
                    k_check_stride=2,
                    progress_stride=2,
                )
                ex_attn_s1 = None
                ex_attn_s2 = None

            ex_o = compile_preemptive_tile_handoff(
                make_w4a16_gemv_kernel(H, H, group_size=g, has_bias=False),
                enable_kloop_handoff=True,
                num_cpu_threads=gemv_threads,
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
                num_cpu_threads=gemv_threads,
                k_check_stride=1,
                progress_stride=1,
            )
            ex_swi = compile_preemptive_tile_handoff(make_fused_swiglu_kernel(1, I, bm=1, bn=64), num_cpu_threads=1)
            ex_down = compile_preemptive_tile_handoff(
                make_w4a16_gemv_kernel(H, I, group_size=g, has_bias=False),
                enable_kloop_handoff=True,
                num_cpu_threads=gemv_threads,
                k_check_stride=2,
                progress_stride=2,
            )
            ex_merge = None
        else:
            pre_threads = self._resolve_threads("prefill")
            bm_lin = min(32, M)
            bm_ew = min(16, M)
            ex_rms = compile_preemptive_tile_handoff(make_rmsnorm_kernel(M, H, eps=self.rms_norm_eps), num_cpu_threads=pre_threads)
            ex_qkv = compile_preemptive_tile_handoff(
                make_w4a16_gemm_kernel(M, QKV_D, H, block_M=bm_lin, block_N=64, block_K=32, group_size=g, has_bias=True),
                enable_kloop_handoff=False,
                num_cpu_threads=pre_threads,
            )
            ex_qkv_rope_kv = compile_preemptive_tile_handoff(
                make_fused_qkv_rope_kv_append_kernel(1, Hq, Hkv, M, self.max_seq_len, D, num_kv_slots=self.num_kv_slots),
                num_cpu_threads=pre_threads,
            )
            ex_attn = compile_preemptive_tile_handoff(
                make_decode_kv_attention_kernel(
                    1,
                    Hq,
                    Hkv,
                    M,
                    self.max_seq_len,
                    D,
                    block_M=min(32, M),
                    block_N=min(32, M),
                    dtype="float16",
                    num_kv_slots=self.num_kv_slots,
                ),
                enable_kloop_handoff="auto",
                num_cpu_threads=pre_threads,
                k_check_stride=1,
                progress_stride=1,
            )
            ex_attn_s1 = None
            ex_attn_s2 = None
            ex_merge = compile_preemptive_tile_handoff(make_merge_heads_f16(1, Hq, M, D, bm=bm_ew), num_cpu_threads=pre_threads)
            ex_o = compile_preemptive_tile_handoff(
                make_w4a16_gemm_kernel(M, H, H, block_M=bm_lin, block_N=64, block_K=32, group_size=g, has_bias=False),
                enable_kloop_handoff=False,
                num_cpu_threads=pre_threads,
            )
            ex_res_rms = compile_preemptive_tile_handoff(
                make_fused_res_rmsnorm_kernel(M, H, eps=self.rms_norm_eps),
                num_cpu_threads=pre_threads,
            )
            ex_gu = compile_preemptive_tile_handoff(
                make_w4a16_gemm_kernel(M, 2 * I, H, block_M=bm_lin, block_N=64, block_K=32, group_size=g, has_bias=False),
                enable_kloop_handoff=False,
                num_cpu_threads=pre_threads,
            )
            ex_swi = compile_preemptive_tile_handoff(make_fused_swiglu_kernel(M, I, bm=bm_ew, bn=64), num_cpu_threads=pre_threads)
            ex_down = compile_preemptive_tile_handoff(
                make_w4a16_gemm_kernel(M, H, I, block_M=bm_lin, block_N=64, block_K=32, group_size=g, has_bias=False),
                enable_kloop_handoff=True,
                num_cpu_threads=pre_threads,
                k_check_stride=4,
                progress_stride=4,
            )

        pipe = HandoffPipeline(runtime=runtime, use_uma=True, use_native_runner=use_native_runner, profile=profile)
        slot_scalar = {"kv_slot": 0} if self.num_kv_slots > 1 else {}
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
                scalars={"pos_offset": 0, **slot_scalar},
            )
            if is_decode and self.use_split_kv:
                assert ex_attn_s1 is not None and ex_attn_s2 is not None
                pipe.add_op(
                    f"{p}_attn_s1",
                    ex_attn_s1,
                    ["q_rot", f"{p}_k_cache", f"{p}_v_cache"],
                    ["attn_partial_o", "attn_partial_lse"],
                    scalars={"kv_len": M, **slot_scalar},
                )
                pipe.add_op(
                    f"{p}_attn_s2",
                    ex_attn_s2,
                    ["attn_partial_o", "attn_partial_lse"],
                    ["attn_4d"],
                )
            else:
                assert ex_attn is not None
                pipe.add_op(
                    f"{p}_attn",
                    ex_attn,
                    ["q_rot", f"{p}_k_cache", f"{p}_v_cache"],
                    ["attn_4d"],
                    scalars={"kv_len": M, **slot_scalar},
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

        if want_lm:
            ex_lm = self._get_or_build_lm_executor()
            pipe.add_op("lm_head", ex_lm, ["out_flat", "lm_qw", "lm_sc"], ["logits"])
        return pipe

    def build_lm_head_pipeline(
        self,
        runtime: HandoffRuntime,
        *,
        use_native_runner: bool | str = "auto",
        profile: str | None = None,
    ) -> HandoffPipeline:
        """Build a 1-op ``lm_head`` pipeline reusing the shared UMA ``lm_qw`` / ``lm_sc`` slots."""
        ex_lm = self._get_or_build_lm_executor()
        pipe = HandoffPipeline(runtime=runtime, use_uma=True, use_native_runner=use_native_runner, profile=profile)
        pipe.add_op("lm_head", ex_lm, ["x_in", "lm_qw", "lm_sc"], ["logits"])
        return pipe

    @staticmethod
    def make_mode_overrides(pipe: HandoffPipeline, mode: str) -> dict[str, dict[str, Any]] | None:
        if mode == "cpu":
            return {op.name: {"tile_split": op.executor.grid_info.total_tiles} for op in pipe._ops}
        if mode == "vulkan":
            return {op.name: {"start_device": "vulkan", "defer_vulkan_sync": i < len(pipe._ops) - 1} for i, op in enumerate(pipe._ops)}
        return None

    def prefill_and_first_logits(
        self,
        bucket_pipes: Mapping[int, HandoffPipeline],
        pipe_dec_with_lm: HandoffPipeline,
        pipe_lm: HandoffPipeline,
        prompt_embs: torch.Tensor,
        *,
        start_pos: int = 0,
        kv_slot: int = 0,
        mode: str = "adaptive",
    ) -> tuple[torch.Tensor, float, int]:
        """Run chunked prefill across bucketed pipelines and return ``(first_logits, ttft_ms, next_pos)``."""
        total_seq = int(prompt_embs.shape[0])
        if total_seq <= 0:
            raise ValueError("prompt_embs must contain at least 1 token")
        multi_buckets = sorted((b for b in bucket_pipes if b > 1), reverse=True)
        dec_nolm = bucket_pipes.get(1)
        overrides_cache = {b: self.make_mode_overrides(pipe, mode) for b, pipe in bucket_pipes.items()}
        dec_lm_ov = self.make_mode_overrides(pipe_dec_with_lm, mode)
        lm_ov = self.make_mode_overrides(pipe_lm, mode)
        slot_kw = {"kv_slot": int(kv_slot)} if self.num_kv_slots > 1 else {}

        pos = int(start_pos)
        consumed = 0
        first_logits: torch.Tensor | None = None
        t0 = time.perf_counter()

        while consumed < total_seq:
            rem = total_seq - consumed
            b = next((bsz for bsz in multi_buckets if bsz <= rem), 1)
            if b == 1:
                chunk = prompt_embs[consumed : consumed + 1].contiguous()
                if rem == 1:
                    res = pipe_dec_with_lm.run(
                        {"x_in": chunk},
                        outputs=["logits"],
                        scalars={"pos_offset": pos, "kv_len": pos + 1, **slot_kw},
                        op_overrides=dec_lm_ov,
                        return_op_records=False,
                    )
                    first_logits = res.outputs["logits"].clone()
                else:
                    target_pipe = dec_nolm if dec_nolm is not None else pipe_dec_with_lm
                    target_ov = overrides_cache[1] if dec_nolm is not None else dec_lm_ov
                    out_key = "out_flat" if dec_nolm is not None else "logits"
                    target_pipe.run(
                        {"x_in": chunk},
                        outputs=[out_key],
                        scalars={"pos_offset": pos, "kv_len": pos + 1, **slot_kw},
                        op_overrides=target_ov,
                        return_op_records=False,
                    )
                consumed += 1
                pos += 1
            else:
                pipe = bucket_pipes[b]
                chunk = prompt_embs[consumed : consumed + b].contiguous()
                res = pipe.run(
                    {"x_in": chunk},
                    outputs=["out_flat"],
                    scalars={"pos_offset": pos, "kv_len": pos + b, **slot_kw},
                    op_overrides=overrides_cache[b],
                    return_op_records=False,
                )
                consumed += b
                pos += b
                if consumed == total_seq:
                    last_h = res.outputs["out_flat"][-1:].clone()
                    lm_res = pipe_lm.run(
                        {"x_in": last_h},
                        outputs=["logits"],
                        op_overrides=lm_ov,
                        return_op_records=False,
                    )
                    first_logits = lm_res.outputs["logits"].clone()

        assert first_logits is not None
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return first_logits, elapsed_ms, pos

    def run_decode_step(
        self,
        pipe_dec_with_lm: HandoffPipeline,
        x_tok: torch.Tensor,
        *,
        pos: int,
        kv_slot: int = 0,
        mode: str = "adaptive",
        overrides: dict[str, dict[str, Any]] | None = None,
    ):
        """Execute one unified decode step (all layers + ``lm_head``) inside a single pipeline call."""
        ov = overrides if overrides is not None else self.make_mode_overrides(pipe_dec_with_lm, mode)
        scalars: dict[str, Any] = {"pos_offset": int(pos), "kv_len": int(pos) + 1}
        if self.num_kv_slots > 1:
            scalars["kv_slot"] = int(kv_slot)
        return pipe_dec_with_lm.run(
            {"x_in": x_tok},
            outputs=["logits"],
            scalars=scalars,
            op_overrides=ov,
            return_op_records=False,
        )
