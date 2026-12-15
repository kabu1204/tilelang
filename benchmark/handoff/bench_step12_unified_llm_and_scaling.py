"""Step 12 benchmark: unified end-to-end LLM pipeline, GEMV/Split-KV optimization, and large-scale validation."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import torch

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from bench_step8_llm_decode_and_resident_monitor import _percentile  # noqa: E402
from bench_step9_w4a16_llm_and_cpp_pipeline import _cosine_similarity, _pytorch_qwen2_reference  # noqa: E402
from gguf_loader import (  # noqa: E402
    GGUFFile,
    SimpleBPETokenizer,
    default_qwen25_gguf_path,
    download_qwen25_gguf,
)
from gpu_interference import RealMPSGpuLoad, RealOSCpuLoad, RealVulkanGpuLoad, has_mps_gpu  # noqa: E402
from qwen2_runner import (  # noqa: E402
    QWEN25_MODEL_CONFIGS,
    UnifiedHandoffQwen2Runner,
    generate_synthetic_qwen2_weights,
    load_qwen2_weights_from_gguf,
)
from tilelang.handoff import (  # noqa: E402
    AdaptiveHandoffPolicy,
    GpuFallbackMode,
    HandoffPipeline,
    HandoffRuntime,
    compile_preemptive_tile_handoff,
    make_decode_kv_attention_kernel,
    make_split_kv_decode_attention_kernels,
    make_w4a16_gemv_kernel,
    make_w8a16_gemv_kernel,
)


def _make_qwen_runtime(
    *,
    enable_batch_gpu_ema: bool = True,
    enable_gpu_recovery: bool = True,
    gpu_fallback_mode: GpuFallbackMode = "cost_aware",
    gpu_degraded_threshold: float = 2.2,
    gpu_recovery_threshold: float = 1.6,
    gpu_cooldown_ms: float = 120.0,
    max_gpu_cooldown_ms: float = 1000.0,
    gpu_ema_alpha: float = 0.5,
    min_gpu_ema_vk_ms: float = 2.0,
    min_sticky_ops: int = 24,
    sticky_cooldown_ms: float = 60.0,
    max_sticky_cooldown_ms: float = 250.0,
    auto_profile: bool = False,
    auto_profile_speedup_threshold: float = 5.0,
) -> HandoffRuntime:
    policy = AdaptiveHandoffPolicy(
        mode="slowdown",
        slowdown_threshold=1.35,
        consecutive_slow_polls=1,
        warmup_observe_ms=0.15,
        poll_interval_ms=0.15,
        min_savings_ms=0.0,
        min_cpu_ms_for_handoff=0.15,
    )
    return HandoffRuntime(
        policy=policy,
        sticky_enter_preemptions=1,
        sticky_enter_slowdown=1.35,
        sticky_exit_slowdown=1.20,
        sticky_enter_slow_ops=4,
        min_sticky_ops=min_sticky_ops,
        sticky_cooldown_ms=sticky_cooldown_ms,
        max_sticky_cooldown_ms=max_sticky_cooldown_ms,
        batch_vulkan_ops=True,
        enable_batch_gpu_ema=enable_batch_gpu_ema,
        enable_gpu_recovery=enable_gpu_recovery,
        gpu_fallback_mode=gpu_fallback_mode,
        gpu_degraded_threshold=gpu_degraded_threshold,
        gpu_recovery_threshold=gpu_recovery_threshold,
        gpu_cooldown_ms=gpu_cooldown_ms,
        max_gpu_cooldown_ms=max_gpu_cooldown_ms,
        gpu_ema_alpha=gpu_ema_alpha,
        min_gpu_ema_vk_ms=min_gpu_ema_vk_ms,
        auto_profile=auto_profile,
        auto_profile_speedup_threshold=auto_profile_speedup_threshold,
    )


def _format_chatml_prompt(prompt: str, tok: SimpleBPETokenizer, raw_prompt: bool) -> str:
    if raw_prompt or "<|im_start|>" not in tok.token_to_id:
        return prompt
    return (
        "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def _gpu_load_factory(*, start_active: bool = False):
    if has_mps_gpu():
        return RealMPSGpuLoad(num_workers=2, dim=4096, iters_per_sync=4, start_active=start_active)
    return RealVulkanGpuLoad(num_workers=2, dim=2048, iters_per_sync=3, start_active=start_active)


def _bench_pipe_mode(
    pipe: HandoffPipeline,
    inputs: dict[str, torch.Tensor],
    scalars: dict[str, Any],
    *,
    output_key: str,
    warmup: int,
    runs: int,
    mode: str,
) -> tuple[float, float]:
    ov = UnifiedHandoffQwen2Runner.make_mode_overrides(pipe, mode)
    for _ in range(warmup):
        pipe.run(inputs, outputs=[output_key], scalars=scalars, op_overrides=ov, return_op_records=False)
    lats: list[float] = []
    for _ in range(runs):
        pipe.runtime.reset()
        t0 = time.perf_counter()
        pipe.run(inputs, outputs=[output_key], scalars=scalars, op_overrides=ov, return_op_records=False)
        lats.append((time.perf_counter() - t0) * 1000.0)
    return _percentile(lats, 50), _percentile(lats, 95)


def scenario1_kernel_opt_and_2layer_parity() -> dict[str, Any]:
    """Benchmark optimized lm_head GEMV, Split-KV FlashDecoding, and 2-layer unified multi-slot accuracy."""
    print("\n=== 1A. Optimized lm_head GEMV Scaling (V=151936 across 0.5B/1.5B/3B) ===")
    print(f"  {'Shape':>24} {'Variant':>18} {'CPU(ms)':>9} {'VK(ms)':>9} {'VK_bat(ms)':>11} {'cpu_vs_vk':>10}")
    torch.manual_seed(0)

    gemv_rows: list[dict[str, Any]] = []
    lm_cases: list[tuple[str, int, int, str, int | None, int | None, int]] = [
        ("0.5B (151936x896)", 151936, 896, "w8a16_old", 32, 4, 4),
        ("0.5B (151936x896)", 151936, 896, "w8a16_opt", None, None, 4),
        ("0.5B (151936x896)", 151936, 896, "w4a16_opt", None, None, 8),
        ("1.5B (151936x1536)", 151936, 1536, "w8a16_opt", None, None, 8),
        ("1.5B (151936x1536)", 151936, 1536, "w4a16_opt", None, None, 8),
        ("3B   (151936x2048)", 151936, 2048, "w8a16_opt", None, None, 8),
    ]
    for label, N, K, variant, bn, kt, thr in lm_cases:
        A = (torch.randn((1, K), dtype=torch.float32) * 0.1).half()
        is_w4 = variant.startswith("w4a16")
        if is_w4:
            qw = torch.randint(-(1 << 31), (1 << 31) - 1, (K // 8, N), dtype=torch.int32).to(torch.uint32)
            sc = (torch.rand((K // 32, N), dtype=torch.float16) * 0.02).contiguous()
            prim = make_w4a16_gemv_kernel(N, K, block_N=bn, k_threads=kt, group_size=32, out_dtype="float32")
        else:
            qw = torch.randint(-64, 64, (K, N), dtype=torch.int8).contiguous()
            sc = (torch.rand((K // 32, N), dtype=torch.float16) * 0.01).contiguous()
            prim = make_w8a16_gemv_kernel(N, K, block_N=bn, k_threads=kt, group_size=32, out_dtype="float32")
        ex = compile_preemptive_tile_handoff(prim, enable_kloop_handoff=(variant == "w8a16_old"), num_cpu_threads=thr)
        uma = ex.prepare_uma(A, qw, sc)
        tot = ex.grid_info.total_tiles
        ex.run(*uma, use_uma=True, tile_split=tot)
        cpu_ms = statistics.median(ex.run(*uma, use_uma=True, tile_split=tot).total_ms for _ in range(5))
        ex.run(*uma, use_uma=True, start_device="vulkan")
        vk_ms = statistics.median(ex.run(*uma, use_uma=True, start_device="vulkan").total_ms for _ in range(5))
        t0 = time.perf_counter()
        for i in range(8):
            ex.run(*uma, use_uma=True, start_device="vulkan", defer_sync=(i < 7))
        vk_bat = (time.perf_counter() - t0) * 1000.0 / 8.0
        out_c = ex.run(*uma, use_uma=True, tile_split=tot).output.clone()
        out_v = ex.run(*uma, use_uma=True, start_device="vulkan").output.clone()
        err = float((out_c - out_v).abs().max().item())
        assert err < 1e-3, f"lm_head CPU vs Vulkan err={err}"
        gemv_rows.append({"shape": label, "variant": variant, "cpu_ms": cpu_ms, "vk_ms": vk_ms, "vk_bat_ms": vk_bat, "cpu_vk_diff": err})
        print(f"  {label:>24} {variant:>18} {cpu_ms:9.2f} {vk_ms:9.2f} {vk_bat:11.2f} {err:10.2e}")
        del ex, uma, qw, sc
    gc.collect()

    print("\n=== 1B. Single-WG vs Split-KV (num_splits=8) Decode Attention (kv_len = 128..4096) ===")
    print(
        f"  {'Model':>14} {'kv_len':>7} {'Single C':>9} {'Single VK':>10} {'Split8 C':>9} {'Split8 VK':>10} {'VK Speedup':>11} {'max_err':>9}"
    )
    attn_rows: list[dict[str, Any]] = []
    for mlabel, Hq, Hkv, D in [("0.5B (D=64)", 14, 2, 64), ("1.5B (D=128)", 12, 2, 128)]:
        MaxSkv = 4096
        Q = torch.randn((1, Hq, 1, D), dtype=torch.float16) * 0.1
        Kc = torch.randn((1, Hkv, MaxSkv, D), dtype=torch.float16) * 0.1
        Vc = torch.randn((1, Hkv, MaxSkv, D), dtype=torch.float16) * 0.1
        ex_ref = compile_preemptive_tile_handoff(
            make_decode_kv_attention_kernel(1, Hq, Hkv, 1, MaxSkv, D, block_M=1, block_N=64),
            enable_kloop_handoff="auto",
            num_cpu_threads=8,
        )
        s1_fn, s2_fn = make_split_kv_decode_attention_kernels(1, Hq, Hkv, MaxSkv, D, num_splits=8, block_N=64)
        ex_s1 = compile_preemptive_tile_handoff(s1_fn, enable_kloop_handoff=False, num_cpu_threads=8)
        ex_s2 = compile_preemptive_tile_handoff(s2_fn, enable_kloop_handoff=False, num_cpu_threads=2)
        u_ref = ex_ref.prepare_uma(Q, Kc, Vc, 128)
        po = torch.zeros((1, Hq, 8, D), dtype=torch.float32)
        pl = torch.zeros((1, Hq, 8), dtype=torch.float32)
        u_s1 = ex_s1.prepare_uma(Q, Kc, Vc, po, pl, 128)
        u_s2 = ex_s2.prepare_uma(ex_s1._uma_pairs[3], ex_s1._uma_pairs[4])

        for kv in (128, 1024, 2048, 4096):
            ar = [*u_ref[:-2], kv, u_ref[-1]]
            a1 = [*u_s1[:-1], kv]
            ex_ref.run(*ar, use_uma=True, tile_split=ex_ref.grid_info.total_tiles)
            cr = statistics.median(ex_ref.run(*ar, use_uma=True, tile_split=ex_ref.grid_info.total_tiles).total_ms for _ in range(5))
            ex_ref.run(*ar, use_uma=True, start_device="vulkan")
            t0 = time.perf_counter()
            for i in range(16):
                ex_ref.run(*ar, use_uma=True, start_device="vulkan", defer_sync=(i < 15))
            vr = (time.perf_counter() - t0) * 1000.0 / 16.0

            def _run_split_cpu(ex1=ex_s1, ex2=ex_s2, u2=u_s2, args1=a1):
                t_c0 = time.perf_counter()
                ex1.run(*args1, use_uma=True, tile_split=ex1.grid_info.total_tiles)
                ex2.run(*u2, use_uma=True, tile_split=ex2.grid_info.total_tiles)
                return (time.perf_counter() - t_c0) * 1000.0

            _run_split_cpu()
            cs = statistics.median(_run_split_cpu() for _ in range(5))
            ex_s1.run(*a1, use_uma=True, start_device="vulkan", defer_sync=True)
            ex_s2.run(*u_s2, use_uma=True, start_device="vulkan", defer_sync=False)
            t0 = time.perf_counter()
            for i in range(16):
                ex_s1.run(*a1, use_uma=True, start_device="vulkan", defer_sync=True)
                ex_s2.run(*u_s2, use_uma=True, start_device="vulkan", defer_sync=(i < 15))
            vs = (time.perf_counter() - t0) * 1000.0 / 16.0

            o_ref = ex_ref.run(*ar, use_uma=True, start_device="vulkan").output.clone()
            ex_s1.run(*a1, use_uma=True, start_device="vulkan", defer_sync=True)
            o_sp = ex_s2.run(*u_s2, use_uma=True, start_device="vulkan").output.clone()
            err = float((o_ref.float() - o_sp.float()).abs().max().item())
            assert err < 1e-2, f"Split-KV parity error {err} on {mlabel} kv={kv}"
            sp = vr / max(vs, 1e-6)
            attn_rows.append(
                {
                    "model": mlabel,
                    "kv_len": kv,
                    "single_cpu_ms": cr,
                    "single_vk_bat_ms": vr,
                    "split_cpu_ms": cs,
                    "split_vk_bat_ms": vs,
                    "vk_speedup": sp,
                    "max_err": err,
                }
            )
            print(f"  {mlabel:>14} {kv:7d} {cr:9.3f} {vr:10.3f} {cs:9.3f} {vs:10.3f} {sp:10.2f}x {err:9.2e}")
        del ex_ref, ex_s1, ex_s2, u_ref, u_s1, u_s2, Kc, Vc, Q
    gc.collect()

    print("\n=== 1C. 2-Layer Unified (Split-KV + In-Pipeline lm_head + Multi-Slot KV) Reference Parity ===")
    runner = UnifiedHandoffQwen2Runner(
        num_layers=2,
        hidden_size=256,
        intermediate_size=512,
        num_heads=4,
        num_kv_heads=2,
        head_dim=64,
        vocab_size=256,
        max_seq_len=128,
        lm_head_quant="w8a16",
        use_split_kv=True,
        split_kv_splits=4,
        num_kv_slots=2,
    )
    weights, ref_layers = generate_synthetic_qwen2_weights(
        2,
        hidden_size=256,
        intermediate_size=512,
        num_heads=4,
        num_kv_heads=2,
        head_dim=64,
        vocab_size=256,
        lm_head_quant="w8a16",
        include_lm_head=True,
        include_fp_ref=True,
    )
    pool = runner.alloc_shared_pool(weights)
    rt = _make_qwen_runtime()
    pipe_p4 = runner.build_pipeline(rt, seq_len=4, is_decode=False, include_lm_head=False, use_native_runner=True)
    pipe_dec = runner.build_pipeline(rt, seq_len=1, is_decode=True, include_lm_head=True, use_native_runner=True)
    pipe_lm = runner.build_lm_head_pipeline(rt, use_native_runner=True)
    for b, p in [(4, pipe_p4), (1, pipe_dec), (1, pipe_lm)]:
        p.prepare_uma(shared_slots=pool, ignore_unused_shared=True)
        p.calibrate(warmup=1, runs=1, scalars={"pos_offset": 0, "kv_len": b, "kv_slot": 0}, unique_executors=True)

    x_pre0 = torch.randn((5, 256), dtype=torch.float16) * 0.25
    x_pre1 = torch.randn((4, 256), dtype=torch.float16) * 0.25
    x_dec0 = torch.randn((1, 256), dtype=torch.float16) * 0.25
    x_dec1 = torch.randn((1, 256), dtype=torch.float16) * 0.25
    k_ref0 = [torch.zeros((1, 2, 128, 64), dtype=torch.float16) for _ in range(2)]
    v_ref0 = [torch.zeros((1, 2, 128, 64), dtype=torch.float16) for _ in range(2)]
    k_ref1 = [torch.zeros((1, 2, 128, 64), dtype=torch.float16) for _ in range(2)]
    v_ref1 = [torch.zeros((1, 2, 128, 64), dtype=torch.float16) for _ in range(2)]
    lm_w = ref_layers[-1]["lm_head_w"].float()
    ref_p0 = _pytorch_qwen2_reference(
        x_pre0, ref_layers, runner.cos_t, runner.sin_t, k_ref0, v_ref0, num_layers=2, num_heads=4, num_kv_heads=2, head_dim=64
    )
    ref_l_p0 = ref_p0[-1:].float() @ lm_w
    ref_p1 = _pytorch_qwen2_reference(
        x_pre1, ref_layers, runner.cos_t, runner.sin_t, k_ref1, v_ref1, num_layers=2, num_heads=4, num_kv_heads=2, head_dim=64
    )
    ref_l_p1 = ref_p1[-1:].float() @ lm_w
    ref_d0 = _pytorch_qwen2_reference(
        x_dec0,
        ref_layers,
        runner.cos_t,
        runner.sin_t,
        k_ref0,
        v_ref0,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        head_dim=64,
        pos_offset=5,
    )
    ref_l_d0 = ref_d0.float() @ lm_w
    ref_d1 = _pytorch_qwen2_reference(
        x_dec1,
        ref_layers,
        runner.cos_t,
        runner.sin_t,
        k_ref1,
        v_ref1,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        head_dim=64,
        pos_offset=4,
    )
    ref_l_d1 = ref_d1.float() @ lm_w

    parity_rows: list[dict[str, Any]] = []
    for mode in ("cpu", "vulkan"):
        rt.reset()
        runner.zero_kv_caches(pool, 2)
        lp0, _, pos0 = runner.prefill_and_first_logits({4: pipe_p4}, pipe_dec, pipe_lm, x_pre0, kv_slot=0, mode=mode)
        lp1, _, pos1 = runner.prefill_and_first_logits({4: pipe_p4}, pipe_dec, pipe_lm, x_pre1, kv_slot=1, mode=mode)
        ld0 = runner.run_decode_step(pipe_dec, x_dec0, pos=pos0, kv_slot=0, mode=mode).outputs["logits"].clone()
        ld1 = runner.run_decode_step(pipe_dec, x_dec1, pos=pos1, kv_slot=1, mode=mode).outputs["logits"].clone()
        max_e = max(
            float((lp0.float() - ref_l_p0).abs().max().item()),
            float((lp1.float() - ref_l_p1).abs().max().item()),
            float((ld0.float() - ref_l_d0).abs().max().item()),
            float((ld1.float() - ref_l_d1).abs().max().item()),
        )
        min_c = min(
            _cosine_similarity(lp0, ref_l_p0),
            _cosine_similarity(lp1, ref_l_p1),
            _cosine_similarity(ld0, ref_l_d0),
            _cosine_similarity(ld1, ref_l_d1),
        )
        assert max_e < 5e-2 and min_c > 0.999, f"Unified 2L parity failed ({mode}): err={max_e}, cos={min_c}"
        parity_rows.append({"mode": mode, "max_err": max_e, "min_cos": min_c})
        print(f"  {mode:>10} | Interleaved 2-req Prefill+Decode+lm_head max_err={max_e:.3e}, min_cos={min_c:.6f}")

    for p in (pipe_p4, pipe_dec, pipe_lm):
        p.close()
    del pool, weights
    gc.collect()
    return {"lm_head_gemv": gemv_rows, "split_kv_attn": attn_rows, "unified_2layer_parity": parity_rows}


def scenario2_real_gguf_unified_e2e(
    gguf_path: str | Path,
    prompt: str,
    max_new_tokens: int,
    *,
    raw_prompt: bool = False,
) -> dict[str, Any]:
    """Run unified end-to-end real GGUF generation (all layers + lm_head in ONE C++ pipeline)."""
    gguf_file = Path(gguf_path)
    t_load0 = time.perf_counter()
    with GGUFFile(gguf_file) as gguf:
        weights_w8, _, cfg = load_qwen2_weights_from_gguf(gguf, lm_head_quant="w8a16", group_size=32)
        tok = SimpleBPETokenizer.from_gguf(gguf)
        lm_name = "output.weight" if "output.weight" in gguf.tensors else "token_embd.weight"
        lm_qw_w4, lm_sc_w4 = gguf.load_linear_w4a16(lm_name, group_size=32)

        num_layers = int(cfg["num_hidden_layers"])
        H = int(cfg["hidden_size"])
        I = int(cfg["intermediate_size"])
        Hq = int(cfg["num_attention_heads"])
        Hkv = int(cfg["num_key_value_heads"])
        D = int(cfg["head_dim"])
        MaxSkv = min(1024, int(cfg["max_position_embeddings"]))
        vocab_size = int(cfg["vocab_size"])

        formatted_prompt = _format_chatml_prompt(prompt, tok, raw_prompt)
        prompt_ids = tok.encode(formatted_prompt, add_bos=False)
        prompt_embs = gguf.lookup_embedding_f16(prompt_ids, "token_embd.weight")
        load_ms = (time.perf_counter() - t_load0) * 1000.0

        def _build_and_bench_quant(lm_quant: str, extra_weights: dict[str, torch.Tensor]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
            runner = UnifiedHandoffQwen2Runner(
                num_layers=num_layers,
                hidden_size=H,
                intermediate_size=I,
                num_heads=Hq,
                num_kv_heads=Hkv,
                head_dim=D,
                vocab_size=vocab_size,
                group_size=32,
                max_seq_len=MaxSkv,
                rope_theta=float(cfg["rope_theta"]),
                rms_norm_eps=float(cfg["rms_norm_eps"]),
                lm_head_quant=lm_quant,  # type: ignore[arg-type]
                use_split_kv=True,
                split_kv_splits=8,
                num_kv_slots=1,
            )
            pool = runner.alloc_shared_pool(extra_weights)
            rt_init = _make_qwen_runtime()
            pipe_p32 = runner.build_pipeline(rt_init, seq_len=32, is_decode=False, include_lm_head=False, use_native_runner=True)
            pipe_dec_nolm = runner.build_pipeline(rt_init, seq_len=1, is_decode=True, include_lm_head=False, use_native_runner=True)
            pipe_dec_lm = runner.build_pipeline(rt_init, seq_len=1, is_decode=True, include_lm_head=True, use_native_runner=True)
            pipe_lm = runner.build_lm_head_pipeline(rt_init, use_native_runner=True)

            bucket_pipes = {32: pipe_p32, 1: pipe_dec_nolm}
            for b, pipe in bucket_pipes.items():
                pipe.prepare_uma(shared_slots=pool, ignore_unused_shared=True)
                pipe.calibrate(warmup=1, runs=2, scalars={"pos_offset": 0, "kv_len": b}, unique_executors=True)
            pipe_dec_lm.prepare_uma(shared_slots=pool, ignore_unused_shared=True)
            pipe_dec_lm.calibrate(warmup=1, runs=2, scalars={"pos_offset": 0, "kv_len": 16}, unique_executors=True)
            pipe_lm.prepare_uma(shared_slots=pool, ignore_unused_shared=True)
            pipe_lm.calibrate(warmup=1, runs=2, unique_executors=True)

            stop_ids = tok.stop_token_ids
            dec_ov_cpu = runner.make_mode_overrides(pipe_dec_lm, "cpu")
            dec_ov_vk = runner.make_mode_overrides(pipe_dec_lm, "vulkan")

            def _run_seq(
                label: str,
                mode: str,
                *,
                cpu_load_on: bool = False,
                dynamic_phase: bool = False,
                enable_batch_gpu_ema: bool = True,
            ) -> dict[str, Any]:
                is_base = mode in ("cpu", "vulkan")
                rt = _make_qwen_runtime(
                    enable_batch_gpu_ema=(not is_base) and enable_batch_gpu_ema,
                    enable_gpu_recovery=not is_base,
                    gpu_fallback_mode="cost_aware",
                )
                if is_base:
                    rt.sticky_enter_preemptions = 10**9
                for pipe in (pipe_p32, pipe_dec_nolm, pipe_dec_lm, pipe_lm):
                    pipe.runtime = rt
                runner.zero_kv_caches(pool, num_layers)
                dec_ov = dec_ov_cpu if mode == "cpu" else (dec_ov_vk if mode == "vulkan" else None)

                gen_ids: list[int] = []
                pipe_ms_list: list[float] = []
                e2e_ms_list: list[float] = []
                phase_a_ms: list[float] = []
                phase_b_ms: list[float] = []

                cpu_ctx = RealOSCpuLoad(burst_on_ms=25.0, burst_off_ms=5.0, start_active=False) if (cpu_load_on or dynamic_phase) else None
                gpu_ctx = _gpu_load_factory(start_active=False) if dynamic_phase else None
                if cpu_ctx is not None:
                    cpu_ctx.__enter__()
                if gpu_ctx is not None:
                    gpu_ctx.__enter__()
                try:
                    if cpu_ctx is not None:
                        cpu_ctx.set_active(True, settle_s=0.06)

                    first_logits, ttft_ms, pos = runner.prefill_and_first_logits(
                        bucket_pipes,
                        pipe_dec_lm,
                        pipe_lm,
                        prompt_embs,
                        start_pos=0,
                        mode=mode,
                    )
                    cur_logits = first_logits

                    for step in range(max_new_tokens):
                        if dynamic_phase and step == 16:
                            assert cpu_ctx is not None and gpu_ctx is not None
                            cpu_ctx.set_active(False, settle_s=0.0)
                            gpu_ctx.set_active(True, settle_s=0.08)

                        t_step0 = time.perf_counter()
                        next_id = int(torch.argmax(cur_logits).item())
                        if next_id in stop_ids:
                            dt = (time.perf_counter() - t_step0) * 1000.0
                            e2e_ms_list.append(dt)
                            break
                        gen_ids.append(next_id)
                        if step + 1 >= max_new_tokens:
                            dt = (time.perf_counter() - t_step0) * 1000.0
                            e2e_ms_list.append(dt)
                            break

                        x_tok = gguf.lookup_embedding_f16([next_id], "token_embd.weight")
                        res_d = runner.run_decode_step(pipe_dec_lm, x_tok, pos=pos, mode=mode, overrides=dec_ov)
                        cur_logits = res_d.outputs["logits"]
                        pos += 1
                        dt = (time.perf_counter() - t_step0) * 1000.0
                        pipe_ms_list.append(res_d.total_ms)
                        e2e_ms_list.append(dt)
                        if dynamic_phase:
                            if step < 16:
                                phase_a_ms.append(dt)
                            else:
                                phase_b_ms.append(dt)
                finally:
                    if gpu_ctx is not None:
                        gpu_ctx.__exit__(None, None, None)
                    if cpu_ctx is not None:
                        cpu_ctx.__exit__(None, None, None)

                snap = rt.snapshot()
                e2e_p50 = _percentile(e2e_ms_list, 50)
                pipe_p50 = _percentile(pipe_ms_list, 50) if pipe_ms_list else e2e_p50
                return {
                    "mode": label,
                    "lm_head_quant": lm_quant,
                    "ids": gen_ids,
                    "text": tok.decode(gen_ids, skip_special_tokens=True),
                    "ttft_ms": ttft_ms,
                    "pipe_p50_ms": pipe_p50,
                    "e2e_p50_ms": e2e_p50,
                    "e2e_p95_ms": _percentile(e2e_ms_list, 95),
                    "e2e_tok_s": 1000.0 / max(e2e_p50, 1e-3),
                    "pipe_tok_s": 1000.0 / max(pipe_p50, 1e-3),
                    "phase_a_p50_ms": _percentile(phase_a_ms, 50) if phase_a_ms else 0.0,
                    "phase_b_p50_ms": _percentile(phase_b_ms, 50) if phase_b_ms else 0.0,
                    "gpu_degradations": snap.total_gpu_degradations,
                    "gpu_probes": snap.total_gpu_probes,
                    "gpu_recoveries": snap.total_gpu_recoveries,
                }

            # Part 2A: Static idle & OS CPU throughput for this lm_head quantization
            static_rows = [
                _run_seq(f"Pure CPU Idle ({lm_quant})", "cpu", cpu_load_on=False),
                _run_seq(f"Pure Vulkan Idle ({lm_quant})", "vulkan", cpu_load_on=False),
                _run_seq(f"Pure CPU OS Load ({lm_quant})", "cpu", cpu_load_on=True),
            ]

            dyn_rows: list[dict[str, Any]] = []
            if lm_quant == "w8a16":
                dyn_rows = [
                    _run_seq("Pure CPU", "cpu", dynamic_phase=True),
                    _run_seq("Pure Vulkan", "vulkan", dynamic_phase=True),
                    _run_seq("Adaptive (No Batch GPU EMA)", "adaptive", dynamic_phase=True, enable_batch_gpu_ema=False),
                    _run_seq("Adaptive Full (cost_aware)", "adaptive", dynamic_phase=True, enable_batch_gpu_ema=True),
                ]

            num_ops_unified = len(pipe_dec_lm._ops)
            for pipe in (pipe_p32, pipe_dec_nolm, pipe_dec_lm, pipe_lm):
                pipe.close()
            return static_rows, {"dynamic": dyn_rows, "num_ops_unified": num_ops_unified}

        print(
            f"\n=== 2. Real GGUF Unified End-to-End Inference ({gguf_file.name}, H={H}, L={num_layers}, V={vocab_size}, load={load_ms:.0f}ms) ==="
        )
        print(f"Prompt ({len(prompt_ids)} tok): {prompt!r}")

        static_w8, dyn_info = _build_and_bench_quant("w8a16", weights_w8)
        weights_w4 = dict(weights_w8)
        weights_w4["lm_qw"] = lm_qw_w4
        weights_w4["lm_sc"] = lm_sc_w4
        static_w4, _ = _build_and_bench_quant("w4a16", weights_w4)
        del weights_w8, weights_w4, lm_qw_w4, lm_sc_w4
        gc.collect()

        print(
            f"\n  --- 2A. Unified Pipeline ({dyn_info['num_ops_unified']} ops/token) Idle & OS-Load Throughput (W8A16 vs W4A16 lm_head) ---"
        )
        print(f"  {'Mode':>30} {'TTFT(ms)':>9} {'Pipe P50':>9} {'E2E P50':>9} {'E2E P95':>9} {'Pipe tok/s':>11} {'E2E tok/s':>10}")
        for r in static_w8 + static_w4:
            print(
                f"  {r['mode']:>30} {r['ttft_ms']:9.2f} {r['pipe_p50_ms']:9.2f} {r['e2e_p50_ms']:9.2f} "
                f"{r['e2e_p95_ms']:9.2f} {r['pipe_tok_s']:11.2f} {r['e2e_tok_s']:10.2f}"
            )

        dyn_rows = dyn_info["dynamic"]
        ref_ids = dyn_rows[0]["ids"]
        print("\n  --- 2B. Unified GGUF Dynamic Interference (Phase A: OS CPU -> Phase B: Real GPU, Lossless W8A16) ---")
        print(
            f"  {'Mode':>30} {'TTFT':>8} {'PhA(OS)':>8} {'PhB(GPU)':>9} {'E2E P50':>8} {'E2E P95':>8} {'tok/s':>7} {'Deg':>4} {'Prb':>4} {'Rec':>4} {'Match':>6}"
        )
        for m in dyn_rows:
            exact = m["ids"] == ref_ids
            m["exact_match_vs_cpu"] = exact
            print(
                f"  {m['mode']:>30} {m['ttft_ms']:>8.1f} {m['phase_a_p50_ms']:>8.2f} {m['phase_b_p50_ms']:>9.2f}"
                f" {m['e2e_p50_ms']:>8.2f} {m['e2e_p95_ms']:>8.2f} {m['e2e_tok_s']:>7.2f}"
                f" {m['gpu_degradations']:>4} {m['gpu_probes']:>4} {m['gpu_recoveries']:>4} {str(exact):>6}"
            )
            assert exact, f"Token mismatch between {m['mode']} and Pure CPU baseline!"
        no_ema_row = next(r for r in dyn_rows if r["mode"] == "Adaptive (No Batch GPU EMA)")
        assert no_ema_row["gpu_degradations"] == 0, f"Unexpected GPU degradation without batch EMA: {no_ema_row}"
        print(f"  Generated ({len(ref_ids)} tok): {dyn_rows[-1]['text']!r}")

    return {
        "gguf_file": gguf_file.name,
        "num_prompt_tokens": len(prompt_ids),
        "num_ops_unified": dyn_info["num_ops_unified"],
        "static_w8a16": static_w8,
        "static_w4a16": static_w4,
        "dynamic_w8a16": dyn_rows,
    }


def scenario3_long_context_scaling() -> dict[str, Any]:
    """Measure 24L Qwen2.5-0.5B unified Decode & Prefill scaling across kv_len = 128..4096."""
    print("\n=== 3. Long-Context Scaling (24L Qwen2.5-0.5B, MaxSkv=4096, kv_len=128..4096) ===")
    torch.manual_seed(0)
    cfg = QWEN25_MODEL_CONFIGS["0.5b"]
    weights, _ = generate_synthetic_qwen2_weights(
        cfg["num_layers"],
        hidden_size=cfg["hidden_size"],
        intermediate_size=cfg["intermediate_size"],
        num_heads=cfg["num_heads"],
        num_kv_heads=cfg["num_kv_heads"],
        head_dim=cfg["head_dim"],
        vocab_size=cfg["vocab_size"],
        lm_head_quant="w8a16",
        include_lm_head=True,
        include_fp_ref=False,
    )
    runner_split = UnifiedHandoffQwen2Runner(**cfg, max_seq_len=4096, lm_head_quant="w8a16", use_split_kv=True, split_kv_splits=8)
    runner_single = UnifiedHandoffQwen2Runner(**cfg, max_seq_len=4096, lm_head_quant="w8a16", use_split_kv=False)
    pool = runner_split.alloc_shared_pool(weights)

    rt = _make_qwen_runtime()
    pipe_dec_single = runner_single.build_pipeline(rt, seq_len=1, is_decode=True, include_lm_head=True, use_native_runner=True)
    pipe_dec_split = runner_split.build_pipeline(rt, seq_len=1, is_decode=True, include_lm_head=True, use_native_runner=True)
    pipe_pre = runner_split.build_pipeline(rt, seq_len=64, is_decode=False, include_lm_head=False, use_native_runner=True)
    for p, kv0 in [(pipe_dec_single, 128), (pipe_dec_split, 128), (pipe_pre, 128)]:
        p.prepare_uma(shared_slots=pool, ignore_unused_shared=True)
        p.calibrate(warmup=1, runs=2, scalars={"pos_offset": 0, "kv_len": kv0}, unique_executors=True)

    x_dec = (torch.randn((1, cfg["hidden_size"]), dtype=torch.float32) * 0.1).half()
    x_pre = (torch.randn((64, cfg["hidden_size"]), dtype=torch.float32) * 0.1).half()

    # Validate dynamic calibrate_batch_scales(scalars={'kv_len': 4096}) accuracy on Split-KV unified decode.
    vk_s_4k, cpu_s_4k = pipe_dec_split.calibrate_batch_scales(warmup=1, runs=2, scalars={"pos_offset": 4095, "kv_len": 4096})
    dec_models = {op.name: op.executor.get_cost_model("uma", op.executor._resolve_active_threads(None)) for op in pipe_dec_split._ops}
    pred_vk_4k = (
        max((m.vk_fixed_ms for m in dec_models.values() if m is not None), default=0.0)
        + sum(m.vk_full_ms for m in dec_models.values() if m is not None) * vk_s_4k
    )
    pred_cpu_4k = sum(m.cpu_base_ms for m in dec_models.values() if m is not None) * cpu_s_4k

    regimes: list[tuple[str, Any]] = [("Idle", None)]
    if has_mps_gpu():
        regimes.append(("MPS 1x4096", RealMPSGpuLoad(num_workers=1, dim=4096, iters_per_sync=4, start_active=False)))
        regimes.append(("MPS 2x4096", RealMPSGpuLoad(num_workers=2, dim=4096, iters_per_sync=4, start_active=False)))
    else:
        regimes.append(("Vulkan 2x2048", RealVulkanGpuLoad(num_workers=2, dim=2048, iters_per_sync=3, start_active=False)))

    print(
        f"  {'kv_len':>6} {'Regime':>14} {'Sng DecC':>9} {'Sng DecV':>9} {'Spl DecC':>9} {'Spl DecV':>9} "
        f"{'Pre C':>8} {'Pre V':>8} {'Dec Win':>8}"
    )
    rows: list[dict[str, Any]] = []
    # Keep background loaders alive across kv_lens to minimize subprocess startup overhead.
    active_loaders = [(rname, ctx.__enter__() if ctx is not None else None) for rname, ctx in regimes]
    try:
        for kv_len in (128, 1024, 2048, 4096):
            dec_sc = {"pos_offset": kv_len - 1, "kv_len": kv_len}
            pre_sc = {"pos_offset": kv_len - 64, "kv_len": kv_len}
            for rname, loader in active_loaders:
                if loader is not None:
                    loader.set_active(True, settle_s=0.06)
                sng_c, _ = _bench_pipe_mode(pipe_dec_single, {"x_in": x_dec}, dec_sc, output_key="logits", warmup=1, runs=4, mode="cpu")
                sng_v, _ = _bench_pipe_mode(pipe_dec_single, {"x_in": x_dec}, dec_sc, output_key="logits", warmup=1, runs=4, mode="vulkan")
                spl_c, _ = _bench_pipe_mode(pipe_dec_split, {"x_in": x_dec}, dec_sc, output_key="logits", warmup=1, runs=5, mode="cpu")
                spl_v, _ = _bench_pipe_mode(pipe_dec_split, {"x_in": x_dec}, dec_sc, output_key="logits", warmup=1, runs=5, mode="vulkan")
                pre_c, _ = _bench_pipe_mode(pipe_pre, {"x_in": x_pre}, pre_sc, output_key="out_flat", warmup=1, runs=2, mode="cpu")
                pre_v, _ = _bench_pipe_mode(pipe_pre, {"x_in": x_pre}, pre_sc, output_key="out_flat", warmup=1, runs=2, mode="vulkan")
                if loader is not None:
                    loader.set_active(False, settle_s=0.02)
                dec_win = "CPU" if spl_c < spl_v else "Vulkan"
                rows.append(
                    {
                        "kv_len": kv_len,
                        "regime": rname,
                        "single_dec_cpu_ms": sng_c,
                        "single_dec_vk_ms": sng_v,
                        "split_dec_cpu_ms": spl_c,
                        "split_dec_vk_ms": spl_v,
                        "pre_cpu_ms": pre_c,
                        "pre_vk_ms": pre_v,
                        "dec_winner": dec_win,
                    }
                )
                print(
                    f"  {kv_len:6d} {rname:>14} {sng_c:9.2f} {sng_v:9.2f} {spl_c:9.2f} {spl_v:9.2f} {pre_c:8.2f} {pre_v:8.2f} {dec_win:>8}"
                )
    finally:
        for _, loader in active_loaders:
            if loader is not None:
                loader.__exit__(None, None, None)

    idle_4k = next(r for r in rows if r["kv_len"] == 4096 and r["regime"] == "Idle")
    vk_err_4k = (pred_vk_4k - idle_4k["split_dec_vk_ms"]) / max(0.01, idle_4k["split_dec_vk_ms"]) * 100.0
    cpu_err_4k = (pred_cpu_4k - idle_4k["split_dec_cpu_ms"]) / max(0.01, idle_4k["split_dec_cpu_ms"]) * 100.0
    print(
        f"  Batch-scale @ kv_len=4096: vk_scale={vk_s_4k:.3f} (pred={pred_vk_4k:.2f} vs act={idle_4k['split_dec_vk_ms']:.2f}, {vk_err_4k:+.1f}%), "
        f"cpu_scale={cpu_s_4k:.3f} (pred={pred_cpu_4k:.2f} vs act={idle_4k['split_dec_cpu_ms']:.2f}, {cpu_err_4k:+.1f}%)"
    )

    for p in (pipe_dec_single, pipe_dec_split, pipe_pre):
        p.close()
    del pool, weights
    gc.collect()
    return {
        "rows": rows,
        "calibration_4096": {
            "vk_batch_scale": vk_s_4k,
            "cpu_batch_scale": cpu_s_4k,
            "pred_vk_ms": pred_vk_4k,
            "act_vk_ms": idle_4k["split_dec_vk_ms"],
            "vk_err_pct": vk_err_4k,
            "pred_cpu_ms": pred_cpu_4k,
            "act_cpu_ms": idle_4k["split_dec_cpu_ms"],
            "cpu_err_pct": cpu_err_4k,
        },
    }


def scenario4_model_scale_sweep(*, skip_3b: bool = False) -> dict[str, Any]:
    """Sweep Qwen2.5-0.5B / 1.5B / 3B across contention regimes to map compute-vs-bandwidth crossover."""
    print("\n=== 4. Model Scale Sweep (Qwen2.5-0.5B vs 1.5B vs 3B, Unified Decode vs Prefill Crossover) ===")
    sizes = ["0.5b", "1.5b"] if skip_3b else ["0.5b", "1.5b", "3b"]

    cpu_loader = RealOSCpuLoad(burst_on_ms=25.0, burst_off_ms=5.0, start_active=False)
    gpu_1x = RealMPSGpuLoad(num_workers=1, dim=4096, iters_per_sync=4, start_active=False) if has_mps_gpu() else None
    gpu_2x = _gpu_load_factory(start_active=False)

    all_rows: list[dict[str, Any]] = []
    cal_rows: list[dict[str, Any]] = []

    with cpu_loader, gpu_2x:
        if gpu_1x is not None:
            gpu_1x.__enter__()
        try:
            for msize in sizes:
                torch.manual_seed(0)
                cfg = QWEN25_MODEL_CONFIGS[msize]
                weights, _ = generate_synthetic_qwen2_weights(
                    cfg["num_layers"],
                    hidden_size=cfg["hidden_size"],
                    intermediate_size=cfg["intermediate_size"],
                    num_heads=cfg["num_heads"],
                    num_kv_heads=cfg["num_kv_heads"],
                    head_dim=cfg["head_dim"],
                    vocab_size=cfg["vocab_size"],
                    lm_head_quant="w8a16",
                    include_lm_head=True,
                    include_fp_ref=False,
                )
                runner = UnifiedHandoffQwen2Runner(
                    **cfg,
                    max_seq_len=512,
                    lm_head_quant="w8a16",
                    use_split_kv=True,
                    split_kv_splits=8,
                )
                pool = runner.alloc_shared_pool(weights)
                rt = _make_qwen_runtime()
                pipe_dec = runner.build_pipeline(rt, seq_len=1, is_decode=True, include_lm_head=True, use_native_runner=True)
                pipe_pre = runner.build_pipeline(rt, seq_len=64, is_decode=False, include_lm_head=False, use_native_runner=True)
                pipe_dec.prepare_uma(shared_slots=pool, ignore_unused_shared=True)
                pipe_pre.prepare_uma(shared_slots=pool, ignore_unused_shared=True)
                pipe_dec.calibrate(warmup=1, runs=2, scalars={"pos_offset": 8, "kv_len": 16}, unique_executors=True)
                pipe_pre.calibrate(warmup=1, runs=2, scalars={"pos_offset": 0, "kv_len": 64}, unique_executors=True)

                x_dec = (torch.randn((1, cfg["hidden_size"]), dtype=torch.float32) * 0.1).half()
                x_pre = (torch.randn((64, cfg["hidden_size"]), dtype=torch.float32) * 0.1).half()

                cal_rows.append(
                    {
                        "model": msize,
                        "dec_vk_scale": pipe_dec._vk_batch_scale,
                        "dec_cpu_scale": pipe_dec._cpu_batch_scale,
                        "pre_vk_scale": pipe_pre._vk_batch_scale,
                        "pre_cpu_scale": pipe_pre._cpu_batch_scale,
                    }
                )

                regimes: list[tuple[str, bool, Any]] = [
                    ("Idle", False, None),
                    ("OS CPU Load", True, None),
                ]
                if gpu_1x is not None:
                    regimes.append(("MPS 1x4096", False, gpu_1x))
                regimes.append(("GPU 2x", False, gpu_2x))
                regimes.append(("Dual (OS+GPU2x)", True, gpu_2x))

                print(f"\n  --- Qwen2.5-{msize.upper()} ({cfg['num_layers']}L, H={cfg['hidden_size']}, I={cfg['intermediate_size']}) ---")
                print(
                    f"  {'Regime':>18} {'Dec CPU':>9} {'Dec VK':>9} {'Dec C/V':>8} {'Dec Win':>8} "
                    f"{'Pre CPU':>9} {'Pre VK':>9} {'Pre C/V':>8} {'Pre Win':>8}"
                )
                for rname, c_on, g_ctx in regimes:
                    cpu_loader.set_active(c_on, settle_s=0.0)
                    if gpu_1x is not None and g_ctx is not gpu_1x:
                        gpu_1x.set_active(False, settle_s=0.0)
                    if g_ctx is not gpu_2x:
                        gpu_2x.set_active(False, settle_s=0.0)
                    if g_ctx is not None:
                        g_ctx.set_active(True, settle_s=0.0)
                    if c_on or g_ctx is not None:
                        time.sleep(0.08)

                    dec_c, _ = _bench_pipe_mode(
                        pipe_dec, {"x_in": x_dec}, {"pos_offset": 8, "kv_len": 16}, output_key="logits", warmup=1, runs=5, mode="cpu"
                    )
                    dec_v, _ = _bench_pipe_mode(
                        pipe_dec, {"x_in": x_dec}, {"pos_offset": 8, "kv_len": 16}, output_key="logits", warmup=1, runs=5, mode="vulkan"
                    )
                    pre_c, _ = _bench_pipe_mode(
                        pipe_pre, {"x_in": x_pre}, {"pos_offset": 0, "kv_len": 64}, output_key="out_flat", warmup=1, runs=2, mode="cpu"
                    )
                    pre_v, _ = _bench_pipe_mode(
                        pipe_pre, {"x_in": x_pre}, {"pos_offset": 0, "kv_len": 64}, output_key="out_flat", warmup=1, runs=2, mode="vulkan"
                    )
                    dec_win = "CPU" if dec_c < dec_v else "Vulkan"
                    pre_win = "CPU" if pre_c < pre_v else "Vulkan"
                    all_rows.append(
                        {
                            "model": msize,
                            "regime": rname,
                            "dec_cpu_ms": dec_c,
                            "dec_vk_ms": dec_v,
                            "dec_ratio_cv": dec_c / max(dec_v, 1e-4),
                            "dec_winner": dec_win,
                            "pre_cpu_ms": pre_c,
                            "pre_vk_ms": pre_v,
                            "pre_ratio_cv": pre_c / max(pre_v, 1e-4),
                            "pre_winner": pre_win,
                        }
                    )
                    print(
                        f"  {rname:>18} {dec_c:9.2f} {dec_v:9.2f} {dec_c / max(dec_v, 1e-4):7.2f}x {dec_win:>8} "
                        f"{pre_c:9.2f} {pre_v:9.2f} {pre_c / max(pre_v, 1e-4):7.2f}x {pre_win:>8}"
                    )

                cpu_loader.set_active(False, settle_s=0.0)
                gpu_2x.set_active(False, settle_s=0.0)
                if gpu_1x is not None:
                    gpu_1x.set_active(False, settle_s=0.0)

                pipe_dec.close()
                pipe_pre.close()
                del pool, weights, runner
                gc.collect()
        finally:
            if gpu_1x is not None:
                gpu_1x.__exit__(None, None, None)

    return {"calibration_scales": cal_rows, "matrix": all_rows}


def scenario5_multireq_mixed_arrival() -> dict[str, Any]:
    """Evaluate multi-request interleaved Prefill+Decode mixed arrival under live contention."""
    print("\n=== 5A. Multi-Request Interleaved Prefill + Decode Mixed Arrival (24L 0.5B, 3 Requests, 5 Phases) ===")
    torch.manual_seed(0)
    cfg05 = QWEN25_MODEL_CONFIGS["0.5b"]
    weights05, _ = generate_synthetic_qwen2_weights(
        cfg05["num_layers"],
        hidden_size=cfg05["hidden_size"],
        intermediate_size=cfg05["intermediate_size"],
        num_heads=cfg05["num_heads"],
        num_kv_heads=cfg05["num_kv_heads"],
        head_dim=cfg05["head_dim"],
        vocab_size=cfg05["vocab_size"],
        lm_head_quant="w8a16",
        include_lm_head=True,
        include_fp_ref=False,
    )
    runner05 = UnifiedHandoffQwen2Runner(
        **cfg05, max_seq_len=512, lm_head_quant="w8a16", use_split_kv=True, split_kv_splits=8, num_kv_slots=4
    )
    pool05 = runner05.alloc_shared_pool(weights05)

    rt_init = _make_qwen_runtime()
    pipe_pre = runner05.build_pipeline(rt_init, seq_len=64, is_decode=False, include_lm_head=False, use_native_runner=True)
    pipe_dec = runner05.build_pipeline(rt_init, seq_len=1, is_decode=True, include_lm_head=True, use_native_runner=True)
    pipe_pre.prepare_uma(shared_slots=pool05, ignore_unused_shared=True)
    pipe_dec.prepare_uma(shared_slots=pool05, ignore_unused_shared=True)
    pipe_pre.calibrate(warmup=1, runs=2, scalars={"pos_offset": 0, "kv_len": 64, "kv_slot": 0}, unique_executors=True)
    pipe_dec.calibrate(warmup=1, runs=2, scalars={"pos_offset": 8, "kv_len": 16, "kv_slot": 0}, unique_executors=True)

    H05 = cfg05["hidden_size"]
    pre_chunks = {
        (0, 0): (torch.randn((64, H05), dtype=torch.float32) * 0.1).half(),
        (0, 64): (torch.randn((64, H05), dtype=torch.float32) * 0.1).half(),
        (1, 0): (torch.randn((64, H05), dtype=torch.float32) * 0.1).half(),
        (1, 64): (torch.randn((64, H05), dtype=torch.float32) * 0.1).half(),
        (2, 0): (torch.randn((64, H05), dtype=torch.float32) * 0.1).half(),
    }
    dec_inputs = [
        [(torch.randn((1, H05), dtype=torch.float32) * 0.1).half() for _ in range(32)],
        [(torch.randn((1, H05), dtype=torch.float32) * 0.1).half() for _ in range(24)],
        [(torch.randn((1, H05), dtype=torch.float32) * 0.1).half() for _ in range(24)],
    ]

    # Deterministic interleaved mixed-arrival schedule (85 total invocations = 5 prefill chunks + 80 decode tokens).
    schedule: list[tuple[str, int, int, int]] = []  # (kind, slot, pos_or_chunk_start, step_in_req)
    schedule.append(("pre", 0, 0, 0))
    schedule.append(("pre", 0, 64, 1))
    for d in range(6):
        schedule.append(("dec", 0, 128 + d, d))
    schedule.append(("pre", 1, 0, 0))
    schedule.append(("dec", 0, 134, 6))
    schedule.append(("pre", 1, 64, 1))
    for d in range(11):
        schedule.append(("dec", 0, 135 + d, 7 + d))
        schedule.append(("dec", 1, 128 + d, d))
    schedule.append(("pre", 2, 0, 0))
    for idx_r2 in range(24):
        if 18 + idx_r2 < 32:
            schedule.append(("dec", 0, 128 + 18 + idx_r2, 18 + idx_r2))
        if 11 + idx_r2 < 24:
            schedule.append(("dec", 1, 128 + 11 + idx_r2, 11 + idx_r2))
        schedule.append(("dec", 2, 64 + idx_r2, idx_r2))

    phases = [
        (0, 17, "P1_Idle", False, False),
        (17, 36, "P2_OS_CPU", True, False),
        (36, 56, "P3_Real_GPU", False, True),
        (56, 71, "P4_Dual_OS_GPU", True, True),
        (71, 85, "P5_Idle_Return", False, False),
    ]

    def _phase_5a(step_idx: int) -> tuple[str, bool, bool]:
        for lo, hi, pname, c_on, g_on in phases:
            if lo <= step_idx < hi:
                return pname, c_on, g_on
        raise AssertionError(step_idx)

    cpu_ov_pre = runner05.make_mode_overrides(pipe_pre, "cpu")
    vk_ov_pre = runner05.make_mode_overrides(pipe_pre, "vulkan")
    cpu_ov_dec = runner05.make_mode_overrides(pipe_dec, "cpu")
    vk_ov_dec = runner05.make_mode_overrides(pipe_dec, "vulkan")

    ref_final_logits: dict[int, torch.Tensor] | None = None
    rows_5a: list[dict[str, Any]] = []
    print(f"  {'Mode':>30} {'Pre P50':>8} {'Dec P50':>8} {'Dec P95':>8} {'All P50':>8} {'Total(s)':>9} {'MaxDiff':>9} {'MinCos':>9}")

    for label, kind, rt_mode in [
        ("Pure CPU", "cpu", "shared"),
        ("Pure Vulkan", "vulkan", "shared"),
        ("Adaptive (Shared RT)", "adaptive", "shared"),
        ("Adaptive (Single RT AutoProf)", "adaptive", "auto_profile"),
        ("Adaptive (Split Pre/Dec RT)", "adaptive", "split"),
    ]:
        rt_pre = _make_qwen_runtime(auto_profile=(rt_mode == "auto_profile"))
        rt_dec = _make_qwen_runtime() if rt_mode == "split" else rt_pre
        if kind in ("cpu", "vulkan"):
            rt_pre.sticky_enter_preemptions = 10**9
            rt_dec.sticky_enter_preemptions = 10**9
        pipe_pre.runtime = rt_pre
        pipe_dec.runtime = rt_dec
        runner05.zero_kv_caches(pool05, cfg05["num_layers"])

        ov_pre = cpu_ov_pre if kind == "cpu" else (vk_ov_pre if kind == "vulkan" else None)
        ov_dec = cpu_ov_dec if kind == "cpu" else (vk_ov_dec if kind == "vulkan" else None)

        pre_lats: list[float] = []
        dec_lats: list[float] = []
        last_logits: dict[int, torch.Tensor] = {}
        prev_c = prev_g = False

        with (
            RealOSCpuLoad(burst_on_ms=25.0, burst_off_ms=5.0, start_active=False) as cpu_load,
            _gpu_load_factory(start_active=False) as gpu_load,
        ):
            t_all0 = time.perf_counter()
            for s_idx, (skind, slot, pos, req_step) in enumerate(schedule):
                _, want_c, want_g = _phase_5a(s_idx)
                if want_c != prev_c or want_g != prev_g:
                    cpu_load.set_active(want_c, settle_s=0.0)
                    gpu_load.set_active(want_g, settle_s=0.0)
                    time.sleep(0.06)
                    prev_c, prev_g = want_c, want_g

                t0 = time.perf_counter()
                if skind == "pre":
                    pipe_pre.run(
                        {"x_in": pre_chunks[(slot, pos)]},
                        outputs=["out_flat"],
                        scalars={"pos_offset": pos, "kv_len": pos + 64, "kv_slot": slot},
                        op_overrides=ov_pre,
                        return_op_records=False,
                    )
                    pre_lats.append((time.perf_counter() - t0) * 1000.0)
                else:
                    res_d = runner05.run_decode_step(pipe_dec, dec_inputs[slot][req_step], pos=pos, kv_slot=slot, overrides=ov_dec)
                    dec_lats.append((time.perf_counter() - t0) * 1000.0)
                    last_logits[slot] = res_d.outputs["logits"].clone()
            wall_s = time.perf_counter() - t_all0

        if ref_final_logits is None:
            ref_final_logits = last_logits
        max_diff = max(float((last_logits[s].float() - ref_final_logits[s].float()).abs().max().item()) for s in (0, 1, 2))
        min_cos = min(_cosine_similarity(last_logits[s], ref_final_logits[s]) for s in (0, 1, 2))
        assert max_diff < 5e-2 and min_cos > 0.999, f"Multi-request parity failed ({label}): diff={max_diff}, cos={min_cos}"

        row = {
            "mode": label,
            "pre_p50_ms": _percentile(pre_lats, 50),
            "dec_p50_ms": _percentile(dec_lats, 50),
            "dec_p95_ms": _percentile(dec_lats, 95),
            "all_p50_ms": _percentile(pre_lats + dec_lats, 50),
            "wall_s": wall_s,
            "max_diff_vs_cpu": max_diff,
            "min_cos_vs_cpu": min_cos,
        }
        rows_5a.append(row)
        print(
            f"  {label:>30} {row['pre_p50_ms']:8.2f} {row['dec_p50_ms']:8.2f} {row['dec_p95_ms']:8.2f} "
            f"{row['all_p50_ms']:8.2f} {row['wall_s']:9.3f} {max_diff:9.3e} {min_cos:9.6f}"
        )

    pipe_pre.close()
    pipe_dec.close()
    del pool05, weights05, runner05
    gc.collect()

    print("\n=== 5B. 28L Qwen2.5-1.5B Mixed Prefill(S=64) + Decode(S=1+lm_head) Under Real GPU Load ===")
    cfg15 = QWEN25_MODEL_CONFIGS["1.5b"]
    weights15, _ = generate_synthetic_qwen2_weights(
        cfg15["num_layers"],
        hidden_size=cfg15["hidden_size"],
        intermediate_size=cfg15["intermediate_size"],
        num_heads=cfg15["num_heads"],
        num_kv_heads=cfg15["num_kv_heads"],
        head_dim=cfg15["head_dim"],
        vocab_size=cfg15["vocab_size"],
        lm_head_quant="w8a16",
        include_lm_head=True,
        include_fp_ref=False,
    )
    runner15 = UnifiedHandoffQwen2Runner(
        **cfg15, max_seq_len=512, lm_head_quant="w8a16", use_split_kv=True, split_kv_splits=8, num_kv_slots=4
    )
    pool15 = runner15.alloc_shared_pool(weights15)
    rt15_init = _make_qwen_runtime()
    p15_pre = runner15.build_pipeline(rt15_init, seq_len=64, is_decode=False, include_lm_head=False, use_native_runner=True)
    p15_dec = runner15.build_pipeline(rt15_init, seq_len=1, is_decode=True, include_lm_head=True, use_native_runner=True)
    p15_pre.prepare_uma(shared_slots=pool15, ignore_unused_shared=True)
    p15_dec.prepare_uma(shared_slots=pool15, ignore_unused_shared=True)
    p15_pre.calibrate(warmup=1, runs=2, scalars={"pos_offset": 0, "kv_len": 64, "kv_slot": 0}, unique_executors=True)
    p15_dec.calibrate(warmup=1, runs=2, scalars={"pos_offset": 8, "kv_len": 16, "kv_slot": 0}, unique_executors=True)

    H15 = cfg15["hidden_size"]
    x15_pre = (torch.randn((64, H15), dtype=torch.float32) * 0.1).half()
    x15_dec = (torch.randn((1, H15), dtype=torch.float32) * 0.1).half()
    cpu_ov15_pre = runner15.make_mode_overrides(p15_pre, "cpu")
    vk_ov15_pre = runner15.make_mode_overrides(p15_pre, "vulkan")
    cpu_ov15_dec = runner15.make_mode_overrides(p15_dec, "cpu")
    vk_ov15_dec = runner15.make_mode_overrides(p15_dec, "vulkan")

    # Sequence of 6 Prefill(S=64) chunks + 16 Decode(S=1+lm_head) interleaved across slots 0..2 under GPU contention.
    mix_seq: list[tuple[str, int, int]] = [
        ("pre", 0, 0),
        ("dec", 0, 64),
        ("dec", 0, 65),
        ("pre", 1, 0),
        ("dec", 0, 66),
        ("dec", 1, 64),
        ("dec", 0, 67),
        ("dec", 1, 65),
        ("pre", 2, 0),
        ("dec", 2, 64),
        ("dec", 0, 68),
        ("dec", 1, 66),
        ("pre", 0, 68),
        ("dec", 2, 65),
        ("dec", 0, 132),
        ("dec", 1, 67),
        ("pre", 1, 68),
        ("dec", 2, 66),
        ("dec", 0, 133),
        ("dec", 1, 132),
        ("pre", 2, 68),
        ("dec", 2, 132),
    ]

    rows_5b: list[dict[str, Any]] = []
    print(f"  {'Mode':>30} {'Pre P50':>9} {'Dec P50':>9} {'Total(ms)':>10} {'Pre GState':>11} {'Dec GState':>11}")
    with _gpu_load_factory(start_active=True):
        time.sleep(0.08)
        for label, kind, rt_mode in [
            ("Pure CPU", "cpu", "shared"),
            ("Pure Vulkan", "vulkan", "shared"),
            ("Adaptive (Shared RT)", "adaptive", "shared"),
            ("Adaptive (Single RT AutoProf)", "adaptive", "auto_profile"),
            ("Adaptive (Split Pre/Dec RT)", "adaptive", "split"),
        ]:
            rt_pre = _make_qwen_runtime(
                gpu_fallback_mode="cost_aware",
                gpu_degraded_threshold=2.2,
                auto_profile=(rt_mode == "auto_profile"),
            )
            rt_dec = _make_qwen_runtime(gpu_fallback_mode="cost_aware", gpu_degraded_threshold=2.2) if rt_mode == "split" else rt_pre
            p15_pre.runtime = rt_pre
            p15_dec.runtime = rt_dec
            if kind in ("cpu", "vulkan"):
                rt_pre.sticky_enter_preemptions = 10**9
                rt_dec.sticky_enter_preemptions = 10**9
            else:
                # Start sticky on GPU so cost_aware immediately evaluates contended GPU vs CPU on first batch.
                pre_prof = p15_pre.resolve_profile()
                dec_prof = p15_dec.resolve_profile()
                rt_pre._enter_gpu_sticky(increment_backoff=False, profile=pre_prof)
                if rt_mode == "split" or dec_prof != pre_prof:
                    rt_dec._enter_gpu_sticky(increment_backoff=False, profile=dec_prof)
            runner15.zero_kv_caches(pool15, cfg15["num_layers"])

            ov_pre = cpu_ov15_pre if kind == "cpu" else (vk_ov15_pre if kind == "vulkan" else None)
            ov_dec = cpu_ov15_dec if kind == "cpu" else (vk_ov15_dec if kind == "vulkan" else None)
            pre_t: list[float] = []
            dec_t: list[float] = []
            t_all0 = time.perf_counter()
            for skind, slot, pos in mix_seq:
                t0 = time.perf_counter()
                if skind == "pre":
                    p15_pre.run(
                        {"x_in": x15_pre},
                        outputs=["out_flat"],
                        scalars={"pos_offset": pos, "kv_len": pos + 64, "kv_slot": slot},
                        op_overrides=ov_pre,
                        return_op_records=False,
                    )
                    pre_t.append((time.perf_counter() - t0) * 1000.0)
                else:
                    runner15.run_decode_step(p15_dec, x15_dec, pos=pos, kv_slot=slot, overrides=ov_dec)
                    dec_t.append((time.perf_counter() - t0) * 1000.0)
            tot_ms = (time.perf_counter() - t_all0) * 1000.0
            pre_gstate = rt_pre.snapshot(p15_pre.resolve_profile()).gpu_state
            dec_gstate = rt_dec.snapshot(p15_dec.resolve_profile()).gpu_state
            row = {
                "mode": label,
                "pre_p50_ms": _percentile(pre_t, 50),
                "dec_p50_ms": _percentile(dec_t, 50),
                "total_ms": tot_ms,
                "pre_gpu_state": pre_gstate,
                "dec_gpu_state": dec_gstate,
            }
            rows_5b.append(row)
            print(
                f"  {label:>30} {row['pre_p50_ms']:9.2f} {row['dec_p50_ms']:9.2f} {row['total_ms']:10.2f} "
                f"{row['pre_gpu_state']:>11} {row['dec_gpu_state']:>11}"
            )

    p15_pre.close()
    p15_dec.close()
    del pool15, weights15, runner15
    gc.collect()
    return {"qwen05b_5phase_mixed": rows_5a, "qwen15b_gpu_load_mixed": rows_5b}


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 12 benchmark: unified LLM pipeline + large-scale validation")
    parser.add_argument("--gguf", type=str, default=None, help="Path to local Qwen2.5 GGUF file")
    parser.add_argument("--download-qwen25-05b", action="store_true", help="Download Qwen2.5-0.5B-Instruct Q4_0 GGUF if missing")
    parser.add_argument(
        "--download-qwen25-1.5b",
        dest="download_qwen25_1_5b",
        action="store_true",
        help="Download Qwen2.5-1.5B-Instruct Q4_0 GGUF if missing",
    )
    parser.add_argument(
        "--download-qwen25-1.5b-q4km",
        dest="download_qwen25_1_5b_q4km",
        action="store_true",
        help="Download Qwen2.5-1.5B-Instruct Q4_K_M GGUF if missing",
    )
    parser.add_argument("--download-qwen25-3b", action="store_true", help="Download Qwen2.5-3B-Instruct Q4_0 GGUF if missing")
    parser.add_argument(
        "--download-qwen25-3b-q4km",
        dest="download_qwen25_3b_q4km",
        action="store_true",
        help="Download Qwen2.5-3B-Instruct Q4_K_M GGUF if missing",
    )
    parser.add_argument("--prompt", type=str, default="Explain what GPU contention is in two concise sentences.")
    parser.add_argument("--raw-prompt", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--save-json", type=str, default=None, help="Write structured benchmark results to JSON")
    parser.add_argument("--scenarios", type=str, default="1,2,3,4,5", help="Comma-separated scenario numbers to run")
    parser.add_argument("--skip-3b", action="store_true", help="Skip 3B sweep in Scenario 4")
    args = parser.parse_args()

    selected = {int(s.strip()) for s in args.scenarios.split(",") if s.strip()}
    results: dict[str, Any] = {}

    if 1 in selected:
        results["scenario1"] = scenario1_kernel_opt_and_2layer_parity()

    if 2 in selected:
        gguf_targets: list[str] = []
        if args.gguf:
            gguf_targets.append(args.gguf)
        if args.download_qwen25_05b:
            gguf_targets.append(str(download_qwen25_gguf("0.5b")))
        if args.download_qwen25_1_5b:
            gguf_targets.append(str(download_qwen25_gguf("1.5b")))
        if args.download_qwen25_1_5b_q4km:
            gguf_targets.append(str(download_qwen25_gguf("1.5b-q4_k_m")))
        if args.download_qwen25_3b:
            gguf_targets.append(str(download_qwen25_gguf("3b")))
        if args.download_qwen25_3b_q4km:
            gguf_targets.append(str(download_qwen25_gguf("3b-q4_k_m")))
        if not gguf_targets:
            cached_05 = default_qwen25_gguf_path("0.5b")
            if cached_05.is_file():
                gguf_targets.append(str(cached_05))

        if gguf_targets:
            results["scenario2"] = [
                scenario2_real_gguf_unified_e2e(path, args.prompt, args.max_new_tokens, raw_prompt=args.raw_prompt) for path in gguf_targets
            ]
        else:
            print("\n=== 2. Real GGUF Unified End-to-End Inference (Skipped: pass --gguf or --download-qwen25-05b) ===")

    if 3 in selected:
        results["scenario3"] = scenario3_long_context_scaling()

    if 4 in selected:
        results["scenario4"] = scenario4_model_scale_sweep(skip_3b=args.skip_3b)

    if 5 in selected:
        results["scenario5"] = scenario5_multireq_mixed_arrival()

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved Step 12 JSON results to {out_path}")


if __name__ == "__main__":
    main()
