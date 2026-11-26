"""Step 6 benchmark (Option C): precise timer, PSO warmup, and GIL-free C++ GPU overlap."""

from __future__ import annotations

import math
import statistics
import threading

import torch

from tilelang.handoff import (
    AdaptiveHandoffPolicy,
    HandoffMonitorHandle,
    compile_preemptive_tile_handoff,
)
import tilelang.language as T


def make_gemm(M: int, N: int, K: int, block_M: int = 64, block_N: int = 64, block_K: int = 32, accum_dtype: str = "float32"):
    @T.prim_func
    def gemm(A: T.Tensor((M, K), "float16"), B: T.Tensor((K, N), "float16")):
        C = T.empty((M, N), "float16")
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            A_s = T.alloc_shared((block_M, block_K), "float16")
            B_s = T.alloc_shared((block_K, block_N), "float16")
            C_l = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_l)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=0):
                T.copy(A[by * block_M, ko * block_K], A_s)
                T.copy(B[ko * block_K, bx * block_N], B_s)
                T.gemm(A_s, B_s, C_l)
            T.copy(C_l, C[by * block_M, bx * block_N])
        return C

    return gemm


def _make_inputs(M: int, N: int, K: int):
    torch.manual_seed(0)
    scale = 1.0 / math.sqrt(K)
    A = (torch.randn((M, K), dtype=torch.float32) * scale).to(torch.float16).contiguous()
    B = (torch.randn((K, N), dtype=torch.float32) * scale).to(torch.float16).contiguous()
    return A, B


def scenario1_precise_timer():
    print("\n=== 1. Hybrid Sleep+Spin C++ Native Monitor Deadline Precision ===")
    print(f"{'Deadline (ms)':>14} {'Median Fire (ms)':>17} {'Median Err (ms)':>16} {'Max Err (ms)':>14}")
    flag = torch.zeros((1,), dtype=torch.int32, device="cpu")
    for d in (0.5, 1.0, 2.0, 5.0, 10.0):
        times = []
        for _ in range(10):
            flag[0] = 0
            handle = HandoffMonitorHandle(
                flag_tensor=flag,
                progress_tensor=None,
                gpu_busy_flag=None,
                policy=AdaptiveHandoffPolicy(mode="deadline", deadline_ms=d, use_native_monitor=True),
                cost_model=None,
                total_steps=1,
                progress_stride=1,
            )
            while int(flag[0].item()) == 0:
                pass
            tel = handle.stop()
            times.append(tel.trigger_time_ms)
        med = statistics.median(times)
        errs = [t - d for t in times]
        print(f"{d:14.2f} {med:17.3f} {statistics.median(errs):+16.3f} {max(errs):+14.3f}")


def scenario2_cold_pso_warmup():
    print("\n=== 2. Zero-Work Vulkan Pipeline Warmup vs Cold First Preemption (2048x2048 UMA, 4 threads) ===")
    # Use distinct K dimensions so in-memory compile cache keeps separate VulkanWrappedFunc scache_ slots.
    A_cold, B_cold = _make_inputs(2048, 2048, 2016)
    ex_cold = compile_preemptive_tile_handoff(make_gemm(2048, 2048, 2016), num_cpu_threads=4)
    uma_cold = ex_cold.prepare_uma(A_cold, B_cold, warmup_vulkan=False)
    r_cold = ex_cold.run(*uma_cold, tile_split=1023, use_uma=True)
    r_cold_2nd = ex_cold.run(*uma_cold, tile_split=1023, use_uma=True)

    A_warm, B_warm = _make_inputs(2048, 2048, 2048)
    ex_warm = compile_preemptive_tile_handoff(make_gemm(2048, 2048, 2048), num_cpu_threads=4)
    uma_warm = ex_warm.prepare_uma(A_warm, B_warm, warmup_vulkan=False)
    warmup_ms = ex_warm.warmup_vulkan(use_uma=True)
    r_warm_1st = ex_warm.run(*uma_warm, tile_split=1023, use_uma=True)

    print(f"  Without warmup -> 1st 1-tile VK dispatch (cold PSO): {r_cold.vk_kernel_ms:7.3f} ms | 2nd: {r_cold_2nd.vk_kernel_ms:6.3f} ms")
    print(f"  With warmup    -> prepare_uma warmup_ms={warmup_ms:7.3f} ms | 1st real 1-tile VK dispatch: {r_warm_1st.vk_kernel_ms:6.3f} ms")


def scenario3_overlapped_outer_tile():
    M = N = K = 2048
    A, B = _make_inputs(M, N, K)
    ex = compile_preemptive_tile_handoff(make_gemm(M, N, K), num_cpu_threads=4)
    uma_args = ex.prepare_uma(A, B)
    ex.prestage(A, B)

    ex.run(*uma_args, tile_split=0, use_uma=True)
    ref_vk = ex.run(*uma_args, tile_split=0, use_uma=True).output.clone()

    print("\n=== 3. GIL-Free Atomic-Stop-Bit Overlapped vs Sequential Handoff (2048^3, 4 threads) ===")
    print(
        f"{'Case':>24} {'ovl':>4} {'cpu_t':>6} {'trig_ms':>8} {'cpu_ms':>8} "
        f"{'vk_up':>7} {'vk_kern':>8} {'vk_cb':>7} {'total_ms':>9} {'saved_ms':>9} {'max_err':>8}"
    )

    stop_gil = threading.Event()
    gil_holder = [False]

    def _gil_hog():
        acc = 0
        while not stop_gil.is_set():
            if gil_holder[0]:
                acc = (acc + sum(range(30000))) & 0xFFFF
            else:
                stop_gil.wait(timeout=0.005)

    t_hog = threading.Thread(target=_gil_hog, daemon=True)
    t_hog.start()

    try:
        cases = [
            ("UMA Preempt 2ms", True, False, False, 2.0, False),
            ("UMA Preempt 2ms", True, False, True, 2.0, False),
            ("UMA Preempt 5ms", True, False, False, 5.0, False),
            ("UMA Preempt 5ms", True, False, True, 5.0, False),
            ("UMA GIL-Hog 2ms", True, False, True, 2.0, True),
            ("Staging Preempt 2ms", False, False, False, 2.0, False),
            ("Staging Preempt 2ms", False, False, True, 2.0, False),
            ("Prestaged Preempt 2ms", False, True, False, 2.0, False),
            ("Prestaged Preempt 2ms", False, True, True, 2.0, False),
        ]
        for label, use_uma, use_pre, ovl, deadline, hog in cases:
            args = uma_args if use_uma else (A, B)
            gil_holder[0] = hog
            ex.run(*args, preempt_after_ms=deadline, use_uma=use_uma, use_prestaged=use_pre, overlap_gpu=ovl)
            rs = [ex.run(*args, preempt_after_ms=deadline, use_uma=use_uma, use_prestaged=use_pre, overlap_gpu=ovl) for _ in range(5)]
            gil_holder[0] = False

            cpu_t = int(statistics.median(r.cpu_tiles for r in rs))
            trig = statistics.median(r.trigger_time_ms for r in rs)
            cpu_m = statistics.median(r.cpu_ms for r in rs)
            vk_u = statistics.median(r.vk_upload_ms for r in rs)
            vk_k = statistics.median(r.vk_kernel_ms for r in rs)
            vk_c = statistics.median(r.vk_copyback_ms for r in rs)
            tot = statistics.median(r.total_ms for r in rs)
            serial_est = statistics.median(r.cpu_ms + r.vk_upload_ms + r.vk_kernel_ms + r.vk_copyback_ms for r in rs)
            saved = max(0.0, serial_est - tot)
            err = max((r.output.float() - ref_vk.float()).abs().max().item() for r in rs)
            print(
                f"{label:>24} {str(ovl):>4} {cpu_t:6d} {trig:8.3f} {cpu_m:8.3f} "
                f"{vk_u:7.2f} {vk_k:8.2f} {vk_c:7.2f} {tot:9.3f} {saved:+9.3f} {err:8.5f}"
            )
    finally:
        gil_holder[0] = False
        stop_gil.set()
        t_hog.join(timeout=2.0)


def scenario4_kloop_staging_preupload():
    M, N, K = 128, 256, 32768
    A, B = _make_inputs(M, N, K)
    ref = (A.float() @ B.float()).to(torch.float16)

    ex = compile_preemptive_tile_handoff(
        make_gemm(M, N, K),
        enable_kloop_handoff=True,
        num_cpu_threads=4,
        k_check_stride=8,
        progress_stride=8,
    )
    ex.warmup_vulkan(use_uma=False)

    print("\n=== 4. K-Loop Staging Input Pre-Upload Overlap (128x256x32768, G=8, 4 threads, Staging) ===")
    print(f"{'Mode':>24} {'cpu_ms':>8} {'vk_up':>7} {'vk_kern':>8} {'vk_cb':>7} {'total_ms':>9} {'max_err':>8}")
    for label, ovl in [("Sequential (overlap=False)", False), ("C++ Pre-Upload (overlap=True)", True)]:
        ex.run(A, B, preempt_after_ms=2.0, use_uma=False, overlap_gpu=ovl)
        rs = [ex.run(A, B, preempt_after_ms=2.0, use_uma=False, overlap_gpu=ovl) for _ in range(5)]
        cpu_m = statistics.median(r.cpu_ms for r in rs)
        vk_u = statistics.median(r.vk_upload_ms for r in rs)
        vk_k = statistics.median(r.vk_kernel_ms for r in rs)
        vk_c = statistics.median(r.vk_copyback_ms for r in rs)
        tot = statistics.median(r.total_ms for r in rs)
        err = max((r.output.float() - ref.float()).abs().max().item() for r in rs)
        print(f"{label:>24} {cpu_m:8.3f} {vk_u:7.2f} {vk_k:8.2f} {vk_c:7.2f} {tot:9.3f} {err:8.5f}")


def main():
    scenario1_precise_timer()
    scenario2_cold_pso_warmup()
    scenario3_overlapped_outer_tile()
    scenario4_kloop_staging_preupload()


if __name__ == "__main__":
    main()
