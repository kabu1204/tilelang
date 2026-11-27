"""Quantized (W4A16/W8A16) linear and RoPE single-source handoff kernels and helpers."""

from collections.abc import Sequence
import math
from typing import Any

import numpy as np

import tilelang.language as T

_TORCH_DTYPE_MAP = {
    "float16": "float16",
    "float32": "float32",
    "bfloat16": "bfloat16",
}


def _resolve_torch_dtype(dtype: str | Any) -> Any:
    import torch

    if isinstance(dtype, torch.dtype):
        return dtype
    mapping = {
        "float16": torch.float16,
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
    }
    if dtype not in mapping:
        raise ValueError(f"Unsupported floating dtype {dtype!r}")
    return mapping[dtype]


def pack_w4a16_weights(
    weight: Any,
    group_size: int = 32,
) -> tuple[Any, Any]:
    """Pack ``(K, N)`` float weights into symmetric signed 4-bit ``uint32`` nibbles + FP16 scales.

    Args:
        weight: Floating-point weight matrix of shape ``(K, N)`` where ``K % group_size == 0``.
        group_size: Group size along ``K`` for per-group scaling (must be a multiple of 8).

    Returns:
        ``(qweight, scales)`` where:
        - ``qweight`` has shape ``(K // 8, N)`` and dtype ``torch.uint32`` (8 x 4-bit unsigned-offset
          values ``q + 8`` in ``[0, 15]`` packed LSB-first per ``uint32`` word).
        - ``scales`` has shape ``(K // group_size, N)`` and dtype ``torch.float16``.
    """
    import torch

    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor (K, N), got shape {tuple(weight.shape)}")
    if group_size <= 0 or group_size % 8 != 0:
        raise ValueError(f"group_size must be a positive multiple of 8, got {group_size}")
    K, N = int(weight.shape[0]), int(weight.shape[1])
    if K % group_size != 0:
        raise ValueError(f"K={K} must be divisible by group_size={group_size}")

    w_f32 = weight.detach().to(device="cpu", dtype=torch.float32)
    num_groups = K // group_size
    w_groups = w_f32.view(num_groups, group_size, N)
    max_abs = w_groups.abs().amax(dim=1)
    scales_f16 = (max_abs / 7.0).to(torch.float16)
    safe_scale = scales_f16.to(torch.float32).unsqueeze(1)
    safe_scale = torch.where(safe_scale > 0.0, safe_scale, torch.ones_like(safe_scale))
    q = torch.round(w_groups / safe_scale).clamp(-8, 7).to(torch.int32).view(K, N)
    nibbles = (q + 8).view(K // 8, 8, N).numpy().astype(np.uint32)

    packed_np = np.zeros((K // 8, N), dtype=np.uint32)
    for b in range(8):
        packed_np |= nibbles[:, b, :] << np.uint32(b * 4)

    return torch.from_numpy(packed_np), scales_f16.contiguous()


def dequant_w4a16_reference(
    qweight: Any,
    scales: Any,
    group_size: int = 32,
) -> Any:
    """Dequantize packed W4A16 ``(qweight, scales)`` back into ``(K, N)`` float16."""
    import torch

    if qweight.ndim != 2 or scales.ndim != 2:
        raise ValueError("qweight and scales must both be 2D tensors")
    k_pack, N = int(qweight.shape[0]), int(qweight.shape[1])
    K = k_pack * 8
    if int(scales.shape[0]) * group_size != K or int(scales.shape[1]) != N:
        raise ValueError(f"Incompatible scales shape {tuple(scales.shape)} for qweight {tuple(qweight.shape)} and group_size={group_size}")

    packed_np = qweight.detach().to("cpu").numpy().astype(np.uint32)
    unpacked_np = np.empty((k_pack, 8, N), dtype=np.float32)
    for b in range(8):
        unpacked_np[:, b, :] = (((packed_np >> np.uint32(b * 4)) & np.uint32(0xF)).astype(np.int32) - 8).astype(np.float32)

    w_f16 = torch.from_numpy(unpacked_np.reshape(K, N)).to(torch.float16)
    scales_expanded = scales.detach().to("cpu", dtype=torch.float16).repeat_interleave(group_size, dim=0)
    return (w_f16 * scales_expanded).contiguous()


def pack_w8a16_weights(
    weight: Any,
    group_size: int = 32,
) -> tuple[Any, Any]:
    """Quantize ``(K, N)`` float weights into symmetric ``int8`` weights + FP16 scales."""
    import torch

    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor (K, N), got shape {tuple(weight.shape)}")
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    K, N = int(weight.shape[0]), int(weight.shape[1])
    if K % group_size != 0:
        raise ValueError(f"K={K} must be divisible by group_size={group_size}")

    w_f32 = weight.detach().to(device="cpu", dtype=torch.float32)
    num_groups = K // group_size
    w_groups = w_f32.view(num_groups, group_size, N)
    max_abs = w_groups.abs().amax(dim=1)
    scales_f16 = (max_abs / 127.0).to(torch.float16)
    safe_scale = scales_f16.to(torch.float32).unsqueeze(1)
    safe_scale = torch.where(safe_scale > 0.0, safe_scale, torch.ones_like(safe_scale))
    q = torch.round(w_groups / safe_scale).clamp(-127, 127).to(torch.int8).view(K, N)
    return q.contiguous(), scales_f16.contiguous()


def dequant_w8a16_reference(
    qweight: Any,
    scales: Any,
    group_size: int = 32,
) -> Any:
    """Dequantize W8A16 ``(qweight, scales)`` back into ``(K, N)`` float16."""
    import torch

    K, N = int(qweight.shape[0]), int(qweight.shape[1])
    if int(scales.shape[0]) * group_size != K or int(scales.shape[1]) != N:
        raise ValueError(f"Incompatible scales shape {tuple(scales.shape)} for qweight {tuple(qweight.shape)} and group_size={group_size}")
    scales_expanded = scales.detach().to("cpu", dtype=torch.float16).repeat_interleave(group_size, dim=0)
    return (qweight.detach().to("cpu", dtype=torch.float16) * scales_expanded).contiguous()


def precompute_rope_tables(
    max_seq_len: int,
    head_dim: int,
    rope_theta: float = 1000000.0,
    dtype: str = "float32",
) -> tuple[Any, Any]:
    """Precompute half-split RoPE cosine and sine tables of shape ``(max_seq_len, head_dim // 2)``."""
    import torch

    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be a positive even integer, got {head_dim}")
    if max_seq_len <= 0:
        raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
    torch_dtype = _resolve_torch_dtype(dtype)
    inv_freq = 1.0 / (float(rope_theta) ** (np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim)))
    positions = np.arange(max_seq_len, dtype=np.float64)[:, None]
    angles = positions * inv_freq[None, :]
    cos_t = torch.from_numpy(np.cos(angles).astype(np.float32)).to(torch_dtype)
    sin_t = torch.from_numpy(np.sin(angles).astype(np.float32)).to(torch_dtype)
    return cos_t.contiguous(), sin_t.contiguous()


def apply_rope_reference(
    x: Any,
    cos: Any,
    sin: Any,
    pos_offset: int = 0,
) -> Any:
    """Reference half-split RoPE over ``x`` of shape ``(B, H, S, D)``."""
    half = int(x.shape[-1]) // 2
    seq_len = int(x.shape[-2])
    c = cos[pos_offset : pos_offset + seq_len, :half].to(dtype=x.dtype, device=x.device).unsqueeze(0).unsqueeze(0)
    s = sin[pos_offset : pos_offset + seq_len, :half].to(dtype=x.dtype, device=x.device).unsqueeze(0).unsqueeze(0)
    x0 = x[..., :half].float()
    x1 = x[..., half:].float()
    c_f = c.float()
    s_f = s.float()
    out0 = x0 * c_f - x1 * s_f
    out1 = x1 * c_f + x0 * s_f
    import torch

    return torch.cat([out0, out1], dim=-1).to(x.dtype)


def make_w4a16_gemm_kernel(
    M: int,
    N: int,
    K: int,
    block_M: int = 32,
    block_N: int = 64,
    block_K: int = 32,
    group_size: int = 32,
    dtype: str = "float16",
    accum_dtype: str = "float32",
    threads: int = 64,
    has_bias: bool = False,
):
    """Build a single-source CPU + Vulkan W4A16 quantized GEMM/GEMV PrimFunc.

    Layout matches ``pack_w4a16_weights``:
    - ``A``: ``(M, K)`` ``float16``
    - ``QWeight``: ``(K // 8, N)`` ``uint32`` (8 x 4-bit nibbles with +8 zero-point)
    - ``Scales``: ``(K // group_size, N)`` ``float16``
    - Optional ``Bias``: ``(N,)`` ``float16``
    """
    if K % 8 != 0 or block_K % 8 != 0:
        raise ValueError(f"K={K} and block_K={block_K} must be multiples of 8")
    if group_size <= 0 or group_size % 8 != 0 or K % group_size != 0:
        raise ValueError(f"group_size={group_size} must be a multiple of 8 dividing K={K}")
    if K % block_K != 0:
        raise ValueError(f"K={K} must be divisible by block_K={block_K}")
    if M % block_M != 0 or N % block_N != 0:
        raise ValueError(f"M={M} and N={N} must be divisible by block_M={block_M} and block_N={block_N}")

    num_k_steps = K // block_K
    pack_per_block = block_K // 8
    pack_per_group = group_size // 8

    if has_bias:

        @T.prim_func
        def w4a16_gemm_bias(
            A: T.Tensor((M, K), dtype),
            QWeight: T.Tensor((K // 8, N), "uint32"),
            Scales: T.Tensor((K // group_size, N), dtype),
            Bias: T.Tensor((N,), dtype),
        ):
            C = T.empty((M, N), dtype)
            with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
                A_shared = T.alloc_shared((block_M, block_K), dtype)
                B_shared = T.alloc_shared((block_K, block_N), dtype)
                C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
                T.clear(C_local)
                for ko in T.Pipelined(num_k_steps, num_stages=0):
                    T.copy(A[by * block_M, ko * block_K], A_shared)
                    for kp, ni in T.Parallel(pack_per_block, block_N):
                        k_pack = ko * pack_per_block + kp
                        n_idx = bx * block_N + ni
                        packed = QWeight[k_pack, n_idx]
                        s = Scales[k_pack // pack_per_group, n_idx]
                        for b in T.unroll(8):
                            q = T.cast((packed >> T.uint32(b * 4)) & T.uint32(0xF), "int32") - 8
                            B_shared[kp * 8 + b, ni] = T.cast(q, dtype) * s
                    T.gemm(A_shared, B_shared, C_local)
                for i, j in T.Parallel(block_M, block_N):
                    C_local[i, j] += T.cast(Bias[bx * block_N + j], accum_dtype)
                T.copy(C_local, C[by * block_M, bx * block_N])
            return C

        return w4a16_gemm_bias

    @T.prim_func
    def w4a16_gemm(
        A: T.Tensor((M, K), dtype),
        QWeight: T.Tensor((K // 8, N), "uint32"),
        Scales: T.Tensor((K // group_size, N), dtype),
    ):
        C = T.empty((M, N), dtype)
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_local)
            for ko in T.Pipelined(num_k_steps, num_stages=0):
                T.copy(A[by * block_M, ko * block_K], A_shared)
                for kp, ni in T.Parallel(pack_per_block, block_N):
                    k_pack = ko * pack_per_block + kp
                    n_idx = bx * block_N + ni
                    packed = QWeight[k_pack, n_idx]
                    s = Scales[k_pack // pack_per_group, n_idx]
                    for b in T.unroll(8):
                        q = T.cast((packed >> T.uint32(b * 4)) & T.uint32(0xF), "int32") - 8
                        B_shared[kp * 8 + b, ni] = T.cast(q, dtype) * s
                T.gemm(A_shared, B_shared, C_local)
            T.copy(C_local, C[by * block_M, bx * block_N])
        return C

    return w4a16_gemm


def concat_w4a16_weights(pairs: Sequence[tuple[Any, Any]]) -> tuple[Any, Any]:
    """Concatenate packed W4A16 ``(qweight, scales)`` pairs along the output dimension ``N``."""
    import torch

    if not pairs:
        raise ValueError("concat_w4a16_weights requires at least one (qweight, scales) pair")
    qweights = []
    scales_list = []
    k_pack_expected: int | None = None
    k_groups_expected: int | None = None
    for idx, (qw, sc) in enumerate(pairs):
        if qw.ndim != 2 or sc.ndim != 2:
            raise ValueError(f"Pair {idx} must contain 2D tensors, got shapes {tuple(qw.shape)} and {tuple(sc.shape)}")
        if int(qw.shape[1]) != int(sc.shape[1]):
            raise ValueError(f"Pair {idx} N mismatch between qweight {tuple(qw.shape)} and scales {tuple(sc.shape)}")
        if k_pack_expected is None:
            k_pack_expected = int(qw.shape[0])
            k_groups_expected = int(sc.shape[0])
        elif int(qw.shape[0]) != k_pack_expected or int(sc.shape[0]) != k_groups_expected:
            raise ValueError(
                f"Pair {idx} K-dimension mismatch: expected ({k_pack_expected}, {k_groups_expected}), "
                f"got ({int(qw.shape[0])}, {int(sc.shape[0])})"
            )
        qweights.append(qw)
        scales_list.append(sc)
    return torch.cat(qweights, dim=1).contiguous(), torch.cat(scales_list, dim=1).contiguous()


def _resolve_gemv_schedule(
    N: int,
    K: int,
    block_N: int | None,
    k_threads: int | None,
    group_size: int,
) -> tuple[int, int]:
    """Choose ``(block_N, k_threads)`` for quantized decode GEMV kernels."""
    if N <= 0 or K <= 0:
        raise ValueError(f"N={N} and K={K} must be positive")
    if group_size <= 0 or K % group_size != 0:
        raise ValueError(f"group_size={group_size} must be positive and divide K={K}")
    num_groups = K // group_size

    if k_threads is None:
        if N >= 32768 and N % 128 == 0:
            if num_groups % 2 == 0 and (num_groups // 2) >= 2:
                resolved_kt = 2
            else:
                resolved_kt = 1
        elif K >= 2048 and num_groups % 8 == 0 and (num_groups // 8) >= 2:
            resolved_kt = 8
        elif num_groups % 4 == 0 and (num_groups // 4) >= 2:
            resolved_kt = 4
        elif num_groups % 2 == 0 and (num_groups // 2) >= 2:
            resolved_kt = 2
        else:
            resolved_kt = 1
    else:
        resolved_kt = int(k_threads)
        if resolved_kt < 1 or num_groups % resolved_kt != 0:
            raise ValueError(f"k_threads={resolved_kt} must be >= 1 and divide K // group_size = {num_groups}")

    if block_N is None:
        if N >= 32768 and N % 128 == 0 and resolved_kt <= 2:
            resolved_bn = 128
        elif resolved_kt >= 8 and N % 16 == 0 and (N // 16) <= 128 and resolved_kt * 16 <= 256:
            resolved_bn = 16
        elif N % 32 == 0 and resolved_kt * 32 <= 256:
            resolved_bn = 32
        elif N % 16 == 0 and resolved_kt * 16 <= 256:
            resolved_bn = 16
        else:
            candidates = [d for d in (8, 4, 2, 1) if N % d == 0 and resolved_kt * d <= 256]
            resolved_bn = candidates[0] if candidates else next(d for d in (8, 4, 2, 1) if N % d == 0)
    else:
        resolved_bn = int(block_N)
        if resolved_bn < 1 or N % resolved_bn != 0:
            raise ValueError(f"block_N={resolved_bn} must be >= 1 and divide N={N}")

    return resolved_bn, resolved_kt


def make_w4a16_gemv_kernel(
    N: int,
    K: int,
    block_N: int | None = None,
    k_threads: int | None = None,
    group_size: int = 32,
    dtype: str = "float16",
    accum_dtype: str = "float32",
    out_dtype: str | None = None,
    has_bias: bool = False,
):
    """Build a single-source CPU + Vulkan W4A16 Decode GEMV PrimFunc (``M=1``).

    Uses register-level 4-bit nibble unpacking, contiguous-``N`` loop interchange for
    cache-friendly SIMD CPU vectorization, ``A_shared`` caching, and cross-thread
    K-reduction (``T.reduce_sum``) so Decode matches ``pack_w4a16_weights`` layout zero-copy
    while keeping the K-loop preemptible along ``num_k_steps = K // (k_threads * group_size)``.
    """
    if K % 8 != 0 or group_size % 8 != 0:
        raise ValueError(f"K={K} and group_size={group_size} must be multiples of 8")
    resolved_bn, resolved_kt = _resolve_gemv_schedule(N, K, block_N, k_threads, group_size)
    resolved_out_dtype = out_dtype or dtype
    block_K = resolved_kt * group_size
    num_k_steps = K // block_K
    pack_per_group = group_size // 8
    threads = resolved_kt * resolved_bn

    if has_bias:

        @T.prim_func
        def w4a16_gemv_bias(
            A: T.Tensor((1, K), dtype),
            QWeight: T.Tensor((K // 8, N), "uint32"),
            Scales: T.Tensor((K // group_size, N), dtype),
            Bias: T.Tensor((N,), dtype),
        ):
            C = T.empty((1, N), resolved_out_dtype)
            with T.Kernel(T.ceildiv(N, resolved_bn), 1, threads=threads) as (bx, by):
                A_shared = T.alloc_shared((block_K,), dtype)
                if resolved_kt > 1:
                    C_part = T.alloc_fragment((resolved_kt, resolved_bn), accum_dtype)
                    acc_g = T.alloc_fragment((resolved_kt, resolved_bn), accum_dtype)
                    C_red = T.alloc_fragment((resolved_bn,), accum_dtype)
                    T.clear(C_part)
                    for ko in T.Pipelined(num_k_steps, num_stages=0):
                        for kk in T.Parallel(block_K):
                            A_shared[kk] = A[0, ko * block_K + kk]
                        T.clear(acc_g)
                        for wp in T.serial(pack_per_group):
                            for tk, j in T.Parallel(resolved_kt, resolved_bn):
                                n_idx = bx * resolved_bn + j
                                g_idx = ko * resolved_kt + tk
                                packed = QWeight[g_idx * pack_per_group + wp, n_idx]
                                acc_w = T.alloc_var(accum_dtype, 0.0)
                                for b in T.unroll(8):
                                    a_val = T.cast(A_shared[tk * group_size + wp * 8 + b], accum_dtype)
                                    q_val = T.cast(T.cast((packed >> T.uint32(b * 4)) & T.uint32(0xF), "int32") - 8, accum_dtype)
                                    acc_w = acc_w + a_val * q_val
                                acc_g[tk, j] += acc_w
                        for tk, j in T.Parallel(resolved_kt, resolved_bn):
                            n_idx = bx * resolved_bn + j
                            g_idx = ko * resolved_kt + tk
                            C_part[tk, j] += acc_g[tk, j] * T.cast(Scales[g_idx, n_idx], accum_dtype)
                    T.reduce_sum(C_part, C_red, dim=0)
                    for j in T.Parallel(resolved_bn):
                        n_idx = bx * resolved_bn + j
                        C[0, n_idx] = T.cast(C_red[j] + T.cast(Bias[n_idx], accum_dtype), resolved_out_dtype)
                else:
                    C_local = T.alloc_fragment((resolved_bn,), accum_dtype)
                    acc_g = T.alloc_fragment((resolved_bn,), accum_dtype)
                    T.clear(C_local)
                    for ko in T.Pipelined(num_k_steps, num_stages=0):
                        for kk in T.Parallel(block_K):
                            A_shared[kk] = A[0, ko * block_K + kk]
                        T.clear(acc_g)
                        for wp in T.serial(pack_per_group):
                            for j in T.Parallel(resolved_bn):
                                n_idx = bx * resolved_bn + j
                                packed = QWeight[ko * pack_per_group + wp, n_idx]
                                acc_w = T.alloc_var(accum_dtype, 0.0)
                                for b in T.unroll(8):
                                    a_val = T.cast(A_shared[wp * 8 + b], accum_dtype)
                                    q_val = T.cast(T.cast((packed >> T.uint32(b * 4)) & T.uint32(0xF), "int32") - 8, accum_dtype)
                                    acc_w = acc_w + a_val * q_val
                                acc_g[j] += acc_w
                        for j in T.Parallel(resolved_bn):
                            n_idx = bx * resolved_bn + j
                            C_local[j] += acc_g[j] * T.cast(Scales[ko, n_idx], accum_dtype)
                    for j in T.Parallel(resolved_bn):
                        n_idx = bx * resolved_bn + j
                        C[0, n_idx] = T.cast(C_local[j] + T.cast(Bias[n_idx], accum_dtype), resolved_out_dtype)
            return C

        return w4a16_gemv_bias

    @T.prim_func
    def w4a16_gemv(
        A: T.Tensor((1, K), dtype),
        QWeight: T.Tensor((K // 8, N), "uint32"),
        Scales: T.Tensor((K // group_size, N), dtype),
    ):
        C = T.empty((1, N), resolved_out_dtype)
        with T.Kernel(T.ceildiv(N, resolved_bn), 1, threads=threads) as (bx, by):
            A_shared = T.alloc_shared((block_K,), dtype)
            if resolved_kt > 1:
                C_part = T.alloc_fragment((resolved_kt, resolved_bn), accum_dtype)
                acc_g = T.alloc_fragment((resolved_kt, resolved_bn), accum_dtype)
                C_red = T.alloc_fragment((resolved_bn,), accum_dtype)
                T.clear(C_part)
                for ko in T.Pipelined(num_k_steps, num_stages=0):
                    for kk in T.Parallel(block_K):
                        A_shared[kk] = A[0, ko * block_K + kk]
                    T.clear(acc_g)
                    for wp in T.serial(pack_per_group):
                        for tk, j in T.Parallel(resolved_kt, resolved_bn):
                            n_idx = bx * resolved_bn + j
                            g_idx = ko * resolved_kt + tk
                            packed = QWeight[g_idx * pack_per_group + wp, n_idx]
                            acc_w = T.alloc_var(accum_dtype, 0.0)
                            for b in T.unroll(8):
                                a_val = T.cast(A_shared[tk * group_size + wp * 8 + b], accum_dtype)
                                q_val = T.cast(T.cast((packed >> T.uint32(b * 4)) & T.uint32(0xF), "int32") - 8, accum_dtype)
                                acc_w = acc_w + a_val * q_val
                            acc_g[tk, j] += acc_w
                    for tk, j in T.Parallel(resolved_kt, resolved_bn):
                        n_idx = bx * resolved_bn + j
                        g_idx = ko * resolved_kt + tk
                        C_part[tk, j] += acc_g[tk, j] * T.cast(Scales[g_idx, n_idx], accum_dtype)
                T.reduce_sum(C_part, C_red, dim=0)
                for j in T.Parallel(resolved_bn):
                    C[0, bx * resolved_bn + j] = T.cast(C_red[j], resolved_out_dtype)
            else:
                C_local = T.alloc_fragment((resolved_bn,), accum_dtype)
                acc_g = T.alloc_fragment((resolved_bn,), accum_dtype)
                T.clear(C_local)
                for ko in T.Pipelined(num_k_steps, num_stages=0):
                    for kk in T.Parallel(block_K):
                        A_shared[kk] = A[0, ko * block_K + kk]
                    T.clear(acc_g)
                    for wp in T.serial(pack_per_group):
                        for j in T.Parallel(resolved_bn):
                            n_idx = bx * resolved_bn + j
                            packed = QWeight[ko * pack_per_group + wp, n_idx]
                            acc_w = T.alloc_var(accum_dtype, 0.0)
                            for b in T.unroll(8):
                                a_val = T.cast(A_shared[wp * 8 + b], accum_dtype)
                                q_val = T.cast(T.cast((packed >> T.uint32(b * 4)) & T.uint32(0xF), "int32") - 8, accum_dtype)
                                acc_w = acc_w + a_val * q_val
                            acc_g[j] += acc_w
                    for j in T.Parallel(resolved_bn):
                        n_idx = bx * resolved_bn + j
                        C_local[j] += acc_g[j] * T.cast(Scales[ko, n_idx], accum_dtype)
                for j in T.Parallel(resolved_bn):
                    C[0, bx * resolved_bn + j] = T.cast(C_local[j], resolved_out_dtype)
        return C

    return w4a16_gemv


def make_w8a16_gemv_kernel(
    N: int,
    K: int,
    block_N: int | None = None,
    k_threads: int | None = None,
    group_size: int = 32,
    dtype: str = "float16",
    accum_dtype: str = "float32",
    out_dtype: str | None = None,
    has_bias: bool = False,
):
    """Build a single-source CPU + Vulkan W8A16 Decode GEMV PrimFunc (``M=1``)."""
    resolved_bn, resolved_kt = _resolve_gemv_schedule(N, K, block_N, k_threads, group_size)
    resolved_out_dtype = out_dtype or dtype
    block_K = resolved_kt * group_size
    num_k_steps = K // block_K
    threads = resolved_kt * resolved_bn

    if has_bias:

        @T.prim_func
        def w8a16_gemv_bias(
            A: T.Tensor((1, K), dtype),
            QWeight: T.Tensor((K, N), "int8"),
            Scales: T.Tensor((K // group_size, N), dtype),
            Bias: T.Tensor((N,), dtype),
        ):
            C = T.empty((1, N), resolved_out_dtype)
            with T.Kernel(T.ceildiv(N, resolved_bn), 1, threads=threads) as (bx, by):
                A_shared = T.alloc_shared((block_K,), dtype)
                if resolved_kt > 1:
                    C_part = T.alloc_fragment((resolved_kt, resolved_bn), accum_dtype)
                    acc_g = T.alloc_fragment((resolved_kt, resolved_bn), accum_dtype)
                    C_red = T.alloc_fragment((resolved_bn,), accum_dtype)
                    T.clear(C_part)
                    for ko in T.Pipelined(num_k_steps, num_stages=0):
                        for kk in T.Parallel(block_K):
                            A_shared[kk] = A[0, ko * block_K + kk]
                        T.clear(acc_g)
                        for kk in T.serial(group_size):
                            for tk, j in T.Parallel(resolved_kt, resolved_bn):
                                n_idx = bx * resolved_bn + j
                                g_idx = ko * resolved_kt + tk
                                a_val = T.cast(A_shared[tk * group_size + kk], accum_dtype)
                                q_val = T.cast(QWeight[g_idx * group_size + kk, n_idx], accum_dtype)
                                acc_g[tk, j] += a_val * q_val
                        for tk, j in T.Parallel(resolved_kt, resolved_bn):
                            n_idx = bx * resolved_bn + j
                            g_idx = ko * resolved_kt + tk
                            C_part[tk, j] += acc_g[tk, j] * T.cast(Scales[g_idx, n_idx], accum_dtype)
                    T.reduce_sum(C_part, C_red, dim=0)
                    for j in T.Parallel(resolved_bn):
                        n_idx = bx * resolved_bn + j
                        C[0, n_idx] = T.cast(C_red[j] + T.cast(Bias[n_idx], accum_dtype), resolved_out_dtype)
                else:
                    C_local = T.alloc_fragment((resolved_bn,), accum_dtype)
                    acc_g = T.alloc_fragment((resolved_bn,), accum_dtype)
                    T.clear(C_local)
                    for ko in T.Pipelined(num_k_steps, num_stages=0):
                        for kk in T.Parallel(block_K):
                            A_shared[kk] = A[0, ko * block_K + kk]
                        T.clear(acc_g)
                        for kk in T.serial(group_size):
                            for j in T.Parallel(resolved_bn):
                                n_idx = bx * resolved_bn + j
                                a_val = T.cast(A_shared[kk], accum_dtype)
                                q_val = T.cast(QWeight[ko * group_size + kk, n_idx], accum_dtype)
                                acc_g[j] += a_val * q_val
                        for j in T.Parallel(resolved_bn):
                            n_idx = bx * resolved_bn + j
                            C_local[j] += acc_g[j] * T.cast(Scales[ko, n_idx], accum_dtype)
                    for j in T.Parallel(resolved_bn):
                        n_idx = bx * resolved_bn + j
                        C[0, n_idx] = T.cast(C_local[j] + T.cast(Bias[n_idx], accum_dtype), resolved_out_dtype)
            return C

        return w8a16_gemv_bias

    @T.prim_func
    def w8a16_gemv(
        A: T.Tensor((1, K), dtype),
        QWeight: T.Tensor((K, N), "int8"),
        Scales: T.Tensor((K // group_size, N), dtype),
    ):
        C = T.empty((1, N), resolved_out_dtype)
        with T.Kernel(T.ceildiv(N, resolved_bn), 1, threads=threads) as (bx, by):
            A_shared = T.alloc_shared((block_K,), dtype)
            if resolved_kt > 1:
                C_part = T.alloc_fragment((resolved_kt, resolved_bn), accum_dtype)
                acc_g = T.alloc_fragment((resolved_kt, resolved_bn), accum_dtype)
                C_red = T.alloc_fragment((resolved_bn,), accum_dtype)
                T.clear(C_part)
                for ko in T.Pipelined(num_k_steps, num_stages=0):
                    for kk in T.Parallel(block_K):
                        A_shared[kk] = A[0, ko * block_K + kk]
                    T.clear(acc_g)
                    for kk in T.serial(group_size):
                        for tk, j in T.Parallel(resolved_kt, resolved_bn):
                            n_idx = bx * resolved_bn + j
                            g_idx = ko * resolved_kt + tk
                            a_val = T.cast(A_shared[tk * group_size + kk], accum_dtype)
                            q_val = T.cast(QWeight[g_idx * group_size + kk, n_idx], accum_dtype)
                            acc_g[tk, j] += a_val * q_val
                    for tk, j in T.Parallel(resolved_kt, resolved_bn):
                        n_idx = bx * resolved_bn + j
                        g_idx = ko * resolved_kt + tk
                        C_part[tk, j] += acc_g[tk, j] * T.cast(Scales[g_idx, n_idx], accum_dtype)
                T.reduce_sum(C_part, C_red, dim=0)
                for j in T.Parallel(resolved_bn):
                    C[0, bx * resolved_bn + j] = T.cast(C_red[j], resolved_out_dtype)
            else:
                C_local = T.alloc_fragment((resolved_bn,), accum_dtype)
                acc_g = T.alloc_fragment((resolved_bn,), accum_dtype)
                T.clear(C_local)
                for ko in T.Pipelined(num_k_steps, num_stages=0):
                    for kk in T.Parallel(block_K):
                        A_shared[kk] = A[0, ko * block_K + kk]
                    T.clear(acc_g)
                    for kk in T.serial(group_size):
                        for j in T.Parallel(resolved_bn):
                            n_idx = bx * resolved_bn + j
                            a_val = T.cast(A_shared[kk], accum_dtype)
                            q_val = T.cast(QWeight[ko * group_size + kk, n_idx], accum_dtype)
                            acc_g[j] += a_val * q_val
                    for j in T.Parallel(resolved_bn):
                        n_idx = bx * resolved_bn + j
                        C_local[j] += acc_g[j] * T.cast(Scales[ko, n_idx], accum_dtype)
                for j in T.Parallel(resolved_bn):
                    C[0, bx * resolved_bn + j] = T.cast(C_local[j], resolved_out_dtype)
        return C

    return w8a16_gemv


def make_w8a16_gemm_kernel(
    M: int,
    N: int,
    K: int,
    block_M: int = 32,
    block_N: int = 64,
    block_K: int = 32,
    group_size: int = 32,
    dtype: str = "float16",
    accum_dtype: str = "float32",
    threads: int = 64,
    has_bias: bool = False,
):
    """Build a single-source CPU + Vulkan W8A16 quantized GEMM/GEMV PrimFunc."""
    if group_size <= 0 or K % group_size != 0:
        raise ValueError(f"group_size={group_size} must divide K={K}")
    if K % block_K != 0:
        raise ValueError(f"K={K} must be divisible by block_K={block_K}")
    if M % block_M != 0 or N % block_N != 0:
        raise ValueError(f"M={M} and N={N} must be divisible by block_M={block_M} and block_N={block_N}")

    num_k_steps = K // block_K

    if has_bias:

        @T.prim_func
        def w8a16_gemm_bias(
            A: T.Tensor((M, K), dtype),
            QWeight: T.Tensor((K, N), "int8"),
            Scales: T.Tensor((K // group_size, N), dtype),
            Bias: T.Tensor((N,), dtype),
        ):
            C = T.empty((M, N), dtype)
            with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
                A_shared = T.alloc_shared((block_M, block_K), dtype)
                B_shared = T.alloc_shared((block_K, block_N), dtype)
                C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
                T.clear(C_local)
                for ko in T.Pipelined(num_k_steps, num_stages=0):
                    T.copy(A[by * block_M, ko * block_K], A_shared)
                    for kk, ni in T.Parallel(block_K, block_N):
                        k_abs = ko * block_K + kk
                        n_idx = bx * block_N + ni
                        B_shared[kk, ni] = T.cast(QWeight[k_abs, n_idx], dtype) * Scales[k_abs // group_size, n_idx]
                    T.gemm(A_shared, B_shared, C_local)
                for i, j in T.Parallel(block_M, block_N):
                    C_local[i, j] += T.cast(Bias[bx * block_N + j], accum_dtype)
                T.copy(C_local, C[by * block_M, bx * block_N])
            return C

        return w8a16_gemm_bias

    @T.prim_func
    def w8a16_gemm(
        A: T.Tensor((M, K), dtype),
        QWeight: T.Tensor((K, N), "int8"),
        Scales: T.Tensor((K // group_size, N), dtype),
    ):
        C = T.empty((M, N), dtype)
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_local)
            for ko in T.Pipelined(num_k_steps, num_stages=0):
                T.copy(A[by * block_M, ko * block_K], A_shared)
                for kk, ni in T.Parallel(block_K, block_N):
                    k_abs = ko * block_K + kk
                    n_idx = bx * block_N + ni
                    B_shared[kk, ni] = T.cast(QWeight[k_abs, n_idx], dtype) * Scales[k_abs // group_size, n_idx]
                T.gemm(A_shared, B_shared, C_local)
            T.copy(C_local, C[by * block_M, bx * block_N])
        return C

    return w8a16_gemm


def make_rope_kernel(
    B: int,
    H: int,
    S: int,
    D: int,
    max_seq_len: int,
    dtype: str = "float16",
    table_dtype: str = "float32",
    threads: int = 32,
):
    """Build a single-source half-split RoPE PrimFunc with dynamic ``pos_offset``."""
    if D <= 0 or D % 2 != 0:
        raise ValueError(f"D must be a positive even integer, got {D}")
    if max_seq_len <= 0:
        raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
    half_D = D // 2
    used_threads = min(int(threads), max(1, int(math.ceil(half_D / 1))))

    @T.prim_func
    def rope_apply(
        X: T.Tensor((B, H, S, D), dtype),
        Cos: T.Tensor((max_seq_len, half_D), table_dtype),
        Sin: T.Tensor((max_seq_len, half_D), table_dtype),
        pos_offset: T.int32,
    ):
        Out = T.empty((B, H, S, D), dtype)
        with T.Kernel(S, H, B, threads=used_threads) as (bx, by, bz):
            pos = pos_offset + bx
            for i in T.Parallel(half_D):
                x0 = T.cast(X[bz, by, bx, i], "float32")
                x1 = T.cast(X[bz, by, bx, i + half_D], "float32")
                c = T.cast(Cos[pos, i], "float32")
                s = T.cast(Sin[pos, i], "float32")
                Out[bz, by, bx, i] = T.cast(x0 * c - x1 * s, dtype)
                Out[bz, by, bx, i + half_D] = T.cast(x1 * c + x0 * s, dtype)
        return Out

    return rope_apply
