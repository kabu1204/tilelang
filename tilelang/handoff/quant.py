"""Quantized (W4A16/W8A16) linear and RoPE single-source handoff kernels and helpers."""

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
                        for b in T.unroll(8):
                            k_abs = ko * block_K + kp * 8 + b
                            s = Scales[k_abs // group_size, n_idx]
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
                    for b in T.unroll(8):
                        k_abs = ko * block_K + kp * 8 + b
                        s = Scales[k_abs // group_size, n_idx]
                        q = T.cast((packed >> T.uint32(b * 4)) & T.uint32(0xF), "int32") - 8
                        B_shared[kp * 8 + b, ni] = T.cast(q, dtype) * s
                T.gemm(A_shared, B_shared, C_local)
            T.copy(C_local, C[by * block_M, bx * block_N])
        return C

    return w4a16_gemm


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
