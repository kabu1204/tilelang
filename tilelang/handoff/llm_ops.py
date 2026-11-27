"""Fused single-source CPU + Vulkan Transformer operator PrimFuncs for handoff pipelines."""

import tilelang.language as T


def make_rmsnorm_kernel(
    M: int,
    D: int,
    *,
    eps: float = 1e-6,
    dtype: str = "float16",
    threads: int = 64,
):
    """Build a chunk-tiled single-source RMSNorm PrimFunc supporting arbitrary hidden width ``D``."""
    if M <= 0 or D <= 0:
        raise ValueError(f"M={M} and D={D} must be positive")
    chunk = 64 if D % 64 == 0 else (32 if D % 32 == 0 else D)
    num_chunks = D // chunk

    @T.prim_func
    def rmsnorm(X: T.Tensor((M, D), dtype), W: T.Tensor((D,), dtype)):
        Y = T.empty((M, D), dtype)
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
            inv_rms = T.rsqrt(acc[0] / float(D) + eps)
            for c in T.serial(num_chunks):
                for j in T.Parallel(chunk):
                    idx = c * chunk + j
                    Y[bx, idx] = T.cast(T.cast(X[bx, idx], "float32") * inv_rms * T.cast(W[idx], "float32"), dtype)
        return Y

    return rmsnorm


def make_fused_res_rmsnorm_kernel(
    M: int,
    D: int,
    *,
    eps: float = 1e-6,
    dtype: str = "float16",
    threads: int = 64,
):
    """Build a fused Residual-Add + RMSNorm PrimFunc emitting ``(ResOut, NormOut)``.

    Explicit output parameters with no ``return`` allow ``inspect_kernel_grid`` to detect
    both ``ResOut`` and ``NormOut`` automatically.
    """
    if M <= 0 or D <= 0:
        raise ValueError(f"M={M} and D={D} must be positive")
    chunk = 64 if D % 64 == 0 else (32 if D % 32 == 0 else D)
    num_chunks = D // chunk

    @T.prim_func
    def fused_res_rmsnorm(
        X: T.Tensor((M, D), dtype),
        Delta: T.Tensor((M, D), dtype),
        W: T.Tensor((D,), dtype),
        ResOut: T.Tensor((M, D), dtype),
        NormOut: T.Tensor((M, D), dtype),
    ):
        with T.Kernel(M, threads=threads) as (bx,):
            sq = T.alloc_fragment((chunk,), "float32")
            sum_f = T.alloc_fragment((1,), "float32")
            acc = T.alloc_fragment((1,), "float32")
            T.fill(acc, 0.0)
            for c in T.serial(num_chunks):
                for j in T.Parallel(chunk):
                    idx = c * chunk + j
                    h = T.cast(X[bx, idx], "float32") + T.cast(Delta[bx, idx], "float32")
                    h16 = T.cast(h, dtype)
                    ResOut[bx, idx] = h16
                    hf = T.cast(h16, "float32")
                    sq[j] = hf * hf
                T.reduce_sum(sq, sum_f, dim=0)
                acc[0] += sum_f[0]
            inv_rms = T.rsqrt(acc[0] / float(D) + eps)
            for c in T.serial(num_chunks):
                for j in T.Parallel(chunk):
                    idx = c * chunk + j
                    NormOut[bx, idx] = T.cast(
                        T.cast(ResOut[bx, idx], "float32") * inv_rms * T.cast(W[idx], "float32"),
                        dtype,
                    )

    return fused_res_rmsnorm


def make_fused_qkv_rope_kv_append_kernel(
    B: int,
    Hq: int,
    Hkv: int,
    S: int,
    MaxSkv: int,
    D: int,
    *,
    dtype: str = "float16",
    table_dtype: str = "float32",
    threads: int | None = None,
):
    """Fuse head-splitting, half-split RoPE, and KV-cache append from packed ``QKV`` output.

    Writes ``Q_rot`` (shape ``(B, Hq, S, D)``) and appends rotated ``K`` plus raw ``V`` directly
    at ``pos_offset : pos_offset + S`` inside ``K_cache`` and ``V_cache`` (``(B, Hkv, MaxSkv, D)``).
    """
    if B <= 0 or Hkv <= 0 or Hq < Hkv or S <= 0 or MaxSkv <= 0:
        raise ValueError(f"Invalid dimensions B={B}, Hq={Hq}, Hkv={Hkv}, S={S}, MaxSkv={MaxSkv}")
    if D <= 0 or D % 2 != 0:
        raise ValueError(f"D must be a positive even integer, got {D}")

    half_D = D // 2
    H = Hq * D
    KVH = Hkv * D
    QKV_D = H + 2 * KVH
    used_threads = min(32 if threads is None else int(threads), max(1, half_D))

    @T.prim_func
    def fused_qkv_rope_kv(
        QKV: T.Tensor((B * S, QKV_D), dtype),
        Cos: T.Tensor((MaxSkv, half_D), table_dtype),
        Sin: T.Tensor((MaxSkv, half_D), table_dtype),
        Q_rot: T.Tensor((B, Hq, S, D), dtype),
        K_cache: T.Tensor((B, Hkv, MaxSkv, D), dtype),
        V_cache: T.Tensor((B, Hkv, MaxSkv, D), dtype),
        pos_offset: T.int32,
    ):
        with T.Kernel(S, Hq, B, threads=used_threads) as (bx, by, bz):
            pos = pos_offset + bx
            row = bz * S + bx
            for i in T.Parallel(half_D):
                c = T.cast(Cos[pos, i], "float32")
                sn = T.cast(Sin[pos, i], "float32")
                q0 = T.cast(QKV[row, by * D + i], "float32")
                q1 = T.cast(QKV[row, by * D + i + half_D], "float32")
                Q_rot[bz, by, bx, i] = T.cast(q0 * c - q1 * sn, dtype)
                Q_rot[bz, by, bx, i + half_D] = T.cast(q1 * c + q0 * sn, dtype)
                if by < Hkv:
                    k_off = H + by * D
                    k0 = T.cast(QKV[row, k_off + i], "float32")
                    k1 = T.cast(QKV[row, k_off + i + half_D], "float32")
                    K_cache[bz, by, pos, i] = T.cast(k0 * c - k1 * sn, dtype)
                    K_cache[bz, by, pos, i + half_D] = T.cast(k1 * c + k0 * sn, dtype)
                    v_off = H + KVH + by * D
                    V_cache[bz, by, pos, i] = QKV[row, v_off + i]
                    V_cache[bz, by, pos, i + half_D] = QKV[row, v_off + i + half_D]

    return fused_qkv_rope_kv


def make_fused_swiglu_kernel(
    M: int,
    I: int,
    *,
    bm: int = 1,
    bn: int = 64,
    dtype: str = "float16",
    threads: int = 64,
):
    """Build a fused SwiGLU kernel reading concatenated ``GateUp`` of shape ``(M, 2 * I)``."""
    if M <= 0 or I <= 0 or M % bm != 0 or I % bn != 0:
        raise ValueError(f"M={M}, I={I} must be positive multiples of bm={bm}, bn={bn}")

    @T.prim_func
    def fused_swiglu(GateUp: T.Tensor((M, 2 * I), dtype)):
        Out = T.empty((M, I), dtype)
        with T.Kernel(T.ceildiv(I, bn), T.ceildiv(M, bm), threads=threads) as (bx, by):
            for i, j in T.Parallel(bm, bn):
                r = by * bm + i
                c = bx * bn + j
                g = T.cast(GateUp[r, c], "float32")
                u = T.cast(GateUp[r, I + c], "float32")
                Out[r, c] = T.cast((g / (1.0 + T.exp(-g))) * u, dtype)
        return Out

    return fused_swiglu


def make_decode_kv_attention_kernel(
    B: int,
    Hq: int,
    Hkv: int,
    Sq: int,
    MaxSkv: int,
    D: int,
    *,
    block_M: int = 1,
    block_N: int = 64,
    dtype: str = "float16",
    threads: int = 64,
):
    """Build a causal GQA KV-cache FlashAttention kernel supporting Decode and chunked Prefill.

    Skips KV blocks strictly beyond the tile's causal horizon ``kv_len - Sq + (bx + 1) * block_M``
    while keeping the K-loop structure compatible with multi-state K-loop handoff.
    """
    if Hkv <= 0 or Hq % Hkv != 0:
        raise ValueError(f"Hq={Hq} must be a positive multiple of Hkv={Hkv}")
    if Sq % block_M != 0:
        raise ValueError(f"Sq={Sq} must be divisible by block_M={block_M}")

    used_threads = min(int(threads), max(1, block_M * block_N), max(1, block_M * D))
    scale = (1.0 / D) ** 0.5 * 1.44269504
    group = Hq // Hkv

    @T.prim_func
    def decode_kv_attn(
        Q: T.Tensor((B, Hq, Sq, D), dtype),
        K_cache: T.Tensor((B, Hkv, MaxSkv, D), dtype),
        V_cache: T.Tensor((B, Hkv, MaxSkv, D), dtype),
        kv_len: T.int32,
    ):
        O = T.empty((B, Hq, Sq, D), dtype)
        with T.Kernel(T.ceildiv(Sq, block_M), Hq, B, threads=used_threads) as (bx, by, bz):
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
                if k * block_N < kv_len - Sq + (bx + 1) * block_M:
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

    return decode_kv_attn
