"""Zero-dependency GGUF (v2/v3) parser, Q4_0/Q8_0/K-quant loader, W4A16 repacker, and byte-level BPE tokenizer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import mmap
from pathlib import Path
import re
import struct
from typing import Any
import urllib.request

import numpy as np

GGUF_MAGIC = 0x46554747  # "GGUF"

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14

_GGML_TYPE_NAME_TO_ID = {
    "F32": GGML_TYPE_F32,
    "F16": GGML_TYPE_F16,
    "Q4_0": GGML_TYPE_Q4_0,
    "Q8_0": GGML_TYPE_Q8_0,
    "Q4_K": GGML_TYPE_Q4_K,
    "Q5_K": GGML_TYPE_Q5_K,
    "Q6_K": GGML_TYPE_Q6_K,
}

QWEN25_GGUF_PRESETS: dict[str, dict[str, Any]] = {
    "0.5b": {
        "repo": "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        "filename": "qwen2.5-0.5b-instruct-q4_0.gguf",
        "min_bytes": 300_000_000,
    },
    "0.5b-q4_k_m": {
        "repo": "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        "filename": "qwen2.5-0.5b-instruct-q4_k_m.gguf",
        "min_bytes": 300_000_000,
    },
    "1.5b": {
        "repo": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        "filename": "qwen2.5-1.5b-instruct-q4_0.gguf",
        "min_bytes": 900_000_000,
    },
    "1.5b-q4_k_m": {
        "repo": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        "filename": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "min_bytes": 900_000_000,
    },
    "3b": {
        "repo": "Qwen/Qwen2.5-3B-Instruct-GGUF",
        "filename": "qwen2.5-3b-instruct-q4_0.gguf",
        "min_bytes": 1_800_000_000,
    },
    "3b-q4_k_m": {
        "repo": "Qwen/Qwen2.5-3B-Instruct-GGUF",
        "filename": "qwen2.5-3b-instruct-q4_k_m.gguf",
        "min_bytes": 1_800_000_000,
    },
}

_GGUF_TYPE_UINT8 = 0
_GGUF_TYPE_INT8 = 1
_GGUF_TYPE_UINT16 = 2
_GGUF_TYPE_INT16 = 3
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_INT32 = 5
_GGUF_TYPE_FLOAT32 = 6
_GGUF_TYPE_BOOL = 7
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9
_GGUF_TYPE_UINT64 = 10
_GGUF_TYPE_INT64 = 11
_GGUF_TYPE_FLOAT64 = 12

_SCALAR_STRUCT_FMTS: dict[int, tuple[str, int]] = {
    _GGUF_TYPE_UINT8: ("<B", 1),
    _GGUF_TYPE_INT8: ("<b", 1),
    _GGUF_TYPE_UINT16: ("<H", 2),
    _GGUF_TYPE_INT16: ("<h", 2),
    _GGUF_TYPE_UINT32: ("<I", 4),
    _GGUF_TYPE_INT32: ("<i", 4),
    _GGUF_TYPE_FLOAT32: ("<f", 4),
    _GGUF_TYPE_BOOL: ("<?", 1),
    _GGUF_TYPE_UINT64: ("<Q", 8),
    _GGUF_TYPE_INT64: ("<q", 8),
    _GGUF_TYPE_FLOAT64: ("<d", 8),
}


def _align_up(offset: int, alignment: int) -> int:
    return ((offset + alignment - 1) // alignment) * alignment


def _tensor_nbytes(ggml_type: int, dims: Sequence[int]) -> int:
    nelem = 1
    for d in dims:
        nelem *= int(d)
    if ggml_type == GGML_TYPE_F32:
        return nelem * 4
    if ggml_type == GGML_TYPE_F16:
        return nelem * 2
    if ggml_type == GGML_TYPE_Q4_0:
        if int(dims[0]) % 32 != 0:
            raise ValueError(f"Q4_0 innermost dimension must be divisible by 32, got {dims}")
        return (nelem // 32) * 18
    if ggml_type == GGML_TYPE_Q8_0:
        if int(dims[0]) % 32 != 0:
            raise ValueError(f"Q8_0 innermost dimension must be divisible by 32, got {dims}")
        return (nelem // 32) * 34
    if ggml_type == GGML_TYPE_Q4_K:
        if int(dims[0]) % 256 != 0:
            raise ValueError(f"Q4_K innermost dimension must be divisible by 256, got {dims}")
        return (nelem // 256) * 144
    if ggml_type == GGML_TYPE_Q5_K:
        if int(dims[0]) % 256 != 0:
            raise ValueError(f"Q5_K innermost dimension must be divisible by 256, got {dims}")
        return (nelem // 256) * 176
    if ggml_type == GGML_TYPE_Q6_K:
        if int(dims[0]) % 256 != 0:
            raise ValueError(f"Q6_K innermost dimension must be divisible by 256, got {dims}")
        return (nelem // 256) * 210
    raise NotImplementedError(f"Unsupported ggml_type={ggml_type}")


def _unpack_k4_scales_mins(scales_bytes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unpack 12-byte GGML ``get_scale_min_k4`` arrays into ``(scales, mins)`` of shape ``(n_blocks, 8)`` float32."""
    n_blocks = scales_bytes.shape[0]
    sc = np.empty((n_blocks, 8), dtype=np.float32)
    mins = np.empty((n_blocks, 8), dtype=np.float32)
    sc[:, 0:4] = (scales_bytes[:, 0:4] & np.uint8(0x3F)).astype(np.float32)
    mins[:, 0:4] = (scales_bytes[:, 4:8] & np.uint8(0x3F)).astype(np.float32)
    sc[:, 4:8] = ((scales_bytes[:, 8:12] & np.uint8(0x0F)) | ((scales_bytes[:, 0:4] >> np.uint8(6)) << np.uint8(4))).astype(np.float32)
    mins[:, 4:8] = ((scales_bytes[:, 8:12] >> np.uint8(4)) | ((scales_bytes[:, 4:8] >> np.uint8(6)) << np.uint8(4))).astype(np.float32)
    return sc, mins


def _pack_k4_scales_mins(sc_u8: np.ndarray, mins_u8: np.ndarray) -> np.ndarray:
    """Pack 6-bit ``(sc_u8, mins_u8)`` of shape ``(n_blocks, 8)`` into 12-byte GGML ``scales`` arrays."""
    n_blocks = sc_u8.shape[0]
    out = np.empty((n_blocks, 12), dtype=np.uint8)
    out[:, 0:4] = (sc_u8[:, 0:4] & np.uint8(0x3F)) | ((sc_u8[:, 4:8] >> np.uint8(4)) << np.uint8(6))
    out[:, 4:8] = (mins_u8[:, 0:4] & np.uint8(0x3F)) | ((mins_u8[:, 4:8] >> np.uint8(4)) << np.uint8(6))
    out[:, 8:12] = (sc_u8[:, 4:8] & np.uint8(0x0F)) | ((mins_u8[:, 4:8] & np.uint8(0x0F)) << np.uint8(4))
    return out


def _dequant_q4_k_blocks(raw: memoryview, n_blocks: int) -> np.ndarray:
    """Dequantize ``n_blocks`` GGML ``Q4_K`` super-blocks (256 elems / 144 bytes each) into ``(n_blocks, 256)`` float32."""
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 144)
    d = blocks[:, 0:2].view(np.float16).astype(np.float32).reshape(n_blocks, 1, 1)
    dmin = blocks[:, 2:4].view(np.float16).astype(np.float32).reshape(n_blocks, 1, 1)
    sc, mins = _unpack_k4_scales_mins(blocks[:, 4:16])
    qs = blocks[:, 16:144].reshape(n_blocks, 4, 32)
    q = np.stack([(qs & np.uint8(0x0F)), (qs >> np.uint8(4))], axis=2).reshape(n_blocks, 8, 32).astype(np.float32)
    return (d * sc[:, :, None] * q - dmin * mins[:, :, None]).reshape(n_blocks, 256)


def _dequant_q5_k_blocks(raw: memoryview, n_blocks: int) -> np.ndarray:
    """Dequantize ``n_blocks`` GGML ``Q5_K`` super-blocks (256 elems / 176 bytes each) into ``(n_blocks, 256)`` float32."""
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 176)
    d = blocks[:, 0:2].view(np.float16).astype(np.float32).reshape(n_blocks, 1, 1)
    dmin = blocks[:, 2:4].view(np.float16).astype(np.float32).reshape(n_blocks, 1, 1)
    sc, mins = _unpack_k4_scales_mins(blocks[:, 4:16])
    qh = blocks[:, 16:48]  # (n_blocks, 32)
    qs = blocks[:, 48:176].reshape(n_blocks, 4, 32)
    lo = np.stack([(qs & np.uint8(0x0F)), (qs >> np.uint8(4))], axis=2).reshape(n_blocks, 8, 32)
    shifts = np.arange(8, dtype=np.uint8)[None, :, None]
    hi = ((qh[:, None, :] >> shifts) & np.uint8(1)) << np.uint8(4)
    q = (lo | hi).astype(np.float32)
    return (d * sc[:, :, None] * q - dmin * mins[:, :, None]).reshape(n_blocks, 256)


def _dequant_q6_k_blocks(raw: memoryview, n_blocks: int) -> np.ndarray:
    """Dequantize ``n_blocks`` GGML ``Q6_K`` super-blocks (256 elems / 210 bytes each) into ``(n_blocks, 256)`` float32."""
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 210)
    ql = blocks[:, 0:128].reshape(n_blocks, 2, 2, 32)
    qh = blocks[:, 128:192].reshape(n_blocks, 2, 32)
    sc = blocks[:, 192:208].view(np.int8).reshape(n_blocks, 2, 4, 2, 1).astype(np.float32)
    d = blocks[:, 208:210].view(np.float16).astype(np.float32).reshape(n_blocks, 1)

    q1 = ((ql[:, :, 0, :] & np.uint8(0x0F)) | (((qh >> np.uint8(0)) & np.uint8(0x03)) << np.uint8(4))).astype(np.int32) - 32
    q2 = ((ql[:, :, 1, :] & np.uint8(0x0F)) | (((qh >> np.uint8(2)) & np.uint8(0x03)) << np.uint8(4))).astype(np.int32) - 32
    q3 = ((ql[:, :, 0, :] >> np.uint8(4)) | (((qh >> np.uint8(4)) & np.uint8(0x03)) << np.uint8(4))).astype(np.int32) - 32
    q4 = ((ql[:, :, 1, :] >> np.uint8(4)) | (((qh >> np.uint8(6)) & np.uint8(0x03)) << np.uint8(4))).astype(np.int32) - 32
    qs = np.stack([q1, q2, q3, q4], axis=2).reshape(n_blocks, 2, 4, 2, 16).astype(np.float32)
    return (qs * sc).reshape(n_blocks, 256) * d


@dataclass(frozen=True)
class GGUFTensorInfo:
    """Metadata descriptor for a tensor entry inside a GGUF file."""

    name: str
    dims: tuple[int, ...]
    ggml_type: int
    offset: int
    nbytes: int

    @property
    def shape_row_major(self) -> tuple[int, ...]:
        """NumPy/PyTorch row-major shape matching reversed GGUF dimension order."""
        return tuple(reversed(self.dims))


class GGUFFile:
    """Read-only memory-mapped GGUF v2/v3 file reader."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._fp = open(self.path, "rb")
        try:
            self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
            self.metadata: dict[str, Any] = {}
            self.tensors: dict[str, GGUFTensorInfo] = {}
            self.version: int = 0
            self.alignment: int = 32
            self.data_offset: int = 0
            self._parse()
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        if hasattr(self, "_mm") and self._mm is not None:
            self._mm.close()
            self._mm = None
        if hasattr(self, "_fp") and self._fp is not None:
            self._fp.close()
            self._fp = None

    def __enter__(self) -> GGUFFile:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _read_u32(self, pos: int) -> tuple[int, int]:
        return struct.unpack_from("<I", self._mm, pos)[0], pos + 4

    def _read_u64(self, pos: int) -> tuple[int, int]:
        return struct.unpack_from("<Q", self._mm, pos)[0], pos + 8

    def _read_str(self, pos: int) -> tuple[str, int]:
        length, pos = self._read_u64(pos)
        raw = self._mm[pos : pos + length]
        return raw.decode("utf-8", errors="replace"), pos + length

    def _read_value(self, vtype: int, pos: int) -> tuple[Any, int]:
        if vtype in _SCALAR_STRUCT_FMTS:
            fmt, size = _SCALAR_STRUCT_FMTS[vtype]
            return struct.unpack_from(fmt, self._mm, pos)[0], pos + size
        if vtype == _GGUF_TYPE_STRING:
            return self._read_str(pos)
        if vtype == _GGUF_TYPE_ARRAY:
            elem_type, pos = self._read_u32(pos)
            length, pos = self._read_u64(pos)
            items = []
            for _ in range(length):
                item, pos = self._read_value(elem_type, pos)
                items.append(item)
            return items, pos
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")

    def _parse(self) -> None:
        pos = 0
        magic, pos = self._read_u32(pos)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic 0x{magic:08x} in {self.path}")
        self.version, pos = self._read_u32(pos)
        if self.version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {self.version}; expected 2 or 3")
        tensor_count, pos = self._read_u64(pos)
        kv_count, pos = self._read_u64(pos)

        for _ in range(kv_count):
            key, pos = self._read_str(pos)
            vtype, pos = self._read_u32(pos)
            val, pos = self._read_value(vtype, pos)
            self.metadata[key] = val

        self.alignment = int(self.metadata.get("general.alignment", 32))
        raw_infos: list[tuple[str, tuple[int, ...], int, int, int]] = []
        for _ in range(tensor_count):
            name, pos = self._read_str(pos)
            n_dims, pos = self._read_u32(pos)
            dims = []
            for _ in range(n_dims):
                d, pos = self._read_u64(pos)
                dims.append(int(d))
            ggml_type, pos = self._read_u32(pos)
            rel_offset, pos = self._read_u64(pos)
            nbytes = _tensor_nbytes(ggml_type, dims)
            raw_infos.append((name, tuple(dims), ggml_type, int(rel_offset), nbytes))

        self.data_offset = _align_up(pos, self.alignment)
        for name, dims, ggml_type, rel_offset, nbytes in raw_infos:
            self.tensors[name] = GGUFTensorInfo(
                name=name,
                dims=dims,
                ggml_type=ggml_type,
                offset=self.data_offset + rel_offset,
                nbytes=nbytes,
            )

    def extract_model_config(self) -> dict[str, Any]:
        """Extract standard Transformer architecture parameters from GGUF metadata."""
        arch = str(self.metadata.get("general.architecture", "qwen2"))
        vocab_tokens = self.metadata.get("tokenizer.ggml.tokens")
        vocab_size = int(self.metadata.get(f"{arch}.vocab_size", len(vocab_tokens) if vocab_tokens else 0))
        hidden_size = int(self.metadata.get(f"{arch}.embedding_length", 0))
        num_heads = int(self.metadata.get(f"{arch}.attention.head_count", 0))
        num_kv_heads = int(self.metadata.get(f"{arch}.attention.head_count_kv", num_heads))
        head_dim = int(self.metadata.get(f"{arch}.attention.key_length", hidden_size // num_heads if num_heads else 0))
        return {
            "architecture": arch,
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "intermediate_size": int(self.metadata.get(f"{arch}.feed_forward_length", 0)),
            "num_hidden_layers": int(self.metadata.get(f"{arch}.block_count", 0)),
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_kv_heads,
            "head_dim": head_dim,
            "rms_norm_eps": float(self.metadata.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)),
            "rope_theta": float(self.metadata.get(f"{arch}.rope.freq_base", 1000000.0)),
            "max_position_embeddings": int(self.metadata.get(f"{arch}.context_length", 32768)),
        }

    def _raw_bytes(self, info: GGUFTensorInfo) -> memoryview:
        return memoryview(self._mm)[info.offset : info.offset + info.nbytes]

    def load_tensor_f32(self, name: str):
        """Load and dequantize tensor ``name`` into a CPU ``torch.float32`` tensor."""
        import torch

        info = self.tensors[name]
        raw = self._raw_bytes(info)
        shape = info.shape_row_major
        if info.ggml_type == GGML_TYPE_F32:
            arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
            return torch.from_numpy(arr)
        if info.ggml_type == GGML_TYPE_F16:
            arr = np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
            return torch.from_numpy(arr)
        if info.ggml_type == GGML_TYPE_Q8_0:
            n_blocks = info.nbytes // 34
            block_view = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 34)
            scales = block_view[:, :2].view(np.float16).astype(np.float32)
            qs = block_view[:, 2:].view(np.int8).astype(np.float32)
            arr = (qs * scales).reshape(shape)
            return torch.from_numpy(np.ascontiguousarray(arr))
        if info.ggml_type == GGML_TYPE_Q4_0:
            n_blocks = info.nbytes // 18
            block_view = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 18)
            scales = block_view[:, :2].view(np.float16).astype(np.float32)
            qs = block_view[:, 2:]
            low = (qs & np.uint8(0x0F)).astype(np.int32) - 8
            high = (qs >> np.uint8(4)).astype(np.int32) - 8
            unpacked = np.concatenate([low, high], axis=1).astype(np.float32)
            arr = (unpacked * scales).reshape(shape)
            return torch.from_numpy(np.ascontiguousarray(arr))
        if info.ggml_type == GGML_TYPE_Q4_K:
            n_blocks = info.nbytes // 144
            arr = _dequant_q4_k_blocks(raw, n_blocks).reshape(shape)
            return torch.from_numpy(np.ascontiguousarray(arr))
        if info.ggml_type == GGML_TYPE_Q5_K:
            n_blocks = info.nbytes // 176
            arr = _dequant_q5_k_blocks(raw, n_blocks).reshape(shape)
            return torch.from_numpy(np.ascontiguousarray(arr))
        if info.ggml_type == GGML_TYPE_Q6_K:
            n_blocks = info.nbytes // 210
            arr = _dequant_q6_k_blocks(raw, n_blocks).reshape(shape)
            return torch.from_numpy(np.ascontiguousarray(arr))
        raise NotImplementedError(f"Unsupported ggml_type={info.ggml_type} for {name}")

    def load_tensor_f16(self, name: str):
        """Load tensor ``name`` as a contiguous CPU ``torch.float16`` tensor."""
        return self.load_tensor_f32(name).half().contiguous()

    def load_linear_w4a16(self, name: str, group_size: int = 32):
        """Load 2D linear weight ``name`` into TileLang W4A16 ``(qweight_uint32, scales_f16)`` of shapes ``(K//8, N)`` & ``(K//g, N)``.

        When the source tensor uses GGML ``Q4_0`` with ``group_size=32``, nibbles and FP16 scales
        are repacked losslessly in-place without intermediate float dequantization/re-quantization.
        """
        import torch

        from tilelang.handoff.quant import pack_w4a16_weights

        info = self.tensors[name]
        if len(info.dims) != 2:
            raise ValueError(f"Expected 2D weight tensor for {name!r}, got dims={info.dims}")
        K, N = int(info.dims[0]), int(info.dims[1])
        if info.ggml_type == GGML_TYPE_Q4_0 and group_size == 32:
            raw = self._raw_bytes(info)
            blocks = np.frombuffer(raw, dtype=np.uint8).reshape(N, K // 32, 18)
            scales_nk = np.ascontiguousarray(blocks[:, :, :2].view(np.float16).reshape(N, K // 32).T)
            qs = blocks[:, :, 2:]  # (N, K // 32, 16)
            low = qs & np.uint8(0x0F)
            high = qs >> np.uint8(4)
            # GGML Q4_0 block stores [0..15] in low nibbles and [16..31] in high nibbles.
            nibbles_kn = np.ascontiguousarray(np.concatenate([low, high], axis=2).reshape(N, K).T)
            nibbles_k8 = nibbles_kn.reshape(K // 8, 8, N).astype(np.uint32)
            packed_np = np.zeros((K // 8, N), dtype=np.uint32)
            for b in range(8):
                packed_np |= nibbles_k8[:, b, :] << np.uint32(b * 4)
            return torch.from_numpy(packed_np), torch.from_numpy(scales_nk)

        # Fallback: load row-major (N, K), transpose to (K, N), and pack via symmetric W4A16.
        w_kn = self.load_tensor_f32(name).T.contiguous()
        return pack_w4a16_weights(w_kn, group_size=group_size)

    def load_linear_w8a16(self, name: str, group_size: int = 32):
        """Load 2D linear weight ``name`` into TileLang W8A16 ``(qweight_int8, scales_f16)`` of shapes ``(K, N)`` & ``(K//g, N)``.

        When the source tensor uses GGML ``Q8_0`` with ``group_size=32``, int8 weights and FP16 scales
        are repacked losslessly without float dequantization/re-quantization.
        """
        import torch

        from tilelang.handoff.quant import pack_w8a16_weights

        info = self.tensors[name]
        if len(info.dims) != 2:
            raise ValueError(f"Expected 2D weight tensor for {name!r}, got dims={info.dims}")
        K, N = int(info.dims[0]), int(info.dims[1])
        if info.ggml_type == GGML_TYPE_Q8_0 and group_size == 32:
            raw = self._raw_bytes(info)
            blocks = np.frombuffer(raw, dtype=np.uint8).reshape(N, K // 32, 34)
            scales_nk = np.ascontiguousarray(blocks[:, :, :2].view(np.float16).reshape(N, K // 32).T)
            qs_kn = np.ascontiguousarray(blocks[:, :, 2:].view(np.int8).reshape(N, K).T)
            return torch.from_numpy(qs_kn), torch.from_numpy(scales_nk)

        w_kn = self.load_tensor_f32(name).T.contiguous()
        return pack_w8a16_weights(w_kn, group_size=group_size)

    def lookup_embedding_f16(self, token_ids: Sequence[int], name: str = "token_embd.weight"):
        """Dequantize only the requested ``token_ids`` rows from a 2D embedding table into ``(len(ids), H)`` float16."""
        import torch

        info = self.tensors[name]
        if len(info.dims) != 2:
            raise ValueError(f"Expected 2D embedding tensor for {name!r}, got dims={info.dims}")
        H, vocab_size = int(info.dims[0]), int(info.dims[1])
        ids = [int(tid) for tid in token_ids]
        for tid in ids:
            if tid < 0 or tid >= vocab_size:
                raise IndexError(f"Token id {tid} out of bounds for embedding table {name!r} with vocab_size={vocab_size}")
        if not ids:
            return torch.empty((0, H), dtype=torch.float16)

        row_bytes = _tensor_nbytes(info.ggml_type, (H,))
        out = np.empty((len(ids), H), dtype=np.float16)
        raw_mv = self._raw_bytes(info)

        if info.ggml_type == GGML_TYPE_F32:
            for i, tid in enumerate(ids):
                sl = raw_mv[tid * row_bytes : (tid + 1) * row_bytes]
                out[i] = np.frombuffer(sl, dtype=np.float32).astype(np.float16)
        elif info.ggml_type == GGML_TYPE_F16:
            for i, tid in enumerate(ids):
                sl = raw_mv[tid * row_bytes : (tid + 1) * row_bytes]
                out[i] = np.frombuffer(sl, dtype=np.float16)
        elif info.ggml_type == GGML_TYPE_Q8_0:
            n_blocks = H // 32
            for i, tid in enumerate(ids):
                sl = raw_mv[tid * row_bytes : (tid + 1) * row_bytes]
                blocks = np.frombuffer(sl, dtype=np.uint8).reshape(n_blocks, 34)
                scales = blocks[:, :2].view(np.float16).astype(np.float32)
                qs = blocks[:, 2:].view(np.int8).astype(np.float32)
                out[i] = (qs * scales).reshape(H).astype(np.float16)
        elif info.ggml_type == GGML_TYPE_Q4_0:
            n_blocks = H // 32
            for i, tid in enumerate(ids):
                sl = raw_mv[tid * row_bytes : (tid + 1) * row_bytes]
                blocks = np.frombuffer(sl, dtype=np.uint8).reshape(n_blocks, 18)
                scales = blocks[:, :2].view(np.float16).astype(np.float32)
                qs = blocks[:, 2:]
                low = (qs & np.uint8(0x0F)).astype(np.int32) - 8
                high = (qs >> np.uint8(4)).astype(np.int32) - 8
                unpacked = np.concatenate([low, high], axis=1).astype(np.float32)
                out[i] = (unpacked * scales).reshape(H).astype(np.float16)
        elif info.ggml_type == GGML_TYPE_Q4_K:
            n_blocks = H // 256
            for i, tid in enumerate(ids):
                sl = raw_mv[tid * row_bytes : (tid + 1) * row_bytes]
                out[i] = _dequant_q4_k_blocks(sl, n_blocks).reshape(H).astype(np.float16)
        elif info.ggml_type == GGML_TYPE_Q5_K:
            n_blocks = H // 256
            for i, tid in enumerate(ids):
                sl = raw_mv[tid * row_bytes : (tid + 1) * row_bytes]
                out[i] = _dequant_q5_k_blocks(sl, n_blocks).reshape(H).astype(np.float16)
        elif info.ggml_type == GGML_TYPE_Q6_K:
            n_blocks = H // 256
            for i, tid in enumerate(ids):
                sl = raw_mv[tid * row_bytes : (tid + 1) * row_bytes]
                out[i] = _dequant_q6_k_blocks(sl, n_blocks).reshape(H).astype(np.float16)
        else:
            raise NotImplementedError(f"Unsupported ggml_type={info.ggml_type} for {name}")

        return torch.from_numpy(np.ascontiguousarray(out))


def _bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


_GPT2_B2U = _bytes_to_unicode()
_GPT2_U2B = {v: k for k, v in _GPT2_B2U.items()}
_PRETOKENIZE_RE = re.compile(r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)| ?[^\s\W0-9_]+| ?[0-9]| ?[^\s\w]+|\s+(?!\S)|\s+""")


class SimpleBPETokenizer:
    """Minimal byte-level BPE tokenizer built directly from GGUF metadata arrays."""

    def __init__(
        self,
        tokens: Sequence[str],
        merges: Sequence[str],
        *,
        bos_id: int | None = None,
        eos_id: int | None = None,
        token_types: Sequence[int] | None = None,
    ) -> None:
        self.id_to_token: list[str] = list(tokens)
        self.token_to_id: dict[str, int] = {tok: idx for idx, tok in enumerate(self.id_to_token)}
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.bpe_ranks: dict[tuple[str, str], int] = {}
        for rank, entry in enumerate(merges):
            parts = entry.split(" ")
            if len(parts) == 2:
                self.bpe_ranks[(parts[0], parts[1])] = rank
        self._special_tokens: set[str] = set()
        if token_types is not None:
            for tok, ttype in zip(self.id_to_token, token_types):
                if ttype in (3, 4):  # GGUF control / user-defined special tokens
                    self._special_tokens.add(tok)
        self._bpe_cache: dict[str, tuple[str, ...]] = {}

    @property
    def stop_token_ids(self) -> set[int]:
        """Return token IDs that should stop autoregressive generation."""
        stops: set[int] = set()
        if self.eos_id is not None:
            stops.add(int(self.eos_id))
        for tok in ("<|im_end|>", "<|endoftext|>"):
            tid = self.token_to_id.get(tok)
            if tid is not None:
                stops.add(int(tid))
        return stops

    @classmethod
    def from_gguf(cls, gguf: GGUFFile) -> SimpleBPETokenizer:
        """Construct a :class:`SimpleBPETokenizer` from a parsed :class:`GGUFFile`."""
        tokens = gguf.metadata.get("tokenizer.ggml.tokens")
        if not tokens:
            raise ValueError(f"GGUF file {gguf.path} has no 'tokenizer.ggml.tokens' metadata")
        merges = gguf.metadata.get("tokenizer.ggml.merges") or []
        token_types = gguf.metadata.get("tokenizer.ggml.token_type")
        bos_id = gguf.metadata.get("tokenizer.ggml.bos_token_id")
        eos_id = gguf.metadata.get("tokenizer.ggml.eos_token_id")
        return cls(
            tokens=tokens,
            merges=merges,
            bos_id=int(bos_id) if bos_id is not None else None,
            eos_id=int(eos_id) if eos_id is not None else None,
            token_types=token_types,
        )

    def _bpe(self, token: str) -> tuple[str, ...]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = tuple(token)
        if len(word) <= 1:
            self._bpe_cache[token] = word
            return word

        while True:
            best_pair: tuple[str, str] | None = None
            best_rank = float("inf")
            for a, b in zip(word, word[1:]):
                rank = self.bpe_ranks.get((a, b))
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = (a, b)
            if best_pair is None:
                break
            first, second = best_pair
            merged: list[str] = []
            i = 0
            while i < len(word):
                if i + 1 < len(word) and word[i] == first and word[i + 1] == second:
                    merged.append(first + second)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            word = tuple(merged)
            if len(word) == 1:
                break

        self._bpe_cache[token] = word
        return word

    def encode(self, text: str, *, add_bos: bool = False) -> list[int]:
        """Encode ``text`` into integer token IDs."""
        ids: list[int] = []
        if add_bos and self.bos_id is not None:
            ids.append(self.bos_id)

        if self._special_tokens:
            ordered = sorted(self._special_tokens, key=len, reverse=True)
            special_re = re.compile("(" + "|".join(re.escape(s) for s in ordered) + ")")
            segments = special_re.split(text)
        else:
            segments = [text]

        for seg in segments:
            if not seg:
                continue
            if seg in self._special_tokens:
                tok_id = self.token_to_id.get(seg)
                if tok_id is not None:
                    ids.append(tok_id)
                continue
            for piece in _PRETOKENIZE_RE.findall(seg):
                byte_str = "".join(_GPT2_B2U[b] for b in piece.encode("utf-8"))
                for bpe_tok in self._bpe(byte_str):
                    if bpe_tok in self.token_to_id:
                        ids.append(self.token_to_id[bpe_tok])
                    else:
                        # Byte-level fallback if individual characters exist in vocab.
                        for ch in bpe_tok:
                            if ch in self.token_to_id:
                                ids.append(self.token_to_id[ch])
        return ids

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        """Decode integer token IDs back into a UTF-8 Python string."""
        raw_bytes = bytearray()
        chunks: list[str] = []

        def _flush_bytes() -> None:
            if raw_bytes:
                chunks.append(bytes(raw_bytes).decode("utf-8", errors="replace"))
                raw_bytes.clear()

        for tid in ids:
            idx = int(tid)
            if idx < 0 or idx >= len(self.id_to_token):
                continue
            tok = self.id_to_token[idx]
            if tok in self._special_tokens:
                if skip_special_tokens:
                    continue
                _flush_bytes()
                chunks.append(tok)
                continue
            if all(ch in _GPT2_U2B for ch in tok):
                for ch in tok:
                    raw_bytes.append(_GPT2_U2B[ch])
            else:
                _flush_bytes()
                chunks.append(tok)
        _flush_bytes()
        return "".join(chunks)


def encode_q4_0_blocks(arr: np.ndarray) -> bytes:
    """Encode a 2D float32 array ``(N, K)`` (``K % 32 == 0``) into raw GGML ``Q4_0`` bytes."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if f32.ndim != 2 or f32.shape[1] % 32 != 0:
        raise ValueError(f"Q4_0 encoding requires 2D (N, K) with K % 32 == 0, got {f32.shape}")
    N, K = f32.shape
    blocks = f32.reshape(N, K // 32, 32)
    abs_max = np.abs(blocks).max(axis=2, keepdims=True)
    scales_f16 = (abs_max / 7.0).astype(np.float16)
    safe_s = scales_f16.astype(np.float32)
    safe_s = np.where(safe_s > 0.0, safe_s, 1.0)
    q = np.clip(np.round(blocks / safe_s), -8, 7).astype(np.int32) + 8
    qs = (q[:, :, :16] | (q[:, :, 16:] << 4)).astype(np.uint8)
    out = np.empty((N, K // 32, 18), dtype=np.uint8)
    out[:, :, :2] = scales_f16.reshape(N, K // 32, 1).view(np.uint8)
    out[:, :, 2:] = qs
    return out.tobytes()


def encode_q4_k_blocks(arr: np.ndarray) -> bytes:
    """Encode a 2D float32 array ``(N, K)`` (``K % 256 == 0``) into raw GGML ``Q4_K`` super-blocks."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if f32.ndim != 2 or f32.shape[1] % 256 != 0:
        raise ValueError(f"Q4_K encoding requires 2D (N, K) with K % 256 == 0, got {f32.shape}")
    N, K = f32.shape
    n_blocks = N * (K // 256)
    sub = f32.reshape(n_blocks, 8, 32)
    sub_min = np.minimum(sub.min(axis=2), 0.0)
    sub_max = sub.max(axis=2)
    sub_scale = np.maximum(sub_max - sub_min, 0.0) / 15.0
    sub_m = -sub_min

    d_f16 = (sub_scale.max(axis=1) / 63.0).astype(np.float16)
    dmin_f16 = (sub_m.max(axis=1) / 63.0).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)[:, None]
    dmin_f32 = dmin_f16.astype(np.float32)[:, None]

    sc_u8 = np.where(d_f32 > 0.0, np.clip(np.round(sub_scale / np.where(d_f32 > 0.0, d_f32, 1.0)), 0, 63), 0).astype(np.uint8)
    m_u8 = np.where(dmin_f32 > 0.0, np.clip(np.round(sub_m / np.where(dmin_f32 > 0.0, dmin_f32, 1.0)), 0, 63), 0).astype(np.uint8)

    eff_d = (d_f32 * sc_u8.astype(np.float32))[:, :, None]
    eff_m = (dmin_f32 * m_u8.astype(np.float32))[:, :, None]
    safe_d = np.where(eff_d > 0.0, eff_d, 1.0)
    q = np.where(eff_d > 0.0, np.clip(np.round((sub + eff_m) / safe_d), 0, 15), 0).astype(np.uint8)
    q_pairs = q.reshape(n_blocks, 4, 2, 32)
    qs = (q_pairs[:, :, 0, :] | (q_pairs[:, :, 1, :] << np.uint8(4))).reshape(n_blocks, 128)

    out = np.empty((n_blocks, 144), dtype=np.uint8)
    out[:, 0:2] = d_f16.reshape(n_blocks, 1).view(np.uint8)
    out[:, 2:4] = dmin_f16.reshape(n_blocks, 1).view(np.uint8)
    out[:, 4:16] = _pack_k4_scales_mins(sc_u8, m_u8)
    out[:, 16:144] = qs
    return out.tobytes()


def encode_q5_k_blocks(arr: np.ndarray) -> bytes:
    """Encode a 2D float32 array ``(N, K)`` (``K % 256 == 0``) into raw GGML ``Q5_K`` super-blocks."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if f32.ndim != 2 or f32.shape[1] % 256 != 0:
        raise ValueError(f"Q5_K encoding requires 2D (N, K) with K % 256 == 0, got {f32.shape}")
    N, K = f32.shape
    n_blocks = N * (K // 256)
    sub = f32.reshape(n_blocks, 8, 32)
    sub_min = np.minimum(sub.min(axis=2), 0.0)
    sub_max = sub.max(axis=2)
    sub_scale = np.maximum(sub_max - sub_min, 0.0) / 31.0
    sub_m = -sub_min

    d_f16 = (sub_scale.max(axis=1) / 63.0).astype(np.float16)
    dmin_f16 = (sub_m.max(axis=1) / 63.0).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)[:, None]
    dmin_f32 = dmin_f16.astype(np.float32)[:, None]

    sc_u8 = np.where(d_f32 > 0.0, np.clip(np.round(sub_scale / np.where(d_f32 > 0.0, d_f32, 1.0)), 0, 63), 0).astype(np.uint8)
    m_u8 = np.where(dmin_f32 > 0.0, np.clip(np.round(sub_m / np.where(dmin_f32 > 0.0, dmin_f32, 1.0)), 0, 63), 0).astype(np.uint8)

    eff_d = (d_f32 * sc_u8.astype(np.float32))[:, :, None]
    eff_m = (dmin_f32 * m_u8.astype(np.float32))[:, :, None]
    safe_d = np.where(eff_d > 0.0, eff_d, 1.0)
    q = np.where(eff_d > 0.0, np.clip(np.round((sub + eff_m) / safe_d), 0, 31), 0).astype(np.uint8)
    lo = (q & np.uint8(0x0F)).reshape(n_blocks, 4, 2, 32)
    qs = (lo[:, :, 0, :] | (lo[:, :, 1, :] << np.uint8(4))).reshape(n_blocks, 128)
    hi_bits = (q >> np.uint8(4)) & np.uint8(1)
    qh = np.zeros((n_blocks, 32), dtype=np.uint8)
    for s in range(8):
        qh |= hi_bits[:, s, :] << np.uint8(s)

    out = np.empty((n_blocks, 176), dtype=np.uint8)
    out[:, 0:2] = d_f16.reshape(n_blocks, 1).view(np.uint8)
    out[:, 2:4] = dmin_f16.reshape(n_blocks, 1).view(np.uint8)
    out[:, 4:16] = _pack_k4_scales_mins(sc_u8, m_u8)
    out[:, 16:48] = qh
    out[:, 48:176] = qs
    return out.tobytes()


def encode_q8_0_blocks(arr: np.ndarray) -> bytes:
    """Encode a 2D float32 array ``(N, K)`` (``K % 32 == 0``) into raw GGML ``Q8_0`` bytes."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if f32.ndim != 2 or f32.shape[1] % 32 != 0:
        raise ValueError(f"Q8_0 encoding requires 2D (N, K) with K % 32 == 0, got {f32.shape}")
    N, K = f32.shape
    blocks = f32.reshape(N, K // 32, 32)
    abs_max = np.abs(blocks).max(axis=2, keepdims=True)
    scales_f16 = (abs_max / 127.0).astype(np.float16)
    safe_s = scales_f16.astype(np.float32)
    safe_s = np.where(safe_s > 0.0, safe_s, 1.0)
    qs = np.clip(np.round(blocks / safe_s), -127, 127).astype(np.int8)
    out = np.empty((N, K // 32, 34), dtype=np.uint8)
    out[:, :, :2] = scales_f16.reshape(N, K // 32, 1).view(np.uint8)
    out[:, :, 2:] = qs.view(np.uint8)
    return out.tobytes()


def _infer_gguf_value_type(val: Any) -> int:
    if isinstance(val, bool):
        return _GGUF_TYPE_BOOL
    if isinstance(val, int):
        return _GGUF_TYPE_INT32 if -(1 << 31) <= val < (1 << 31) else _GGUF_TYPE_INT64
    if isinstance(val, float):
        return _GGUF_TYPE_FLOAT32
    if isinstance(val, str):
        return _GGUF_TYPE_STRING
    if isinstance(val, (list, tuple)):
        return _GGUF_TYPE_ARRAY
    raise TypeError(f"Unsupported GGUF metadata value type: {type(val)}")


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_gguf_value(vtype: int, val: Any) -> bytes:
    if vtype == _GGUF_TYPE_STRING:
        return _pack_gguf_str(str(val))
    if vtype == _GGUF_TYPE_ARRAY:
        items = list(val)
        elem_type = _infer_gguf_value_type(items[0]) if items else _GGUF_TYPE_STRING
        chunks = [struct.pack("<IQ", elem_type, len(items))]
        for item in items:
            chunks.append(_pack_gguf_value(elem_type, item))
        return b"".join(chunks)
    fmt, _ = _SCALAR_STRUCT_FMTS[vtype]
    return struct.pack(fmt, val)


def write_synthetic_gguf(
    path: str | Path,
    metadata: Mapping[str, Any],
    tensors: Mapping[str, Any],
    *,
    alignment: int = 32,
) -> Path:
    """Write a valid GGUF v3 file for deterministic tests and offline benchmarks."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    meta_items = dict(metadata)
    meta_items.setdefault("general.alignment", int(alignment))
    align = int(meta_items["general.alignment"])

    tensor_entries: list[tuple[str, tuple[int, ...], int, int, bytes]] = []
    cur_data_off = 0
    for name, spec in tensors.items():
        if isinstance(spec, Mapping):
            arr = spec["data"]
            if hasattr(arr, "detach"):
                arr = arr.detach().cpu().numpy()
            arr = np.asarray(arr)
            type_name = str(spec.get("ggml_type", "F16" if arr.dtype == np.float16 else "F32"))
            gtype = _GGML_TYPE_NAME_TO_ID[type_name]
            dims = tuple(int(d) for d in (spec.get("dims") or tuple(reversed(arr.shape))))
        else:
            arr = spec.detach().cpu().numpy() if hasattr(spec, "detach") else np.asarray(spec)
            if arr.dtype == np.float16:
                gtype = GGML_TYPE_F16
            else:
                gtype = GGML_TYPE_F32
            dims = tuple(int(d) for d in reversed(arr.shape))

        if gtype == GGML_TYPE_F32:
            raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        elif gtype == GGML_TYPE_F16:
            raw = np.ascontiguousarray(arr, dtype=np.float16).tobytes()
        elif gtype == GGML_TYPE_Q4_0:
            raw = encode_q4_0_blocks(np.asarray(arr, dtype=np.float32))
        elif gtype == GGML_TYPE_Q8_0:
            raw = encode_q8_0_blocks(np.asarray(arr, dtype=np.float32))
        elif gtype == GGML_TYPE_Q4_K:
            raw = encode_q4_k_blocks(np.asarray(arr, dtype=np.float32))
        elif gtype == GGML_TYPE_Q5_K:
            raw = encode_q5_k_blocks(np.asarray(arr, dtype=np.float32))
        else:
            raise ValueError(f"Unsupported synthetic ggml_type={gtype}")

        aligned_off = _align_up(cur_data_off, align)
        tensor_entries.append((name, dims, gtype, aligned_off, raw))
        cur_data_off = aligned_off + len(raw)

    header = bytearray()
    header += struct.pack("<IIQQ", GGUF_MAGIC, 3, len(tensor_entries), len(meta_items))
    for k, v in meta_items.items():
        header += _pack_gguf_str(str(k))
        vtype = _infer_gguf_value_type(v)
        header += struct.pack("<I", vtype)
        header += _pack_gguf_value(vtype, v)

    for name, dims, gtype, rel_off, _ in tensor_entries:
        header += _pack_gguf_str(name)
        header += struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", int(d))
        header += struct.pack("<IQ", gtype, rel_off)

    data_start = _align_up(len(header), align)
    with open(out_path, "wb") as f:
        f.write(header)
        if data_start > len(header):
            f.write(b"\x00" * (data_start - len(header)))
        written = 0
        for _, _, _, rel_off, raw in tensor_entries:
            if rel_off > written:
                f.write(b"\x00" * (rel_off - written))
                written = rel_off
            f.write(raw)
            written += len(raw)
    return out_path


def default_qwen25_gguf_path(size: str = "0.5b") -> Path:
    """Return the default HuggingFace cache path for a preset Qwen2.5-Instruct Q4_0 GGUF model."""
    key = size.lower().strip()
    if key not in QWEN25_GGUF_PRESETS:
        raise ValueError(f"Unknown Qwen2.5 GGUF preset {size!r}; expected one of {sorted(QWEN25_GGUF_PRESETS)}")
    preset = QWEN25_GGUF_PRESETS[key]
    repo_dir = f"models--{preset['repo'].replace('/', '--')}"
    return Path.home() / ".cache" / "huggingface" / "hub" / repo_dir / preset["filename"]


def download_qwen25_gguf(size: str = "0.5b", dest_path: Path | None = None) -> Path:
    """Download a preset Qwen2.5-Instruct Q4_0 GGUF model (0.5b / 1.5b / 3b) into the HF cache."""
    key = size.lower().strip()
    if key not in QWEN25_GGUF_PRESETS:
        raise ValueError(f"Unknown Qwen2.5 GGUF preset {size!r}; expected one of {sorted(QWEN25_GGUF_PRESETS)}")
    preset = QWEN25_GGUF_PRESETS[key]
    target = Path(dest_path) if dest_path is not None else default_qwen25_gguf_path(key)
    if target.exists() and target.stat().st_size > int(preset["min_bytes"]):
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".gguf.part")
    repo = preset["repo"]
    filename = preset["filename"]
    urls = (
        f"https://huggingface.co/{repo}/resolve/main/{filename}",
        f"https://hf-mirror.com/{repo}/resolve/main/{filename}",
    )
    last_err: Exception | None = None
    for url in urls:
        try:
            print(f"Downloading {filename} from {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "tilelang-handoff/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_path, "wb") as out_f:
                total = int(resp.headers.get("Content-Length") or 0)
                downloaded = 0
                next_report = 50 * 1024 * 1024
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    downloaded += len(chunk)
                    if downloaded >= next_report:
                        pct = f" ({100.0 * downloaded / total:.1f}%)" if total > 0 else ""
                        print(f"  downloaded {downloaded / (1024 * 1024):.1f} MB{pct}")
                        next_report += 50 * 1024 * 1024
            tmp_path.replace(target)
            print(f"Saved GGUF model to {target} ({target.stat().st_size / (1024 * 1024):.1f} MB)")
            return target
        except Exception as exc:
            last_err = exc
            if tmp_path.exists():
                tmp_path.unlink()
    raise RuntimeError(f"Failed to download {filename} from all mirrors: {last_err}") from last_err
