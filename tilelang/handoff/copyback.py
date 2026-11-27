"""Staging DMA and disjoint tile copyback helpers for CPU -> Vulkan handoff."""

from __future__ import annotations

import ctypes
from collections.abc import Callable, Sequence
from typing import Any

from tilelang import tvm

from .analysis import OutputTileSpec


def slab_elem_range(spec: OutputTileSpec, pid: int) -> tuple[int, int]:
    """Return the half-open flattened element range ``[s0, s1)`` for slab tile ``pid``."""
    assert spec.tile_n is not None and spec.slab_dim_extent is not None and spec.slab_inner_elems is not None
    outer = pid // spec.gx
    bx = pid % spec.gx
    dim_ext = spec.slab_dim_extent
    inner = spec.slab_inner_elems
    step = spec.tile_n
    s0 = (outer * dim_ext + min(bx * step, dim_ext)) * inner
    s1 = (outer * dim_ext + min((bx + 1) * step, dim_ext)) * inner
    return s0, s1


def copy_host_to_vulkan(vk_tensor: Any, cpu_tensor: Any, nbytes: int | None = None) -> None:
    """Copy bytes from a contiguous CPU tensor into a Vulkan ``TVMTensor``."""
    byte_count = int(cpu_tensor.numel() * cpu_tensor.element_size()) if nbytes is None else int(nbytes)
    if byte_count > 0:
        tvm.runtime._ffi_api.TVMTensorCopyFromBytes(
            vk_tensor,
            ctypes.c_void_p(cpu_tensor.data_ptr()),
            byte_count,
        )


def copy_vulkan_to_host(vk_tensor: Any, host_ptr: int, nbytes: int) -> None:
    """Copy ``nbytes`` from a Vulkan ``TVMTensor`` (or view) to ``host_ptr``."""
    if nbytes > 0:
        tvm.runtime._ffi_api.TVMTensorCopyToBytes(
            vk_tensor,
            ctypes.c_void_p(host_ptr),
            int(nbytes),
        )


def _copyback_elem_range(
    spec: OutputTileSpec,
    cpu_tensor: Any,
    vk_tensor: Any,
    s0: int,
    s1: int,
) -> None:
    if s1 <= s0:
        return
    off = s0 * spec.itemsize
    view = vk_tensor._create_view((s1 - s0,), spec.dtype, off)
    copy_vulkan_to_host(view, cpu_tensor.data_ptr() + off, (s1 - s0) * spec.itemsize)


def copyback_output_tail(
    spec: OutputTileSpec,
    cpu_tensor: Any,
    vk_tensor: Any,
    k: int,
    total_tiles: int,
    get_band_staging: Callable[[tuple[int, int], Any], Any],
) -> None:
    """Copy only GPU-written regions ``[k, total_tiles)`` back to ``cpu_tensor``."""
    if k >= total_tiles or spec.total_bytes == 0:
        return

    if k <= 0 or spec.mode == "full":
        if 0 < k < total_tiles and spec.mode == "full":
            raise RuntimeError(
                f"Output buffer {spec.name!r} uses non-disjoint or unsupported tile indexing ({spec.mode}); "
                "cannot safely perform partial CPU/GPU merge without clobbering CPU-completed tiles"
            )
        copy_vulkan_to_host(vk_tensor, cpu_tensor.data_ptr(), spec.total_bytes)
        return

    if spec.mode == "linear_1d":
        assert spec.tile_n is not None
        elem_start = min(k * spec.tile_n, spec.shape[0])
        if elem_start >= spec.shape[0]:
            return
        byte_offset = elem_start * spec.itemsize
        nbytes = spec.total_bytes - byte_offset
        view = vk_tensor._create_view((spec.shape[0] - elem_start,), spec.dtype, byte_offset)
        copy_vulkan_to_host(view, cpu_tensor.data_ptr() + byte_offset, nbytes)
        return

    if spec.mode == "contiguous_slabs":
        elem_start, _ = slab_elem_range(spec, k)
        total_elems = spec.total_bytes // spec.itemsize
        if elem_start >= total_elems:
            return
        byte_offset = elem_start * spec.itemsize
        nbytes = spec.total_bytes - byte_offset
        view = vk_tensor._create_view((total_elems - elem_start,), spec.dtype, byte_offset)
        copy_vulkan_to_host(view, cpu_tensor.data_ptr() + byte_offset, nbytes)
        return

    # spec.mode == "row_major_2d"
    assert spec.tile_m is not None and spec.tile_n is not None
    rows, cols = spec.shape
    gx = spec.gx
    r0 = k // gx
    c0 = k % gx
    row_start = min(r0 * spec.tile_m, rows)
    if row_start >= rows:
        return
    row_stride_bytes = cols * spec.itemsize

    if c0 == 0:
        tail_rows = rows - row_start
        byte_offset = row_start * row_stride_bytes
        nbytes = tail_rows * row_stride_bytes
        view = vk_tensor._create_view((tail_rows, cols), spec.dtype, byte_offset)
        copy_vulkan_to_host(view, cpu_tensor.data_ptr() + byte_offset, nbytes)
        return

    row_end = min((r0 + 1) * spec.tile_m, rows)
    band_rows = row_end - row_start
    col_start = c0 * spec.tile_n

    # Copy the split row-band once into a small host staging buffer and slice only
    # columns >= col_start so CPU-completed columns [0, col_start) remain intact.
    if band_rows > 0 and col_start < cols:
        band_offset = row_start * row_stride_bytes
        band_bytes = band_rows * row_stride_bytes
        band_view = vk_tensor._create_view((band_rows, cols), spec.dtype, band_offset)
        band_buf = get_band_staging((band_rows, cols), cpu_tensor.dtype)
        copy_vulkan_to_host(band_view, band_buf.data_ptr(), band_bytes)
        cpu_tensor[row_start:row_end, col_start:cols].copy_(band_buf[:, col_start:cols])

    if row_end < rows:
        tail_rows = rows - row_end
        tail_offset = row_end * row_stride_bytes
        tail_bytes = tail_rows * row_stride_bytes
        tail_view = vk_tensor._create_view((tail_rows, cols), spec.dtype, tail_offset)
        copy_vulkan_to_host(tail_view, cpu_tensor.data_ptr() + tail_offset, tail_bytes)


def copyback_scattered_tiles(
    spec: OutputTileSpec,
    cpu_tensor: Any,
    vk_tensor: Any,
    resume_pids: Sequence[int],
    tail_start: int,
    total_tiles: int,
    get_band_staging: Callable[[tuple[int, int], Any], Any],
) -> None:
    """Copy scattered GPU-resumed tiles and contiguous tail back without clobbering CPU tiles."""
    if spec.total_bytes == 0:
        return

    if tail_start <= 0 and not resume_pids:
        copy_vulkan_to_host(vk_tensor, cpu_tensor.data_ptr(), spec.total_bytes)
        return

    if spec.mode == "full":
        raise RuntimeError(
            f"Output buffer {spec.name!r} uses non-disjoint or unsupported tile indexing ({spec.mode}); "
            "multi-core K-loop staging handoff requires use_uma=True or disjoint tiled outputs"
        )

    if spec.mode in ("linear_1d", "contiguous_slabs"):
        elems_total = spec.shape[0]
        for pid in resume_pids:
            if pid < 0 or pid >= total_tiles or pid >= tail_start:
                continue
            if spec.mode == "linear_1d":
                assert spec.tile_n is not None
                s0 = pid * spec.tile_n
                s1 = min((pid + 1) * spec.tile_n, elems_total)
            else:
                s0, s1 = slab_elem_range(spec, pid)
            _copyback_elem_range(spec, cpu_tensor, vk_tensor, s0, s1)
        copyback_output_tail(
            spec=spec,
            cpu_tensor=cpu_tensor,
            vk_tensor=vk_tensor,
            k=tail_start,
            total_tiles=total_tiles,
            get_band_staging=get_band_staging,
        )
        return

    # spec.mode == "row_major_2d"
    assert spec.tile_m is not None and spec.tile_n is not None
    rows, cols = spec.shape
    gx = spec.gx
    row_stride_bytes = cols * spec.itemsize

    by_row: dict[int, list[int]] = {}
    for pid in resume_pids:
        if 0 <= pid < total_tiles and pid < tail_start:
            by_row.setdefault(pid // gx, []).append(pid % gx)

    for r, col_tiles in by_row.items():
        row_start = min(r * spec.tile_m, rows)
        row_end = min((r + 1) * spec.tile_m, rows)
        band_rows = row_end - row_start
        if band_rows <= 0:
            continue
        band_offset = row_start * row_stride_bytes
        band_bytes = band_rows * row_stride_bytes
        band_view = vk_tensor._create_view((band_rows, cols), spec.dtype, band_offset)
        band_buf = get_band_staging((band_rows, cols), cpu_tensor.dtype)
        copy_vulkan_to_host(band_view, band_buf.data_ptr(), band_bytes)
        for c in col_tiles:
            col_start = min(c * spec.tile_n, cols)
            col_end = min((c + 1) * spec.tile_n, cols)
            if col_end > col_start:
                cpu_tensor[row_start:row_end, col_start:col_end].copy_(band_buf[:, col_start:col_end])

    copyback_output_tail(
        spec=spec,
        cpu_tensor=cpu_tensor,
        vk_tensor=vk_tensor,
        k=tail_start,
        total_tiles=total_tiles,
        get_band_staging=get_band_staging,
    )
