"""Real cross-process GPU (Metal/MPS and Vulkan) and OS CPU interference generators."""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import threading
import time
from typing import Any


def has_mps_gpu() -> bool:
    """Return True if PyTorch Metal/MPS backend is available on this host."""
    try:
        import torch

        return bool(torch.backends.mps.is_available())
    except Exception:
        return False


_COMMON_WORKER_CONTROL = """
import sys, threading
_active = threading.Event()
_stop = threading.Event()

def _stdin_loop():
    for line in sys.stdin:
        cmd = line.strip()
        if cmd == "ON":
            _active.set()
        elif cmd == "OFF":
            _active.clear()
        elif cmd == "QUIT":
            _stop.set()
            _active.set()
            return
    _stop.set()
    _active.set()

_ctl = threading.Thread(target=_stdin_loop, daemon=True)
_ctl.start()
"""

_MPS_WORKER_SRC = (
    _COMMON_WORKER_CONTROL
    + """
import torch
dim = int(sys.argv[1])
iters = int(sys.argv[2])
dev = torch.device("mps")
a = torch.randn((dim, dim), dtype=torch.float16, device=dev)
b = torch.randn((dim, dim), dtype=torch.float16, device=dev)
c = torch.mm(a, b)
torch.mps.synchronize()
print("READY", flush=True)
while not _stop.is_set():
    if _active.is_set():
        for _ in range(iters):
            c = torch.mm(a, b)
        torch.mps.synchronize()
    else:
        _active.wait(timeout=0.01)
"""
)

_VULKAN_WORKER_SRC = (
    _COMMON_WORKER_CONTROL
    + """
import tilelang
from tilelang import tvm
import tilelang.language as T

N = int(sys.argv[1])
iters = int(sys.argv[2])

@T.prim_func
def bg_vk_gemm(
    A: T.Tensor((N, N), "float16"),
    B: T.Tensor((N, N), "float16"),
    C: T.Tensor((N, N), "float16"),
):
    with T.Kernel(T.ceildiv(N, 64), T.ceildiv(N, 64), threads=128) as (bx, by):
        A_s = T.alloc_shared((64, 32), "float16")
        B_s = T.alloc_shared((32, 64), "float16")
        C_l = T.alloc_fragment((64, 64), "float32")
        T.clear(C_l)
        for ko in T.Pipelined(T.ceildiv(N, 32), num_stages=0):
            T.copy(A[by * 64, ko * 32], A_s)
            T.copy(B[ko * 32, bx * 64], B_s)
            T.gemm(A_s, B_s, C_l)
        T.copy(C_l, C[by * 64, bx * 64])

kern = tilelang.compile(bg_vk_gemm, out_idx=None, target="vulkan", execution_backend="tvm_ffi")
dev = tvm.vulkan(0)
a = tvm.runtime.empty((N, N), "float16", dev)
b = tvm.runtime.empty((N, N), "float16", dev)
c = tvm.runtime.empty((N, N), "float16", dev)
kern(a, b, c)
dev.sync()
print("READY", flush=True)
while not _stop.is_set():
    if _active.is_set():
        for _ in range(iters):
            kern(a, b, c)
        dev.sync()
    else:
        _active.wait(timeout=0.01)
"""
)

_CPU_WORKER_SRC = (
    _COMMON_WORKER_CONTROL
    + """
import torch
torch.set_num_threads(1)
dim = int(sys.argv[1])
a = torch.randn((dim, dim), dtype=torch.float32)
b = torch.randn((dim, dim), dtype=torch.float32)
c = torch.empty((dim, dim), dtype=torch.float32)
torch.mm(a, b, out=c)
print("READY", flush=True)
while not _stop.is_set():
    if _active.is_set():
        torch.mm(a, b, out=c)
    else:
        _active.wait(timeout=0.01)
"""
)


class _SubprocessLoadBase:
    """Leak-free cross-process load generator with instant ON/OFF stdin control and optional bursting."""

    def __init__(
        self,
        *,
        worker_src: str,
        worker_args: tuple[Any, ...],
        num_workers: int,
        burst_on_ms: float = 0.0,
        burst_off_ms: float = 0.0,
        start_active: bool = True,
    ) -> None:
        self._worker_src = worker_src
        self._worker_args = [str(a) for a in worker_args]
        self.num_workers = max(1, int(num_workers))
        self.burst_on_ms = float(burst_on_ms)
        self.burst_off_ms = float(burst_off_ms)
        self.start_active = bool(start_active)

        self._procs: list[subprocess.Popen[str]] = []
        self._io_lock = threading.Lock()
        self._desired_active = False
        self._stop_ctrl = threading.Event()
        self._ctrl_thread: threading.Thread | None = None

    def _send_all(self, cmd: str) -> None:
        line = cmd + "\n"
        with self._io_lock:
            for p in self._procs:
                if p.poll() is None and p.stdin is not None:
                    try:
                        p.stdin.write(line)
                        p.stdin.flush()
                    except OSError:
                        pass

    def _burst_loop(self) -> None:
        while not self._stop_ctrl.is_set():
            if not self._desired_active:
                self._stop_ctrl.wait(timeout=0.005)
                continue
            self._send_all("ON")
            if self._stop_ctrl.wait(timeout=self.burst_on_ms / 1000.0):
                break
            if not self._desired_active:
                self._send_all("OFF")
                continue
            self._send_all("OFF")
            if self._stop_ctrl.wait(timeout=self.burst_off_ms / 1000.0):
                break

    def start(self) -> _SubprocessLoadBase:
        if self._procs:
            return self
        env = os.environ.copy()
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        for _ in range(self.num_workers):
            proc = subprocess.Popen(
                [sys.executable, "-c", self._worker_src, *self._worker_args],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                bufsize=1,
                env=env,
            )
            self._procs.append(proc)

        for proc in self._procs:
            assert proc.stdout is not None
            seen_lines: list[str] = []
            ready = ""
            while True:
                raw_line = proc.stdout.readline()
                if not raw_line:
                    break
                stripped = raw_line.strip()
                if stripped == "READY":
                    ready = "READY"
                    break
                if stripped:
                    seen_lines.append(stripped)
            if ready != "READY":
                self.stop()
                tail = " | ".join(seen_lines[-4:])
                raise RuntimeError(f"Background interference worker failed to initialize (tail={tail!r})")

        if self.burst_on_ms > 0.0 and self.burst_off_ms > 0.0:
            self._desired_active = self.start_active
            self._ctrl_thread = threading.Thread(target=self._burst_loop, daemon=True)
            self._ctrl_thread.start()
        if self.start_active:
            self.set_active(True, settle_s=0.05)
        return self

    def set_active(self, active: bool, *, settle_s: float = 0.0) -> None:
        self._desired_active = bool(active)
        self._send_all("ON" if active else "OFF")
        if settle_s > 0.0:
            time.sleep(settle_s)

    def stop(self) -> None:
        self._desired_active = False
        self._stop_ctrl.set()
        if self._ctrl_thread is not None:
            self._ctrl_thread.join(timeout=2.0)
            self._ctrl_thread = None
        self._send_all("QUIT")
        for proc in self._procs:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except OSError:
                pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
            if proc.stdout is not None:
                with contextlib.suppress(OSError):
                    proc.stdout.close()
        self._procs.clear()

    def __enter__(self) -> _SubprocessLoadBase:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()


class RealMPSGpuLoad(_SubprocessLoadBase):
    """Cross-process Metal/MPS GPU compute contention generator."""

    def __init__(
        self,
        *,
        num_workers: int = 2,
        dim: int = 4096,
        iters_per_sync: int = 4,
        burst_on_ms: float = 0.0,
        burst_off_ms: float = 0.0,
        start_active: bool = True,
    ) -> None:
        if not has_mps_gpu():
            raise RuntimeError("PyTorch MPS GPU backend is not available on this machine")
        super().__init__(
            worker_src=_MPS_WORKER_SRC,
            worker_args=(int(dim), int(iters_per_sync)),
            num_workers=num_workers,
            burst_on_ms=burst_on_ms,
            burst_off_ms=burst_off_ms,
            start_active=start_active,
        )


class RealVulkanGpuLoad(_SubprocessLoadBase):
    """Cross-process TileLang Vulkan compute contention generator."""

    def __init__(
        self,
        *,
        num_workers: int = 2,
        dim: int = 2048,
        iters_per_sync: int = 3,
        burst_on_ms: float = 0.0,
        burst_off_ms: float = 0.0,
        start_active: bool = True,
    ) -> None:
        super().__init__(
            worker_src=_VULKAN_WORKER_SRC,
            worker_args=(int(dim), int(iters_per_sync)),
            num_workers=num_workers,
            burst_on_ms=burst_on_ms,
            burst_off_ms=burst_off_ms,
            start_active=start_active,
        )


class RealOSCpuLoad(_SubprocessLoadBase):
    """Cross-process OS CPU oversubscription load generator with instant ON/OFF control."""

    def __init__(
        self,
        *,
        num_workers: int | None = None,
        dim: int = 384,
        burst_on_ms: float = 25.0,
        burst_off_ms: float = 5.0,
        start_active: bool = True,
    ) -> None:
        workers = max(1, int(num_workers or os.cpu_count() or 4))
        super().__init__(
            worker_src=_CPU_WORKER_SRC,
            worker_args=(int(dim),),
            num_workers=workers,
            burst_on_ms=burst_on_ms,
            burst_off_ms=burst_off_ms,
            start_active=start_active,
        )
