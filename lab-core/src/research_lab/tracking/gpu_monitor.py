"""Background GPU utilisation sampler via nvidia-smi (no extra deps). Silent no-op without a GPU."""

from __future__ import annotations

import shutil
import subprocess
import threading


class GpuMonitor:
    def __init__(self, interval_s: float = 2.0):
        self.interval_s = interval_s
        self.samples: list[tuple[float, float]] = []  # (util %, mem MiB)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _poll(self) -> None:
        cmd = ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits", "-i", "0"]
        while not self._stop.wait(self.interval_s):
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=True).stdout
                util, mem = (float(x) for x in out.strip().split(","))
                self.samples.append((util, mem))
            except (OSError, subprocess.SubprocessError, ValueError):
                return

    def __enter__(self) -> GpuMonitor:
        if shutil.which("nvidia-smi"):
            self._thread = threading.Thread(target=self._poll, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)

    def summary(self) -> dict:
        if not self.samples:
            return {"gpu_util_mean_pct": None, "gpu_util_samples": 0, "gpu_mem_used_max_mib": None}
        utils = [u for u, _ in self.samples]
        return {
            "gpu_util_mean_pct": sum(utils) / len(utils),
            "gpu_util_samples": len(utils),
            "gpu_mem_used_max_mib": max(m for _, m in self.samples),
        }
