
from __future__ import annotations

import gc
import os
import threading
import time

import psutil

RAM_W_PER_GB = 3.0 / 8.0  # CodeCarbon varsayımı: 8 GB RAM ~ 3 W
_MB = 1024 ** 2


class _RssSampler(threading.Thread):
    def __init__(self, proc: psutil.Process, interval: float = 0.01):
        super().__init__(daemon=True)
        self.proc = proc
        self.interval = interval
        self.peak = 0
        self._stop_evt = threading.Event()

    def run(self):
        while not self._stop_evt.is_set():
            try:
                rss = self.proc.memory_info().rss
            except psutil.Error:
                break
            if rss > self.peak:
                self.peak = rss
            self._stop_evt.wait(self.interval)

    def stop(self):
        self._stop_evt.set()
        self.join()


def _cc_start():
    try:
        from codecarbon import OfflineEmissionsTracker

        tracker = OfflineEmissionsTracker(
            country_iso_code="TUR", measure_power_secs=1, save_to_file=False,
            log_level="error", tracking_mode="process",
        )
        tracker.start()
        return tracker
    except Exception as exc:  # noqa: BLE001
        print(f"[uyarı] CodeCarbon başlatılamadı: {exc}")
        return None


def _cc_stop(tracker) -> float:
    if tracker is None:
        return float("nan")
    try:
        tracker.stop()
        return float(tracker.final_emissions_data.energy_consumed) * 3.6e6  # kWh -> J
    except Exception:  # noqa: BLE001
        return float("nan")


def measure(func, *, cpu_tdp_w: float = 65.0, idle_w: float = 5.0,
            use_codecarbon: bool = False):
    gc.collect()
    proc = psutil.Process(os.getpid())
    n_logical = psutil.cpu_count(logical=True) or 1

    base_rss = proc.memory_info().rss
    sampler = _RssSampler(proc)
    sampler.peak = base_rss
    sampler.start()
    tracker = _cc_start() if use_codecarbon else None

    cpu0 = proc.cpu_times()
    t0 = time.perf_counter()
    result = func()
    t1 = time.perf_counter()
    cpu1 = proc.cpu_times()

    energy_cc = _cc_stop(tracker) if use_codecarbon else float("nan")
    sampler.stop()
    peak_rss = max(sampler.peak, proc.memory_info().rss)

    wall = t1 - t0
    cpu_s = (cpu1.user - cpu0.user) + (cpu1.system - cpu0.system)
    util = min(1.0, cpu_s / (wall * n_logical)) if wall > 0 else 0.0
    cpu_w = idle_w + (cpu_tdp_w - idle_w) * util
    ram_w = RAM_W_PER_GB * peak_rss / 1024 ** 3
    power = cpu_w + ram_w

    return result, {
        "time_s": wall,
        "peak_ram_mb": max(peak_rss - base_rss, 0) / _MB,
        "peak_rss_mb": peak_rss / _MB,
        "cpu_util": util,
        "power_w": power,
        "energy_j": power * wall,
        "energy_cc_j": energy_cc,
    }