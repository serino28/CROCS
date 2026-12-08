"""Logging utilities: a single configured logger plus helpers for highly
informative, progress-aware logs.

The pipeline emits, for every stage:
  * a banner naming the (model, seed, stage),
  * periodic progress lines with a percentage, throughput and ETA,
  * GPU-memory snapshots so memory pressure is visible in the log,
  * a closing summary line with wall-clock time.

Everything goes both to stdout and to a per-run file so a ``nohup`` run can be
followed live (``tail -f``) and audited afterwards.
"""

from __future__ import annotations

import os
import sys
import time
import logging

import torch


# ---------------------------------------------------------------------------
# Logger setup
# ---------------------------------------------------------------------------

_NOISY = ("httpx", "urllib3", "filelock", "huggingface_hub", "fsspec",
          "transformers", "datasets", "matplotlib", "PIL", "sentence_transformers",
          "accelerate")


def setup_logging(logfile: str | None = None, level: int = logging.INFO) -> logging.Logger:
    """Configure the root logger (stdout + optional file) and return ``h4s``."""
    fmt = "%(asctime)s | %(levelname)-7s | %(name)-12s | %(message)s"
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if logfile:
        os.makedirs(os.path.dirname(os.path.abspath(logfile)), exist_ok=True)
        handlers.append(logging.FileHandler(logfile, mode="a"))
    logging.basicConfig(level=level, format=fmt, datefmt="%H:%M:%S",
                        handlers=handlers, force=True)
    for name in _NOISY:
        logging.getLogger(name).setLevel(logging.WARNING)
    return logging.getLogger("h4s")


def get_logger(name: str = "h4s") -> logging.Logger:
    return logging.getLogger(name)


# ---------------------------------------------------------------------------
# GPU memory
# ---------------------------------------------------------------------------

def gpu_mem_str(device: str = "cuda") -> str:
    """Compact GPU memory snapshot, e.g. ``GPU0 alloc=2.5G resv=2.5G``."""
    if not torch.cuda.is_available():
        return "cpu"
    try:
        i = torch.cuda.current_device()
        alloc = torch.cuda.memory_allocated(i) / 1e9
        resv = torch.cuda.memory_reserved(i) / 1e9
        return f"GPU{i} alloc={alloc:.1f}G resv={resv:.1f}G"
    except Exception:
        return "gpu?"


# ---------------------------------------------------------------------------
# Banners and progress
# ---------------------------------------------------------------------------

def banner(log: logging.Logger, *parts: str, char: str = "=", width: int = 78) -> None:
    """Log a visually separated section header, e.g. ``banner(log, "FIT", model, seed)``."""
    log.info(char * width)
    log.info(" | ".join(str(p) for p in parts if p != ""))


class Progress:
    """Lightweight progress tracker for a loop of known length.

    Usage::

        prog = Progress(log, total=len(batches), desc="ENC train", device=device)
        for b in batches:
            ...                      # do work
            prog.step(n=len(b))      # logs every ``every`` items or ``every_s`` seconds

    It reports completion percentage, items/s, elapsed and ETA, plus a GPU snapshot.
    """

    def __init__(self, log: logging.Logger, total: int, desc: str = "",
                 device: str = "cuda", every: int | None = None, every_s: float = 30.0):
        self.log, self.total, self.desc, self.device = log, max(int(total), 1), desc, device
        # default: ~10 progress lines, but never more often than ``every_s`` seconds
        self.every = every or max(1, self.total // 10)
        self.every_s = every_s
        self.done = 0
        self.t0 = time.time()
        self._last_log_t = self.t0
        self._last_log_n = 0

    def step(self, n: int = 1) -> None:
        self.done += n
        now = time.time()
        if (self.done - self._last_log_n) >= self.every or (now - self._last_log_t) >= self.every_s:
            self._emit(now)

    def _emit(self, now: float) -> None:
        elapsed = now - self.t0
        rate = self.done / elapsed if elapsed > 0 else 0.0
        frac = self.done / self.total
        eta = (self.total - self.done) / rate if rate > 0 else float("nan")
        self.log.info("  [%s] %d/%d (%.0f%%) | %.1f it/s | elapsed %.0fs eta %.0fs | %s",
                      self.desc, self.done, self.total, 100 * frac, rate, elapsed, eta,
                      gpu_mem_str(self.device))
        self._last_log_t = now
        self._last_log_n = self.done

    def close(self) -> None:
        elapsed = time.time() - self.t0
        self.log.info("  [%s] done %d in %.1fs | %s", self.desc, self.done, elapsed,
                      gpu_mem_str(self.device))
