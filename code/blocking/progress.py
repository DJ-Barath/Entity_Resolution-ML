"""Throttled batch-level reporting for blocking workflows."""

import math
import sys
from dataclasses import dataclass
from time import perf_counter


@dataclass(frozen=True)
class RetrievalProgressConfig:
    progress_interval_seconds: float = 5.0
    progress_bar_width: int = 24


class _Progress:
    def __init__(self, config):
        self.interval = config.progress_interval_seconds
        self.width = config.progress_bar_width
        if not math.isfinite(self.interval) or self.interval <= 0:
            raise ValueError("progress_interval_seconds must be finite and positive")
        if type(self.width) is not int or self.width < 1:
            raise ValueError("progress_bar_width must be a positive integer")
        self.started = perf_counter()
        self.next_update = self.started + self.interval

    def elapsed(self, finished):
        now = perf_counter()
        if not finished and now < self.next_update:
            return None
        self.next_update = now + self.interval
        return now - self.started

    def bar(self, completed, total):
        filled = min(self.width, completed * self.width // total)
        return "[" + "#" * filled + "-" * (self.width - filled) + "]"


class BatchProgress(_Progress):
    def __init__(self, config, label, unit, total=None):
        super().__init__(config)
        self.label = label
        self.unit = unit
        self.total = total
        self.update(0, started=True)

    def update(self, completed, *, started=False, finished=False, detail=""):
        elapsed = self.elapsed(started or finished)
        if elapsed is None:
            return
        count = f"{completed:,} {self.unit}"
        if self.total:
            count = f"{self.bar(completed, self.total)} {completed:,}/{self.total:,} {self.unit}"
        rate = completed / elapsed if elapsed else 0
        status = " complete" if finished else ""
        suffix = f" | {detail}" if detail else ""
        print(
            f"{self.label}{status} | {count} | {rate:,.1f} {self.unit}/s | {elapsed:,.1f}s elapsed{suffix}",
            file=sys.stderr,
            flush=True,
        )


class RetrievalProgress(_Progress):
    def __init__(self, config, limit):
        super().__init__(config)
        self.limit = limit
        target = "all remaining S1 rows" if limit is None else f"up to {limit:,} S1 rows"
        print(f"Retrieval started for {target}", file=sys.stderr, flush=True)

    def update(self, queries, pairs, *, finished=False):
        elapsed = self.elapsed(finished)
        if elapsed is None:
            return
        rate = queries / elapsed if elapsed else 0
        prefix = "Retrieval complete" if finished else "Retrieving"
        if self.limit is not None and not finished:
            prefix += f" {self.bar(queries, self.limit)} {queries:,}/{self.limit:,} limit"
        print(
            f"{prefix} | {queries:,} S1 rows | {pairs:,} candidates | "
            f"{rate:,.1f} rows/s | {elapsed:,.1f}s elapsed",
            file=sys.stderr,
            flush=True,
        )
