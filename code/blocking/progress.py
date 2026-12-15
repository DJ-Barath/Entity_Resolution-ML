"""Throttled batch-level reporting for candidate retrieval."""

import math
import sys
from dataclasses import dataclass
from time import perf_counter


@dataclass(frozen=True)
class RetrievalProgressConfig:
    progress_interval_seconds: float = 5.0
    progress_bar_width: int = 24


class RetrievalProgress:
    def __init__(self, config, limit):
        self.interval = config.progress_interval_seconds
        self.width = config.progress_bar_width
        if not math.isfinite(self.interval) or self.interval <= 0:
            raise ValueError("progress_interval_seconds must be finite and positive")
        if type(self.width) is not int or self.width < 1:
            raise ValueError("progress_bar_width must be a positive integer")
        self.limit = limit
        self.started = perf_counter()
        self.next_update = self.started + self.interval
        target = "all remaining S1 rows" if limit is None else f"up to {limit:,} S1 rows"
        print(f"Retrieval started for {target}", file=sys.stderr, flush=True)

    def update(self, queries, pairs, *, finished=False):
        now = perf_counter()
        if not finished and now < self.next_update:
            return
        self.next_update = now + self.interval
        elapsed = now - self.started
        rate = queries / elapsed if elapsed else 0
        prefix = "Retrieval complete" if finished else "Retrieving"
        if self.limit is not None and not finished:
            filled = min(self.width, queries * self.width // self.limit)
            bar = "#" * filled + "-" * (self.width - filled)
            prefix += f" [{bar}] {queries:,}/{self.limit:,} limit"
        print(
            f"{prefix} | {queries:,} S1 rows | {pairs:,} candidates | "
            f"{rate:,.1f} rows/s | {elapsed:,.1f}s elapsed",
            file=sys.stderr,
            flush=True,
        )
