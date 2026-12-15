---
name: modular-code-progress
description: Build and edit configurable, modular code with visible, low-overhead progress. Use for implementation work involving tunable parameters, paths, thresholds, or commands that process data or run in stages.
---

# Modular code and progress

- Keep orchestration, configuration, and processing logic separate. Pass validated settings into modules and reuse the project's existing entry points and abstractions.
- Put user-tunable values in the project's configuration file, including dataset and output paths, model parameters, thresholds, limits, and batch sizes. Use sensible defaults, keep one source of truth, and preserve established CLI overrides. Keep temporary state and algorithm invariants in code. Keep credentials out of committed config.
- Provide a progress bar or status indicator for implemented workflows. For quick operations, stage messages can be enough. For long-running work, show work completed, rate, and elapsed time. Add a total or ETA when available cheaply. Use an indeterminate indicator when the total is unknown.
- Update progress outside hot loops, at batch or stage boundaries. Throttle rendering by time, reuse existing counters, and avoid extra dataset passes or dependency imports solely for progress. Send progress separately from machine-readable outputs and offer a quiet or disable option for batch jobs.
- Check a representative run with progress enabled and disabled. Verify that outputs agree and that configuration changes take effect through the normal entry point.
