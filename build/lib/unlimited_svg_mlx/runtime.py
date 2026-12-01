"""An explicit memory budget for MLX.

MLX sizes its memory limit from the recommended working set, which on this Mac
is 522 GB: no allocation is ever refused, so a leak grows until the kernel kills
the process and the machine has to page itself back from a standstill. Entry
points call this first so a bug stays a Python exception instead of a system
freeze.
"""

import mlx.core as mx

DEFAULT_BUDGET_GB = 32.0
DEFAULT_CACHE_GB = 4.0


def set_memory_budget(budget_gb=None, cache_gb=DEFAULT_CACHE_GB):
    """Cap MLX's allocations and its reuse pool. Returns the limit in bytes."""
    budget = DEFAULT_BUDGET_GB if budget_gb is None else float(budget_gb)
    limit = int(budget * 1024**3)
    mx.set_memory_limit(limit)
    mx.set_cache_limit(min(int(float(cache_gb) * 1024**3), limit // 2))
    return limit
