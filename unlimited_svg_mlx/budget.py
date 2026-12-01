"""An explicit memory budget for MLX.

MLX sizes its memory limit and its reuse pool from the recommended working set,
which on a 512 GB Mac is 522 GB: nothing is ever refused, and a cache rebuilt on
every step fills the pool until the kernel kills the process. Set a budget first.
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
