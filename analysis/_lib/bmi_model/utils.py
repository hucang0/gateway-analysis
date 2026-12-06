"""GPU memory clean-up helper."""

from __future__ import annotations

import gc

import torch


def cleanup_gpu() -> None:
    """Free cached PyTorch and CuPy GPU memory (no effect without a GPU)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    try:
        import cupy as cp

        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except ImportError:
        pass
