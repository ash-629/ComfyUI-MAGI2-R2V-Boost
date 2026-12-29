"""ComfyUI-MAGI2-R2V-Boost: R2V Multi-Prompt Batching, Windows NVMe Direct IO Tuner, and Turnaround Sheet Splitter."""

from __future__ import annotations

from .nodes import (
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    apply_windows_nvme_defaults,
)

# Lazily ensure Windows NVMe Direct IO defaults (64 MiB x 4 threads) are active even after upstream git pulls.
apply_windows_nvme_defaults(silent=True)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
