"""ComfyUI-MAGI2-R2V-Boost: R2V Multi-Prompt Batching, Windows NVMe Direct IO Tuner, Hybrid Attention (SAGE/Flash + Z-SOL), and Turnaround Sheet Splitter."""

from __future__ import annotations

from .nodes import (
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    apply_windows_nvme_defaults,
    ensure_hybrid_attention_hooks,
    unlock_20fps_in_magi2_nodes,
)

# Lazily ensure Windows NVMe Direct IO defaults (64 MiB x 4 threads), Hybrid Attention hooks, and 20.0 fps unlock are armed.
apply_windows_nvme_defaults(silent=True)
ensure_hybrid_attention_hooks(silent=True)
unlock_20fps_in_magi2_nodes(silent=True)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
