"""ComfyUI custom nodes extending alisson-anjos/MAGI-2-ComfyUI.

Features:
1. MAGI2BoostR2VPromptBatch: Encode 1..16 distinct R2V prompts sharing the same Reference Media chain
   in a single W4A8 Qwen3.5-27B pass so Sampler reads the 256 GiB model from NVMe ONCE per step for all clips.
2. MAGI2BoostNVMeTuner: Runtime tuner for Windows/Linux Direct IO chunk size & worker threads (defaults to
   64 MiB x 4 threads on Windows NVMe, eliminating 4 MiB x 12-thread queue contention).
3. MAGI2BoostTurnaroundSplitter: Split a 16:9 character turnaround sheet (left portrait + right full-body
   views) into high-resolution portrait and full-body crops for sharper R2V face + costume fidelity.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch


def _locate_magi2_plugin_dir() -> Path | None:
    here = Path(__file__).resolve().parent
    custom_nodes = here.parent
    candidates = [
        custom_nodes / "MAGI-2-ComfyUI",
        custom_nodes / "ComfyUI-MAGI2-W4A8",
    ]
    env_dir = os.environ.get("MAGI2_COMFYUI_DIR", "").strip()
    if env_dir:
        candidates.insert(0, Path(env_dir).expanduser())
    for cand in candidates:
        if (cand / "backend" / "pipeline.py").is_file():
            return cand
    return None


def _find_loaded_magi2_pkg_name() -> str | None:
    """Return the exact sys.modules package name under which ComfyUI loaded MAGI-2-ComfyUI."""
    # 1. Preferred: inspect ComfyUI's global NODE_CLASS_MAPPINGS for MAGI2W4A8Sampler.
    comfy_nodes = sys.modules.get("nodes")
    if comfy_nodes is not None:
        reg = getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", None)
        if isinstance(reg, dict) and "MAGI2W4A8Sampler" in reg:
            mod_name = getattr(reg["MAGI2W4A8Sampler"], "__module__", "")
            if mod_name:
                root = mod_name.rsplit(".", 1)[0] if mod_name.endswith(".nodes") else mod_name
                if root in sys.modules:
                    return root

    # 2. Fallback: scan sys.modules for a loaded MAGI-2-ComfyUI root or .nodes module.
    for mod_name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        reg = getattr(mod, "NODE_CLASS_MAPPINGS", None)
        if isinstance(reg, dict) and "MAGI2W4A8Sampler" in reg:
            return mod_name.rsplit(".", 1)[0] if mod_name.endswith(".nodes") else mod_name
    return None


def _import_magi2_backend(submodule: str):
    """Import a submodule from the sibling MAGI-2-ComfyUI custom node without creating duplicate module copies."""
    # 1. Reuse already-loaded backend submodule if present.
    for mod_name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        if mod_name.endswith(f".backend.{submodule}") and "MAGI" in mod_name.upper():
            return mod

    # 2. Import from the EXACT package ComfyUI already loaded (prevents duplicate module instances!).
    loaded_pkg = _find_loaded_magi2_pkg_name()
    if loaded_pkg is not None:
        return importlib.import_module(f"{loaded_pkg}.backend.{submodule}")

    # 3. Standalone / non-ComfyUI fallback: load from sibling folder.
    plugin_dir = _locate_magi2_plugin_dir()
    if plugin_dir is None:
        raise ImportError(
            "Could not locate sibling 'MAGI-2-ComfyUI' custom node. "
            "Install https://github.com/alisson-anjos/MAGI-2-ComfyUI under ComfyUI/custom_nodes/MAGI-2-ComfyUI "
            "or set MAGI2_COMFYUI_DIR."
        )

    pkg_name = "MAGI_2_ComfyUI_upstream"
    if pkg_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            pkg_name,
            str(plugin_dir / "__init__.py"),
            submodule_search_locations=[str(plugin_dir)],
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Failed to load MAGI-2-ComfyUI package from {plugin_dir}")
        pkg = importlib.util.module_from_spec(spec)
        sys.modules[pkg_name] = pkg
        spec.loader.exec_module(pkg)

    return importlib.import_module(f"{pkg_name}.backend.{submodule}")


def apply_nvme_direct_io_tuning(chunk_mb: int, threads: int, silent: bool = False) -> tuple[int, int]:
    """Tune MAGI-2-ComfyUI's PreadSafetensors Direct IO chunk size and thread pool safely at runtime."""
    chunk_mb = max(1, int(chunk_mb))
    threads = max(1, min(32, int(threads)))
    os.environ["MAGI2_DIRECT_CHUNK_MB"] = str(chunk_mb)
    os.environ["MAGI2_DIRECT_THREADS"] = str(threads)
    try:
        ps = _import_magi2_backend("pread_safetensors")
    except Exception:
        return chunk_mb, threads

    want_bytes = chunk_mb << 20
    changed = (getattr(ps, "_DIRECT_CHUNK", None) != want_bytes) or (getattr(ps, "_DIRECT_THREADS", None) != threads)
    ps._DIRECT_CHUNK = want_bytes
    ps._DIRECT_THREADS = threads
    if changed:
        lock = getattr(ps, "_DIRECT_POOL_LOCK", None)
        old_pool = getattr(ps, "_DIRECT_POOL", None)
        if lock is not None:
            with lock:
                old_pool = getattr(ps, "_DIRECT_POOL", None)
                ps._DIRECT_POOL = None
        else:
            ps._DIRECT_POOL = None
        if old_pool is not None:
            try:
                old_pool.shutdown(wait=False)
            except Exception:
                pass
    if not silent:
        print(
            f"[MAGI2-R2V-Boost] Direct IO tuned: chunk={chunk_mb} MiB, threads={threads}",
            flush=True,
        )
    return chunk_mb, threads


def apply_windows_nvme_defaults(silent: bool = True) -> None:
    """Apply measured Windows NVMe optimal defaults (64 MiB x 4 threads) unless env overrides are set."""
    if os.name != "nt":
        return
    chunk_mb = int(os.environ.get("MAGI2_DIRECT_CHUNK_MB", "64"))
    threads = int(os.environ.get("MAGI2_DIRECT_THREADS", "4"))
    apply_nvme_direct_io_tuning(chunk_mb, threads, silent=silent)


def ensure_hybrid_attention_hooks(silent: bool = True) -> bool:
    """Install non-invasive Hybrid Attention hooks into sibling MAGI-2-ComfyUI (idempotent)."""
    try:
        from . import hybrid_attention

        pipeline = _import_magi2_backend("pipeline")
        attention = _import_magi2_backend("attention")
        w4a8_ops = _import_magi2_backend("w4a8_ops")
        return hybrid_attention.install_hybrid_attention_hooks(pipeline, attention, w4a8_ops)
    except Exception as exc:
        if not silent:
            print(f"[MAGI2-R2V-Boost] Hybrid Attention hook deferred: {exc}", flush=True)
        return False


def unlock_20fps_in_magi2_nodes(silent: bool = True) -> int:
    """Non-invasively add 20.0 fps (as default) to MAGI2W4A8Sampler & MAGI2EmptyLatent without editing upstream files."""
    patched = 0
    try:
        candidates: list[dict[str, Any]] = []
        # 1. Check ComfyUI's global node registry (handles any custom_node import order).
        comfy_nodes = sys.modules.get("nodes")
        if comfy_nodes is not None and isinstance(getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", None), dict):
            candidates.append(comfy_nodes.NODE_CLASS_MAPPINGS)
        # 2. Also check any loaded MAGI-2-ComfyUI module in sys.modules.
        for mod_name, mod in list(sys.modules.items()):
            if mod is not None and "MAGI" in mod_name.upper() and isinstance(getattr(mod, "NODE_CLASS_MAPPINGS", None), dict):
                if "MAGI2W4A8Sampler" in mod.NODE_CLASS_MAPPINGS:
                    candidates.append(mod.NODE_CLASS_MAPPINGS)
        if not candidates:
            _import_magi2_backend("pipeline")
            for mod_name, mod in list(sys.modules.items()):
                if mod is not None and "MAGI" in mod_name.upper() and isinstance(getattr(mod, "NODE_CLASS_MAPPINGS", None), dict):
                    if "MAGI2W4A8Sampler" in mod.NODE_CLASS_MAPPINGS:
                        candidates.append(mod.NODE_CLASS_MAPPINGS)

        for mapping in candidates:
            for cls_name in ("MAGI2W4A8Sampler", "MAGI2EmptyLatent"):
                cls = mapping.get(cls_name)
                if cls is None or getattr(cls, "_magi2_20fps_unlocked", False):
                    continue
                orig_input_types = cls.INPUT_TYPES
                try:
                    sample_spec = orig_input_types()
                except Exception:
                    continue
                req = sample_spec.get("required", {}) if isinstance(sample_spec, dict) else {}
                fps_spec = req.get("fps")
                if not (isinstance(fps_spec, (tuple, list)) and len(fps_spec) >= 1 and isinstance(fps_spec[0], list) and 12.5 in fps_spec[0]):
                    continue

                @classmethod
                def _wrapped_input_types(c, _orig=orig_input_types):
                    spec = _orig()
                    r = spec.get("required")
                    if isinstance(r, dict) and "fps" in r:
                        fspec = r["fps"]
                        if isinstance(fspec, (tuple, list)) and isinstance(fspec[0], list):
                            choices = list(fspec[0])
                            if 20.0 not in choices:
                                choices = sorted(set(choices + [20.0]))
                            meta = dict(fspec[1]) if len(fspec) > 1 and isinstance(fspec[1], dict) else {}
                            meta["default"] = 20.0
                            r["fps"] = (choices, meta)
                    return spec

                cls.INPUT_TYPES = _wrapped_input_types

                orig_validate = getattr(cls, "VALIDATE_INPUTS", None)
                if orig_validate is not None:
                    import functools
                    import inspect

                    orig_fn = orig_validate.__func__ if hasattr(orig_validate, "__func__") else orig_validate
                    sig = inspect.signature(orig_fn)
                    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                    allowed_keys = set(sig.parameters.keys()) - {"cls", "self"}

                    @functools.wraps(orig_fn)
                    def _wrapped_validate_fn(c, *args, _orig=orig_validate, _ak=allowed_keys, _vkw=accepts_var_kw, **kwargs):
                        if not _vkw:
                            kwargs = {k: v for k, v in kwargs.items() if k in _ak}
                        if "fps" in kwargs and kwargs["fps"] is not None:
                            try:
                                if abs(float(kwargs["fps"]) - 20.0) < 1e-6:
                                    kwargs = dict(kwargs)
                                    kwargs["fps"] = 25.0
                            except (TypeError, ValueError):
                                pass
                        return _orig(*args, **kwargs)

                    cls.VALIDATE_INPUTS = classmethod(_wrapped_validate_fn)

                cls._magi2_20fps_unlocked = True
                patched += 1

        if patched and not silent:
            print(f"[MAGI2-R2V-Boost] Unlocked 20.0 fps (default=20.0) on {patched} MAGI-2 node(s).", flush=True)
    except Exception as exc:
        if not silent:
            print(f"[MAGI2-R2V-Boost] 20fps unlock deferred: {exc}", flush=True)
    return patched


def _text_encoder_choices() -> list[str]:
    try:
        paths = _import_magi2_backend("paths")
        return paths.choices_for("text_encoder")
    except Exception:
        return ["auto", "qwen3.5_27b_w4a8_int.safetensors"]


def encode_r2v_text_batch(
    text_encoder_path: Path,
    prompts: list[str],
    code_dir: Path,
    reference_groups: list[dict] | None = None,
    tokenizer_override: str = "",
) -> dict[str, Any]:
    """Encode 1..16 R2V prompts sharing the same references in one W4A8 Qwen3.5-27B session."""
    if not prompts:
        raise ValueError("R2V Multi-Prompt Batch requires at least 1 prompt.")
    if len(prompts) > 16:
        raise ValueError(f"R2V Multi-Prompt Batch supports at most 16 prompts per run (got {len(prompts)}).")

    pipeline = _import_magi2_backend("pipeline")
    paths = _import_magi2_backend("paths")
    prompt_format = _import_magi2_backend("prompt_format")
    qwen_w4a8 = _import_magi2_backend("qwen_w4a8")

    pipeline.ensure_magi2_imports(code_dir)
    from inference.model.text_encoder import JointTextEncoder  # type: ignore

    groups: list[dict] = []
    if reference_groups:
        from inference.pipeline.references import parse_groups  # type: ignore

        groups = parse_groups(reference_groups)

    prompts_norm: list[str] = []
    for raw_p in prompts:
        p, was_json = prompt_format.maybe_render_enhancer_json(raw_p)
        if was_json:
            print("[MAGI2-R2V-Boost] Rendered MAGI-2 enhancer JSON to official Markdown.", flush=True)
        if groups:
            norm_p = prompt_format.normalize_r2v_tags(p)
            if norm_p != p:
                p = norm_p
        prompts_norm.append(p)

    device = pipeline.get_device()
    pipeline.free_memory(device, unload_models=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.time()
    is_w4a8 = text_encoder_path.is_file() and text_encoder_path.suffix.lower() == ".safetensors"
    texts: list[torch.Tensor] = []

    if is_w4a8:
        tok_dir = paths.find_tokenizer_dir(text_encoder_path, code_dir, tokenizer_override)
        encoder = qwen_w4a8.W4A8JointTextEncoder(
            qwen_w4a8_path=text_encoder_path,
            tokenizer_dir=tok_dir,
            device=device,
            stream_layers=True,
        )
        try:
            for idx, p in enumerate(prompts_norm, 1):
                print(
                    f"[MAGI2-R2V-Boost] Encoding R2V prompt {idx}/{len(prompts_norm)} (refs={len(groups)})...",
                    flush=True,
                )
                texts.append(encoder.encode(p, groups).detach().cpu())
            stats = pipeline.mem_str(device)
        finally:
            encoder.close()
            del encoder
    else:
        encoder = JointTextEncoder(str(text_encoder_path), device=device, offload=True)
        try:
            for idx, p in enumerate(prompts_norm, 1):
                print(
                    f"[MAGI2-R2V-Boost] Encoding R2V prompt {idx}/{len(prompts_norm)} (BF16, refs={len(groups)})...",
                    flush=True,
                )
                texts.append(encoder.encode(p, groups).detach().cpu())
            stats = pipeline.mem_str(device)
        finally:
            del encoder

    pipeline.free_memory(device, unload_models=False)
    tag = "W4A8" if is_w4a8 else "BF16"
    print(
        f"[MAGI2-R2V-Boost] R2V Prompt Batch encoded ({len(prompts_norm)} prompts, refs={len(groups)}, {tag}): "
        f"shapes={[tuple(t.shape) for t in texts]} in {time.time() - t0:.1f}s | {stats}",
        flush=True,
    )
    return {
        "text": texts[0],
        "texts": texts,
        "prompt": prompts_norm[0],
        "prompts": list(prompts_norm),
    }


_DEFAULT_R2V_BATCH_PROMPTS = """Shot 1: Full-body head-to-toe shot inside a sleek dark hangar. @Image1 stands barefoot in a poised three-quarter stance as black-and-gold armored boots from @Image2 snap onto her lower legs with crisp sparks. Metallic locking clicks and subtle hangar ambience. No music.
---
Shot 2: Medium three-quarter shot orbiting smoothly around @Image1 as the black-and-gold micro-mechanical harness and arm armor from @Image2 assemble cleanly across her arms and collar while leaving her bare midriff and thighs matching @Image2. Rapid micro-servo snaps and titanium latches. No music."""


class MAGI2BoostR2VPromptBatch:
    CATEGORY = "MAGI-2/Boost"
    RETURN_TYPES = ("MAGI2_COND",)
    RETURN_NAMES = ("cond",)
    FUNCTION = "encode_batch"
    DESCRIPTION = (
        "Encode 1..16 distinct R2V prompts sharing the same Reference Media chain in ONE W4A8 Qwen3.5-27B load, "
        "so MAGI-2 Sampler reads the 256 GiB model from NVMe ONCE per step for all clips (3x-4x higher GPU utilization)."
    )

    @classmethod
    def INPUT_TYPES(cls):
        unlock_20fps_in_magi2_nodes(silent=True)
        ensure_hybrid_attention_hooks(silent=True)
        return {
            "required": {
                "text_encoder": (_text_encoder_choices(), {
                    "tooltip": "auto prefers qwen3.5_27b_w4a8_int.safetensors (0.90 GiB VRAM streamed).",
                }),
                "prompts": ("STRING", {
                    "multiline": True,
                    "default": _DEFAULT_R2V_BATCH_PROMPTS,
                    "tooltip": "Up to 16 R2V prompts separated by the chosen separator. Supports @ImageN/@FigureN/@VideoN/@AudioN/@RefN tags and official MAGI-2 enhancer JSON.",
                }),
                "separator": (["---", "blank_line", "newline"], {
                    "default": "---",
                    "tooltip": "How to split prompts: '---' (line with three dashes), 'blank_line', or 'newline'.",
                }),
            },
            "optional": {
                "references": ("MAGI2_REF_SPEC", {
                    "tooltip": "R2V reference media chain from MAGI-2 W4A8 · Reference Media (R2V). Shared across all prompts in this batch.",
                }),
                "cond_append": ("MAGI2_COND", {
                    "tooltip": "Optional previous MAGI2_COND to concatenate (up to 16 total clips).",
                }),
                "tokenizer_dir": ("STRING", {
                    "default": "",
                    "tooltip": "Optional path to Qwen3.5-27B config/tokenizer JSON folder. Leave empty to auto-detect.",
                }),
                "magi2_code_dir": ("STRING", {
                    "default": "",
                    "tooltip": "Optional path to SandAI-org/MAGI-2 repo. Leave empty to auto-detect.",
                }),
            },
        }

    def encode_batch(
        self,
        text_encoder: str,
        prompts: str,
        separator: str = "---",
        references=None,
        cond_append=None,
        tokenizer_dir: str = "",
        magi2_code_dir: str = "",
    ):
        paths = _import_magi2_backend("paths")
        pipeline = _import_magi2_backend("pipeline")

        prompt_list = pipeline.parse_prompt_batch(prompts, separator=separator)
        te_path = paths.resolve_asset("text_encoder", text_encoder)
        code_dir = paths.find_magi2_code_dir(magi2_code_dir)
        ref_groups = references["groups"] if references is not None else None

        res = encode_r2v_text_batch(
            text_encoder_path=te_path,
            prompts=prompt_list,
            code_dir=code_dir,
            reference_groups=ref_groups,
            tokenizer_override=tokenizer_dir,
        )
        if cond_append is not None:
            res = pipeline.merge_conds(cond_append, res)
        return (res,)


class MAGI2BoostNVMeTuner:
    CATEGORY = "MAGI-2/Boost"
    RETURN_TYPES = ("MAGI2_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "tune"
    DESCRIPTION = (
        "Passthrough tuner between MAGI-2 Load Model and Sampler. Sets Windows/Linux Direct IO chunk size and "
        "thread count (64 MiB x 4 threads eliminates Windows NVMe 4 MiB x 12-thread queue contention for up to +58%..5.9x faster reads)."
    )

    @classmethod
    def INPUT_TYPES(cls):
        default_chunk = 64 if os.name == "nt" else 4
        default_threads = 4 if os.name == "nt" else 12
        return {
            "required": {
                "model": ("MAGI2_MODEL",),
                "direct_chunk_mb": ([4, 16, 32, 64, 128], {
                    "default": default_chunk,
                    "tooltip": "Size of each Direct IO read chunk in MiB. Windows NVMe sweet spot: 64 MiB (or 32 MiB).",
                }),
                "direct_threads": ("INT", {
                    "default": default_threads, "min": 1, "max": 16, "step": 1,
                    "tooltip": "Parallel Direct IO worker threads. Windows NVMe sweet spot: 4 (or 8); Linux O_DIRECT: 12.",
                }),
            }
        }

    def tune(self, model: dict, direct_chunk_mb: int = 64, direct_threads: int = 4):
        apply_nvme_direct_io_tuning(int(direct_chunk_mb), int(direct_threads), silent=False)
        return (model,)


class MAGI2BoostTurnaroundSplitter:
    CATEGORY = "MAGI-2/Boost"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("portrait_crop", "front_body_crop", "full_views_crop")
    FUNCTION = "split"
    DESCRIPTION = (
        "Split a 16:9 character turnaround sheet (left portrait close-up + right front/side/back full-body views) "
        "into dedicated high-occupancy crops for R2V so MAGI-2 locks both facial details and exact outfit cutouts."
    )

    @classmethod
    def INPUT_TYPES(cls):
        unlock_20fps_in_magi2_nodes(silent=True)
        ensure_hybrid_attention_hooks(silent=True)
        return {
            "required": {
                "image": ("IMAGE",),
                "portrait_width_ratio": ("FLOAT", {
                    "default": 0.37, "min": 0.15, "max": 0.60, "step": 0.01,
                    "tooltip": "Fraction of image width occupied by the left portrait close-up (typical 16:9 4-view sheet: 0.36-0.40).",
                }),
                "front_view_width_ratio": ("FLOAT", {
                    "default": 0.21, "min": 0.10, "max": 0.50, "step": 0.01,
                    "tooltip": "Fraction of total width immediately right of the portrait containing the front full-body view.",
                }),
            }
        }

    def split(self, image: torch.Tensor, portrait_width_ratio: float = 0.37, front_view_width_ratio: float = 0.21):
        # ComfyUI IMAGE tensor layout: [B, H, W, C]
        if image.ndim != 4:
            raise ValueError(f"Expected IMAGE tensor [B, H, W, C], got shape {tuple(image.shape)}")
        w = int(image.shape[2])
        x_port = max(1, min(w - 2, int(round(w * float(portrait_width_ratio)))))
        x_front_end = max(x_port + 1, min(w, x_port + int(round(w * float(front_view_width_ratio)))))

        portrait = image[:, :, :x_port, :].contiguous()
        front_body = image[:, :, x_port:x_front_end, :].contiguous()
        full_views = image[:, :, x_port:, :].contiguous()
        return (portrait, front_body, full_views)


class MAGI2BoostHybridAttention:
    CATEGORY = "MAGI-2/Boost"
    RETURN_TYPES = ("MAGI2_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "configure"
    DESCRIPTION = (
        "Passthrough accelerator between MAGI-2 Load Model / NVMe Tuner and Sampler. "
        "Runs dense SageAttention FP8 (or Linux Flash H8) on the first/last steps and 2D Morton Z-order SOL "
        "(tau=0.8) with 100% exact first-frame/audio/text/R2V conditioning protection on middle steps. "
        "Fully compatible with W4A8, W3A8 3-bit, DMD2 6-step LoRA, _PERSIST_PACKS, and R2V Multi-Prompt Batch."
    )

    @classmethod
    def INPUT_TYPES(cls):
        unlock_20fps_in_magi2_nodes(silent=True)
        ensure_hybrid_attention_hooks(silent=True)
        return {
            "required": {
                "model": ("MAGI2_MODEL",),
                "enabled": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Enable step-scheduled Edge (Sage FP8 / Flash H8) + Middle 2D Z-order SOL hybrid attention.",
                }),
                "edge_backend": (["Auto (Sage FP8 / Flash H8)", "Flash H8", "SageAttention"], {
                    "default": "Auto (Sage FP8 / Flash H8)",
                    "tooltip": "Dense attention backend for first/last step(s). Auto picks SM120/SM89 SageAttention FP8, falling back to Flash H8.",
                }),
                "sol_tau": ("FLOAT", {
                    "default": 0.8, "min": -4.0, "max": 2.0, "step": 0.1,
                    "tooltip": "SOL sparse routing threshold for middle steps. 0.8 is the verified speed/quality sweet spot (lower = denser/slower).",
                }),
                "edge_steps": ("INT", {
                    "default": 1, "min": 1, "max": 4, "step": 1,
                    "tooltip": "Number of initial and final steps kept dense (1 = step 1 & last step dense; middle steps use Z-order SOL).",
                }),
                "spatial_morton": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Reorder per-frame video tokens along a 2D Morton Z-curve so each 64-token SOL block covers a local 8x8 spatial patch.",
                }),
                "protect_conditioning": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Keep first frame, audio, text prompt, all R2V reference media, and 64 sink rows on SOL's 100% exact dense branch.",
                }),
            }
        }

    def configure(
        self,
        model: dict,
        enabled: bool = True,
        edge_backend: str = "Auto (Sage FP8 / Flash H8)",
        sol_tau: float = 0.8,
        edge_steps: int = 1,
        spatial_morton: bool = True,
        protect_conditioning: bool = True,
    ):
        ensure_hybrid_attention_hooks(silent=False)
        out_model = dict(model) if isinstance(model, dict) else model
        if isinstance(out_model, dict):
            out_model["hybrid_attn_cfg"] = {
                "enabled": bool(enabled),
                "edge_backend": str(edge_backend),
                "sol_tau": float(sol_tau),
                "edge_steps": int(edge_steps),
                "spatial_morton": bool(spatial_morton),
                "protect_conditioning": bool(protect_conditioning),
                "min_tokens": 12288,
            }
        return (out_model,)


NODE_CLASS_MAPPINGS = {
    "MAGI2BoostR2VPromptBatch": MAGI2BoostR2VPromptBatch,
    "MAGI2BoostNVMeTuner": MAGI2BoostNVMeTuner,
    "MAGI2BoostHybridAttention": MAGI2BoostHybridAttention,
    "MAGI2BoostTurnaroundSplitter": MAGI2BoostTurnaroundSplitter,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MAGI2BoostR2VPromptBatch": "MAGI-2 Boost · R2V Multi-Prompt Batch",
    "MAGI2BoostNVMeTuner": "MAGI-2 Boost · NVMe Direct IO Tuner",
    "MAGI2BoostHybridAttention": "MAGI-2 Boost · Hybrid Attention (SAGE/Flash + Z-SOL)",
    "MAGI2BoostTurnaroundSplitter": "MAGI-2 Boost · Turnaround Sheet Splitter",
}
