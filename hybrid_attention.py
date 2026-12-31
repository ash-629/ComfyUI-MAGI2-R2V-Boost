"""Step-scheduled Hybrid Attention (Edge Sage FP8 / Flash H8 + Middle 2D Morton Z-order SOL)
for alisson-anjos/MAGI-2-ComfyUI (compatible with W4A8, W3A8 3-bit, DMD2 6-step LoRA, and _PERSIST_PACKS).

Key design (inspired by Work-Fisher/WF-MAGI2, decoupled from its DMD2/cache locks):
1. Edge steps (step 1 and final step, configurable via edge_steps):
   Run dense exact/FP8 attention (SM120/SM89 SageAttention qk_int8+pv_fp8, or Linux Flash H8 BF16)
   to lock global composition, R2V identity, and final high-frequency textures.
2. Middle steps (steps 2 .. total_steps-1):
   Run comfy-kitchen SOL block-sparse attention (default tau=0.8) with:
   - 2D Morton (Z-curve) spatial reordering within each video frame so every 64-token SOL block
     maps to a compact 8x8 local 2D spatial patch instead of a thin horizontal scanline.
   - 100% exact dense conditioning branch (`sink_blocks` / `sink_q`) covering first-frame I2V,
     audio latents, text prompt, all R2V reference images/videos/audios, and 64 distributed sink rows.
   - Automatic VRAM headroom group sizing (8 -> 4 -> 2 -> 1 Q heads) and first-group finiteness
     self-check with graceful fallback to edge_backend on any kernel/OOM fault.
"""

from __future__ import annotations

from contextvars import ContextVar
from functools import lru_cache, partial
import logging
import math
import os
import sys
import weakref
from typing import Any

import torch

log = logging.getLogger(__name__)

_SINK_ROWS = 64
_HYBRID_SESSION: ContextVar["HybridAttentionSession | None"] = ContextVar("magi2_hybrid_attn_session", default=None)
_HOOKED_MODULES: set[int] = set()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def env_hybrid_config() -> dict[str, Any] | None:
    """Return hybrid attention config from env vars when MAGI2_HYBRID_ATTN=1 is set."""
    if not _env_bool("MAGI2_HYBRID_ATTN", False):
        return None
    return {
        "enabled": True,
        "edge_backend": os.environ.get("MAGI2_HYBRID_EDGE", "Auto (Sage FP8 / Flash H8)").strip()
        or "Auto (Sage FP8 / Flash H8)",
        "sol_tau": float(os.environ.get("MAGI2_HYBRID_TAU", "0.8")),
        "edge_steps": max(1, int(os.environ.get("MAGI2_HYBRID_EDGE_STEPS", "1"))),
        "spatial_morton": _env_bool("MAGI2_HYBRID_MORTON", True),
        "protect_conditioning": _env_bool("MAGI2_HYBRID_EXACT_COND", True),
        "min_tokens": max(2048, int(os.environ.get("MAGI2_HYBRID_MIN_TOKENS", "12288"))),
    }


def _arch_tag(device: torch.device) -> str | None:
    if torch.version.hip or device.type != "cuda":
        return None
    major, minor = torch.cuda.get_device_capability(device)
    return f"sm{major}{minor}" if major >= 8 else None


@lru_cache(maxsize=8)
def _morton_frame_order(height: int, width: int) -> tuple[int, ...]:
    """2D Morton Z-curve permutation for a single (height, width) latent frame."""
    def interleave(n: int) -> int:
        out = 0
        for bit in range(n.bit_length()):
            out |= ((n >> bit) & 1) << (2 * bit)
        return out

    area = height * width
    return tuple(sorted(range(area), key=lambda p: interleave(p % width) + 2 * interleave(p // width)))


def build_video_order(
    grid: tuple[int, int, int],
    has_first_frame: bool,
    valid: int,
    device: torch.device,
    spatial_morton: bool = True,
) -> tuple[torch.Tensor, int]:
    """Reorder sequence rows into [generated_video (optionally 2D Morton) | first_frame | audio | text | R2V refs]."""
    frames, height, width = grid
    area = height * width
    offset = area if has_first_frame else 0
    end = frames * area
    if not (0 <= offset < end <= valid):
        raise ValueError(f"Invalid MAGI-2 video grid {grid} for valid={valid} (first_frame={has_first_frame})")

    if spatial_morton and area > 1:
        frame_perm = torch.tensor(_morton_frame_order(height, width), dtype=torch.long)
        frame_starts = torch.arange(offset, end, area, dtype=torch.long)[:, None]
        video = (frame_starts + frame_perm[None, :]).flatten()
    else:
        video = torch.arange(offset, end, dtype=torch.long)

    parts = [video]
    if offset > 0:
        parts.append(torch.arange(offset, dtype=torch.long))
    if end < valid:
        parts.append(torch.arange(end, valid, dtype=torch.long))
    return torch.cat(parts).to(device=device, non_blocking=True), int(end - offset)


@lru_cache(maxsize=4)
def _resolve_sol_backend(device_index: int):
    device = torch.device("cuda", device_index)
    import comfy_kitchen as ck
    from comfy_kitchen.backends import cuda as ck_cuda

    avail_fn = getattr(ck, "sol_attn_is_available", None)
    if callable(avail_fn):
        try:
            ok = bool(avail_fn(device, 128))
        except TypeError:
            ok = bool(avail_fn(device))
        if not ok:
            raise RuntimeError(f"comfy_kitchen.sol_attn_is_available returned False on {device}")
    sol_fn = getattr(ck_cuda, "sol_attn", None) or getattr(ck, "sol_attn", None)
    if not callable(sol_fn):
        raise RuntimeError("comfy_kitchen CUDA sol_attn not available")
    plan_fn = getattr(getattr(ck_cuda, "_C", None), "sol_attn_plan", None)
    return sol_fn, plan_fn


@lru_cache(maxsize=4)
def _resolve_sage_op(device_index: int):
    device = torch.device("cuda", device_index)
    arch = _arch_tag(device)
    if not arch:
        raise ImportError("SageAttention requires SM80+ CUDA GPU")
    import sageattention as sa

    if arch in ("sm120", "sm121"):
        fn = getattr(sa, "sageattn_qk_int8_pv_fp8_cuda", None)
        sm89_ok = getattr(getattr(sa, "core", sa), "SM89_ENABLED", True)
        if callable(fn) and sm89_ok:
            return partial(fn, qk_quant_gran="per_warp", pv_accum_dtype="fp32+fp16"), f"SageAttention FP8 ({arch})"
        # If wheel was built without SM89 FP8 cubins (e.g. Linux SM120-only wheel), prefer Flash H8 on Linux
        # or auto-dispatched sageattn if available.
        if _flash_h8_available():
            raise ImportError(f"SageAttention wheel lacks SM89 FP8 kernel on {arch}; using Flash H8")
    elif arch == "sm89":
        fn = getattr(sa, "sageattn_qk_int8_pv_fp8_cuda", None)
        if callable(fn) and getattr(getattr(sa, "core", sa), "SM89_ENABLED", True):
            return fn, f"SageAttention FP8 ({arch})"
    elif arch in ("sm80", "sm86", "sm87"):
        fn = getattr(sa, "sageattn_qk_int8_pv_fp16_cuda", None)
        if callable(fn):
            return fn, f"SageAttention FP16 ({arch})"

    fn = getattr(sa, "sageattn", None)
    if callable(fn):
        return fn, f"SageAttention ({arch})"
    raise ImportError("No compatible SageAttention kernel found")


def _flash_h8_available() -> bool:
    return (
        not sys.platform.startswith("win")
        and hasattr(torch.ops, "aten")
        and hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention")
    )


def _sol_extra_bytes(plan_fn, valid: int, group: int) -> int:
    total = valid + _SINK_ROWS
    # Packed Q, K, V, Out (BF16) + FP32 key_bias & log2 copy + allocator margin.
    base = (288 << 20) + group * total * (4 * 128 * 2 + 8)
    if callable(plan_fn):
        try:
            plan = plan_fn(group, total, 1, token_aug=0)
            return base + int(plan["total"])
        except Exception:
            pass
    return base + group * total * 256


def _sol_group(
    sol_fn,
    q_g: torch.Tensor,
    k_g: torch.Tensor,
    v_g: torch.Tensor,
    sinks_g: torch.Tensor,
    order: torch.Tensor,
    video_len: int,
    tau: float,
    protect_conditioning: bool,
) -> torch.Tensor:
    """Run SOL block-sparse attention on one GQA head group (q_g: [N, g, 128], k_g/v_g: [N, 1, 128])."""
    rows, heads, dim = q_g.shape
    total = rows + _SINK_ROWS

    def pack_q(x: torch.Tensor) -> torch.Tensor:
        out = x.new_empty((heads, total, 1, dim))
        out[:, :rows, 0].copy_(x.index_select(0, order).transpose(0, 1))
        out[:, rows:].zero_()
        return out

    def pack_kv(x: torch.Tensor) -> torch.Tensor:
        # Single KV head shared across all `heads` Q heads in the GQA group.
        reordered = x.index_select(0, order)[:, 0, :]  # [rows, dim]
        out = x.new_empty((heads, total, 1, dim))
        out[:, :rows, 0].copy_(reordered.unsqueeze(0).expand(heads, -1, -1))
        out[:, rows:].zero_()
        return out

    bias = torch.zeros((heads, total), device=q_g.device, dtype=torch.float32)
    bias[:, rows:].copy_(sinks_g.float()[:, None] - math.log(_SINK_ROWS))

    if protect_conditioning:
        exact = [video_len // 64, (total + 63) // 64]
    else:
        exact = [rows // 64, (total + 63) // 64]

    out = sol_fn(
        pack_q(q_g),
        pack_kv(k_g),
        pack_kv(v_g),
        tau=float(tau),
        sink_blocks=exact,
        sink_q=exact,
        key_bias=bias,
        tail=True,
    )
    return out[:, :rows, 0].transpose(0, 1)


def _sage_group(
    sage_op,
    q_g: torch.Tensor,
    k_g: torch.Tensor,
    v_g: torch.Tensor,
    sinks_g: torch.Tensor,
) -> torch.Tensor:
    """Run SageAttention on one GQA head group (NHD layout, exact sink weighting)."""
    values, lse = sage_op(
        q_g.contiguous().unsqueeze(0),
        k_g.contiguous().unsqueeze(0),
        v_g.contiguous().unsqueeze(0),
        tensor_layout="NHD",
        is_causal=False,
        return_lse=True,
    )
    if lse.shape != (1, q_g.shape[1], q_g.shape[0]) or values.shape != (1, *q_g.shape):
        raise ValueError(f"Unexpected SageAttention output/LSE shape: {tuple(values.shape)}, {tuple(lse.shape)}")
    mass = torch.sigmoid(lse[0].t().float() - sinks_g.float())
    out = values[0]
    torch.mul(out, mass.to(out.dtype).unsqueeze(-1), out=out)
    return out


def _flash_h8_group(
    q_g: torch.Tensor,
    k_g: torch.Tensor,
    v_g: torch.Tensor,
    sinks_g: torch.Tensor,
) -> torch.Tensor:
    """Run Linux PyTorch native FlashAttention-2 (Flash H8) with exact sink weighting."""
    rows, heads, _ = q_g.shape
    qh = q_g.transpose(0, 1).contiguous().unsqueeze(0)  # [1, g, N, D]
    kh = k_g[:, 0].unsqueeze(0).expand(heads, -1, -1).contiguous().unsqueeze(0)
    vh = v_g[:, 0].unsqueeze(0).expand(heads, -1, -1).contiguous().unsqueeze(0)
    y, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(qh, kh, vh, 0.0, False, False)
    weight = torch.sigmoid(lse[0].float() - sinks_g.float()[:, None])
    out = (y[0].float() * weight.unsqueeze(-1)).to(q_g.dtype)
    return out.transpose(0, 1).contiguous()


class HybridAttentionSession:
    """Per-clip step-scheduled Hybrid Attention controller (Edge Sage/Flash + Middle 2D Z-order SOL)."""

    def __init__(
        self,
        *,
        grid: tuple[int, int, int],
        has_first_frame: bool,
        total_steps: int,
        edge_backend: str = "Auto (Sage FP8 / Flash H8)",
        sol_tau: float = 0.8,
        edge_steps: int = 1,
        spatial_morton: bool = True,
        protect_conditioning: bool = True,
        min_tokens: int = 12288,
    ) -> None:
        self.grid = tuple(int(x) for x in grid)
        self.has_first_frame = bool(has_first_frame)
        self.total_steps = max(1, int(total_steps))
        self.edge_backend_pref = str(edge_backend)
        self.sol_tau = float(sol_tau)
        self.edge_steps = max(1, int(edge_steps))
        self.spatial_morton = bool(spatial_morton)
        self.protect_conditioning = bool(protect_conditioning)
        self.min_tokens = int(min_tokens)

        self._wrapper_ref: weakref.ReferenceType | None = None
        self._sol_fn = None
        self._sol_plan_fn = None
        self._sol_disabled = False
        self._sol_checked = False
        self._sol_group_size = 8
        self._order_cache: dict[tuple[int, int], tuple[torch.Tensor, int]] = {}

        self._sage_op = None
        self._sage_label = ""
        self._sage_failed = False

        self.edge_calls = 0
        self.sol_calls = 0
        self.fallback_calls = 0
        self._banner_printed = False

    def attach_wrapper(self, wrapper: Any) -> None:
        self._wrapper_ref = weakref.ref(wrapper)
        w_steps = getattr(wrapper, "total_steps", None)
        if isinstance(w_steps, int) and w_steps > 0:
            self.total_steps = w_steps

    def current_step_1based(self) -> int:
        if self._wrapper_ref is not None:
            w = self._wrapper_ref()
            if w is not None:
                step_idx = getattr(w, "_step_idx", 0)
                w_steps = getattr(w, "total_steps", None)
                if isinstance(w_steps, int) and w_steps > 0:
                    self.total_steps = w_steps
                return int(step_idx) + 1
        return 1

    def _is_edge_step(self, step_1based: int) -> bool:
        if self.total_steps <= 2 * self.edge_steps:
            return True
        return step_1based <= self.edge_steps or step_1based > (self.total_steps - self.edge_steps)

    def _resolve_edge_mode(self, device: torch.device) -> str:
        pref = self.edge_backend_pref.lower()
        if "flash" in pref and "sage" not in pref:
            if _flash_h8_available():
                return "flash_h8"
            log.warning("[MAGI2-HybridAttn] Flash H8 requested but unavailable on this platform; using SageAttention.")
        if "sage" in pref or "auto" in pref:
            if not self._sage_failed:
                try:
                    if self._sage_op is None:
                        self._sage_op, self._sage_label = _resolve_sage_op(device.index or 0)
                    return "sage"
                except Exception as exc:
                    self._sage_failed = True
                    log.warning("[MAGI2-HybridAttn] SageAttention unavailable (%s); trying Flash H8.", exc)
        if _flash_h8_available():
            return "flash_h8"
        return "fallback"

    def _ensure_sol(self, device: torch.device, valid: int) -> tuple[torch.Tensor, int] | None:
        if self._sol_disabled or valid < self.min_tokens:
            return None
        dev_idx = device.index or 0
        if self._sol_fn is None:
            try:
                self._sol_fn, self._sol_plan_fn = _resolve_sol_backend(dev_idx)
            except Exception as exc:
                self._sol_disabled = True
                log.warning("[MAGI2-HybridAttn] SOL unavailable (%s); using edge backend for all steps.", exc)
                return None

        key = (dev_idx, valid)
        cached = self._order_cache.get(key)
        if cached is None:
            try:
                order, video_len = build_video_order(
                    self.grid, self.has_first_frame, valid, device, spatial_morton=self.spatial_morton
                )
            except Exception as exc:
                self._sol_disabled = True
                log.warning("[MAGI2-HybridAttn] SOL layout mismatch (%s); falling back to edge backend.", exc)
                return None
            if video_len < 256:
                return None
            cached = (order, video_len)
            self._order_cache[key] = cached

        # Dynamically shrink Q-head batch size if VRAM headroom is tight.
        try:
            free_b, _ = torch.cuda.mem_get_info(device)
            while self._sol_group_size > 1 and free_b < _sol_extra_bytes(self._sol_plan_fn, valid, self._sol_group_size):
                self._sol_group_size //= 2
                print(
                    f"[MAGI2-HybridAttn] Tight VRAM ({free_b / (1024**3):.2f} GiB free): "
                    f"shrinking SOL head group to {self._sol_group_size}.",
                    flush=True,
                )
        except Exception:
            pass
        return cached

    def _print_banner(self, device: torch.device, valid: int) -> None:
        if self._banner_printed:
            return
        self._banner_printed = True
        edge_mode = self._resolve_edge_mode(device)
        edge_desc = self._sage_label if edge_mode == "sage" else ("Flash H8 (BF16)" if edge_mode == "flash_h8" else "Fallback")
        mid_lo = self.edge_steps + 1
        mid_hi = self.total_steps - self.edge_steps
        mid_desc = f"steps {mid_lo}..{mid_hi}" if mid_lo <= mid_hi else "none (edge-only)"
        print(
            f"[MAGI2-HybridAttn] Active | tokens={valid} | grid={self.grid} | first_frame={self.has_first_frame} | "
            f"edge={edge_desc} (first/last {self.edge_steps} step(s)) | "
            f"middle=Z-order SOL (tau={self.sol_tau:g}, morton={self.spatial_morton}, "
            f"exact_cond={self.protect_conditioning}, {mid_desc})",
            flush=True,
        )

    def report(self) -> None:
        print(
            f"[MAGI2-HybridAttn] Summary: edge_calls={self.edge_calls} | sol_calls={self.sol_calls} "
            f"(tau={self.sol_tau:g}) | fallbacks={self.fallback_calls}",
            flush=True,
        )

    @torch.inference_mode()
    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        sinks: torch.Tensor,
        valid: int,
        *,
        over_queries: bool = False,
    ) -> torch.Tensor | None:
        """Compute attention output or return None to let upstream attention handle it."""
        if (
            q.ndim != 3
            or q.shape[1:] != (64, 128)
            or k.shape[1:] != (8, 128)
            or v.shape != k.shape
            or not q.is_cuda
            or q.dtype != torch.bfloat16
            or not (0 < valid <= q.shape[0])
        ):
            return None

        device = q.device
        self._print_banner(device, valid)

        step = self.current_step_1based()
        use_sol = not self._is_edge_step(step)
        sol_info = self._ensure_sol(device, valid) if use_sol else None

        out = q if over_queries else torch.empty_like(q)
        out[valid:].zero_()

        if sol_info is not None:
            order, video_len = sol_info
            g = self._sol_group_size
            try:
                for start in range(0, 64, g):
                    hs = slice(start, start + g)
                    ks = slice(start // 8, start // 8 + 1)
                    res = _sol_group(
                        self._sol_fn,
                        q[:valid, hs],
                        k[:valid, ks],
                        v[:valid, ks],
                        sinks[hs],
                        order,
                        video_len,
                        self.sol_tau,
                        self.protect_conditioning,
                    )
                    if not self._sol_checked:
                        if res.shape != (valid, g, 128) or not torch.isfinite(res).all().item():
                            raise ValueError("SOL first-group sanity check failed (non-finite or bad shape)")
                        self._sol_checked = True
                    out[:valid, hs].index_copy_(0, order, res)
                    del res
                self.sol_calls += 1
                return out
            except Exception as exc:
                self._sol_disabled = True
                self.fallback_calls += 1
                log.warning(
                    "[MAGI2-HybridAttn] SOL failed at step %d (%s: %s); falling back to edge backend.",
                    step,
                    type(exc).__name__,
                    str(exc)[:180],
                )
                # If over_queries=True and we already overwrote part of q, cannot safely replay from q.
                if over_queries and start > 0:
                    raise

        # Edge backend path (SageAttention FP8 or Linux Flash H8)
        edge_mode = self._resolve_edge_mode(device)
        if edge_mode == "fallback":
            self.fallback_calls += 1
            return None

        try:
            for start in range(0, 64, 8):
                hs = slice(start, start + 8)
                ks = slice(start // 8, start // 8 + 1)
                if edge_mode == "sage":
                    res = _sage_group(self._sage_op, q[:valid, hs], k[:valid, ks], v[:valid, ks], sinks[hs])
                else:
                    res = _flash_h8_group(q[:valid, hs], k[:valid, ks], v[:valid, ks], sinks[hs])
                out[:valid, hs].copy_(res)
                del res
            self.edge_calls += 1
            return out
        except Exception as exc:
            if edge_mode == "sage":
                self._sage_failed = True
            self.fallback_calls += 1
            log.warning(
                "[MAGI2-HybridAttn] Edge backend '%s' failed (%s: %s); delegating to upstream.",
                edge_mode,
                type(exc).__name__,
                str(exc)[:180],
            )
            if edge_mode == "sage" and _flash_h8_available():
                try:
                    for start in range(0, 64, 8):
                        hs = slice(start, start + 8)
                        ks = slice(start // 8, start // 8 + 1)
                        res = _flash_h8_group(q[:valid, hs], k[:valid, ks], v[:valid, ks], sinks[hs])
                        out[:valid, hs].copy_(res)
                        del res
                    self.edge_calls += 1
                    return out
                except Exception:
                    pass
            if over_queries:
                raise
            return None


def install_hybrid_attention_hooks(pipeline_mod, attention_mod, w4a8_ops_mod) -> bool:
    """Idempotently wrap MAGI-2-ComfyUI's sample_latents, grouped attention, and StreamingMagi2Wrapper."""
    key = id(pipeline_mod)
    if key in _HOOKED_MODULES:
        return False

    # 1. Hook StreamingMagi2Wrapper.__init__ so active session tracks exact _step_idx & total_steps.
    wrapper_cls = getattr(w4a8_ops_mod, "StreamingMagi2Wrapper", None)
    if wrapper_cls is not None and not getattr(wrapper_cls, "_magi2_hybrid_hooked", False):
        orig_init = wrapper_cls.__init__

        def _wrapped_init(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            sess = _HYBRID_SESSION.get()
            if sess is not None:
                sess.attach_wrapper(self)

        wrapper_cls.__init__ = _wrapped_init
        wrapper_cls._magi2_hybrid_hooked = True

    # 2. Hook attention.grouped (dynamically looked up by attention.dispatch).
    orig_grouped = attention_mod.grouped
    over_q_var = getattr(attention_mod, "over_queries", None)

    def _hybrid_grouped(q, k, v, sinks, valid, mode, *args, **kwargs):
        sess = _HYBRID_SESSION.get()
        rows = kwargs.get("rows", None)
        if sess is not None and (rows is None or rows == valid):
            over_q = bool(over_q_var.get()) if over_q_var is not None else False
            out = sess(q, k, v, sinks, valid, over_queries=over_q)
            if out is not None:
                return out
        return orig_grouped(q, k, v, sinks, valid, mode, *args, **kwargs)

    attention_mod.grouped = _hybrid_grouped

    # 3. Hook pipeline.sample_latents to bind per-clip HybridAttentionSession.
    orig_sample_latents = pipeline_mod.sample_latents

    def _hybrid_sample_latents(
        model_bundle: dict,
        cond: dict,
        width: int,
        height: int,
        seconds: float,
        fps: float,
        steps: int,
        top_k: int,
        seed: int,
        *args,
        **kwargs,
    ):
        cfg = None
        if isinstance(model_bundle, dict):
            cfg = model_bundle.get("hybrid_attn_cfg")
        if cfg is None:
            cfg = env_hybrid_config()

        if not cfg or not cfg.get("enabled", True):
            return orig_sample_latents(model_bundle, cond, width, height, seconds, fps, steps, top_k, seed, *args, **kwargs)

        # Compute exact (T, H, W) grid matching MAGI-2 latent_lengths.
        first_frame = args[0] if len(args) >= 1 else kwargs.get("first_frame", None)
        sigmas = args[8] if len(args) >= 9 else kwargs.get("sigmas", None)
        eff_steps = max(1, int(sigmas.numel()) - 1) if (sigmas is not None and hasattr(sigmas, "numel")) else int(steps)

        tail = 1 if float(fps) == 25.0 else 0
        raw_frames = float(seconds) * float(fps)
        snapped = round(raw_frames) if math.isclose(raw_frames, round(raw_frames), rel_tol=0.0, abs_tol=1e-6) else raw_frames
        t_lat = max(1, math.ceil((snapped - 1 - tail) / 4) + 1)
        grid = (t_lat, int(height) // 16, int(width) // 16)

        sess = HybridAttentionSession(
            grid=grid,
            has_first_frame=(first_frame is not None),
            total_steps=eff_steps,
            edge_backend=cfg.get("edge_backend", "Auto (Sage FP8 / Flash H8)"),
            sol_tau=float(cfg.get("sol_tau", 0.8)),
            edge_steps=int(cfg.get("edge_steps", 1)),
            spatial_morton=bool(cfg.get("spatial_morton", True)),
            protect_conditioning=bool(cfg.get("protect_conditioning", True)),
            min_tokens=int(cfg.get("min_tokens", 12288)),
        )

        # Ensure upstream attention.dispatch enters attention.grouped instead of bypassing on "Default".
        # attention_backend is positional index 10 in *args (after seed) or keyword 'attention_backend'.
        new_args = list(args)
        new_kwargs = dict(kwargs)
        default_dispatch_mode = "Flash H8" if _flash_h8_available() else "SageAttention"
        if len(new_args) >= 11:
            if new_args[10] in ("Default", "Spark", "Similar"):
                new_args[10] = default_dispatch_mode
        else:
            cur_mode = new_kwargs.get("attention_backend", "Default")
            if cur_mode in ("Default", "Spark", "Similar"):
                new_kwargs["attention_backend"] = default_dispatch_mode

        token = _HYBRID_SESSION.set(sess)
        try:
            return orig_sample_latents(
                model_bundle, cond, width, height, seconds, fps, steps, top_k, seed, *new_args, **new_kwargs
            )
        finally:
            _HYBRID_SESSION.reset(token)
            sess.report()

    pipeline_mod.sample_latents = _hybrid_sample_latents
    _HOOKED_MODULES.add(key)
    print(
        "[MAGI2-HybridAttn] Hooks installed (compatible with W4A8/W3A8, DMD2 LoRA, _PERSIST_PACKS, and R2V Batch).",
        flush=True,
    )
    return True
