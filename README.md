# ComfyUI-MAGI2-R2V-Boost

ComfyUI companion plugin for [`alisson-anjos/MAGI-2-ComfyUI`](https://github.com/alisson-anjos/MAGI-2-ComfyUI) focused on **multi-reference (R2V) throughput**, **Windows NVMe Direct IO speed**, and **character turnaround sheet fidelity** on consumer GPUs (8–32 GB VRAM).

> 面向 [`alisson-anjos/MAGI-2-ComfyUI`](https://github.com/alisson-anjos/MAGI-2-ComfyUI) 的轻量无侵入增强插件，专注解决本地单卡跑 MAGI-2 482B 时的三大痛点：**多参批量并发提速**、**Windows NVMe 碎读掉速**、以及**四视图角色参考图剪裁失真**。

---

## Features / 核心功能

### 1. `MAGI-2 Boost · R2V Multi-Prompt Batch`（多参一次读盘并发多条）
- Upstream `Prompt Batch` supports T2V only. This node accepts **`references` (`MAGI2_REF_SPEC`)** from `MAGI-2 W4A8 · Reference Media (R2V)` and encodes **1–16 distinct R2V prompts** in a single `Qwen3.5-27B W4A8` (`0.90 GiB` VRAM) session.
- Automatically normalizes `@ImageN` / `@FigureN` / `@VideoN` / `@AudioN` / `@RefN` tags and official MAGI-2 enhancer JSON captions.
- Wire directly into `MAGI-2 W4A8 · Sampler` + `MAGI-2 W4A8 · Decode Batch (All Clips)`: the `256 GiB` model is streamed from NVMe **once per denoising step for all N R2V clips**, raising GPU utilization by **3×–4×** and slashing per-clip time.

### 2. `MAGI-2 Boost · NVMe Direct IO Tuner`（Windows NVMe 读盘加速）
- On Windows (`FILE_FLAG_NO_BUFFERING`), upstream defaults (`4 MiB × 12 threads`) can trigger severe NVMe queue contention on small MoE head reads.
- Automatically applies **`64 MiB × 4 threads`** on Windows at plugin import time (zero modification to upstream files, survives `git pull`), and exposes an interactive passthrough node between `Load Model` and `Sampler`.

Measured on Windows 11 + RTX 5070 Ti 16 GB + PCIe 3.0 x4 NVMe (`w4a8_sharded`):

| Read Pattern | Upstream (`4 MiB × 12`) | Tuned (`64 MiB × 4`) | Speedup |
| :--- | ---: | ---: | ---: |
| Cold 4 GiB tensor read | `1.97 GiB/s` | **`3.11 GiB/s`** | **+58%** |
| Single MoE head cold slice (`0.42 GiB`) | `0.46 GiB/s` | **`2.72 GiB/s`** | **5.9×** |
| Full 6.75 GiB MoE layer (`4096` experts) | `2.58 GiB/s` | **`2.97 GiB/s`** | **+15%** |

### 3. `MAGI-2 Boost · Hybrid Attention (SAGE/Flash + Z-SOL)`（首尾稠密 + 中间 2D Z 序 SOL 混合注意力）
- Passthrough node between `Load Model` / `NVMe Tuner` and `Sampler` (also controllable via env var `MAGI2_HYBRID_ATTN=1` for headless Colab G4 / Linux scripts without editing workflows).
- Runs dense **`SageAttention FP8`** (SM120/SM89 `qk_int8 + pv_fp8`) or Linux **`Flash H8`** on the first and last step(s), and **`comfy-kitchen` SOL block-sparse attention** (`tau=0.8`) on middle steps with **2D Morton Z-curve spatial reordering** (`8×8` local patches) and **100% exact conditioning protection** (first frame, audio, text prompt, all R2V references, and 64 distributed sink rows stay on SOL's exact branch).
- Fully compatible with `W4A8`, `W3A8` 3-bit, `DMD2` 6-step LoRA, `_PERSIST_PACKS`, `over_queries`, and `R2V Multi-Prompt Batch`.
- Verified on Blackwell SM120 (`10s @ 25fps`, `117,500` tokens): middle step drops from `72.2 s/step` (`Sage FP8`) to **`37.1 s/step`** (`1.48×` faster 6-step attention total vs pure `Sage FP8`, `>2×` vs BF16 `Flash H8`), with bit-exact `over_queries` parity and `0.038` conditioning relative error.

### 4. `MAGI-2 Boost · Turnaround Sheet Splitter`（角色四视图智能拆图）
- Splits a 16:9 turnaround sheet (left portrait close-up + right front/side/back full-body views) into high-occupancy **`portrait_crop`**, **`front_body_crop`**, and **`full_views_crop`** tensors.
- Plug `portrait_crop` and `front_body_crop` into separate slots (`image`, `image_2`) of `Reference Media (R2V)` so MAGI-2 preserves both exact facial features and costume cutouts without over-armoring exposed areas.

---

## Installation & Updates / 安装与更新

Requires [`alisson-anjos/MAGI-2-ComfyUI`](https://github.com/alisson-anjos/MAGI-2-ComfyUI) installed in `ComfyUI/custom_nodes/MAGI-2-ComfyUI`.

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/ash-629/ComfyUI-MAGI2-R2V-Boost.git
```

Update anytime:
```bash
cd ComfyUI/custom_nodes/ComfyUI-MAGI2-R2V-Boost
git pull
```

---

## Included Workflow / 内置工作流

- [`examples/r2v_multi_prompt_batch_5070ti.json`](examples/r2v_multi_prompt_batch_5070ti.json): Ready-to-run R2V Multi-Prompt Batch workflow tuned for 16 GB VRAM + 96 GB RAM (`64 MiB × 4` NVMe Tuner + `Expert Reuse (1.5x, Live Attn)` + `Sol Sparse` + `Decode Batch`).

## License

MIT
