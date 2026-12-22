---
license: cc-by-nc-sa-4.0
language:
- ja
pipeline_tag: image-to-text
tags:
- ocr
- manga
- japanese
- character-detection
- onnx
datasets:
- JustANormalTinkerer/animetext-ocr
tasks:
- ocr-recognition
frameworks:
- pytorch
- onnx
---

# manga-ocr-charspot

English | [中文](README_zh.md) · [GitHub](https://github.com/muscgab/manga-ocr-charspot) · [Hugging Face](https://huggingface.co/muscgab/manga-ocr-charspot)

Unified repository for the **CharSpot** Japanese manga text-box OCR family (**`base`** 44.2M / **`small`** 11.0M / **`nano`** 1.7M). Every model detects each character in a cropped text box, classifies it, and orders characters with a learned reading-order head (no autoregressive text decoder), returning both the reading-order text and per-character boxes and scores.

> **Do not `git clone` the Hugging Face weights repository** (~811 MB across all 3 tiers and variants). Use the lightweight Python package (downloads only the single file you need with SHA-256 verification), `hf download --include`, or direct HTTP links below.
>
> **Backward compatibility**: The legacy standalone repositories (`muscgab/manga-ocr-charspot-small`, `muscgab/manga-ocr-charspot-nano`) and the `small/` / `nano/` subdirectories in GitHub remain intact so existing integrations continue to work without breaking.

---

## Model Tiers & Accuracy

All models are evaluated with the official `eval/score.py` scorers (RIN v1.2) on full **JMangaBench_Read v1.3.3** (7,789 boxes) and **JMangaBench_Hard v1.1** (2,980 boxes).

| Tier | Params | Default ONNX (`model.onnx`) | Read v1.3.3 Comp ↑ / CER ↓ / EM ↑ | Read `printed` / `non_printed` / `horiz` EM ↑ | JMB-Hard v1.1 Score ↑ / CER ↓ / EM ↑ | Primary Niche |
| :--- | ---: | ---: | :---: | :---: | :---: | :--- |
| **`base`** (S2, `THR=0.15`) | 44.15M | 176.9 MB | **98.42** / **0.95%** / **94.84%** | **96.97%** / **88.28%** / **87.70%** | **96.23** / **4.36%** / **89.56%** | Highest accuracy (handwriting, SFX, long/horizontal lines, GPU / desktop) |
| **`small`** (`THR=0.30`) | 10.96M | 43.97 MB | 97.17 / 1.37% / 92.37% | 96.49% / 79.71% / 75.40% | 90.30 / 11.01% / 75.17% | Balanced desktop CPU workhorse |
| **`nano`** (`THR=0.30`, 196 cells) | 1.70M | 6.92 MB | 95.75 / 2.14% / 89.40% | 95.59% / 70.35% / 65.83% | 85.33 / 17.47% / 66.04% | Ultra-light edge / browser / mobile printed dialogue |

*With optional `2×2` embedded cascade (`fast` / `q8_fast`): **`small`** improves to Read **97.53–97.55 / EM 92.76%** and Hard **90.86–90.88 / EM 76.14%–76.21%** (acting as multi-scale TTA for large handwriting/SFX); **`base`** holds Read **98.42–98.44 / EM 94.84%–94.88%** with a slight **−0.54 pp** EM drop on Hard (**96.19 / EM 89.06%**).*

---

## ONNX Variants & Cross-Platform Speed

All single-file ONNX graphs share the exact drop-in I/O contract (`img [1,3,H,W]` raw 0–255 RGB float32 → `boxes [N,4], scores [N], ids [N], order [N]`), contain **zero `ScatterND`** (fixing CUDA EP atomic reduction warnings/drift) and **zero asymmetric Stem `Pad`**.

**Default `model.onnx` is always non-cascade FP32** for maximum compatibility, exact benchmark parity, and fast GPU execution. Optional acceleration files are selected explicitly:

| File | Size | Target Hardware | M1 Pro (ORT 1.23.2 CPU) mean / p50 | Xeon Gold 6148 (non-VNNI, ORT 1.31.0) mean / p50 | RTX 2080 Ti (ORT 1.23.2 CUDA EP) mean | Full Accuracy (Read EM / Hard EM) |
| :--- | ---: | :--- | :---: | :---: | :---: | :---: |
| `base/model.onnx` *(default)* | 176.9 MB | All x86 CPU / CUDA / GPU | 75.4 / 74.6 ms (8T) | 68.1 / 66.9 ms (8T) | **15.24 ms** | **94.84%** / **89.56%** |
| `base/model_fast.onnx` | 177.2 MB | Non-VNNI x86 CPU (`2×2` cascade) | 41.7 / 29.3 ms (8T) | **45.3 / 30.8 ms** (8T) | 22.1 ms *(avoid on GPU)* | **94.88%** / 89.06% |
| `base/model_q8.onnx` | 49.5 MB | ARM64 / Apple Silicon (non-cascade Q8) | 56.2 / 55.2 ms (8T) | 107.4 ms *(no VNNI)* | CPU-only op | **94.84%** / **89.60%** |
| `base/model_q8_fast.onnx` | 49.8 MB | ARM64 / Apple Silicon (Q8 + cascade) | **31.5 / 21.7 ms** (8T) | 61.5 ms *(no VNNI)* | CPU-only op | **94.84%** / 89.06% |
| `base/model.safetensors` | 176.6 MB | PyTorch CUDA (Triton fused + Graphs) | — | — | **3.70 ms** *(Triton, 677 img/s @ B=1024)* | **94.84%** / **89.60%** |
| `small/model.onnx` *(default)* | 43.97 MB | All x86 CPU / CUDA / GPU | 24.66 / 20.22 ms (8T) | 21.87 / 21.79 ms (8T) | **10.65 ms** *(3.09× vs v1.0)* | 92.37% / 75.17% |
| `small/model_fast.onnx` | 44.15 MB | Non-VNNI x86 CPU (NCHW + cascade) | — | **18.28 / 9.49 ms** (8T) | 27+ ms *(avoid on GPU)* | **92.76%** / **76.21%** |
| `small/model_q8.onnx` | 12.95 MB | ARM64 / Apple Silicon (non-cascade Q8) | 19.77 / 19.60 ms (4T) | 36.1 ms *(no VNNI)* | CPU-only op | 92.30% / 75.00% |
| `small/model_q8_fast.onnx` | 13.13 MB | ARM64 / Apple Silicon (Q8 + cascade) | **14.05 / 7.39 ms** (8T) | 30.2 ms *(no VNNI)* | CPU-only op | **92.76%** / **76.14%** |
| `small/model.safetensors` | 43.86 MB | PyTorch CUDA Graphs | — | — | **7.2 ms** *(289 img/s)* | 92.37% / 75.17% |
| `nano/model.onnx` *(default)* | 6.92 MB | All CPU (NCHW FP32, 196 cells) | 6.54 / 6.58 ms (4T) | **6.29 / 6.42 ms** (8T) | 26.43 ms | 89.40% / 66.04% |
| `nano/model_gpu.onnx` | 6.92 MB | CUDA / GPU ONNX EP (NHWC FP32) | 6.28 / 5.99 ms (4T) | 8.39 ms | **9.32 ms** *(3.14× vs v1.1)* | 89.40% / 66.04% |
| `nano/model_q8.onnx` | 2.17 MB | ARM64 / Mobile (non-cascade Q8) | **5.74 / 5.59 ms** (4T) | 12.9 ms *(no VNNI)* | CPU-only op | 89.27% / 65.94% |
| `nano/model.safetensors` | 6.83 MB | PyTorch CUDA Graphs (FP16) | — | — | **5.2 ms** *(633 img/s)* | 89.40% / 66.04% |

*CPU timings: 100 real Read crops interleaved, excluding PIL resize, `session.force_spinning_stop=1`. Note: `q8` uses `MatMulNBits`, which accelerates ARM64 (NEON/DotProd) and VNNI x86 (unverified on consumer VNNI hardware), but is slower on older non-VNNI x86 CPUs; `nano` is fastest at 4 threads on M1 and does not benefit from `2×2` cascade at 196 cells. Embedded `If` cascades (`*_fast.onnx`) are verified on macOS/Linux ORT CPU and CUDA EP; DirectML/CoreML/mobile/ort-web compatibility is unverified.*

---

## Quick Start

### 1. Python Package (recommended — downloads only the single file you use)

```bash
pip install "git+https://github.com/muscgab/manga-ocr-charspot[cpu]"    # ONNX Runtime CPU
# Optional: "[cuda]" for PyTorch GPU, "[triton]" for base S2 fused Triton CUDA Graphs (Linux NVIDIA)
```

```python
from manga_ocr_charspot import MangaOcrCharspot

# Default: non-cascade FP32 ONNX on CPU (or PyTorch CUDA if available)
ocr = MangaOcrCharspot("base")                              # "base" | "small" | "nano"
print(ocr("crop.png"))                                      # -> str
print(ocr.read("crop.png"))                                 # -> {"text": ..., "chars": [{"char", "box", "score"}, ...]}

# Explicit CPU acceleration variants:
ocr_mac = MangaOcrCharspot("base", backend="onnx", variant="q8_fast")   # Apple Silicon / ARM64 (49.8 MB)
ocr_x86 = MangaOcrCharspot("base", backend="onnx", variant="fast")      # Older non-VNNI x86 CPU (cascade FP32)
ocr_nano = MangaOcrCharspot("nano", backend="onnx", variant="q8")       # 2.17 MB ultra-light ARM64
```

CLI:

```bash
manga-ocr-charspot --model base crop.png                    # default fp32
manga-ocr-charspot --model small --variant q8_fast --chars crop.png
manga-ocr-charspot --model base --variant q8 --download-only
```

### 2. Single-File Download for Non-Python Runtimes (Rust / C# / Swift / JS)

Download only the model file + `vocab.json` via `hf` CLI or direct URL (see [`manifest.json`](manifest.json) for machine-readable sizes & SHA-256):

```bash
# Example: download only charspot-small Q8 fast (13.1 MB)
hf download muscgab/manga-ocr-charspot --include "small/model_q8_fast.onnx" "small/config.json" "small/vocab.json"
```

Direct URLs:
- `https://huggingface.co/muscgab/manga-ocr-charspot/resolve/main/<tier>/<file>`
- Replace `<tier>` with `base`, `small`, or `nano`, and `<file>` with any filename from the table above plus `vocab.json`.

---

## License & Provenance

- **Code**: Apache License 2.0 ([LICENSE](LICENSE)).
- **Model weights**: CC BY-NC-SA 4.0 ([LICENSE_MODEL](LICENSE_MODEL)); commercial use requires separate permission.
- Provenance details: [base/NOTICE.md](base/NOTICE.md), [small/NOTICE.md](small/NOTICE.md), [nano/NOTICE.md](nano/NOTICE.md).
