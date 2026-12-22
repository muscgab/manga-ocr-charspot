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

OCR for Japanese manga text boxes by character detection. Each model detects every character in a cropped text box, classifies it, and puts the characters in reading order with a learned ordering head; there is no text decoder. Besides the text, it returns a box and a score for each character.

This repository holds the unified `manga-ocr-charspot` package and model definitions for three models: `base` (44.2M), `small` (11.0M) and `nano` (1.7M). All weights are hosted in a single Hugging Face repository ([muscgab/manga-ocr-charspot](https://huggingface.co/muscgab/manga-ocr-charspot)) under `base/`, `small/` and `nano/`.

| | `base` | `small` | `nano` |
|---|---|---|---|
| Parameters | 44.2M | 11.0M | 1.7M |
| Default ONNX (`model.onnx`) | 176.9 MB | 44.0 MB | 6.9 MB |
| Read v1.3.3 Composite ↑ | **98.42** | 97.17 | 95.75 |
| Read v1.3.3 CER % ↓ | **0.95** | 1.37 | 2.14 |
| Read v1.3.3 EM % ↑ | **94.84** | 92.37 | 89.40 |
| EM printed / non-printed % ↑ | **96.97** / **88.28** | 96.49 / 79.71 | 95.59 / 70.35 |
| EM horizontal % ↑ (439 boxes) | **87.70** | 75.40 | 65.83 |
| JMB-Hard v1.1 Score ↑ | **96.23** | 90.30 | 85.33 |
| JMB-Hard v1.1 CER % ↓ | **4.36** | 11.01 | 17.47 |
| JMB-Hard v1.1 EM % ↑ | **89.56** | 75.17 | 66.04 |
| CPU (M1 Pro, default fp32, 8T / 4T) ↓ | 75.4 / — ms | 24.7 / 26.4 ms | 6.96 / **6.54** ms |
| CPU (Xeon 6148, default fp32, 8T) ↓ | 68.1 ms | 21.9 ms | **6.29** ms |
| GPU (RTX 2080 Ti, PyTorch) per image ↓ | **3.70** ms | 7.2 ms | 5.2 ms |
| GPU (RTX 2080 Ti, ONNX CUDA EP) ↓ | 15.2 ms | 10.7 ms | **9.3** ms |

`base` is the most accurate model, especially on handwriting, sound effects and horizontal text. `small` balances speed and accuracy on CPU. `nano` is the smallest and fastest model, mainly suited for printed text and lightweight environments.

- **Accuracy**: [JMangaBench_Read v1.3.3](https://github.com/muscgab/JMangaBench_Read) (7,789 boxes) and JMangaBench_Hard v1.1 (2,980 boxes), official `eval/score.py` (RIN v1.2). Read v1.2 (3,142 boxes, part of v1.3) served as the development set. Scores in the table above are from each model's default `model.onnx` (`THR=0.15` for `base`, `THR=0.30` for `small` and `nano`).
- **ONNX speed**: interleaved 100-crop Read sample, mean ms per crop, excluding PIL resize, `session.force_spinning_stop=1` (M1 Pro ORT 1.23.2, Xeon Gold 6148 non-VNNI ORT 1.31.0, RTX 2080 Ti ORT 1.23.2 CUDA EP). `nano` uses its 196-cell input budget; `base` and `small` use 256 cells.
- **PyTorch GPU speed**: RTX 2080 Ti with the Read leaderboard's protocol (`base`: Triton fused fp16 + CUDA graphs, `Per-Page` p50 23.1 ms, offline `B=1024` 677 img/s; `small`: fp32 CUDA graphs, 274 img/s; `nano`: fp16 CUDA graphs, 633 img/s).

## Usage

Install the code package (no weights bundled; the needed files are downloaded on first use with SHA-256 verification and cached under `~/.cache/manga-ocr-charspot`):

```bash
pip install "git+https://github.com/muscgab/manga-ocr-charspot[cpu]"   # ONNX Runtime (CPU)
# "[cuda]" for PyTorch GPU; "[triton]" for Triton-fused base GPU backend on Linux
```

```python
from manga_ocr_charspot import MangaOcrCharspot

ocr = MangaOcrCharspot("base")                      # "base" | "small" | "nano"; default ONNX variant is "fp32"
ocr("crop.png")                                     # -> str
ocr(["a.png", "b.png"])                             # -> list[str]
ocr.read("crop.png")                                # -> {"text": str, "chars": [{"char", "box", "score"}, ...]}

# Optional ONNX variants (explicitly selected):
ocr_arm = MangaOcrCharspot("base", backend="onnx", variant="q8_fast")   # ARM64 / Apple Silicon
ocr_x86 = MangaOcrCharspot("base", backend="onnx", variant="fast")      # non-VNNI x86 CPU
```

Command line:

```bash
manga-ocr-charspot --model base crop.png
manga-ocr-charspot --model small --variant q8_fast --chars crop.png
manga-ocr-charspot --model base --variant q8 --download-only
```

## Weight Files & Variants

All three tiers live in [muscgab/manga-ocr-charspot](https://huggingface.co/muscgab/manga-ocr-charspot) (~811 MB total across all variants). Avoid `git clone` if you only need one model; use the Python package, `hf download --include`, or direct URLs (`https://huggingface.co/muscgab/manga-ocr-charspot/resolve/main/<path>`). Exact byte sizes and SHA-256 checksums are listed in [manifest.json](manifest.json).

```bash
hf download muscgab/manga-ocr-charspot --include "small/model.onnx" "small/config.json" "small/vocab.json"
```

Default `model.onnx` is always non-cascade FP32. Every single-file ONNX graph takes `img [1, 3, H, W]` (float32, raw 0–255 RGB, H and W multiples of 16) and returns `boxes [N, 4]`, `scores [N]`, `ids [N]`, `order [N]`, without `ScatterND` or asymmetric `Pad` nodes.

| File | Size | Description | M1 Pro (mean / p50) | Xeon 6148 non-VNNI (mean / p50) | 2080 Ti ONNX CUDA | Read EM / Hard EM |
|---|---:|---|---|---|---|---|
| `base/model.onnx` | 176.9 MB | Default FP32 (no cascade) | 75.4 / 74.6 ms (8T) | 68.1 / 66.9 ms (8T) | 15.2 ms | 94.84% / 89.56% |
| `base/model_fast.onnx` | 177.2 MB | FP32 + 2×2 cascade (x86 CPU) | 41.7 / 29.3 ms (8T) | 45.3 / 30.8 ms (8T) | 22.1 ms | 94.88% / 89.06% |
| `base/model_q8.onnx` | 49.5 MB | 8-bit `MatMulNBits` (ARM64) | 56.2 / 55.2 ms (8T) | 107.4 ms | — | 94.84% / 89.60% |
| `base/model_q8_fast.onnx` | 49.8 MB | 8-bit + 2×2 cascade (ARM64) | 31.5 / 21.7 ms (8T) | 61.5 ms | — | 94.84% / 89.06% |
| `base/model.safetensors` | 176.6 MB | PyTorch FP32 (folded) | — | — | — | 94.85% / 89.60% |
| `small/model.onnx` | 44.0 MB | Default FP32 (NHWC, no cascade) | 24.7 / 20.2 ms (8T) | 21.9 / 21.8 ms (8T) | 10.7 ms | 92.37% / 75.17% |
| `small/model_fast.onnx` | 44.2 MB | FP32 + 2×2 cascade (NCHW, x86 CPU) | — | 18.3 / 9.5 ms (8T) | — | 92.76% / 76.21% |
| `small/model_q8.onnx` | 13.0 MB | 8-bit `MatMulNBits` (ARM64) | 19.8 / 19.6 ms (4T) | 36.1 ms | — | 92.30% / 75.00% |
| `small/model_q8_fast.onnx` | 13.1 MB | 8-bit + 2×2 cascade (ARM64) | 14.1 / 7.4 ms (8T) | 30.2 ms | — | 92.76% / 76.14% |
| `small/model.safetensors` | 43.9 MB | PyTorch FP32 | — | — | — | 92.37% / 75.17% |
| `nano/model.onnx` | 6.9 MB | Default FP32 (NCHW, CPU) | 6.54 / 6.58 ms (4T) | 6.29 / 6.42 ms (8T) | 26.4 ms | 89.40% / 66.04% |
| `nano/model_gpu.onnx` | 6.9 MB | FP32 (NHWC, ONNX CUDA EP) | 6.28 / 5.99 ms (4T) | 8.39 ms | 9.3 ms | 89.40% / 66.04% |
| `nano/model_q8.onnx` | 2.2 MB | 8-bit `MatMulNBits` (ARM64) | 5.74 / 5.59 ms (4T) | 12.9 ms | — | 89.27% / 65.94% |
| `nano/model.safetensors` | 6.8 MB | PyTorch FP32 | — | — | — | 89.40% / 66.04% |

Notes:

- `q8` models use ONNX Runtime's `MatMulNBits` (requires `onnxruntime>=1.18`). They speed up ARM64 CPUs, but run slower on older x86 CPUs without VNNI; consumer x86 CPUs with AVX-VNNI / AVX-512 VNNI have not been benchmarked.
- `*_fast.onnx` models embed a 2×2 downsampled first pass inside an `If` branch and re-run at full resolution when character confidence is low or heatmap peaks remain uncovered. On GPU they run slower than the non-cascade models. On `small`, the 2×2 pass improves Read and Hard accuracy on large characters; on `base`, it reduces Hard EM by 0.54 points; on `nano` (196 cells), more than half of crops trigger a re-run so no cascade variant is provided.
- Embedded `If` cascades have been tested on macOS/Linux ORT CPU and CUDA EP; DirectML, CoreML, mobile and WebAssembly runtimes have not been tested.
- On M1 Pro, `nano` runs fastest at 4 threads (8 threads adds synchronization overhead).

## Compatibility

The previous standalone repositories ([muscgab/manga-ocr-charspot-small](https://huggingface.co/muscgab/manga-ocr-charspot-small), [muscgab/manga-ocr-charspot-nano](https://huggingface.co/muscgab/manga-ocr-charspot-nano)) and the `small/` and `nano/` subdirectories in this GitHub repository are kept unchanged for existing integrations.

## Limitations

`small` and `nano` are weaker than decoder-based OCR on rough handwriting and horizontal text. `base` closes most of that gap on JMB-Hard and horizontal text, though very dense or heavily stylized crops remain harder than standard dialogue.

## License

Code: Apache-2.0 ([LICENSE](LICENSE)). Weights: CC BY-NC-SA 4.0 ([LICENSE_MODEL](LICENSE_MODEL); trained on AnimeText-OCR). Data sources and attribution: [base/NOTICE.md](base/NOTICE.md), [small/NOTICE.md](small/NOTICE.md), [nano/NOTICE.md](nano/NOTICE.md).
