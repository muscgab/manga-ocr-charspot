# First series: base, small, nano

For the newer v2 series, see [README.md](README.md).

English | [中文](FIRST_SERIES_zh.md) · Hugging Face: [`base`](https://huggingface.co/muscgab/manga-ocr-charspot-base), [`small`](https://huggingface.co/muscgab/manga-ocr-charspot-small), [`nano`](https://huggingface.co/muscgab/manga-ocr-charspot-nano), [collection](https://huggingface.co/collections/muscgab/manga-ocr-charspot-6b2db961fcb7fc2add6020ba) · [Technical Report (`nano` / v1)](nano/TECHNICAL_REPORT.md)

OCR for Japanese manga text boxes by character detection. Each model detects every character in a cropped text box, classifies it, and puts the characters in reading order with a learned ordering head; there is no text decoder. Besides the text, it returns a box and a score for each character.

This repository holds the unified `manga-ocr-charspot` package, model definitions, and documentation for three tiers: `base` (44.2M), `small` (11.0M), and `nano` (1.7M). Weights are on Hugging Face, one repository per model: [manga-ocr-charspot-base](https://huggingface.co/muscgab/manga-ocr-charspot-base), [manga-ocr-charspot-small](https://huggingface.co/muscgab/manga-ocr-charspot-small), and [manga-ocr-charspot-nano](https://huggingface.co/muscgab/manga-ocr-charspot-nano).

<img src="small/samples/char_boxes.png" width="100%">

Example outputs on three Read v1.3 boxes (`small`): character boxes (red) and reading order (blue). Crops are from [JMangaBench_Read](https://github.com/muscgab/JMangaBench_Read) (CC BY-NC-SA 4.0).

## Benchmarks

| | `base` | `small` | `nano` |
|---|---|---|---|
| Parameters | 44.2M | 11.0M | 1.7M |
| Default FP32 ONNX | 176.9 MB | 44.0 MB | 6.9 MB |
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

`base` is the most accurate model, especially on handwriting, sound effects, and horizontal text. `small` balances speed and accuracy on CPU. `nano` is the smallest and fastest model, mainly suited for printed text and lightweight environments.

- **Accuracy**: [JMangaBench_Read v1.3.3](https://github.com/muscgab/JMangaBench_Read) (7,789 boxes) and JMangaBench_Hard v1.1 (2,980 boxes), official `eval/score.py` (RIN v1.2). Read v1.2 (3,142 boxes, part of v1.3) served as the development set. Scores above are from each tier's default FP32 ONNX (`heat_threshold=0.15` for `base`, `0.30` for `small` and `nano`).
- **ONNX speed**: interleaved 100-crop Read sample, mean ms per crop, excluding PIL resize, `session.force_spinning_stop=1` (M1 Pro ORT 1.23.2, Xeon Gold 6148 non-VNNI ORT 1.31.0, RTX 2080 Ti ORT 1.23.2 CUDA EP). `nano` uses 196 input cells (`9.3 ms` on ONNX CUDA EP uses `model_gpu.onnx`; the default FP32 ONNX is `26.4 ms`); `base` and `small` use 256 cells.
- **PyTorch GPU speed**: RTX 2080 Ti with the Read leaderboard protocol (`base`: Triton fused fp16 + CUDA graphs, per-page p50 23.1 ms, offline `B=1024` 677 img/s; `small`: fp32 CUDA graphs, 274 img/s; `nano`: fp16 CUDA graphs, 633 img/s).
- **Additional benchmarks**: Manga109-s (123,014 boxes) and comparison against decoder-based OCR models for `small` and `nano` are recorded in [small/README.md](small/README.md) and [nano/README.md](nano/README.md).

## Usage

Install the Python package (no weights bundled; the needed files are downloaded on first use with SHA-256 verification and cached under `~/.cache/manga-ocr-charspot`):

```bash
pip install "manga-ocr-charspot[cpu] @ git+https://github.com/muscgab/manga-ocr-charspot"   # ONNX Runtime (CPU)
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

## Weight Files & Which Variant to Use

Each model has its own Hugging Face repository: [manga-ocr-charspot-base](https://huggingface.co/muscgab/manga-ocr-charspot-base), [manga-ocr-charspot-small](https://huggingface.co/muscgab/manga-ocr-charspot-small), [manga-ocr-charspot-nano](https://huggingface.co/muscgab/manga-ocr-charspot-nano). The Python package downloads only the files it needs; to fetch a single file yourself, use `hf download` or a direct URL (`https://huggingface.co/muscgab/manga-ocr-charspot-<model>/resolve/main/<file>`). Exact sizes and SHA-256 checksums are in [manifest.json](manifest.json).

```bash
hf download muscgab/manga-ocr-charspot-base model.onnx config.json vocab.json
```

Recommended choice by platform:

- **Default / general CPU**: the default FP32 ONNX without cascade (`model.onnx` for `base`, `model_fp32.onnx` for `small` and `nano`). Pick `base` for accuracy, `small` for balanced CPU speed, `nano` for minimal latency and printed text.
- **Apple Silicon / ARM64 CPU**: `model_q8_fast.onnx` (`base`, `small`) for lowest latency; `model_q8.onnx` to keep non-cascade accuracy, and for `nano`.
- **x86 CPU without VNNI**: `model_fast.onnx` (`base`, `small`) or `model_fp32.onnx` (`nano`); avoid `q8` on non-VNNI x86.
- **NVIDIA GPU**: `model.safetensors` with the PyTorch CUDA backend is fastest; for ONNX Runtime CUDA EP, use the default FP32 ONNX (`base`, `small`) or `model_gpu.onnx` (`nano`). Avoid `*_fast` on GPU.

Every single-file ONNX graph takes `img [1, 3, H, W]` (float32, raw 0–255 RGB, H and W multiples of 16) and returns `boxes [N, 4]`, `scores [N]`, `ids [N]`, `order [N]`, without `ScatterND` or asymmetric `Pad` nodes.

| Model | File | Size | Purpose | M1 Pro (mean / p50) | Xeon 6148 non-VNNI (mean / p50) | 2080 Ti ONNX CUDA | Read EM / Hard EM |
|---|---|---:|---|---|---|---|---|
| `base` | `model.onnx` | 176.9 MB | Default FP32 (no cascade) | 75.4 / 74.6 ms (8T) | 68.1 / 66.9 ms (8T) | 15.2 ms | 94.84% / 89.56% |
| `base` | `model_fast.onnx` | 177.2 MB | FP32 + 2×2 cascade (x86 CPU) | 41.7 / 29.3 ms (8T) | 45.3 / 30.8 ms (8T) | 22.1 ms | 94.88% / 89.06% |
| `base` | `model_q8.onnx` | 49.5 MB | 8-bit `MatMulNBits` (ARM64) | 56.2 / 55.2 ms (8T) | 107.4 ms | — | 94.84% / 89.60% |
| `base` | `model_q8_fast.onnx` | 49.8 MB | 8-bit + 2×2 cascade (ARM64) | 31.5 / 21.7 ms (8T) | 61.5 ms | — | 94.84% / 89.06% |
| `base` | `model.safetensors` | 176.6 MB | PyTorch FP32 (folded) | — | — | — | 94.85% / 89.60% |
| `small` | `model_fp32.onnx` | 44.0 MB | Default FP32 (NHWC, no cascade) | 24.7 / 20.2 ms (8T) | 21.9 / 21.8 ms (8T) | 10.7 ms | 92.37% / 75.17% |
| `small` | `model_fast.onnx` | 44.1 MB | FP32 + 2×2 cascade (NCHW, x86 CPU) | — | 18.3 / 9.5 ms (8T) | — | 92.76% / 76.21% |
| `small` | `model_q8.onnx` | 13.0 MB | 8-bit `MatMulNBits` (ARM64) | 19.8 / 19.6 ms (4T) | 36.1 ms | — | 92.30% / 75.00% |
| `small` | `model_q8_fast.onnx` | 13.1 MB | 8-bit + 2×2 cascade (ARM64) | 14.1 / 7.4 ms (8T) | 30.2 ms | — | 92.76% / 76.14% |
| `small` | `model.safetensors` | 43.9 MB | PyTorch FP32 | — | — | — | 92.37% / 75.17% |
| `nano` | `model_fp32.onnx` | 6.9 MB | Default FP32 (NCHW, CPU) | 6.54 / 6.58 ms (4T) | 6.29 / 6.42 ms (8T) | 26.4 ms | 89.40% / 66.04% |
| `nano` | `model_gpu.onnx` | 6.9 MB | FP32 (NHWC, ONNX CUDA EP) | 6.28 / 5.99 ms (4T) | 8.39 ms | 9.3 ms | 89.40% / 66.04% |
| `nano` | `model_q8.onnx` | 2.2 MB | 8-bit `MatMulNBits` (ARM64) | 5.74 / 5.59 ms (4T) | 12.9 ms | — | 89.27% / 65.94% |
| `nano` | `model.safetensors` | 6.8 MB | PyTorch FP32 | — | — | — | 89.40% / 66.04% |

Notes:

- `q8` models use ONNX Runtime's `MatMulNBits` (requires `onnxruntime>=1.18`). They speed up ARM64 CPUs, but run slower on older x86 CPUs without VNNI; consumer x86 CPUs with AVX-VNNI / AVX-512 VNNI have not been benchmarked.
- `*_fast.onnx` models embed a 2×2 downsampled first pass inside an `If` branch and re-run at full resolution when character confidence is low or heatmap peaks remain uncovered. On GPU they run slower than non-cascade models. On `small`, the 2×2 pass improves Read and Hard accuracy on large characters; on `base`, it reduces Hard EM by 0.54 points; on `nano` (196 cells), more than half of crops trigger a re-run so no cascade variant is provided.
- Embedded `If` cascades have been tested on macOS/Linux ORT CPU and CUDA EP; DirectML, CoreML, mobile, and WebAssembly runtimes have not been tested.
- On M1 Pro, `nano` runs fastest at 4 threads (8 threads adds synchronization overhead).

**GPU note (ONNX Runtime CUDA, `small` and `nano`)**: on an RTX 4070, the only card tested, with `onnxruntime-gpu` 1.23.2 and cuDNN 9.10 (the version bundled with PyTorch 2.10), every image whose size differs from the previous one takes about 0.6 s (`small` 0.62 s, `nano` 0.55–0.58 s), against 0.02 s (`small`) and 0.02–0.07 s (`nano`) with cuDNN 9.1. Same-size images, the text read, CPU inference and `base` are not affected. On a GPU, use cuDNN 9.1, or run on the CPU.

## How It Works & Architecture

<p align="center"><img src="nano/samples/pipeline.png" width="70%"></p>

Pipeline overview (shown for `nano` at stride 8; vector version in [nano/samples/pipeline.pdf](nano/samples/pipeline.pdf)): a dense backbone + stride-16 attention encoder produces a character-centre heatmap, box offsets, a furigana flag, and character embeddings; peaks above threshold are decoded and filtered by NMS and furigana removal; a lightweight transformer over the detected characters classifies each character and predicts pairwise next-character and start/end scores for a greedy reading-order chain.

| | `nano` (v1) | `small` (v1) | `base` (v2 / S2) |
|---|---|---|---|
| Input budget (16×16 cells) | ≤ 196 | ≤ 256 | ≤ 256 |
| CNN backbone channels / blocks | 48 / 96 / 192; [2, 3, 5] | 108 / 216 / 432; [2, 3, 5] | 160 / 320 / 640; [2, 3, 7] (ChanRMSNorm, stage-3 ConvSwiGLU) |
| Stride-16 encoder | 1 layer, d=192, 3 heads | 2 layers, d=432, 6 heads, QK-Norm | 3 layers, d=512, 8 heads, 2D RoPE, QK-RMSNorm, SwiGLU 1280, 1×7/7×1 cross conv |
| Neck & detection stride | P16→P8 merge; stride 8 | P16→P8 merge; stride 8 | P16→P8→P4 (folded 7×7 RepLK DWConv, c=192); stride 4 |
| Character embedding | 64-d (P8, 4-point sample) | 144-d (P8, 4-point sample) | Dual-scale P4 (128-d, 4×4) + P8 (64-d, 2×2) → 320-d |
| Tail (classification & order) | 2 layers, d=64, 4 heads | 4 layers, d=192, 12 heads | 6 layers, d=384, 6 heads, SwiGLU 1024, 2D geometric bias |
| Output classes & decode threshold | 6,830; `heat > 0.30` | 6,830; `heat > 0.30` | 6,831 (incl. `rej_id=6830`, filtered in-graph); `heat > 0.15` |
| Parameters (folded) | 1,703,263 | 10,960,137 | 44,153,422 |

## Technical Reports & Detailed Docs

- **Technical report (`nano` / v1 design, ablations, training, error analysis)**: [nano/TECHNICAL_REPORT.md](nano/TECHNICAL_REPORT.md) | [中文](nano/TECHNICAL_REPORT_zh.md)
- **Standalone model docs & Manga109-s results**: [small/README.md](small/README.md) ([中文](small/README_zh.md)) · [nano/README.md](nano/README.md) ([中文](nano/README_zh.md))

## Compatibility

In the `small` and `nano` Hugging Face repositories, the original `model.onnx`, `model.safetensors`, `config.json`, and standalone Python packages are unchanged; `model_fp32.onnx` and the other variants were added next to them. The `small/` and `nano/` subdirectories in this GitHub repository also keep the original packages. The combined Hugging Face repository used by package version 2.0.0 has been removed, so 2.0.0 can no longer download models; upgrade to 2.1.0 or later.

## Limitations

`small` and `nano` are weaker than decoder-based OCR on rough handwriting and horizontal text. `base` closes most of that gap on JMB-Hard and horizontal text, though very dense or heavily stylized crops remain harder than standard dialogue.

## Acknowledgements

This work builds on [PageNet](https://arxiv.org/abs/2207.14807) (weakly supervised grid character detection and iterative pseudo-box updates), [CenterNet](https://arxiv.org/abs/1904.07850), [KuroNet](https://arxiv.org/abs/1910.09433), pairwise reading-order formulations ([Zhang et al.](https://arxiv.org/abs/2409.19672), [Hakim et al.](https://arxiv.org/abs/2607.01018), [Lamb et al.](https://arxiv.org/abs/2106.06786)), [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR), [UniRepLKNet](https://arxiv.org/abs/2311.15599), [Cluster-NMS](https://arxiv.org/abs/2005.03572), [AnimeText-OCR](https://huggingface.co/datasets/JustANormalTinkerer/animetext-ocr), and [Manga109](http://www.manga109.org/). Full references are listed in [nano/TECHNICAL_REPORT.md](nano/TECHNICAL_REPORT.md).

## License

Code and model weights: Apache-2.0 ([LICENSE](LICENSE)). Data sources and attribution: [base/NOTICE.md](base/NOTICE.md), [small/NOTICE.md](small/NOTICE.md), [nano/NOTICE.md](nano/NOTICE.md).
