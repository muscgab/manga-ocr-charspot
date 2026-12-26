# manga-ocr-charspot

English | [中文](README_zh.md) · Hugging Face: [`v2-base`](https://huggingface.co/muscgab/manga-ocr-charspot-v2-base) · [`v2-small`](https://huggingface.co/muscgab/manga-ocr-charspot-v2-small) · [`v2-tiny`](https://huggingface.co/muscgab/manga-ocr-charspot-v2-tiny) · [`v2-nano`](https://huggingface.co/muscgab/manga-ocr-charspot-v2-nano) · [First series](FIRST_SERIES.md)

OCR for Japanese manga text boxes. CharSpot finds every character in a cropped text box, classifies it, and predicts the reading order. There is no text decoder. Besides the text, it returns a box and a score for each character.

<img src="assets/v2/pareto.png" width="100%" alt="Exact match against parameter count on Read and Hard">

## Models

| Model | Params | Read EM % | Hard EM % | ms per crop, M1 Pro | Default ONNX | Suited to |
|---|---:|---:|---:|---:|---:|---|
| [`v2-base`](https://huggingface.co/muscgab/manga-ocr-charspot-v2-base) | 47.2M | 96.69 | 93.77 | 36.0 (fast) / 89.4 | 192.9 MB | Highest accuracy |
| [`v2-small`](https://huggingface.co/muscgab/manga-ocr-charspot-v2-small) | 10.3M | 95.88 | 91.83 | 11.0 (fast) / 28.5 | 41.8 MB | General use |
| [`v2-tiny`](https://huggingface.co/muscgab/manga-ocr-charspot-v2-tiny) | 5.3M | 95.40 | 90.81 | 7.4 (fast) / 16.3 | 21.5 MB | Fast reading on CPU |
| [`v2-nano`](https://huggingface.co/muscgab/manga-ocr-charspot-v2-nano) | 1.9M | 93.09 | 87.14 | 9.2 | 7.8 MB | Smallest files |

EM (exact match) is the share of boxes read without a single error. Read holds everyday manga text; Hard holds sound effects, handwriting, and decorative lettering.

## Usage

```bash
# [cpu]: ONNX Runtime. [cuda]: PyTorch on an NVIDIA GPU.
pip install "manga-ocr-charspot[cpu] @ git+https://github.com/muscgab/manga-ocr-charspot"
manga-ocr-charspot --model v2-small crop.png
```

```python
from manga_ocr_charspot import MangaOcrCharspot

ocr = MangaOcrCharspot("v2-small")   # ONNX Runtime on CPU
ocr("crop.png")                # -> str
ocr(["a.png", "b.png"])        # -> list[str]
ocr.read("crop.png")           # -> {"text": str, "chars": [{"char", "box", "score"}, ...]}

# Faster on CPU
MangaOcrCharspot("v2-small", backend="onnx", variant="fast")

# NVIDIA GPU through ONNX Runtime (needs onnxruntime-gpu)
MangaOcrCharspot("v2-base", backend="onnx", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
```

The input is a crop of one text box, not a whole page. The first call downloads the files it needs and checks their SHA-256.

`chars` is in reading order, and `box` is in pixels of the input image. Without a model name, the package still loads the first `base`, so existing code keeps its results.

## Benchmarks

<img src="assets/v2/bars.png" width="100%" alt="Exact match of the first series and v2 on Read and Hard">

`v2-nano` (1.9M) matches the first `small` (11.0M) on Read, within 0.08 points, and is 11.4 points higher on Hard. `v2-tiny` (5.3M) is level with the first `base` (44.2M): 0.04 points lower on Read, 0.58 higher on Hard.

| Model | Params | Read EM % ↑ | Read CER % ↓ | Hard EM % ↑ | Hard CER % ↓ |
|---|---:|---:|---:|---:|---:|
| **[`v2-base`](https://huggingface.co/muscgab/manga-ocr-charspot-v2-base)** | **47.2M** | **96.69** | **0.45** | **93.77** | **2.42** |
| **[`v2-small`](https://huggingface.co/muscgab/manga-ocr-charspot-v2-small)** | **10.3M** | **95.88** | **0.60** | **91.83** | **3.13** |
| **[`v2-tiny`](https://huggingface.co/muscgab/manga-ocr-charspot-v2-tiny)** | **5.3M** | **95.40** | **0.68** | **90.81** | **3.55** |
| **[`v2-nano`](https://huggingface.co/muscgab/manga-ocr-charspot-v2-nano)** | **1.9M** | **93.09** | **0.99** | **87.14** | **5.28** |
| [`base`](https://huggingface.co/muscgab/manga-ocr-charspot-base) (first series) | 44.2M | 95.44 | 0.84 | 90.23 | 4.05 |
| [`small`](https://huggingface.co/muscgab/manga-ocr-charspot-small) (first series) | 11.0M | 93.01 | 1.28 | 75.77 | 10.68 |
| [`nano`](https://huggingface.co/muscgab/manga-ocr-charspot-nano) (first series) | 1.7M | 90.10 | 2.01 | 66.59 | 17.15 |
| ns3-98k | 131M | 96.58 | 0.65 | 93.16 | 2.78 |
| Hayai v2.7 Supernova (auto) | 158M | 96.20 | 0.73 | 91.90 | 3.10 |
| manga-ocr-base-CPT-flex | 111M | 92.21 | 1.44 | 76.45 | 10.39 |
| PaddleOCR-VL-1.6 manga LoRA v6 | 959M | 90.06 | 1.93 | 80.40 | 8.56 |
| PaddleOCR-VL-1.6 manga LoRA v8_preview | 906M | — | — | 86.83 | 5.76 |
| PaddleOCR-VL-For-Manga | 959M | 88.52 | 1.88 | — | — |
| mangaOCR | 111M | 79.08 | 4.68 | 31.71 | 47.96 |

- Benchmarks: [JMangaBench_Read v1.3.4](https://github.com/muscgab/JMangaBench_Read) (7,745 boxes) and [JMangaBench_Hard v1.2](https://github.com/muscgab/JMangaBench_Hard) (2,939 boxes), official `eval/score.py` (RIN v1.2). EM is the share of boxes read without any error, CER the character error rate. Scores from different benchmark versions are not comparable.
- Conflict of interest: both benchmarks and these models come from the same author. The benchmark versions of 2026-12-26 corrected and removed some boxes, partly picked by where OCR models, including v2-base, differ from the labels, so they slightly favor these models; the benchmark pages describe the process. Scores of other models are taken from the public leaderboards of the two benchmarks and refer to the weights tested there; newer weights may score higher. Hayai v2.7 was tested on 2026-12-26 with the weights published then (its official code, `max_patches="auto"`, fp16). "—" means not measured.
- Development set: Read v1.2 (3,142 boxes, nearly all of them part of the current Read) and a fixed subset of 500 Hard boxes were used to stop training and pick checkpoints, so results on those boxes are slightly optimistic. The boxes added in v1.3 (4,638 now) were not used for selection; EM on them: v2-base 96.81, v2-small 95.92, v2-tiny 95.45, v2-nano 93.04.
- Training data and benchmarks: training crops of 8 or more characters whose text equals a Read label were removed. There was no page-level image de-duplication, so a small overlap of pages cannot be excluded.

### Detailed scores

| | `v2-base` | `v2-small` | `v2-tiny` | `v2-nano` |
|---|---:|---:|---:|---:|
| Read Composite ↑ | 99.04 | 98.83 | 98.64 | 97.83 |
| Read EM, printed (5,866) % ↑ | 98.07 | 97.63 | 97.66 | 96.83 |
| Read EM, non-printed (1,879) % ↑ | 92.39 | 90.42 | 88.34 | 81.43 |
| Read EM, vertical (7,118) % ↑ | 96.99 | 96.43 | 96.05 | 94.25 |
| Read EM, horizontal (435) % ↑ | 93.33 | 88.97 | 87.59 | 78.16 |
| Hard Score ↑ | 97.88 | 97.20 | 96.91 | 95.48 |

<img src="assets/v2/subsets.png" width="100%" alt="Exact match by subset, first series and v2 at the same size">

## Speed

| ms per crop ↓ | M1 Pro | M1 Pro, fast | Xeon 6148 | Xeon 6148, fast |
|---|---:|---:|---:|---:|
| `v2-base` | 89.4 | 36.0 | 83.0 | 38.6 |
| `v2-small` | 28.5 | 11.0 | 27.7 | 12.5 |
| `v2-tiny` | 16.3 | 7.4 | 17.3 | 9.4 |
| `v2-nano` | 9.2 | — | 10.0 | — |

Mean over 100 crops (72 from Read, 28 from Hard), one crop at a time, without image resizing, 4 CPU threads. M1 Pro: ONNX Runtime 1.23.2. Xeon Gold 6148: 1.31.0.

`fast` reads a reduced image first and the full image only when it is unsure. It is 1.8–2.6 times as fast as the default file, and its exact match on the two benchmarks stays within 0.34 points. It is meant for CPUs.

On an NVIDIA GPU, use `v2-base`: 15.5 ms per crop on an RTX 2080 Ti with ONNX Runtime CUDA, 34.4 ms with the PyTorch backend. The first `base` has dedicated Triton kernels and is still faster on that card (3.7 ms with the method in [its documentation](https://github.com/muscgab/manga-ocr-charspot/blob/main/FIRST_SERIES.md)).

`v2-small`, `v2-tiny`, and `v2-nano` are meant for CPUs: with the fastest file of each model, both CPUs above are faster than an RTX 2080 Ti (12.0–14.5 ms). There is also a known problem on GPUs. On an RTX 4070 with cuDNN 9.10 (installed with PyTorch 2.10), ONNX inference takes about 0.4 s whenever the crop size differs from the previous one; with cuDNN 9.1 it takes about 0.03 s. The text is not affected, and `v2-base` does not have this problem. Only this card has been tested.

## Files

Each model has its own Hugging Face repository. The table lists the size of each file and its own exact match on Read / Hard.

| File | `v2-base` | `v2-small` | `v2-tiny` | `v2-nano` |
|---|---:|---:|---:|---:|
| `model.onnx` | 192.9 MB<br>96.69 / 93.77 | 41.8 MB<br>95.88 / 91.83 | 21.5 MB<br>95.40 / 90.81 | 7.8 MB<br>93.09 / 87.14 |
| `model_fast.onnx` | 193.1 MB<br>96.82 / 93.88 | 41.9 MB<br>95.97 / 91.87 | 21.5 MB<br>95.35 / 91.15 | — |
| `model.safetensors` | 188.8 MB<br>96.69 / 93.81 | 41.3 MB<br>95.88 / 91.83 | 21.3 MB<br>95.38 / 90.85 | 7.7 MB<br>93.08 / 87.07 |

All ONNX files share one interface. Input: `img [1, 3, H, W]`, float32, RGB, 0–255, height and width multiples of 16. Outputs: `boxes [N, 4]`, `scores [N]`, `ids [N]`, `order [N]`. Joining the vocabulary entries of `ids` along `order` gives the text. A separate `゛` or `゜` follows its character and has the same box. Resizing and padding are in `core.preprocess` of the package.

## How it works

<img src="assets/v2/arch_overview.png" width="100%" alt="Network overview of v1-small and v2-small">

Changes in v2:

- **Look-back attention.** While classifying a character, the model attends again to the features around it and to the whole image. `v2-base` does this in every layer, `v2-small` in the first two, `v2-tiny` in the first, `v2-nano` in none.
- **Reading order over the whole line.** The first series links characters one at a time and cannot undo a wrong link. v2 searches for the order with the highest total score.
- **Separate voicing marks.** Kana without a standard voiced form, such as `あ゛` and `ん゛`, are followed by a separate `゛`.
- **Finer detection.** All four models detect characters at stride 4; the first `small` and `nano` use stride 8.

The first `base` already had stride-4 detection and most of the shaded modules. The first three items are new in v2.

<img src="assets/v2/arch_blocks.png" width="100%" alt="Building blocks of the first series and v2">

<img src="assets/v2/maps.png" width="100%" alt="Heat maps, boxes, reading order and look-back attention on one crop">

| | `v2-base` | `v2-small` | `v2-tiny` | `v2-nano` |
|---|---|---|---|---|
| CNN backbone channels; blocks | 160 / 320 / 640; [2, 5, 7] | 108 / 216 / 432; [2, 3, 5] | 72 / 144 / 288; [2, 3, 5] | 48 / 96 / 192; [2, 3, 5] |
| Normalization in the CNN | RMSNorm | BatchNorm | BatchNorm | BatchNorm |
| Whole-image attention (stride 16) | 3 × d=512, 8 heads | 3 × d=192, 3 heads | 2 × d=192, 3 heads | 2 × d=96, 2 heads |
| Neck channels (detection at stride 4) | 192 | 104 | 72 | 48 |
| Character embedding | 320-d (P4 128, P8 128) | 128-d (P4 72, P8 36) | 96-d (P4 48, P8 24) | 64-d (P4 32, P8 16) |
| Tail: classification and order | 6 × d=384, 6 heads | 4 × d=192, 3 heads | 3 × d=128, 2 heads | 2 × d=64, 2 heads |
| Look-back attention | 6 layers, d=256 | 2 layers, d=128 | 1 layer, d=64 | none |
| Classifier | full | full | full | low rank (80) |
| Parameters | 47,196,177 | 10,309,173 | 5,295,055 | 1,910,141 |

## Examples

<img src="assets/v2/qualitative.png" width="100%" alt="Crops that v1-small misreads and v2-nano reads">

## Limitations

- Horizontal text is weaker than vertical text. On Read, `v2-base` has 93.3% on horizontal and 97.0% on vertical boxes; `v2-nano` has 78.2% and 94.2%.
- Very dense, heavily stylized, or occluded text is still misread.
- Japanese only.
- The models do not find text boxes on a page. Crop them with a detector first.

## First series

The repositories, files, and results of the first `base`, `small`, and `nano` are unchanged. Their speed, INT8 files, and technical report are in [FIRST_SERIES.md](FIRST_SERIES.md).

## Acknowledgements

This work builds on [PageNet](https://arxiv.org/abs/2207.14807) (weakly supervised grid character detection and iterative pseudo-box updates), [CenterNet](https://arxiv.org/abs/1904.07850), [KuroNet](https://arxiv.org/abs/1910.09433), pairwise reading-order formulations ([Zhang et al.](https://arxiv.org/abs/2409.19672), [Hakim et al.](https://arxiv.org/abs/2607.01018), [Lamb et al.](https://arxiv.org/abs/2106.06786)), [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR), [UniRepLKNet](https://arxiv.org/abs/2311.15599), [Cluster-NMS](https://arxiv.org/abs/2005.03572), [AnimeText-OCR](https://huggingface.co/datasets/JustANormalTinkerer/animetext-ocr), and [Manga109](http://www.manga109.org/). Full references are listed in [nano/TECHNICAL_REPORT.md](nano/TECHNICAL_REPORT.md).

## License

Code and model weights are licensed under Apache-2.0 ([LICENSE](LICENSE)). Data sources and attribution are in the `NOTICE.md` of each model repository. Crops shown in the figures are from JMangaBench_Read and JMangaBench_Hard (CC BY-NC-SA 4.0).
