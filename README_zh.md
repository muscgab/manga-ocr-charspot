# manga-ocr-charspot

[English](README.md) | 中文 · Hugging Face：[`v2-base`](https://huggingface.co/muscgab/manga-ocr-charspot-v2-base) · [`v2-small`](https://huggingface.co/muscgab/manga-ocr-charspot-v2-small) · [`v2-tiny`](https://huggingface.co/muscgab/manga-ocr-charspot-v2-tiny) · [`v2-nano`](https://huggingface.co/muscgab/manga-ocr-charspot-v2-nano) · [第一代模型](FIRST_SERIES_zh.md)

日文漫画文字框 OCR。CharSpot 在裁好的文字框里找出每一个字，逐字分类，再预测阅读顺序，没有文本解码器。除了文字，还输出每个字的框和分数。

<img src="assets/v2/pareto.png" width="100%" alt="Exact match against parameter count on Read and Hard">

参数量与整句正确率。蓝点是 v2，灰点是第一代，空心圆是公开榜单上的其他模型（Hayai v2.7 是我们用它现在的权重重测的），菱形是没有公开参数量的大语言模型（它们也参与过这两份考卷的标注）。虚线是参数量不超过横坐标时的最高成绩。

## 模型

| 模型 | 参数量 | Read EM % | Hard EM % | M1 Pro 毫秒/张 | 默认 ONNX | 适合 |
|---|---:|---:|---:|---:|---:|---|
| [`v2-base`](https://huggingface.co/muscgab/manga-ocr-charspot-v2-base) | 47.2M | 96.69 | 93.77 | 36.0 (fast) / 89.4 | 192.9 MB | 最准 |
| [`v2-small`](https://huggingface.co/muscgab/manga-ocr-charspot-v2-small) | 10.3M | 95.88 | 91.83 | 11.0 (fast) / 28.5 | 41.8 MB | 通用 |
| [`v2-tiny`](https://huggingface.co/muscgab/manga-ocr-charspot-v2-tiny) | 5.3M | 95.40 | 90.81 | 7.4 (fast) / 16.3 | 21.5 MB | CPU 上最快 |
| [`v2-nano`](https://huggingface.co/muscgab/manga-ocr-charspot-v2-nano) | 1.9M | 93.09 | 87.14 | 9.2 | 7.8 MB | 文件最小 |

EM 是整句一个字都不错的比例。Read 是日常漫画文字，Hard 是拟声字、手写体和花体字。

## 用法

```bash
# [cpu] 用 ONNX Runtime；[cuda] 用 PyTorch 跑 NVIDIA 显卡
pip install "manga-ocr-charspot[cpu] @ git+https://github.com/muscgab/manga-ocr-charspot"
manga-ocr-charspot --model v2-small crop.png
```

```python
from manga_ocr_charspot import MangaOcrCharspot

ocr = MangaOcrCharspot("v2-small")   # 用 ONNX Runtime（CPU）
ocr("crop.png")                # -> str
ocr(["a.png", "b.png"])        # -> list[str]
ocr.read("crop.png")           # -> {"text": str, "chars": [{"char", "box", "score"}, ...]}

# CPU 上更快
MangaOcrCharspot("v2-small", backend="onnx", variant="fast")

# 用 ONNX Runtime 跑 NVIDIA 显卡（需要 onnxruntime-gpu）
MangaOcrCharspot("v2-base", backend="onnx", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
```

输入是一个文字框的裁图，不是整页。第一次调用时会下载用到的文件并核对 SHA-256。国内下载可以设 `HF_ENDPOINT=https://hf-mirror.com`。

`chars` 按阅读顺序排列，`box` 是原图像素坐标。不写模型名时仍然加载第一代 `base`，已有代码的结果不变。

## 成绩

<a id="benchmarks"></a>

<img src="assets/v2/bars.png" width="100%" alt="Exact match of the first series and v2 on Read and Hard">

各模型的整句正确率。两根横线是第一代 `small` 和 `base` 的成绩；纵轴从 50 开始。

`v2-nano`（1.9M）和第一代 `small`（11.0M）相比，Read 相同（相差 0.08 个百分点），Hard 高 11.4 个百分点。`v2-tiny`（5.3M）和第一代 `base`（44.2M）基本持平，Read 低 0.04，Hard 高 0.58。

| 模型 | 参数量 | Read EM % ↑ | Read CER % ↓ | Hard EM % ↑ | Hard CER % ↓ |
|---|---:|---:|---:|---:|---:|
| **[`v2-base`](https://huggingface.co/muscgab/manga-ocr-charspot-v2-base)** | **47.2M** | **96.69** | **0.45** | **93.77** | **2.42** |
| **[`v2-small`](https://huggingface.co/muscgab/manga-ocr-charspot-v2-small)** | **10.3M** | **95.88** | **0.60** | **91.83** | **3.13** |
| **[`v2-tiny`](https://huggingface.co/muscgab/manga-ocr-charspot-v2-tiny)** | **5.3M** | **95.40** | **0.68** | **90.81** | **3.55** |
| **[`v2-nano`](https://huggingface.co/muscgab/manga-ocr-charspot-v2-nano)** | **1.9M** | **93.09** | **0.99** | **87.14** | **5.28** |
| [`base`](https://huggingface.co/muscgab/manga-ocr-charspot-base) (第一代) | 44.2M | 95.44 | 0.84 | 90.23 | 4.05 |
| [`small`](https://huggingface.co/muscgab/manga-ocr-charspot-small) (第一代) | 11.0M | 93.01 | 1.28 | 75.77 | 10.68 |
| [`nano`](https://huggingface.co/muscgab/manga-ocr-charspot-nano) (第一代) | 1.7M | 90.10 | 2.01 | 66.59 | 17.15 |
| ns3-98k | 131M | 96.58 | 0.65 | 93.16 | 2.78 |
| Hayai v2.7 Supernova (auto) | 158M | 96.20 | 0.73 | 91.90 | 3.10 |
| manga-ocr-base-CPT-flex | 111M | 92.21 | 1.44 | 76.45 | 10.39 |
| PaddleOCR-VL-1.6 manga LoRA v6 | 959M | 90.06 | 1.93 | 80.40 | 8.56 |
| PaddleOCR-VL-1.6 manga LoRA v8_preview | 906M | — | — | 86.83 | 5.76 |
| PaddleOCR-VL-For-Manga | 959M | 88.52 | 1.88 | — | — |
| mangaOCR | 111M | 79.08 | 4.68 | 31.71 | 47.96 |

- 考卷：[JMangaBench_Read v1.3.4](https://github.com/muscgab/JMangaBench_Read)（7,745 框）和 [JMangaBench_Hard v1.2](https://github.com/muscgab/JMangaBench_Hard)（2,939 框），官方 `eval/score.py`（RIN v1.2）。EM 是整句全对的比例，CER 是错字率。换了考卷版本，分数不能直接相比。
- 利益关系：两份考卷和这些模型出自同一作者。两份考卷 2026-12-26 的改版改正和删除了一些框，这些框有一部分是按 OCR 模型（包括 v2-base）与标签不同挑出来的，所以新版对这些模型略有利，经过见两份考卷的说明。其他模型的分数取自两份考卷的公开榜单，是当时测的那一版权重，新版可能更高；其中 Hayai v2.7 是 2026-12-26 用它当时公开的权重测的（官方代码，`max_patches="auto"`，fp16）。“—”表示没有测过。
- 开发集：训练中用 Read v1.2（3,142 框，绝大部分并入了现在的 Read）和 Hard 里固定的 500 框决定何时停训、选哪一步，所以这部分成绩略偏乐观。v1.3 新增的框（现有 4,638 个）没有用于选点，EM 为：v2-base 96.81、v2-small 95.92、v2-tiny 95.45、v2-nano 93.04。
- 训练数据和考卷：训练图里，8 个字以上且文字与 Read 标签相同的已剔除；没有做整页图片去重，不能排除少量页面重合。

### 分项成绩

| | `v2-base` | `v2-small` | `v2-tiny` | `v2-nano` |
|---|---:|---:|---:|---:|
| Read Composite ↑ | 99.04 | 98.83 | 98.64 | 97.83 |
| Read EM，印刷体（5,866 框）% ↑ | 98.07 | 97.63 | 97.66 | 96.83 |
| Read EM，非印刷体（1,879 框）% ↑ | 92.39 | 90.42 | 88.34 | 81.43 |
| Read EM，竖排（7,118 框）% ↑ | 96.99 | 96.43 | 96.05 | 94.25 |
| Read EM，横排（435 框）% ↑ | 93.33 | 88.97 | 87.59 | 78.16 |
| Hard Score ↑ | 97.88 | 97.20 | 96.91 | 95.48 |

<img src="assets/v2/subsets.png" width="100%" alt="Exact match by subset, first series and v2 at the same size">

同一尺寸的两代模型在各类文字上的整句正确率。空心是第一代，实心是 v2。

## 速度

| 毫秒/张 ↓ | M1 Pro | M1 Pro, fast | Xeon 6148 | Xeon 6148, fast |
|---|---:|---:|---:|---:|
| `v2-base` | 89.4 | 36.0 | 83.0 | 38.6 |
| `v2-small` | 28.5 | 11.0 | 27.7 | 12.5 |
| `v2-tiny` | 16.3 | 7.4 | 17.3 | 9.4 |
| `v2-nano` | 9.2 | — | 10.0 | — |

100 张裁图（Read 72 张、Hard 28 张）的平均值，逐张推理，不含图片缩放，CPU 用 4 线程。M1 Pro 为 ONNX Runtime 1.23.2，Xeon Gold 6148 为 1.31.0。

`fast` 先读缩小的图，没有把握时再读原图。速度是默认文件的 1.8～2.6 倍，两份考卷上的整句正确率相差不超过 0.34 个百分点。它只适合 CPU。

显卡上请用 `v2-base`：RTX 2080 Ti 上用 ONNX Runtime CUDA 是 15.5 毫秒/张，用 PyTorch 后端是 34.4 毫秒。第一代 `base` 有专门的 Triton 加速，在这张卡上仍然更快（它自己的测法下是 3.7 毫秒，见[第一代文档](https://github.com/muscgab/manga-ocr-charspot/blob/main/FIRST_SERIES_zh.md)）。

`v2-small`、`v2-tiny`、`v2-nano` 是给 CPU 用的：用各自最快的文件时，上面两种 CPU 都比 RTX 2080 Ti（12.0～14.5 毫秒）快。显卡上还有一个已知问题：在 RTX 4070、cuDNN 9.10（PyTorch 2.10 自带）下，只要裁图尺寸和上一张不同，ONNX 推理就要约 0.4 秒；换成 cuDNN 9.1 是约 0.03 秒。读出的文字不受影响，`v2-base` 也没有这个问题。目前只在这一张显卡上测过。

## 文件

每个模型一个 Hugging Face 仓库。下表是文件大小，以及这个文件自己的 Read / Hard 整句正确率。

| 文件 | `v2-base` | `v2-small` | `v2-tiny` | `v2-nano` |
|---|---:|---:|---:|---:|
| `model.onnx` | 192.9 MB<br>96.69 / 93.77 | 41.8 MB<br>95.88 / 91.83 | 21.5 MB<br>95.40 / 90.81 | 7.8 MB<br>93.09 / 87.14 |
| `model_fast.onnx` | 193.1 MB<br>96.82 / 93.88 | 41.9 MB<br>95.97 / 91.87 | 21.5 MB<br>95.35 / 91.15 | — |
| `model.safetensors` | 188.8 MB<br>96.69 / 93.81 | 41.3 MB<br>95.88 / 91.83 | 21.3 MB<br>95.38 / 90.85 | 7.7 MB<br>93.08 / 87.07 |

所有 ONNX 文件接口相同：输入 `img [1, 3, H, W]`（float32，RGB，0～255，高和宽是 16 的倍数），输出 `boxes [N, 4]`、`scores [N]`、`ids [N]`、`order [N]`。按 `order` 把 `ids` 查字表拼起来就是文字。单独的 `゛`、`゜` 排在它所属的字后面，框和那个字相同。缩放和补边见代码包的 `core.preprocess`。

## 原理

<img src="assets/v2/arch_overview.png" width="100%" alt="Network overview of v1-small and v2-small">

网络结构，以 small 为例，左边是第一代，右边是 v2。浅蓝底是新增或改动的模块，蓝线是新增的通路。

v2 的改动：

- **回头看图**：认字时，再看一遍这个字周围和整张图的特征。`v2-base` 每层都看，`v2-small` 前两层，`v2-tiny` 第一层，`v2-nano` 没有。
- **整句定顺序**：第一代逐字往后接，接错了不能回头；v2 找整句总分最高的顺序。
- **独立浊点**：`あ゛`、`ん゛` 这类没有标准写法的浊音，在字后面单独输出 `゛`。
- **更细的检测**：四个模型都在步长 4 上找字，第一代 `small` 和 `nano` 是步长 8。

第一代 `base` 已经有步长 4 检测和图中大部分浅蓝色模块，前三项是 v2 新加的。

<img src="assets/v2/arch_blocks.png" width="100%" alt="Building blocks of the first series and v2">

模块内部。(a) 卷积块；(b) 整图注意力层；(c) 认字读序块；(d) 回头看图；(e) 定阅读顺序：第一代逐字往后接，v2 找整句总分最高的顺序。

<img src="assets/v2/maps.png" width="100%" alt="Heat maps, boxes, reading order and look-back attention on one crop">

一张 Read 裁图上的中间结果。(b)(c) 两代的字心热图；(d) 字框和阅读顺序；(e) 认某个字时回头看图的注意力，黑框是正在认的字。

| | `v2-base` | `v2-small` | `v2-tiny` | `v2-nano` |
|---|---|---|---|---|
| 卷积主干通道；块数 | 160 / 320 / 640; [2, 5, 7] | 108 / 216 / 432; [2, 3, 5] | 72 / 144 / 288; [2, 3, 5] | 48 / 96 / 192; [2, 3, 5] |
| 卷积部分的归一化 | RMSNorm | BatchNorm | BatchNorm | BatchNorm |
| 整图注意力（步长 16） | 3 × d=512, 8 heads | 3 × d=192, 3 heads | 2 × d=192, 3 heads | 2 × d=96, 2 heads |
| 特征融合通道（步长 4 检测） | 192 | 104 | 72 | 48 |
| 字特征 | 320-d (P4 128, P8 128) | 128-d (P4 72, P8 36) | 96-d (P4 48, P8 24) | 64-d (P4 32, P8 16) |
| 认字与读序 | 6 × d=384, 6 heads | 4 × d=192, 3 heads | 3 × d=128, 2 heads | 2 × d=64, 2 heads |
| 回头看图 | 6 层，d=256 | 2 层，d=128 | 1 层，d=64 | 无 |
| 分类表 | 完整 | 完整 | 完整 | 低秩（80） |
| 参数量 | 47,196,177 | 10,309,173 | 5,295,055 | 1,910,141 |

## 例子

<img src="assets/v2/qualitative.png" width="100%" alt="Crops that v1-small misreads and v2-nano reads">

第一代 `small` 读错、`v2-nano` 读对的例子，从 624 道这样的题里挑选；反过来的有 284 道，总共 10,684 道。红色是读错的字，“_”是漏掉的字。裁图来自 JMangaBench_Hard（CC BY-NC-SA 4.0）。

## 不足

- 横排比竖排弱：Read 上，`v2-base` 横排 93.3%、竖排 97.0%，`v2-nano` 横排 78.2%、竖排 94.2%。
- 非常密集、极度花体或被遮挡的文字仍会读错。
- 只支持日文。
- 不检测整页里的文字框，需要先用别的检测模型裁图。

## 第一代模型

第一代 `base`、`small`、`nano` 的仓库、文件和结果都没有变化。它们的速度、INT8 文件和技术报告见 [FIRST_SERIES_zh.md](FIRST_SERIES_zh.md)。

## 致谢

本项目参考了 [PageNet](https://arxiv.org/abs/2207.14807)（网格逐字检测与迭代伪框弱监督）、[CenterNet](https://arxiv.org/abs/1904.07850)、[KuroNet](https://arxiv.org/abs/1910.09433)、成对后继阅读顺序建模（[Zhang et al.](https://arxiv.org/abs/2409.19672)、[Hakim et al.](https://arxiv.org/abs/2607.01018)、[Lamb et al.](https://arxiv.org/abs/2106.06786)）、[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)、[UniRepLKNet](https://arxiv.org/abs/2311.15599)、[Cluster-NMS](https://arxiv.org/abs/2005.03572)、[AnimeText-OCR](https://huggingface.co/datasets/JustANormalTinkerer/animetext-ocr) 与 [Manga109](http://www.manga109.org/)。完整参考文献见 [nano/TECHNICAL_REPORT_zh.md](nano/TECHNICAL_REPORT_zh.md)。

## 许可

代码与模型权重采用 Apache-2.0（[LICENSE](LICENSE)）。数据来源与署名见各模型仓库的 `NOTICE.md`。图里的裁图来自 JMangaBench_Read 和 JMangaBench_Hard（CC BY-NC-SA 4.0）。
