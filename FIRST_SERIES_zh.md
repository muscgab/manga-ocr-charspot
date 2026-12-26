# 第一代模型：base、small、nano

新模型（v2 系列）见 [README_zh.md](README_zh.md)。

[English](FIRST_SERIES.md) | 中文 · Hugging Face：[`base`](https://huggingface.co/muscgab/manga-ocr-charspot-base)、[`small`](https://huggingface.co/muscgab/manga-ocr-charspot-small)、[`nano`](https://huggingface.co/muscgab/manga-ocr-charspot-nano)、[合集](https://huggingface.co/collections/muscgab/manga-ocr-charspot-6b2db961fcb7fc2add6020ba) · [技术报告（`nano` / v1）](nano/TECHNICAL_REPORT_zh.md)

基于逐字检测的日文漫画文本框 OCR。模型在裁好的文本框里检测每一个字、逐字分类，再用一个小的阅读顺序模块把字排成文本；没有文本解码器。除了文字，还输出每个字的框和分数。

本仓库提供统一的 `manga-ocr-charspot` Python 包、模型代码与完整文档，覆盖三档模型：`base`（44.2M）、`small`（11.0M）和 `nano`（1.7M）。权重放在 Hugging Face，每个模型一个仓库：[manga-ocr-charspot-base](https://huggingface.co/muscgab/manga-ocr-charspot-base)、[manga-ocr-charspot-small](https://huggingface.co/muscgab/manga-ocr-charspot-small)、[manga-ocr-charspot-nano](https://huggingface.co/muscgab/manga-ocr-charspot-nano)。

<img src="small/samples/char_boxes.png" width="100%">

三个 Read v1.3 文本框上的输出示例（`small`）：红框为逐字框，蓝字为阅读顺序。裁图来自 [JMangaBench_Read](https://github.com/muscgab/JMangaBench_Read)（CC BY-NC-SA 4.0）。

## 跑分对比

| | `base` | `small` | `nano` |
|---|---|---|---|
| 参数量 | 44.2M | 11.0M | 1.7M |
| 默认 FP32 ONNX | 176.9 MB | 44.0 MB | 6.9 MB |
| Read v1.3.3 Composite ↑ | **98.42** | 97.17 | 95.75 |
| Read v1.3.3 CER % ↓ | **0.95** | 1.37 | 2.14 |
| Read v1.3.3 EM % ↑ | **94.84** | 92.37 | 89.40 |
| EM 印刷 / 非印刷 % ↑ | **96.97** / **88.28** | 96.49 / 79.71 | 95.59 / 70.35 |
| EM 横排 % ↑（439 框） | **87.70** | 75.40 | 65.83 |
| JMB-Hard v1.1 Score ↑ | **96.23** | 90.30 | 85.33 |
| JMB-Hard v1.1 CER % ↓ | **4.36** | 11.01 | 17.47 |
| JMB-Hard v1.1 EM % ↑ | **89.56** | 75.17 | 66.04 |
| CPU（M1 Pro，默认 fp32，8 核 / 4 核）↓ | 75.4 / — ms | 24.7 / 26.4 ms | 6.96 / **6.54** ms |
| CPU（Xeon 6148，默认 fp32，8 核）↓ | 68.1 ms | 21.9 ms | **6.29** ms |
| GPU（RTX 2080 Ti，PyTorch）逐张 ↓ | **3.70** ms | 7.2 ms | 5.2 ms |
| GPU（RTX 2080 Ti，ONNX CUDA EP）↓ | 15.2 ms | 10.7 ms | **9.3** ms |

`base` 准确度最高，手写体、拟声字和横排的提升最明显；`small` 在 CPU 上兼顾速度与准确度；`nano` 体积最小、速度最快，适合印刷体和轻量环境。

- **精度**：[JMangaBench_Read v1.3.3](https://github.com/muscgab/JMangaBench_Read)（7,789 框）与 JMangaBench_Hard v1.1（2,980 框），使用官方 `eval/score.py`（RIN v1.2）。Read v1.2（3,142 框，属于 v1.3）为开发集。上表精度对应各档默认 FP32 ONNX（`base` 阈值 `0.15`，`small` 和 `nano` 阈值 `0.30`）。
- **ONNX 速度**：100 张 Read 裁图轮测均值，不含 PIL 缩放，开启 `session.force_spinning_stop=1`（M1 Pro 为 ORT 1.23.2，Xeon Gold 6148 无 VNNI 为 ORT 1.31.0，RTX 2080 Ti 为 ORT 1.23.2 CUDA EP）。`nano` 按 196 格输入（ONNX CUDA EP 的 `9.3 ms` 对应 `model_gpu.onnx`，默认 FP32 ONNX 为 `26.4 ms`）；`base` 和 `small` 按 256 格输入。
- **PyTorch GPU 速度**：RTX 2080 Ti 按 Read 排行榜方法测试（`base`：Triton 融合 fp16 + CUDA Graph，逐页 p50 23.1 ms，离线 `B=1024` 为 677 张/秒；`small`：fp32 CUDA Graph，274 张/秒；`nano`：fp16 CUDA Graph，633 张/秒）。
- **其他基准**：`small` 与 `nano` 在 Manga109-s（123,014 框）上的成绩及与带解码器 OCR 模型的对照见 [small/README_zh.md](small/README_zh.md) 与 [nano/README_zh.md](nano/README_zh.md)。

## 用法

安装包本身不含权重，首次调用时按需下载选中的单个文件并校验 SHA-256，默认缓存至 `~/.cache/manga-ocr-charspot`：

```bash
pip install "manga-ocr-charspot[cpu] @ git+https://github.com/muscgab/manga-ocr-charspot"   # ONNX Runtime（CPU）
# GPU 装 "[cuda]"；Linux NVIDIA 显卡上需要 base 的 Triton 融合加速装 "[triton]"
```

```python
from manga_ocr_charspot import MangaOcrCharspot

ocr = MangaOcrCharspot("base")                      # "base" | "small" | "nano"；ONNX 默认为 "fp32"
ocr("crop.png")                                     # -> str
ocr(["a.png", "b.png"])                             # -> list[str]
ocr.read("crop.png")                                # -> {"text": str, "chars": [{"char", "box", "score"}, ...]}

# 需要加速时可显式指定变体：
ocr_arm = MangaOcrCharspot("base", backend="onnx", variant="q8_fast")   # ARM64 / Apple Silicon
ocr_x86 = MangaOcrCharspot("base", backend="onnx", variant="fast")      # 无 VNNI 的 x86 CPU
```

命令行：

```bash
manga-ocr-charspot --model base crop.png
manga-ocr-charspot --model small --variant q8_fast --chars crop.png
manga-ocr-charspot --model base --variant q8 --download-only
```

## 权重文件与选型建议

每个模型有自己的 Hugging Face 仓库：[manga-ocr-charspot-base](https://huggingface.co/muscgab/manga-ocr-charspot-base)、[manga-ocr-charspot-small](https://huggingface.co/muscgab/manga-ocr-charspot-small)、[manga-ocr-charspot-nano](https://huggingface.co/muscgab/manga-ocr-charspot-nano)。Python 包只下载用到的文件；自己下载单个文件可用 `hf download` 或直链（`https://huggingface.co/muscgab/manga-ocr-charspot-<模型>/resolve/main/<文件名>`；国内可设 `HF_ENDPOINT=https://hf-mirror.com`）。各文件的字节数和 SHA-256 见 [manifest.json](manifest.json)。

```bash
hf download muscgab/manga-ocr-charspot-base model.onnx config.json vocab.json
```

按硬件场景推荐选择：

- **通用 / 默认 CPU**：不含级联的默认 FP32 ONNX（`base` 是 `model.onnx`，`small` 和 `nano` 是 `model_fp32.onnx`）。追求精度选 `base`，速度与精度均衡选 `small`，极速或纯印刷体选 `nano`。
- **Apple Silicon / ARM64 CPU**：追求最快选 `model_q8_fast.onnx`（`base`、`small`）；不想引入级联误差，或者用 `nano`，选 `model_q8.onnx`。
- **无 VNNI 的 x86 CPU**：选 `model_fast.onnx`（`base`、`small`）或 `model_fp32.onnx`（`nano`）；无 VNNI 机器不要选 `q8`。
- **NVIDIA GPU**：最快方案是用 PyTorch CUDA 后端加载 `model.safetensors`；若使用 ONNX Runtime CUDA EP，选默认 FP32 ONNX（`base`、`small`）或 `model_gpu.onnx`（`nano`）。GPU 上不要选 `*_fast`。

所有单文件 ONNX 输入输出接口一致：输入 `img [1, 3, H, W]`（float32，0–255 RGB，高宽为 16 的倍数），输出 `boxes [N, 4]`、`scores [N]`、`ids [N]`、`order [N]`；图中不包含 `ScatterND` 和 Stem 非对称 `Pad` 节点。

| 模型 | 文件 | 大小 | 用途 | M1 Pro（均值 / p50） | Xeon 6148 无 VNNI（均值 / p50） | 2080 Ti ONNX CUDA | Read EM / Hard EM |
|---|---|---:|---|---|---|---|---|
| `base` | `model.onnx` | 176.9 MB | 默认 FP32（无级联） | 75.4 / 74.6 ms (8T) | 68.1 / 66.9 ms (8T) | 15.2 ms | 94.84% / 89.56% |
| `base` | `model_fast.onnx` | 177.2 MB | FP32 + 2×2 级联（x86 CPU） | 41.7 / 29.3 ms (8T) | 45.3 / 30.8 ms (8T) | 22.1 ms | 94.88% / 89.06% |
| `base` | `model_q8.onnx` | 49.5 MB | 8 位 `MatMulNBits`（ARM64） | 56.2 / 55.2 ms (8T) | 107.4 ms | — | 94.84% / 89.60% |
| `base` | `model_q8_fast.onnx` | 49.8 MB | 8 位 + 2×2 级联（ARM64） | 31.5 / 21.7 ms (8T) | 61.5 ms | — | 94.84% / 89.06% |
| `base` | `model.safetensors` | 176.6 MB | PyTorch FP32（重参折叠后） | — | — | — | 94.85% / 89.60% |
| `small` | `model_fp32.onnx` | 44.0 MB | 默认 FP32（NHWC，无级联） | 24.7 / 20.2 ms (8T) | 21.9 / 21.8 ms (8T) | 10.7 ms | 92.37% / 75.17% |
| `small` | `model_fast.onnx` | 44.1 MB | FP32 + 2×2 级联（NCHW，x86 CPU） | — | 18.3 / 9.5 ms (8T) | — | 92.76% / 76.21% |
| `small` | `model_q8.onnx` | 13.0 MB | 8 位 `MatMulNBits`（ARM64） | 19.8 / 19.6 ms (4T) | 36.1 ms | — | 92.30% / 75.00% |
| `small` | `model_q8_fast.onnx` | 13.1 MB | 8 位 + 2×2 级联（ARM64） | 14.1 / 7.4 ms (8T) | 30.2 ms | — | 92.76% / 76.14% |
| `small` | `model.safetensors` | 43.9 MB | PyTorch FP32 | — | — | — | 92.37% / 75.17% |
| `nano` | `model_fp32.onnx` | 6.9 MB | 默认 FP32（NCHW，CPU） | 6.54 / 6.58 ms (4T) | 6.29 / 6.42 ms (8T) | 26.4 ms | 89.40% / 66.04% |
| `nano` | `model_gpu.onnx` | 6.9 MB | FP32（NHWC，ONNX CUDA EP） | 6.28 / 5.99 ms (4T) | 8.39 ms | 9.3 ms | 89.40% / 66.04% |
| `nano` | `model_q8.onnx` | 2.2 MB | 8 位 `MatMulNBits`（ARM64） | 5.74 / 5.59 ms (4T) | 12.9 ms | — | 89.27% / 65.94% |
| `nano` | `model.safetensors` | 6.8 MB | PyTorch FP32 | — | — | — | 89.40% / 66.04% |

说明：

- `q8` 变体使用 ONNX Runtime 的 `MatMulNBits`（需 `onnxruntime>=1.18`），在 ARM64 上提速明显，在无 VNNI 的旧 x86 CPU 上反而更慢；带 AVX-VNNI / AVX-512 VNNI 的消费级 x86 尚未实测。
- `*_fast.onnx` 在图内通过 `If` 分支先对 2×2 缩小的图做一次前向，遇到分类把握低或疑似漏检时再切回原图重跑。GPU 上运行会慢于无级联版本。在 `small` 上，2×2 先读对大字反而提升了 Read 和 Hard 分数；在 `base` 上会使 Hard EM 降低 0.54 个百分点；`nano`（196 格）缩半后超过一半样本会触发重读，因此不提供级联版。
- 内嵌 `If` 级联目前在 macOS / Linux 的 ORT CPU 与 CUDA EP 上验证通过，DirectML、CoreML、移动端和浏览器 WASM 尚未实机验证。
- `nano` 在 M1 Pro 上 4 线程最快，8 线程下同步开销会抵消并行收益。

**显卡提醒（ONNX Runtime CUDA，`small` 与 `nano`）**：只在一张 RTX 4070 上测过。用 `onnxruntime-gpu` 1.23.2 加 cuDNN 9.10（PyTorch 2.10 自带）时，只要图片尺寸和上一张不同，这张就要约 0.6 秒（`small` 0.62 秒，`nano` 0.55～0.58 秒），cuDNN 9.1 下是 0.02 秒（`small`）和 0.02～0.07 秒（`nano`）；尺寸相同的图、读出的文字、CPU 推理和 `base` 不受影响。显卡上建议用 cuDNN 9.1，或者改用 CPU。

## 原理与三档架构对照

<p align="center"><img src="nano/samples/pipeline.png" width="70%"></p>

推理流程示意（图为 `nano` stride-8 路径，矢量版见 [nano/samples/pipeline.pdf](nano/samples/pipeline.pdf)）：骨干网络与 stride-16 全局编码器输出字心热图、字框偏移、注音标记与字特征图；高于阈值的峰值经解码、NMS 和去注音得到无序字框；轻量级尾部 Transformer 对检测到的字做逐字分类，并预测两两后继与起止得分，经贪心连链输出阅读顺序。

| | `nano`（v1） | `small`（v1） | `base`（v2 / S2） |
|---|---|---|---|
| 输入预算（16×16 格） | ≤ 196 | ≤ 256 | ≤ 256 |
| CNN 骨干通道 / 块数 | 48 / 96 / 192；[2, 3, 5] | 108 / 216 / 432；[2, 3, 5] | 160 / 320 / 640；[2, 3, 7]（ChanRMSNorm，Stage-3 ConvSwiGLU） |
| Stride-16 编码器 | 1 层，d=192，3 头 | 2 层，d=432，6 头，QK-Norm | 3 层，d=512，8 头，2D RoPE，QK-RMSNorm，SwiGLU 1280，1×7/7×1 十字卷积 |
| Neck 与检测步幅 | P16→P8 融合；stride 8 | P16→P8 融合；stride 8 | P16→P8→P4（折叠 7×7 RepLK DWConv，c=192）；stride 4 |
| 字特征采样 | 64 维（P8，4 点采样） | 144 维（P8，4 点采样） | 双尺度 P4（128 维，4×4）+ P8（64 维，2×2）→ 320 维 |
| 尾部（分类与排序） | 2 层，d=64，4 头 | 4 层，d=192，12 头 | 6 层，d=384，6 头，SwiGLU 1024，2D 相对几何偏置 |
| 输出类别与解码阈值 | 6,830；`heat > 0.30` | 6,830；`heat > 0.30` | 6,831（含拒绝类 `rej_id=6830`，图内过滤）；`heat > 0.15` |
| 参数量（折叠后） | 1,703,263 | 10,960,137 | 44,153,422 |

## 技术报告与详细文档

- **技术报告（`nano` / v1 设计、消融实验、训练流程与错误分析）**：[nano/TECHNICAL_REPORT_zh.md](nano/TECHNICAL_REPORT_zh.md) | [English](nano/TECHNICAL_REPORT.md)
- **原独立模型说明与 Manga109-s 成绩**：[small/README_zh.md](small/README_zh.md)（[English](small/README.md)）· [nano/README_zh.md](nano/README_zh.md)（[English](nano/README.md)）

## 兼容性

`small` 和 `nano` 的 Hugging Face 仓库里，原有的 `model.onnx`、`model.safetensors`、`config.json` 和独立 Python 包都没有改动，`model_fp32.onnx` 等变体是在旁边新增的；本仓库的 `small/`、`nano/` 子目录也保留原来的包。2.0.0 版使用的 Hugging Face 合并仓库已删除，2.0.0 无法再下载模型，请升级到 2.1.0 或更高版本。

## 局限

`small` 和 `nano` 在潦草手写和横排文字上弱于带解码器的 OCR。`base` 在 JMB-Hard 和横排上缩小了这一差距，但极密集或强艺术化字体仍难于常规印刷对白。

## 致谢

本项目参考了 [PageNet](https://arxiv.org/abs/2207.14807)（网格逐字检测与迭代伪框弱监督）、[CenterNet](https://arxiv.org/abs/1904.07850)、[KuroNet](https://arxiv.org/abs/1910.09433)、成对后继阅读顺序建模（[Zhang et al.](https://arxiv.org/abs/2409.19672)、[Hakim et al.](https://arxiv.org/abs/2607.01018)、[Lamb et al.](https://arxiv.org/abs/2106.06786)）、[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)、[UniRepLKNet](https://arxiv.org/abs/2311.15599)、[Cluster-NMS](https://arxiv.org/abs/2005.03572)、[AnimeText-OCR](https://huggingface.co/datasets/JustANormalTinkerer/animetext-ocr) 与 [Manga109](http://www.manga109.org/)。完整参考文献见 [nano/TECHNICAL_REPORT_zh.md](nano/TECHNICAL_REPORT_zh.md)。

## 许可

代码与模型权重：Apache-2.0（[LICENSE](LICENSE)）。数据来源与署名：[base/NOTICE.md](base/NOTICE.md)、[small/NOTICE.md](small/NOTICE.md)、[nano/NOTICE.md](nano/NOTICE.md)。
