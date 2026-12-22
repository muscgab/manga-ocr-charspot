# manga-ocr-charspot

[English](README.md) | 中文 · [GitHub](https://github.com/muscgab/manga-ocr-charspot) · [Hugging Face](https://huggingface.co/muscgab/manga-ocr-charspot)

基于逐字检测的日文漫画文本框 OCR。模型在裁好的文本框里检测每一个字、逐字分类，再用一个小的阅读顺序模块把字排成文本；没有文本解码器。除了文字，还输出每个字的框和分数。

本仓库提供统一的 `manga-ocr-charspot` Python 包以及三个模型的代码和说明：`base`（44.2M）、`small`（11.0M）和 `nano`（1.7M）。三档权重统一存放在 Hugging Face 仓库 [muscgab/manga-ocr-charspot](https://huggingface.co/muscgab/manga-ocr-charspot) 的 `base/`、`small/` 和 `nano/` 子目录下。

| | `base` | `small` | `nano` |
|---|---|---|---|
| 参数量 | 44.2M | 11.0M | 1.7M |
| 默认 ONNX（`model.onnx`） | 176.9 MB | 44.0 MB | 6.9 MB |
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

- **精度**：[JMangaBench_Read v1.3.3](https://github.com/muscgab/JMangaBench_Read)（7,789 框）与 JMangaBench_Hard v1.1（2,980 框），使用官方 `eval/score.py`（RIN v1.2）。Read v1.2（3,142 框，属于 v1.3）为开发集。上表精度对应各模型默认 `model.onnx`（`base` 阈值 `0.15`，`small` 和 `nano` 阈值 `0.30`）。
- **ONNX 速度**：100 张 Read 裁图轮测均值，不含 PIL 缩放，开启 `session.force_spinning_stop=1`（M1 Pro 为 ORT 1.23.2，Xeon Gold 6148 无 VNNI 为 ORT 1.31.0，RTX 2080 Ti 为 ORT 1.23.2 CUDA EP）。`nano` 按 196 格输入，`base` 和 `small` 按 256 格输入。
- **PyTorch GPU 速度**：RTX 2080 Ti 按 Read 排行榜方法测试（`base`：Triton 融合 fp16 + CUDA Graph，逐页 p50 23.1 ms，离线 `B=1024` 为 677 张/秒；`small`：fp32 CUDA Graph，274 张/秒；`nano`：fp16 CUDA Graph，633 张/秒）。

## 用法

安装包本身不含权重，首次调用时按需下载选中的单个文件并校验 SHA-256，默认缓存至 `~/.cache/manga-ocr-charspot`：

```bash
pip install "git+https://github.com/muscgab/manga-ocr-charspot[cpu]"   # ONNX Runtime（CPU）
# GPU 装 ".[cuda]"；Linux NVIDIA 显卡上需要 base 的 Triton 融合加速装 ".[triton]"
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

## 权重文件与变体说明

三档模型的全部权重都在 [muscgab/manga-ocr-charspot](https://huggingface.co/muscgab/manga-ocr-charspot)（总计约 811 MB）。如果只需要其中某一个模型，不要整仓 `git clone`，直接用 Python 包、`hf download --include` 或单文件链接（`https://huggingface.co/muscgab/manga-ocr-charspot/resolve/main/<路径>`；国内可设 `HF_ENDPOINT=https://hf-mirror.com`）。各文件的字节数和 SHA-256 见 [manifest.json](manifest.json)。

```bash
hf download muscgab/manga-ocr-charspot --include "small/model.onnx" "small/config.json" "small/vocab.json"
```

默认的 `model.onnx` 均为不含级联的 FP32 单文件。所有单文件 ONNX 输入输出接口一致：输入 `img [1, 3, H, W]`（float32，0–255 RGB，高宽为 16 的倍数），输出 `boxes [N, 4]`、`scores [N]`、`ids [N]`、`order [N]`；图中不包含 `ScatterND` 和 Stem 非对称 `Pad` 节点。

| 文件 | 大小 | 说明 | M1 Pro（均值 / p50） | Xeon 6148 无 VNNI（均值 / p50） | 2080 Ti ONNX CUDA | Read EM / Hard EM |
|---|---:|---|---|---|---|---|
| `base/model.onnx` | 176.9 MB | 默认 FP32（无级联） | 75.4 / 74.6 ms (8T) | 68.1 / 66.9 ms (8T) | 15.2 ms | 94.84% / 89.56% |
| `base/model_fast.onnx` | 177.2 MB | FP32 + 2×2 级联（x86 CPU） | 41.7 / 29.3 ms (8T) | 45.3 / 30.8 ms (8T) | 22.1 ms | 94.88% / 89.06% |
| `base/model_q8.onnx` | 49.5 MB | 8 位 `MatMulNBits`（ARM64） | 56.2 / 55.2 ms (8T) | 107.4 ms | — | 94.84% / 89.60% |
| `base/model_q8_fast.onnx` | 49.8 MB | 8 位 + 2×2 级联（ARM64） | 31.5 / 21.7 ms (8T) | 61.5 ms | — | 94.84% / 89.06% |
| `base/model.safetensors` | 176.6 MB | PyTorch FP32（重参折叠后） | — | — | — | 94.85% / 89.60% |
| `small/model.onnx` | 44.0 MB | 默认 FP32（NHWC，无级联） | 24.7 / 20.2 ms (8T) | 21.9 / 21.8 ms (8T) | 10.7 ms | 92.37% / 75.17% |
| `small/model_fast.onnx` | 44.2 MB | FP32 + 2×2 级联（NCHW，x86 CPU） | — | 18.3 / 9.5 ms (8T) | — | 92.76% / 76.21% |
| `small/model_q8.onnx` | 13.0 MB | 8 位 `MatMulNBits`（ARM64） | 19.8 / 19.6 ms (4T) | 36.1 ms | — | 92.30% / 75.00% |
| `small/model_q8_fast.onnx` | 13.1 MB | 8 位 + 2×2 级联（ARM64） | 14.1 / 7.4 ms (8T) | 30.2 ms | — | 92.76% / 76.14% |
| `small/model.safetensors` | 43.9 MB | PyTorch FP32 | — | — | — | 92.37% / 75.17% |
| `nano/model.onnx` | 6.9 MB | 默认 FP32（NCHW，CPU） | 6.54 / 6.58 ms (4T) | 6.29 / 6.42 ms (8T) | 26.4 ms | 89.40% / 66.04% |
| `nano/model_gpu.onnx` | 6.9 MB | FP32（NHWC，ONNX CUDA EP） | 6.28 / 5.99 ms (4T) | 8.39 ms | 9.3 ms | 89.40% / 66.04% |
| `nano/model_q8.onnx` | 2.2 MB | 8 位 `MatMulNBits`（ARM64） | 5.74 / 5.59 ms (4T) | 12.9 ms | — | 89.27% / 65.94% |
| `nano/model.safetensors` | 6.8 MB | PyTorch FP32 | — | — | — | 89.40% / 66.04% |

说明：

- `q8` 变体使用 ONNX Runtime 的 `MatMulNBits`（需 `onnxruntime>=1.18`），在 ARM64 上提速明显，在无 VNNI 的旧 x86 CPU 上反而更慢；带 AVX-VNNI / AVX-512 VNNI 的消费级 x86 尚未实测。
- `*_fast.onnx` 在图内通过 `If` 分支先对 2×2 缩小的图做一次前向，遇到分类把握低或疑似漏检时再切回原图重跑。GPU 上运行会慢于无级联版本。在 `small` 上，2×2 先读对大字反而提升了 Read 和 Hard 分数；在 `base` 上会使 Hard EM 降低 0.54 个百分点；`nano`（196 格）缩半后超过一半样本会触发重读，因此不提供级联版。
- 内嵌 `If` 级联目前在 macOS / Linux 的 ORT CPU 与 CUDA EP 上验证通过，DirectML、CoreML、移动端和浏览器 WASM 尚未实机验证。
- `nano` 在 M1 Pro 上 4 线程最快，8 线程下同步开销会抵消并行收益。

## 兼容性

旧的独立仓库（[muscgab/manga-ocr-charspot-small](https://huggingface.co/muscgab/manga-ocr-charspot-small)、[muscgab/manga-ocr-charspot-nano](https://huggingface.co/muscgab/manga-ocr-charspot-nano)）以及本仓库里的 `small/`、`nano/` 目录保持原样，已有代码和下游项目不受影响。

## 局限

`small` 和 `nano` 在潦草手写和横排文字上弱于带解码器的 OCR。`base` 在 JMB-Hard 和横排上缩小了这一差距，但极密集或强艺术化字体仍难于常规印刷对白。

## 许可

代码：Apache-2.0（[LICENSE](LICENSE)）。权重：CC BY-NC-SA 4.0（[LICENSE_MODEL](LICENSE_MODEL)；训练用到 AnimeText-OCR）。数据来源与署名：[base/NOTICE.md](base/NOTICE.md)、[small/NOTICE.md](small/NOTICE.md)、[nano/NOTICE.md](nano/NOTICE.md)。
