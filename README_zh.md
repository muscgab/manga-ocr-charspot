# manga-ocr-charspot

[English](README.md) | 中文 · [GitHub](https://github.com/muscgab/manga-ocr-charspot) · [Hugging Face](https://huggingface.co/muscgab/manga-ocr-charspot)

**CharSpot** 日漫文本框非自回归 OCR 统一仓库，涵盖三档生态位互补的模型：**`base`（44.15M 旗舰） / `small`（10.96M 通用 CPU） / `nano`（1.70M 超轻端侧）**。所有模型均采用逐字检测 + 分类 + 读序头（无自回归解码器），同时输出按读序排列的文本与逐字坐标/置信度。

> **请勿整仓 `git clone` Hugging Face 权重仓库**（含三代全部变体共约 811 MB）。请使用本轻量 Python 包（自动按需只下载对应的单文件并校验 SHA-256）、`hf download --include` 或下方单文件直链。
>
> **旧仓库向后兼容**：历史独立仓库（`muscgab/manga-ocr-charspot-small`、`muscgab/manga-ocr-charspot-nano`）及本 GitHub 仓内的 `small/`、`nano/` 子目录保持原样，现有第三方拉取代码不受任何破坏。

---

## 三代模型档位与全量官方准确率

全部成绩由官方 `eval/score.py`（RIN v1.2）在全量 **JMangaBench_Read v1.3.3**（7,789 框）与 **JMangaBench_Hard v1.1**（2,980 框）上统一评定。

| 档位 | 参数量 | 默认 ONNX (`model.onnx`) | Read v1.3.3 综合 ↑ / CER ↓ / EM ↑ | Read `printed` / `non_printed` / `horiz` EM ↑ | JMB-Hard v1.1 得分 ↑ / CER ↓ / EM ↑ | 适用生态位 |
| :--- | ---: | ---: | :---: | :---: | :---: | :--- |
| **`base`** (S2, `THR=0.15`) | 44.15M | 176.9 MB | **98.42** / **0.95%** / **94.84%** | **96.97%** / **88.28%** / **87.70%** | **96.23** / **4.36%** / **89.56%** | 全能高精（手写、拟声字、长横排、桌面/独显） |
| **`small`** (`THR=0.30`) | 10.96M | 43.97 MB | 97.17 / 1.37% / 92.37% | 96.49% / 79.71% / 75.40% | 90.30 / 11.01% / 75.17% | 轻桌面纯 CPU 主力均衡档 |
| **`nano`** (`THR=0.30`, 196 格) | 1.70M | 6.92 MB | 95.75 / 2.14% / 89.40% | 95.59% / 70.35% / 65.83% | 85.33 / 17.47% / 66.04% | 超轻端侧 / 浏览器 / 手机离线印刷对白 |

*开启可选内置 `2×2` 级联（`fast` / `q8_fast`）后：**`small`** 在两份全量基准上双双涨点（Read **97.53–97.55 / EM 92.76%**，Hard **90.86–90.88 / EM 76.14%–76.21%**，等效大字多尺度 TTA）；**`base`** 在 Read 保持 **98.42–98.44 / EM 94.84%–94.88%**，在 Hard 轻微下降 **−0.54 pp** EM（**96.19 / EM 89.06%**）。*

---

## 全量权重文件选型与多端实测速度

所有单文件 ONNX 保持完全统一的下游接口（输入 `img [1,3,H,W]` 0–255 RGB float32 → 输出 `boxes [N,4], scores [N], ids [N], order [N]`），**零 `ScatterND`**（消除 CUDA EP 警告与漂移）、**零 Stem 非对称 `Pad`**。

**默认 `model.onnx` 一律为无级联全精度 FP32**，确保跨端零坑、榜单精度精确复现与 GPU 高速运行；按硬件可选配对应加速档：

| 文件路径 | 体积 | 适用硬件 | M1 Pro (ORT 1.23.2 CPU) 均值 / p50 | Xeon Gold 6148 (无 VNNI, ORT 1.31.0) 均值 / p50 | RTX 2080 Ti (ORT 1.23.2 CUDA EP) 均值 | 全量精度 (Read EM / Hard EM) |
| :--- | ---: | :--- | :---: | :---: | :---: | :---: |
| `base/model.onnx` *（默认）* | 176.9 MB | 全平台 x86 / CUDA / GPU 兜底 | 75.4 / 74.6 ms (8T) | 68.1 / 66.9 ms (8T) | **15.24 ms** | **94.84%** / **89.56%** |
| `base/model_fast.onnx` | 177.2 MB | 无 VNNI 老 x86 CPU（`2×2` 级联） | 41.7 / 29.3 ms (8T) | **45.3 / 30.8 ms** (8T) | 22.1 ms *（GPU 勿选）* | **94.88%** / 89.06% |
| `base/model_q8.onnx` | 49.5 MB | ARM64 / Apple Silicon（无级联零掉点） | 56.2 / 55.2 ms (8T) | 107.4 ms *（无 VNNI 反慢）* | CPU 算子 | **94.84%** / **89.60%** |
| `base/model_q8_fast.onnx` | 49.8 MB | ARM64 / Apple Silicon（Q8 级联极速） | **31.5 / 21.7 ms** (8T) | 61.5 ms *（无 VNNI 反慢）* | CPU 算子 | **94.84%** / 89.06% |
| `base/model.safetensors` | 176.6 MB | PyTorch CUDA（Triton 融合 + Graph） | — | — | **3.70 ms** *（Triton，B=1024 677 img/s）* | **94.84%** / **89.60%** |
| `small/model.onnx` *（默认）* | 43.97 MB | 全平台 x86 / CUDA / GPU | 24.66 / 20.22 ms (8T) | 21.87 / 21.79 ms (8T) | **10.65 ms** *（较 v1.0 快 3.09×）* | 92.37% / 75.17% |
| `small/model_fast.onnx` | 44.15 MB | 无 VNNI 老 x86 CPU（NCHW 级联） | — | **18.28 / 9.49 ms** (8T) | 27+ ms *（GPU 勿选）* | **92.76%** / **76.21%** |
| `small/model_q8.onnx` | 12.95 MB | ARM64 / Apple Silicon（无级联 Q8） | 19.77 / 19.60 ms (4T) | 36.1 ms *（无 VNNI 反慢）* | CPU 算子 | 92.30% / 75.00% |
| `small/model_q8_fast.onnx` | 13.13 MB | ARM64 / Apple Silicon（Q8 级联极速） | **14.05 / 7.39 ms** (8T) | 30.2 ms *（无 VNNI 反慢）* | CPU 算子 | **92.76%** / **76.14%** |
| `small/model.safetensors` | 43.86 MB | PyTorch CUDA Graphs | — | — | **7.2 ms** *（289 img/s）* | 92.37% / 75.17% |
| `nano/model.onnx` *（默认）* | 6.92 MB | 全平台 CPU（NCHW FP32，196 格） | 6.54 / 6.58 ms (4T) | **6.29 / 6.42 ms** (8T) | 26.43 ms | 89.40% / 66.04% |
| `nano/model_gpu.onnx` | 6.92 MB | CUDA / GPU ONNX EP（NHWC FP32） | 6.28 / 5.99 ms (4T) | 8.39 ms | **9.32 ms** *（较 v1.1 快 3.14×）* | 89.40% / 66.04% |
| `nano/model_q8.onnx` | 2.17 MB | ARM64 / 移动端（无级联超轻 Q8） | **5.74 / 5.59 ms** (4T) | 12.9 ms *（无 VNNI 反慢）* | CPU 算子 | 89.27% / 65.94% |
| `nano/model.safetensors` | 6.83 MB | PyTorch CUDA Graphs (FP16) | — | — | **5.2 ms** *（633 img/s）* | 89.40% / 66.04% |

*测速口径：100 张 Read 真实裁图轮测，不含 PIL 缩放，`session.force_spinning_stop=1`。说明：`q8` 采用 `MatMulNBits`，在 ARM64 上提速明显，在无 VNNI 老 x86 上反慢（带 VNNI 的消费级新 x86 尚未实机验证）；`nano` 在 4 线程下最快且 196 格不宜开 `2×2` 级联；内嵌 `If` 级联（`*_fast.onnx`）已在 macOS/Linux ORT CPU 与 CUDA EP 验证，DirectML/CoreML/移动端/ort-web 尚未实机验证。*

---

## 快速上手

### 1. Python 统一包（推荐：仅按需下载选中的单个文件）

```bash
pip install "git+https://github.com/muscgab/manga-ocr-charspot[cpu]"    # ONNX Runtime CPU
# 可选："[cuda]" 启用 PyTorch GPU，"[triton]" 在 Linux NVIDIA 上启用 base S2 的 3.7 ms 融合加速
```

```python
from manga_ocr_charspot import MangaOcrCharspot

# 默认：无级联全精度 FP32 ONNX（检测到 CUDA 时自动切 PyTorch GPU）
ocr = MangaOcrCharspot("base")                                # "base" | "small" | "nano"
print(ocr("crop.png"))                                        # -> str
print(ocr.read("crop.png"))                                   # -> {"text": ..., "chars": [{"char", "box", "score"}, ...]}

# 按硬件显式选用加速档：
ocr_mac = MangaOcrCharspot("base", backend="onnx", variant="q8_fast")   # Apple Silicon / ARM64 (49.8 MB)
ocr_x86 = MangaOcrCharspot("base", backend="onnx", variant="fast")      # 无 VNNI 老 x86 CPU (级联 FP32)
ocr_nano = MangaOcrCharspot("nano", backend="onnx", variant="q8")       # 2.17 MB 超轻 ARM64
```

命令行：

```bash
manga-ocr-charspot --model base crop.png
manga-ocr-charspot --model small --variant q8_fast --chars crop.png
manga-ocr-charspot --model base --variant q8 --download-only
```

### 2. 非 Python 第三方接入（单文件按需下载）

通过 `hf` CLI 或直链只拉所需单文件与 `vocab.json`（完整字节数与 SHA-256 见 [`manifest.json`](manifest.json)）：

```bash
# 例：只下载 charspot-small 的 ARM64 加速版（13.1 MB）
hf download muscgab/manga-ocr-charspot --include "small/model_q8_fast.onnx" "small/config.json" "small/vocab.json"
```

单文件 HTTP 直链模板：`https://huggingface.co/muscgab/manga-ocr-charspot/resolve/main/<tier>/<file>`（国内可设 `HF_ENDPOINT=https://hf-mirror.com`）。

---

## 许可与数据声明

- **代码**：Apache License 2.0（[LICENSE](LICENSE)）。
- **模型权重**：CC BY-NC-SA 4.0（[LICENSE_MODEL](LICENSE_MODEL)），商业使用需另行授权。
- 来源声明：[base/NOTICE.md](base/NOTICE.md)、[small/NOTICE.md](small/NOTICE.md)、[nano/NOTICE.md](nano/NOTICE.md)。
