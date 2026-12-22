# Notices and provenance (charspot-base S2)

## 中文

- 代码采用 Apache License 2.0（`LICENSE`）；该许可不含模型权重。模型权重（`model.safetensors`、`model*.onnx`）采用 CC BY-NC-SA 4.0（`LICENSE_MODEL`），商业使用需要另行取得授权。
- 模型（44.15M 折叠参数）从随机初始化端到端训练，未使用任何外部预训练权重。
- 真实训练样本包含 [JustANormalTinkerer/animetext-ocr](https://huggingface.co/datasets/JustANormalTinkerer/animetext-ocr)（CC BY-NC-SA 4.0，仅用文字标签，逐字框由 CharSpot 在线增量重打生成）及作者私有漫画语料的弱监督伪标签；本仓库不含任何训练图片、字体文件或原始漫画数据。
- 合成训练数据（含全监督印刷、手写、长文本与注音样本）由项目渲染器生成；JMangaBench_Read 候选池与评测集（v1.3 新增盲测集）及 JMangaBench_Hard v1.1 均未用于训练，仅 Read v1.2 用作开发集选点。

## English

- Code is licensed under Apache License 2.0 (`LICENSE`); this does not cover the model weights. Model weights (`model.safetensors`, `model*.onnx`) are licensed under CC BY-NC-SA 4.0 (`LICENSE_MODEL`); commercial use requires separate permission.
- The model (44.15M folded parameters) was trained end-to-end from random initialization with no pretrained weights.
- Real training samples include [JustANormalTinkerer/animetext-ocr](https://huggingface.co/datasets/JustANormalTinkerer/animetext-ocr) (CC BY-NC-SA 4.0; text labels only, character boxes refined iteratively) and pseudo-labeled crops from private manga corpora. No training images, fonts, or raw manga scans are included in this repository.
- Synthetic training data (printed, handwritten, long lines, and furigana) was produced by the project renderer. Neither the JMangaBench_Read v1.3 blind split nor JMangaBench_Hard v1.1 was used for training; only Read v1.2 served as the development set for checkpoint selection.
