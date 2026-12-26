"""Unified manga-ocr-charspot package: the v2 series (v2-base / v2-small / v2-tiny / v2-nano) and the first series
(base / small / nano).

    from manga_ocr_charspot import MangaOcrCharspot

    ocr = MangaOcrCharspot("v2-small")                  # see MODELS; default ONNX variant="fp32" (no cascade)
    ocr("crop.png")                                     # -> str
    ocr(["a.png", "b.png"])                             # -> list[str]
    ocr.read("crop.png")                                # -> {"text": str, "chars": [{"char", "box", "score"}, ...]}

Weights are downloaded on demand per model & variant from that model's own Hugging Face repository.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

from .hub import resolve_files

__version__ = "2.2.1"
__all__ = ["MangaOcrCharspot", "MODELS"]

# "v2" is the architecture name of the first charspot-base; the v2 model series is "charspot-v2".
_MODEL_TYPES = {
    "v2-base": "charspot-v2", "v2-small": "charspot-v2", "v2-tiny": "charspot-v2", "v2-nano": "charspot-v2",
    "base": "v2", "small": "v1_small", "nano": "v1_nano",
}
MODELS = tuple(_MODEL_TYPES)


# These three are meant for CPUs (see "Speed" in the README), so "auto" does not pick the GPU for them.
_CPU_FIRST = ("v2-small", "v2-tiny", "v2-nano")


def _auto_backend(model: str) -> str:
    if model in _CPU_FIRST and importlib.util.find_spec("onnxruntime") is not None:
        return "onnx"
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "onnx"


class MangaOcrCharspot:
    def __init__(
        self,
        model: str = "base",
        backend: str = "auto",
        variant: str = "fp32",
        model_dir: str | Path | None = None,
        cache_dir: str | Path | None = None,
        source: str = "hf",
        repo_id: str | None = None,
        revision: str = "main",
        threads: int | None = None,
        providers: list[str] | None = None,
        device: str = "cuda",
        precision: str | None = None,
        quiet: bool = False,
        **cuda_kwargs,
    ):
        """
        Args:
            model: v2 series: "v2-base" (highest accuracy), "v2-small", "v2-tiny", "v2-nano" (smallest).
                First series, unchanged: "base" (44.15M), "small" (10.96M), "nano" (1.70M). The default stays "base" so that
                existing code keeps its results.
            backend: "auto" (PyTorch CUDA if available, else ONNX CPU; v2-small, v2-tiny and v2-nano use ONNX CPU whenever
                onnxruntime is installed), "onnx", or "cuda" (PyTorch).
                The v2 series also accepts device="cpu" or "mps" with backend="cuda"; it then runs in fp32.
            variant: ONNX weight variant when backend="onnx":
                - "fp32"    : default lossless non-cascade FP32 (all platforms, 0 ScatterND)
                - "fast"    : FP32 cascade, reads a small image first (v2-base / v2-small / v2-tiny, base / small)
                - "q8"      : MatMulNBits 8-bit non-cascade for ARM64 / Apple Silicon / VNNI x86 (first series)
                - "q8_fast" : MatMulNBits 8-bit + 2x2 cascade for ARM64 / Apple Silicon (base / small)
                - "gpu"     : NHWC FP32 for CUDA/GPU ONNX EP (nano only; base/small default fp32 is already NHWC)
            model_dir: optional local directory holding the model files (disables network downloads).
            cache_dir: optional local cache root (defaults to ~/.cache/manga-ocr-charspot).
            source: "hf" (Hugging Face, honours HF_ENDPOINT) or "modelscope".
            repo_id: optional repository in the combined layout (`base/`, `small/`, `nano/` subdirectories);
                by default each model is fetched from its own repository.
            threads: ONNX intra-op CPU thread count (defaults to 4 for nano / v2-tiny / v2-nano, 8 for the others).
            providers: optional ONNX Runtime execution providers list (defaults to ["CPUExecutionProvider"]).
        """
        if model not in _MODEL_TYPES:
            raise ValueError(f"unknown model {model!r}; available: {list(MODELS)}")
        self.model = model
        self.backend = _auto_backend(model) if backend == "auto" else backend
        self.variant = variant

        if self.backend == "onnx":
            files = resolve_files(
                model, ["config", "vocab", variant],
                model_dir=model_dir, cache_dir=cache_dir, source=source,
                repo_id=repo_id, revision=revision, quiet=quiet,
            )
            from .backends.onnx import OnnxBackend
            self._b = OnnxBackend(
                files[variant], files["config"], files["vocab"],
                threads=threads, providers=providers, model_type=_MODEL_TYPES[model],
            )
        elif self.backend == "cuda":
            files = resolve_files(
                model, ["config", "vocab", "safetensors"],
                model_dir=model_dir, cache_dir=cache_dir, source=source,
                repo_id=repo_id, revision=revision, quiet=quiet,
            )
            if _MODEL_TYPES[model] == "charspot-v2":
                from .backends.charspot_v2 import CharspotV2Backend
                self._b = CharspotV2Backend(
                    files["safetensors"], files["config"], files["vocab"],
                    device=device, precision=precision, **cuda_kwargs,
                )
            elif model == "base":
                from .backends.cuda_v2 import CudaV2Backend
                self._b = CudaV2Backend(
                    files["safetensors"], files["config"], files["vocab"],
                    device=device, precision=precision or "fp16", **cuda_kwargs,
                )
            elif model in ("small", "nano"):
                from .backends.cuda_v1 import CudaV1Backend
                default_prec = "fp16" if model == "nano" else "fp32"
                self._b = CudaV1Backend(
                    files["safetensors"], files["config"], files["vocab"],
                    device=device, precision=precision or default_prec, model_type=_MODEL_TYPES[model], **cuda_kwargs,
                )
            else:
                raise ValueError(f"unknown model {model!r}")
        else:
            raise ValueError(f"unknown backend {backend!r}; expected 'auto', 'onnx', or 'cuda'")

    def warmup(self):
        if hasattr(self._b, "warmup"):
            self._b.warmup()
        return self

    def read(self, crops):
        """One crop -> dict; a list/tuple of crops -> list[dict]."""
        if isinstance(crops, (list, tuple)):
            return self._b.read_many(list(crops))
        return self._b.read_many([crops])[0]

    def __call__(self, crops):
        r = self.read(crops)
        return [x["text"] for x in r] if isinstance(r, list) else r["text"]
