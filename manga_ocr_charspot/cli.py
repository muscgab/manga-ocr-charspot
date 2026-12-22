"""Command-line interface for manga-ocr-charspot."""
from __future__ import annotations

import argparse
import json
import sys

from . import MangaOcrCharspot
from .hub import resolve_files


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(prog="manga-ocr-charspot", description="Japanese manga text-box OCR (base / small / nano)")
    ap.add_argument("images", nargs="*", help="image file paths to read")
    ap.add_argument("--model", "-m", default="base", choices=["base", "small", "nano"], help="model tier (default: base)")
    ap.add_argument("--backend", "-b", default="auto", choices=["auto", "onnx", "cuda"], help="inference backend")
    ap.add_argument("--variant", "-v", default="fp32", help="ONNX variant: fp32 (default), fast, q8, q8_fast, gpu")
    ap.add_argument("--model-dir", default=None, help="local directory with weights (skip download)")
    ap.add_argument("--cache-dir", default=None, help="local download cache directory")
    ap.add_argument("--source", default="hf", choices=["hf", "modelscope"], help="download source (default: hf)")
    ap.add_argument("--threads", type=int, default=None, help="ONNX CPU thread count")
    ap.add_argument("--chars", action="store_true", help="output JSON lines with per-character boxes and scores")
    ap.add_argument("--download-only", action="store_true", help="download the selected weights and exit")
    args = ap.parse_args(argv)

    if args.download_only:
        key = "safetensors" if args.backend == "cuda" else args.variant
        files = resolve_files(args.model, ["config", "vocab", key], model_dir=args.model_dir,
                              cache_dir=args.cache_dir, source=args.source)
        for k, p in files.items():
            print(f"{k}\t{p}")
        return

    if not args.images:
        ap.error("provide at least one image path, or pass --download-only")

    ocr = MangaOcrCharspot(
        model=args.model,
        backend=args.backend,
        variant=args.variant,
        model_dir=args.model_dir,
        cache_dir=args.cache_dir,
        source=args.source,
        threads=args.threads,
    )
    results = ocr.read(args.images)
    for path, res in zip(args.images, results):
        if args.chars:
            print(json.dumps({"path": path, **res}, ensure_ascii=False))
        else:
            print(f"{path}\t{res['text']}")


if __name__ == "__main__":
    main(sys.argv[1:])
