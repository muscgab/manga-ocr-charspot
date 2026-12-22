"""On-demand single-file downloader with SHA-256 verification (Hugging Face & ModelScope).

Zero extra dependencies beyond the Python standard library; avoids cloning the full ~810 MB repository.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

DEFAULT_HF_REPO = "muscgab/manga-ocr-charspot"
DEFAULT_MS_REPO = "muscgab/manga-ocr-charspot"
_PKG_MANIFEST = Path(__file__).resolve().parent / "manifest.json"


def load_manifest(manifest_path: Path | None = None) -> dict:
    p = manifest_path or _PKG_MANIFEST
    return json.loads(p.read_text(encoding="utf-8"))


def default_cache_dir() -> Path:
    env = os.environ.get("MANGA_OCR_CHARSPOT_CACHE")
    if env:
        return Path(env).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg).expanduser() / "manga-ocr-charspot"
    return Path.home() / ".cache" / "manga-ocr-charspot"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_url(rel_path: str, source: str = "hf", repo_id: str | None = None, revision: str = "main") -> str:
    if source == "hf":
        endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
        repo = repo_id or DEFAULT_HF_REPO
        return f"{endpoint}/{repo}/resolve/{revision}/{rel_path}"
    if source == "modelscope":
        endpoint = os.environ.get("MODELSCOPE_ENDPOINT", "https://modelscope.cn").rstrip("/")
        repo = repo_id or DEFAULT_MS_REPO
        rev = "master" if revision == "main" else revision
        return f"{endpoint}/models/{repo}/resolve/{rev}/{rel_path}"
    raise ValueError(f"unknown source {source!r}; expected 'hf' or 'modelscope'")


def _download_file(url: str, dst: Path, expected_sha256: str | None = None, quiet: bool = False) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file():
        if expected_sha256 is None or _sha256(dst) == expected_sha256:
            return dst
        dst.unlink(missing_ok=True)

    req = urllib.request.Request(url, headers={"User-Agent": "manga-ocr-charspot/2.0"})
    fd, tmp_name = tempfile.mkstemp(prefix=dst.name + ".", suffix=".part", dir=str(dst.parent))
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        if not quiet:
            print(f"[charspot] downloading {url} -> {dst}", file=sys.stderr, flush=True)
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
            h = hashlib.sha256()
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                h.update(chunk)
        got = h.hexdigest()
        if expected_sha256 and got != expected_sha256:
            raise RuntimeError(f"SHA-256 mismatch for {dst.name}: expected {expected_sha256}, got {got}")
        os.replace(tmp, dst)
        return dst
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def resolve_files(
    model: str,
    keys: list[str],
    model_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    source: str = "hf",
    repo_id: str | None = None,
    revision: str = "main",
    quiet: bool = False,
) -> dict[str, Path]:
    """Ensure only the requested files (e.g. ['config', 'vocab', 'fp32']) exist locally and return their paths.

    If `model_dir` is given, look up files locally inside `model_dir` (either flat `model.onnx` or nested `<model>/model.onnx`)
    without touching the network.
    """
    mf = load_manifest()
    if model not in mf["models"]:
        raise ValueError(f"unknown model {model!r}; available: {sorted(mf['models'])}")
    spec = mf["models"][model]["files"]
    for k in keys:
        if k not in spec:
            avail = [x for x in spec if x not in ("config", "vocab")]
            raise ValueError(f"variant {k!r} is not available for model {model!r}; available: {avail}")

    if model_dir is not None:
        base = Path(model_dir).expanduser()
        out = {}
        for k in keys:
            rel = spec[k]["path"]
            nested = base / rel
            flat = base / Path(rel).name
            if nested.is_file():
                out[k] = nested
            elif flat.is_file():
                out[k] = flat
            else:
                raise FileNotFoundError(f"missing {rel!r} (checked {nested} and {flat})")
        return out

    root = Path(cache_dir).expanduser() if cache_dir else default_cache_dir()
    out = {}
    for k in keys:
        meta = spec[k]
        rel = meta["path"]
        dst = root / rel
        url = file_url(rel, source=source, repo_id=repo_id, revision=revision)
        out[k] = _download_file(url, dst, expected_sha256=meta.get("sha256"), quiet=quiet)
    return out
