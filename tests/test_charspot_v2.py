"""pytest tests/test_charspot_v2.py

Tests that need weights run only when CHARSPOT_V2_DIR points to a directory holding the four Hugging Face repositories
(manga-ocr-charspot-v2-base, ...); the rest need neither weights nor network.
"""
import itertools
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from manga_ocr_charspot import MODELS, MangaOcrCharspot, core
from manga_ocr_charspot.hub import load_manifest

V2 = [m for m in MODELS if m.startswith("v2-")]
ROOT = Path(os.environ.get("CHARSPOT_V2_DIR", "/nonexistent"))
needs_weights = pytest.mark.skipif(not ROOT.is_dir(), reason="CHARSPOT_V2_DIR is not set")


def log_softmax(a):
    a = np.asarray(a, np.float64)
    return a - a.max() - np.log(np.exp(a - a.max()).sum())


def test_preprocess_does_not_depend_on_pillow_version():
    """Digests from Pillow 12.3.0, the version behind the published scores; Pillow 13 resizes in a different order."""
    import hashlib

    expected = {  # a single resize() call gives other pixels for the first two sizes with Pillow 13
        (900, 300): "63b61347727c5b6a", (1200, 260): "053bc329b314ffff", (300, 900): "8cd42e524a48b637", (120, 55): "5b2b6d0ea6848ce0"}
    for (h, w), digest in expected.items():
        img = Image.fromarray(np.random.default_rng(h * 10000 + w).integers(0, 256, (h, w, 3), dtype=np.uint8))
        assert hashlib.sha256(core.preprocess(img)[0].tobytes()).hexdigest()[:16] == digest, (h, w)


def test_auto_backend(monkeypatch):
    import sys
    import types

    import manga_ocr_charspot as pkg

    def setup(cuda, ort):
        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: cuda))
        monkeypatch.setitem(sys.modules, "torch", torch)
        monkeypatch.setattr(pkg.importlib.util, "find_spec", lambda name: object() if ort else None)
        return {m: pkg._auto_backend(m) for m in MODELS}

    small = {"v2-small", "v2-tiny", "v2-nano"}
    assert setup(cuda=True, ort=True) == {m: "onnx" if m in small else "cuda" for m in MODELS}
    assert set(setup(cuda=True, ort=False).values()) == {"cuda"}
    assert set(setup(cuda=False, ort=True).values()) == {"onnx"}


def test_best_chain_matches_brute_force():
    rng = np.random.default_rng(0)
    differs_from_greedy = 0
    for _ in range(300):
        n = int(rng.integers(1, 7))
        pair, st, en = (rng.normal(0, 1.5, s).astype(np.float32) for s in ((n, n), n, n))
        rows = [log_softmax(np.append(np.where(np.arange(n) == i, -1e4, pair[i]), en[i])) for i in range(n)]
        first = log_softmax(st)

        def total(p):
            return first[p[0]] + sum(rows[a][b] for a, b in zip(p, p[1:])) + rows[p[-1]][n]

        best = max(itertools.permutations(range(n)), key=total)
        got = core.best_chain(pair, st, en)
        assert sorted(got) == list(range(n))
        assert total(got) == pytest.approx(total(best), abs=1e-6)
        differs_from_greedy += got != core.chain(pair, st, en)
    assert differs_from_greedy > 10


def test_mark_carriers():
    kana = [chr(c) for c in range(0x3041, 0x3100)]
    assert sum(map(core.can_carry_mark, kana)) == 64
    assert all(map(core.can_carry_mark, "あいえおんなアンマ"))
    assert not any(map(core.can_carry_mark, ["か", "が", "は", "ぱ", "っ", "漢", "A", "", "!?"]))


def test_result_merges_added_marks_only():
    out = ["あ", "゛", "ん"]
    a, b = [0, 0, 10, 10], [0, 12, 10, 22]
    r = core.result([0, 1, 2], [0, 1, 2], np.array([a, a, b], np.float32), [0.9, 0.9, 0.8], (2.0, 2.0), out, mark_ids=(1,))
    assert r["text"] == "あ゛ん" and [c["char"] for c in r["chars"]] == ["あ゛", "ん"]
    assert r["chars"][1]["box"] == [0.0, 24.0, 20.0, 44.0]
    own_box = core.result([0, 1], [0, 1], np.array([a, b], np.float32), [0.9, 0.9], (1.0, 1.0), out, mark_ids=(1,))
    assert [c["char"] for c in own_box["chars"]] == ["あ", "゛"]


def test_manifest_and_names():
    models = load_manifest()["models"]
    assert set(models) == set(MODELS)
    for m in V2:
        assert models[m]["hf_repo"].endswith(m)
        assert {"config", "vocab", "safetensors"} <= set(models[m]["files"])
    with pytest.raises(ValueError):
        MangaOcrCharspot("v3-huge")


def odd_images():
    noise = np.random.default_rng(1).integers(0, 256, (90, 70, 3), np.uint8)
    yield "white", Image.new("RGB", (120, 300), "white")
    yield "black", Image.new("RGB", (120, 300), "black")
    yield "one pixel", Image.new("RGB", (1, 1), "white")
    yield "very narrow", Image.new("L", (3, 1500), 255)
    yield "very wide", Image.new("L", (1500, 3), 255)
    yield "large", Image.new("RGB", (2400, 3200), "white")
    yield "noise", noise
    yield "palette", Image.fromarray(noise).convert("P")
    yield "alpha", Image.fromarray(noise).convert("RGBA")
    yield "gray array", noise[..., 0]


def variants(m):
    files = load_manifest()["models"][m]["files"]
    return [v for v in ("fp32", "fast") if v in files]


@needs_weights
@pytest.mark.parametrize("model", V2)
def test_odd_inputs_and_backends_agree(model):
    d = ROOT / f"manga-ocr-charspot-{model}"
    torch_ocr = MangaOcrCharspot(model, backend="cuda", device="cpu", model_dir=d)
    onnx_ocr = {v: MangaOcrCharspot(model, backend="onnx", variant=v, model_dir=d, threads=2) for v in variants(model)}
    for name, im in odd_images():
        for tag, ocr in {"torch": torch_ocr, **onnx_ocr}.items():
            r = ocr.read(im)
            assert r["text"] == "".join(c["char"] for c in r["chars"]), (name, tag)
            assert all(len(c["box"]) == 4 and 0 <= c["score"] <= 1 for c in r["chars"]), (name, tag)
            if name in ("white", "black", "one pixel", "very narrow", "very wide", "large"):
                assert r["text"] == "", (name, tag)
    assert onnx_ocr["fp32"]([im for _, im in odd_images()]) == [onnx_ocr["fp32"](im) for _, im in odd_images()]


@needs_weights
@pytest.mark.parametrize("model", V2)
def test_boxes_match_between_backends(model):
    crops = sorted(Path(os.environ["CHARSPOT_V2_CROPS"]).glob("*.png"))[:12] if "CHARSPOT_V2_CROPS" in os.environ else []
    if not crops:
        pytest.skip("CHARSPOT_V2_CROPS is not set")
    d = ROOT / f"manga-ocr-charspot-{model}"
    a = MangaOcrCharspot(model, backend="cuda", device="cpu", model_dir=d).read(crops)
    b = MangaOcrCharspot(model, backend="onnx", model_dir=d, threads=2).read(crops)
    for x, y in zip(a, b):
        assert x["text"] == y["text"]
        assert np.allclose([c["box"] for c in x["chars"]], [c["box"] for c in y["chars"]], atol=0.35)
