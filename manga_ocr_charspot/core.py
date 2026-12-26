"""Backend-independent preprocessing, box decoding / NMS, reading-order chain, and result formatting."""
from __future__ import annotations

import json
import math
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image

CELL = 16
NMS_IOU = 0.2
NMS_INSIDE = 0.5
RUBY_THR = 0.5
COMBOS = [a + b for a in "!?" for b in "!?"] + [a + b + c for a in "!?" for b in "!?" for c in "!?"]


def load_vocab(path: str | Path, n_cls: int = 6818) -> list[str]:
    chars = json.loads(Path(path).read_text(encoding="utf-8"))["characters"]
    return chars + [""] * (n_cls - len(chars)) + COMBOS


def to_rgb(img) -> Image.Image:
    if isinstance(img, (str, Path)):
        img = Image.open(img)
    elif isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    return img.convert("RGB")


def pad_grid(height: int, width: int, budget: int = 256) -> tuple[float, int, int]:
    lo, hi = 1e-4, 1000.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if math.ceil(height * mid / 14) * math.ceil(width * mid / 14) <= budget:
            lo = mid
        else:
            hi = mid
    return lo * CELL / 14.0, math.ceil(height * lo / 14), math.ceil(width * lo / 14)


def preprocess(img: Image.Image, budget: int = 256) -> tuple[np.ndarray, tuple[float, float]]:
    """-> uint8 [3, H, W] (H, W multiples of 16), and (fx, fy) scaling input px back to crop px."""
    s, gh, gw = pad_grid(img.height, img.width, budget=budget)
    rw = max(1, min(gw * CELL, round(img.width * s)))
    rh = max(1, min(gh * CELL, round(img.height * s)))
    # Horizontal pass, then vertical pass: Pillow 13 changed the order it uses for a single resize() call, which changes some pixels.
    small = img.resize((rw, img.height), Image.Resampling.BICUBIC).resize((rw, rh), Image.Resampling.BICUBIC)
    small = np.asarray(small, np.uint8)
    border = np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]])
    arr = np.empty((gh * CELL, gw * CELL, 3), np.uint8)
    arr[:] = np.median(border, axis=0).astype(np.uint8)
    arr[:rh, :rw] = small
    return np.ascontiguousarray(arr.transpose(2, 0, 1)), (img.width / rw, img.height / rh)


def nms(b: np.ndarray, s: np.ndarray, thr: float = NMS_IOU, inside_ratio: float = NMS_INSIDE) -> list[int]:
    order = np.argsort(-s, kind="stable")
    b = b[order]
    area = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
    inter = (
        np.clip(np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0]), 0, None)
        * np.clip(np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1]), 0, None)
    )
    half = inside_ratio / 2
    hx, hy = (b[:, 2] - b[:, 0]) * half, (b[:, 3] - b[:, 1]) * half
    inside = (np.abs(cx[None, :] - cx[:, None]) <= hx[:, None]) & (np.abs(cy[None, :] - cy[:, None]) <= hy[:, None])
    sup = ~(inter / (area[:, None] + area[None, :] - inter + 1e-6) < thr) | inside
    alive = np.ones(len(b), bool)
    keep = []
    for i in range(len(b)):
        if alive[i]:
            keep.append(int(order[i]))
            alive &= ~sup[i]
    return keep


def detect(heat: np.ndarray, box: np.ndarray, ruby: np.ndarray,
           heat_thr: float = 0.3, stride: int = 8, ruby_thr: float = RUBY_THR,
           nms_iou: float = NMS_IOU, nms_inside: float = NMS_INSIDE, max_candidates: int | None = None):
    hm = heat[0]
    ci, cj = np.nonzero(hm > heat_thr)
    if not len(ci):
        return None
    if max_candidates is not None and len(ci) > max_candidates:
        top = np.argsort(-hm[ci, cj], kind="stable")[:max_candidates]
        ci, cj = ci[top], cj[top]
    bx = box[:, ci, cj]
    cx, cy = (cj + bx[0]) * stride, (ci + bx[1]) * stride
    w, h = np.exp(bx[2]) * stride, np.exp(bx[3]) * stride
    b = np.stack((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), 1).astype(np.float32)
    keep = [k for k in nms(b, hm[ci, cj], nms_iou, nms_inside) if ruby[0, ci[k], cj[k]] < ruby_thr]
    if not keep:
        return None
    kb = b[keep]
    sc = hm[ci, cj][keep]
    sz = np.maximum(kb[:, 2] - kb[:, 0], kb[:, 3] - kb[:, 1])
    u = float(np.sort(sz)[(len(sz) - 1) // 2])
    geo = np.stack((
        (kb[:, 0] + kb[:, 2]) / 2 / u,
        (kb[:, 1] + kb[:, 3]) / 2 / u,
        np.clip(kb[:, 2] - kb[:, 0], 1, None) / u,
        np.clip(kb[:, 3] - kb[:, 1], 1, None) / u,
    ), 1).astype(np.float32)
    return kb, sc, geo


def chain(pair: np.ndarray, st: np.ndarray, en: np.ndarray) -> list[int]:
    n = len(st)
    used = np.zeros(n, bool)
    cur = int(st.argmax())
    seq = [cur]
    used[cur] = True
    while not used.all():
        sc = np.where(used, -np.inf, pair[cur])
        j = int(np.argmax(sc))
        if en[cur] > sc[j]:
            rest = np.where(~used)[0]
            j = int(rest[np.argmax(st[rest])])
        seq.append(j)
        used[j] = True
        cur = j
    return seq


def _log_softmax(a: np.ndarray, axis: int) -> np.ndarray:
    m = a.max(axis, keepdims=True)
    return a - m - np.log(np.exp(a - m).sum(axis, keepdims=True))


def best_chain(pair: np.ndarray, st: np.ndarray, en: np.ndarray, width: int = 64) -> list[int]:
    """Reading order with the highest total log-probability (charspot v2 models).

    A complete order scores log p(start) + sum log p(next | current) + log p(end | last), as in training. The greedy
    `chain` is returned when it is provably optimal (it takes the maximum of the start distribution and of every row);
    otherwise a beam search of `width` runs and the better of the two orders is returned.
    """
    n = len(st)
    if n == 1:
        return [0]
    greedy = chain(pair, st, en)
    logp = np.empty((n, n + 1))
    logp[:, :n], logp[:, n] = pair, en
    logp[np.arange(n), np.arange(n)] = -1e4
    logp = _log_softmax(logp, 1)
    first = _log_softmax(np.asarray(st, np.float64), 0)

    def total(seq) -> float:
        q = np.asarray(seq)
        return float(first[q[0]] + logp[q[:-1], q[1:]].sum() + logp[q[-1], n])

    greedy_score = total(greedy)
    if greedy_score >= first.max() + logp.max(1).sum() - 1e-6:
        return greedy

    w = min(width, n)
    last = np.argsort(-first, kind="stable")[:w]
    score = first[last]
    used = np.zeros((w, n), bool)
    used[np.arange(w), last] = True
    path = last[:, None]
    for _ in range(n - 1):
        cand = np.where(used, -np.inf, score[:, None] + logp[last, :n]).ravel()
        k = min(width, int(np.isfinite(cand).sum()))
        ix = np.argpartition(-cand, k - 1)[:k] if k < len(cand) else np.argsort(-cand)[:k]
        parent, last = ix // n, ix % n
        score, used = cand[ix], used[parent]
        used[np.arange(k), last] = True
        path = np.concatenate((path[parent], last[:, None]), 1)
    beam = path[int(np.argmax(score + logp[last, n]))].tolist()
    return beam if total(beam) > greedy_score + 1e-9 else greedy


_NO_MARK = set("ゕゖヵヶゐゑヰヱっッぅゥ")


def can_carry_mark(c: str) -> bool:
    """True for the 64 kana that have no standard voiced form and may carry a separate ゛ or ゜ in manga (あ゛, ん゛ ...)."""
    if len(c) != 1 or not ("ぁ" <= c <= "ん" or "ァ" <= c <= "ン") or c in _NO_MARK:
        return False
    if len(unicodedata.normalize("NFD", c)) != 1:
        return False
    return all(len(unicodedata.normalize("NFC", c + m)) == 2 for m in ("\u3099", "\u309a"))


def result(seq, ids, kb, sc, fx_fy, out_str, rej_id: int | None = None, mark_ids=()) -> dict:
    """`mark_ids`: class ids of the separate voicing marks. A mark that directly follows a character and has the same box
    was added by the mark head, so it is merged into that character ("あ゛" is one entry with one box)."""
    fx, fy = fx_fy
    chars = []
    prev = -1
    for k in seq:
        cid = int(ids[k])
        if rej_id is not None and cid == rej_id:
            continue
        if cid in mark_ids and prev >= 0 and np.array_equal(kb[k], kb[prev]):
            chars[-1]["char"] += out_str[cid]
            continue
        prev = k
        x0, y0, x1, y1 = (float(v) for v in kb[k])
        chars.append({
            "char": out_str[cid],
            "box": [round(x0 * fx, 1), round(y0 * fy, 1), round(x1 * fx, 1), round(y1 * fy, 1)],
            "score": round(float(sc[k]), 4),
        })
    return {"text": "".join(c["char"] for c in chars), "chars": chars}
