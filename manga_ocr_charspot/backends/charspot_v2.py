"""PyTorch backend of the charspot v2 models (v2-base / v2-small / v2-tiny / v2-nano).

CUDA runs in fp16 (autocast) by default; "cpu" and "mps" devices run in fp32. One crop at a time.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from .. import core
from ..models import charspot_v2 as net


class CharspotV2Backend:
    def __init__(self, weights_path: Path, config_path: Path, vocab_path: Path, device: str = "cuda",
                 precision: str | None = None):
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        self.dev = torch.device(device)
        precision = precision or ("fp16" if self.dev.type == "cuda" else "fp32")
        if precision not in ("fp16", "fp32"):
            raise ValueError(f"unknown precision {precision!r}; expected 'fp16' or 'fp32'")
        if precision == "fp16" and self.dev.type != "cuda":
            raise ValueError("fp16 is only supported on CUDA devices")
        self.amp = precision == "fp16"
        self.budget = int(cfg["input"]["budget_cells"])
        self.dec = cfg["decode"]
        self.rej_id = int(cfg["rej_id"])
        self.mark_ids = tuple(cfg["mark_ids"])
        self.out_str = core.load_vocab(vocab_path, int(cfg["n_cls"]))
        self.can_mark = np.array([core.can_carry_mark(c) for c in self.out_str] + [False] * (cfg["n_out"] - len(self.out_str)))
        self.dense, self.tail = net.build(cfg["arch"])
        net.load_weights(self.dense, self.tail, load_file(str(weights_path)))
        self.dense.to(self.dev).eval()
        self.tail.to(self.dev).eval()

    def warmup(self):
        self.read_one(np.full((64, 32, 3), 255, np.uint8))

    @torch.inference_mode()
    def read_one(self, img) -> dict:
        arr, scale = core.preprocess(core.to_rgb(img), budget=self.budget)
        d, empty = self.dec, {"text": "", "chars": []}
        with torch.autocast(self.dev.type, dtype=torch.float16, enabled=self.amp):
            heat, box, ruby, emb4, emb8, f16 = self.dense(torch.from_numpy(arr)[None].to(self.dev, torch.float32))
        det = core.detect(torch.sigmoid(heat[0]).cpu().numpy(), box[0].cpu().numpy(), torch.sigmoid(ruby[0]).cpu().numpy(),
                          heat_thr=d["heat_threshold"], stride=d["stride"], ruby_thr=d["ruby_threshold"],
                          nms_iou=d["nms_iou"], nms_inside=d["nms_centre_inside"], max_candidates=d["max_candidates"])
        if det is None:
            return empty
        boxes, scores, geo = det
        with torch.autocast(self.dev.type, dtype=torch.float16, enabled=self.amp):
            out = self.tail(emb4, emb8, f16, torch.from_numpy(boxes).to(self.dev), torch.from_numpy(geo).to(self.dev))
        ids = out[0].float().argmax(-1).cpu().numpy()
        marks = torch.softmax(out[1].float(), -1).cpu().numpy()
        pair, start, end = (t.float().cpu().numpy() for t in out[2:])
        keep = np.flatnonzero(ids != self.rej_id)
        if not len(keep):
            return empty
        order = keep[core.best_chain(pair[np.ix_(keep, keep)], start[keep], end[keep], width=d["beam_width"])]

        # Same output form as the ONNX graphs: a separate mark is its own entry right after its character, with the same box.
        seq, out_ids, out_boxes, out_scores = [], [], [], []
        for k in order:
            entries = [int(ids[k])]
            if self.can_mark[ids[k]] and marks[k, 1:].max() >= d["mark_threshold"]:
                entries.append(self.mark_ids[int(marks[k, 1:].argmax())])
            for cid in entries:
                seq.append(len(seq))
                out_ids.append(cid)
                out_boxes.append(boxes[k])
                out_scores.append(scores[k])
        return core.result(seq, out_ids, np.stack(out_boxes), out_scores, scale, self.out_str, mark_ids=self.mark_ids)

    def read_many(self, imgs: list) -> list[dict]:
        return [self.read_one(im) for im in imgs]
