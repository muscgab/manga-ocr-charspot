"""Unified ONNX Runtime backend for all charspot models.

All models share the exact single-file ONNX I/O contract (0 ScatterND, 0 Pad):
    input : img [1, 3, H, W] float32 (raw 0..255 RGB, H/W multiples of 16)
    output: boxes [N, 4], scores [N], ids [N] (REJ already filtered), order [N]
The v2 series returns a separate ゛ / ゜ as its own entry right after its character, with the same box; `core.result` merges it.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .. import core


class OnnxBackend:
    def __init__(
        self,
        onnx_path: Path,
        config_path: Path,
        vocab_path: Path,
        threads: int | None = None,
        providers: list[str] | None = None,
        model_type: str | None = None,
    ):
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        self.budget = int(cfg["input"]["budget_cells"])
        self.out_str = core.load_vocab(vocab_path, int(cfg["n_cls"]))
        self.rej_id = cfg.get("rej_id")
        self.mark_ids = tuple(cfg.get("mark_ids", ()))

        # nano (1.7M) regresses at 8 threads due to threadpool sync overhead; default to 4T for nano, 8T for small/base
        default_t = 4 if (model_type or cfg.get("model_type")) == "v1_nano" else int(cfg.get("default_threads", 8))
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads or min(default_t, os.cpu_count() or 1)
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.add_session_config_entry("session.force_spinning_stop", "1")
        provs = providers or ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=provs)

    def read_one(self, img) -> dict:
        x, f = core.preprocess(core.to_rgb(img), budget=self.budget)
        boxes, scores, ids, order = self.sess.run(None, {"img": x[None].astype(np.float32)})
        if not len(order):
            return {"text": "", "chars": []}
        return core.result(order.tolist(), ids, boxes, scores, f, self.out_str, rej_id=self.rej_id,
                           mark_ids=self.mark_ids)

    def read_many(self, imgs: list) -> list[dict]:
        return [self.read_one(im) for im in imgs]
