"""NVIDIA GPU PyTorch backend for charspot-base (S2, 44.15M).

Supports two execution modes seamlessly from base/model.safetensors:
  1. Fused Triton FP16 + CUDA Graphs (Linux NVIDIA GPUs when triton>=3.0 is installed; ~3.7 ms/crop on RTX 2080 Ti).
  2. Standard PyTorch CUDA FP16/FP32 fallback (works on Windows/Linux without Triton).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from .. import core
from ..models import v2 as model_v2

_HAS_TRITON = False
try:
    import triton  # noqa: F401
    from . import s2_fused, triton_ops as T
    _HAS_TRITON = True
except Exception:
    s2_fused = None
    T = None


def _fast_nms_packed(packed: np.ndarray, iou_thr: float = 0.2):
    """Exact greedy NMS on Triton packed rows [K, 6] = (x0, y0, x1, y1, score, ruby_logit)."""
    scores = packed[:, 4]
    order = np.argsort(-scores, kind="stable")
    p = packed[order]
    x0, y0, x1, y1 = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    w = np.clip(x1 - x0, 0.0, None)
    h = np.clip(y1 - y0, 0.0, None)
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    area = w * h
    iw = np.clip(np.minimum(x1[:, None], x1[None, :]) - np.maximum(x0[:, None], x0[None, :]), 0.0, None)
    ih = np.clip(np.minimum(y1[:, None], y1[None, :]) - np.maximum(y0[:, None], y0[None, :]), 0.0, None)
    inter = iw * ih
    hx, hy = w * 0.25, h * 0.25
    inside = (np.abs(cx[None, :] - cx[:, None]) <= hx[:, None]) & (np.abs(cy[None, :] - cy[:, None]) <= hy[:, None])
    sup = ~(inter / (area[:, None] + area[None, :] - inter + 1e-6) < iou_thr) | inside
    alive = np.ones(len(p), dtype=bool)
    keep = []
    for i in range(len(p)):
        if alive[i]:
            if p[i, 5] < 0.0:
                keep.append(i)
            alive &= ~sup[i]
    if not keep:
        return None
    k = np.array(keep, dtype=np.int64)
    kb = p[k, :4].astype(np.float32)
    ks = p[k, 4].astype(np.float32)
    sz = np.maximum(kb[:, 2] - kb[:, 0], kb[:, 3] - kb[:, 1])
    u = float(np.sort(sz)[(len(sz) - 1) // 2])
    geo = np.stack((
        (kb[:, 0] + kb[:, 2]) * 0.5 / u,
        (kb[:, 1] + kb[:, 3]) * 0.5 / u,
        np.clip(kb[:, 2] - kb[:, 0], 1.0, None) / u,
        np.clip(kb[:, 3] - kb[:, 1], 1.0, None) / u,
    ), axis=1).astype(np.float32)
    return kb, ks, geo


class CudaV2Backend:
    def __init__(
        self,
        weights_path: Path,
        config_path: Path,
        vocab_path: Path,
        device: str = "cuda",
        precision: str = "fp16",
        use_triton: bool | str = "auto",
        graphs: bool = True,
    ):
        assert precision in ("fp16", "fp32"), precision
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        self.budget = int(cfg["input"]["budget_cells"])
        self.heat_thr = float(cfg["decode"]["heat_threshold"])
        self.ruby_thr = float(cfg["decode"]["ruby_threshold"])
        self.stride = int(cfg["decode"]["stride"])
        self.rej_id = int(cfg.get("rej_id", 6830))
        self.thr_logit = math.log(self.heat_thr / (1.0 - self.heat_thr))
        self.out_str = core.load_vocab(vocab_path, int(cfg["n_cls"]))
        self.dev = torch.device(device)
        self.precision = precision

        dn, tl = model_v2.build(cfg["arch"], reparam=False, use_sdpa=True)
        w = load_file(str(weights_path))
        dn.load_state_dict({k[6:]: v for k, v in w.items() if k.startswith("dense.")})
        tl.load_state_dict({k[5:]: v for k, v in w.items() if k.startswith("tail.")})
        dn.eval(); tl.eval()

        want_triton = (_HAS_TRITON and precision == "fp16") if use_triton == "auto" else bool(use_triton)
        self.use_triton = want_triton and _HAS_TRITON
        self.use_graphs = bool(graphs) and self.use_triton

        if self.use_triton:
            torch.backends.cudnn.benchmark = False
            self.dense = s2_fused.FastDenseV2(dn).to(self.dev).eval()
            self.tail = s2_fused.FastTailV2(tl).to(self.dev).eval()
            self._pool = torch.cuda.graph_pool_handle() if self.use_graphs else None
            self._g_b1 = {}
            self._g_tail = {}
            self._cand_buf = torch.empty((2048, 6), dtype=torch.float32, device=self.dev)
            self._cnt_buf = torch.empty((1,), dtype=torch.int32, device=self.dev)
        else:
            self.dense = dn.to(self.dev)
            self.tail = tl.to(self.dev)

    @torch.inference_mode()
    def warmup(self):
        self.read_one(np.full((64, 32, 3), 255, np.uint8))
        torch.cuda.synchronize(self.dev)

    def _run_triton_one(self, arr_chw: np.ndarray, fx_fy: tuple[float, float]) -> dict:
        x_nhwc = torch.from_numpy(np.ascontiguousarray(arr_chw.transpose(1, 2, 0)))[None].to(self.dev, non_blocking=False)
        _, H, W, _ = x_nhwc.shape
        if self.use_graphs:
            g = self._g_b1.get((H, W))
            if g is None:
                st = torch.zeros_like(x_nhwc)
                st_cl = st.permute(0, 3, 1, 2)
                s = torch.cuda.Stream(self.dev)
                s.wait_stream(torch.cuda.current_stream(self.dev))
                with torch.cuda.stream(s):
                    for _ in range(2):
                        hbr_, _, _ = self.dense.forward_nhwc(st_cl)
                        T.extract_cands_b1_f32(hbr_, self.heat_thr, self._cand_buf, self._cnt_buf, self.stride)
                torch.cuda.current_stream(self.dev).wait_stream(s)
                cg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg, pool=self._pool):
                    so = self.dense.forward_nhwc(st_cl)
                    T.extract_cands_b1_f32(so[0], self.heat_thr, self._cand_buf, self._cnt_buf, self.stride)
                g = self._g_b1[(H, W)] = (cg, st, so)
            cg, st, (hbr, emb4, emb8) = g
            st.copy_(x_nhwc)
            cg.replay()
        else:
            hbr, emb4, emb8 = self.dense.forward_nhwc(x_nhwc.permute(0, 3, 1, 2))
            T.extract_cands_b1_f32(hbr, self.heat_thr, self._cand_buf, self._cnt_buf, self.stride)

        cnt = int(self._cnt_buf.item())
        if cnt == 0:
            return {"text": "", "chars": []}
        if cnt <= 2048:
            packed = self._cand_buf[:cnt].cpu().numpy()
        else:
            hl0 = hbr[0, :, :, 0]
            cand = (hl0 > (self.thr_logit - 1e-6)).nonzero()
            cand = cand[hl0[cand[:, 0], cand[:, 1]].topk(2048).indices]
            ci, cj = cand[:, 0], cand[:, 1]
            sc = torch.sigmoid(hl0[ci, cj])
            bx = hbr[0, ci, cj, 1:5]
            cx = (cj.float() + bx[:, 0]) * self.stride
            cy = (ci.float() + bx[:, 1]) * self.stride
            w2 = torch.exp(bx[:, 2]) * (self.stride * 0.5)
            h2 = torch.exp(bx[:, 3]) * (self.stride * 0.5)
            rb = hbr[0, ci, cj, 5]
            packed = torch.stack((cx - w2, cy - h2, cx + w2, cy + h2, sc, rb), dim=1).cpu().numpy()

        det = _fast_nms_packed(packed, core.NMS_IOU)
        if det is None:
            return {"text": "", "chars": []}
        kb, ks, geo_np = det
        n = len(kb)
        kb_t = torch.from_numpy(kb[None]).to(self.dev)
        geo_t = torch.from_numpy(geo_np[None]).to(self.dev)
        s4, s8 = T.roi_sample_dual_nhwc_f16(emb4, emb8, kb_t)
        m = torch.ones((1, n), dtype=torch.bool, device=self.dev)
        ids_t, pse_t = self.tail.forward_from_roi(s4.unsqueeze(0), s8.unsqueeze(0), geo_t, m)
        ids = ids_t[0].cpu().numpy()
        pse = pse_t[0].cpu().numpy()
        keep = ids != self.rej_id
        if not keep.any():
            return {"text": "", "chars": []}
        kb, ks, ids = kb[keep], ks[keep], ids[keep]
        pair = pse[:n, :n][keep][:, keep]
        st_v = pse[:, -2][keep]
        en_v = pse[:, -1][keep]
        seq = core.chain(pair, st_v, en_v)
        return core.result(seq, ids, kb, ks, fx_fy, self.out_str)

    def _run_pytorch_one(self, arr_chw: np.ndarray, fx_fy: tuple[float, float]) -> dict:
        x = torch.from_numpy(arr_chw)[None].to(self.dev, dtype=torch.float32)
        use_amp = self.precision == "fp16" and self.dev.type == "cuda"
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
            hl, bx, rl, e4, e8 = self.dense(x)
        hm = torch.sigmoid(hl.float())[0].cpu().numpy()
        rb = torch.sigmoid(rl.float())[0].cpu().numpy()
        bx_np = bx.float()[0].cpu().numpy()
        det = core.detect(hm, bx_np, rb, heat_thr=self.heat_thr, stride=self.stride, ruby_thr=self.ruby_thr)
        if det is None:
            return {"text": "", "chars": []}
        kb, ks, geo_np = det
        kb_t = torch.from_numpy(kb)[None].to(self.dev)
        geo_t = torch.from_numpy(geo_np)[None].to(self.dev)
        mask = torch.ones((1, len(kb)), dtype=torch.bool, device=self.dev)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
            e = self.tail.pooled_b(e4.float(), e8.float(), kb_t, geo_t)
            lg, pair_t, st_t, en_t = self.tail.forward_b(e, geo_t, mask, torch.arange(len(kb), device=self.dev))
        ids = lg.argmax(-1).cpu().numpy()
        pair = pair_t[0].float().cpu().numpy()
        st_v = st_t[0].float().cpu().numpy()
        en_v = en_t[0].float().cpu().numpy()
        keep = ids != self.rej_id
        if not keep.any():
            return {"text": "", "chars": []}
        kb, ks, ids = kb[keep], ks[keep], ids[keep]
        pair, st_v, en_v = pair[keep][:, keep], st_v[keep], en_v[keep]
        seq = core.chain(pair, st_v, en_v)
        return core.result(seq, ids, kb, ks, fx_fy, self.out_str)

    @torch.inference_mode()
    def read_one(self, img) -> dict:
        arr, fx_fy = core.preprocess(core.to_rgb(img), budget=self.budget)
        if self.use_triton:
            return self._run_triton_one(arr, fx_fy)
        return self._run_pytorch_one(arr, fx_fy)

    def read_many(self, imgs: list) -> list[dict]:
        return [self.read_one(im) for im in imgs]
