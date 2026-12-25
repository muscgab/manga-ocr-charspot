"""NVIDIA GPU PyTorch backend for v1 models (charspot-small and charspot-nano)."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from .. import core
from ..models import v1_nano, v1_small
from .gpu_preprocess import GpuPreprocess

LADDER = (1, 2, 3, 4, 6, 8, 11, 14, 20, 28, 40, 56, 80, 112, 160, 196, 256)
GRAPH_CANVASES = ((28, 11), (40, 8), (20, 14), (28, 14), (56, 6), (20, 20), (11, 28), (40, 6))
GRAPH_BATCHES = (1, 2, 4, 8)
GRAPH_CHARS = (8, 16, 32, 64, 128)


def _canvas(h_px: int, w_px: int) -> tuple[int, int]:
    up = lambda n: core.CELL * next(v for v in LADDER if v >= n // core.CELL)
    return up(h_px), up(w_px)


def _nms_keep(bb, cnt):
    B, K = bb.shape[:2]
    area = (bb[..., 2] - bb[..., 0]).clamp(min=0) * (bb[..., 3] - bb[..., 1]).clamp(min=0)
    cx, cy = (bb[..., 0] + bb[..., 2]) / 2, (bb[..., 1] + bb[..., 3]) / 2
    iw = (torch.minimum(bb[:, :, None, 2], bb[:, None, :, 2]) - torch.maximum(bb[:, :, None, 0], bb[:, None, :, 0])).clamp(min=0)
    ih = (torch.minimum(bb[:, :, None, 3], bb[:, None, :, 3]) - torch.maximum(bb[:, :, None, 1], bb[:, None, :, 1])).clamp(min=0)
    inter = iw * ih
    hx, hy = (bb[..., 2] - bb[..., 0]) * 0.25, (bb[..., 3] - bb[..., 1]) * 0.25
    inside = ((cx[:, None, :] - cx[:, :, None]).abs() <= hx[:, :, None]) & ((cy[:, None, :] - cy[:, :, None]).abs() <= hy[:, :, None])
    sup = (~(inter / (area[:, :, None] + area[:, None, :] - inter + 1e-6) < core.NMS_IOU)) | inside
    sup = (sup & torch.ones(K, K, dtype=torch.bool, device=bb.device).triu(1)).float()
    valid = torch.arange(K, device=bb.device)[None] < cnt[:, None]
    keep = valid.clone()
    for _ in range(K):
        new = valid & ~(torch.bmm(keep.float()[:, None, :], sup)[:, 0] > 0)
        if torch.equal(new, keep):
            break
        keep = new
    return keep


def _chain_gpu(pair, st, en, n):
    B, N = st.shape
    ar = torch.arange(N, device=st.device)
    used = ar[None] >= n[:, None]
    ninf = st.new_full((), float("-inf"))
    rows = torch.arange(B, device=st.device)
    seq = torch.zeros(B, N, dtype=torch.long, device=st.device)
    cur = torch.where(used, ninf, st).argmax(1)
    seq[:, 0] = cur
    used = used.clone().scatter_(1, cur[:, None], True)
    for k in range(1, N):
        sc = torch.where(used, ninf, pair[rows, cur])
        j = sc.argmax(1)
        restart = en[rows, cur] > sc[rows, j]
        j = torch.where(restart, torch.where(used, ninf, st).argmax(1), j)
        live = k < n
        cur = torch.where(live, j, cur)
        seq[:, k] = torch.where(live, j, 0)
        used[rows, j] = used[rows, j] | live
    return seq


class CudaV1Backend:
    MERGE_OVERHEAD = 1024
    ROWS_PER_TAIL = 512
    CPU_DECODE_MAX = 8

    def __init__(
        self,
        weights_path: Path,
        config_path: Path,
        vocab_path: Path,
        precision: str = "fp32",
        device: str = "cuda",
        max_batch: int | None = None,
        tail_budget: int | None = None,
        nms_budget: int | None = None,
        graphs: bool | None = None,
        model_type: str | None = None,
    ):
        assert precision in ("fp32", "fp16"), precision
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        self.budget = int(cfg["input"]["budget_cells"])
        self.heat_thr = float(cfg["decode"]["heat_threshold"])
        self.ruby_thr = float(cfg["decode"]["ruby_threshold"])
        self.stride = int(cfg["decode"]["stride"])
        w = load_file(str(weights_path))
        n_out = w["tail.cls.weight"].shape[0]
        self.dev, self.precision = torch.device(device), precision
        self.dt = torch.float16 if precision == "fp16" else torch.float32

        if (model_type or cfg.get("model_type")) == "v1_nano":
            self.dense, self.tail = v1_nano.Dense().eval(), v1_nano.Tail(n_out).eval()
            self.emb_dim = v1_nano.EMB
        else:
            self.dense, self.tail = (m.eval() for m in v1_small.build(cfg, n_out))
            self.emb_dim = self.tail.emb_dim

        self.dense.load_state_dict({k[6:]: v for k, v in w.items() if k.startswith("dense.")})
        self.tail.load_state_dict({k[5:]: v for k, v in w.items() if k.startswith("tail.")})
        self.dense.to(self.dev).to(memory_format=torch.channels_last)
        self.tail.to(self.dev)
        if precision == "fp16":
            self.dense.half()
        self.out_str = core.load_vocab(vocab_path, int(cfg["n_cls"]))

        big = torch.cuda.get_device_properties(self.dev).total_memory >= 4 << 30
        pick = lambda v, a, b: v if v is not None else (a if big else b)
        self.max_batch = pick(max_batch, 64, 8)
        self.tail_budget = pick(tail_budget, 1 << 18, 1 << 17)
        self.nms_budget = pick(nms_budget, 1 << 23, 1 << 21)
        self.graphs = pick(graphs, True, False)
        self.prep = GpuPreprocess(self.budget, self.dev)
        self._g = {}
        self._pool = torch.cuda.graph_pool_handle() if self.graphs else None

    def _run(self, key, fn, inputs):
        g = self._g.get(key)
        if g is None:
            st = [t.clone() for t in inputs]
            s = torch.cuda.Stream(self.dev)
            s.wait_stream(torch.cuda.current_stream(self.dev))
            with torch.cuda.stream(s):
                for _ in range(2):
                    fn(*st)
            torch.cuda.current_stream(self.dev).wait_stream(s)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._pool):
                so = fn(*st)
            g = self._g[key] = (graph, st, so)
        for d, t in zip(g[1], inputs):
            d.copy_(t)
        g[0].replay()
        return g[2]

    def _dense_fn(self, x, hw):
        return tuple(z.float() for z in self.dense(x.to(self.dt).contiguous(memory_format=torch.channels_last), hw))

    def _dense(self, x, hw):
        B, _, H, W = x.shape
        if not (self.graphs and B <= GRAPH_BATCHES[-1] and (H // core.CELL, W // core.CELL) in GRAPH_CANVASES):
            return self._dense_fn(x, hw)
        b = next(v for v in GRAPH_BATCHES if v >= B)
        if b > B:
            x = torch.cat((x, x.new_zeros(b - B, *x.shape[1:])))
            hw = torch.cat((hw, hw.new_full((b - B, 2), core.CELL)))
        return tuple(z[:B] for z in self._run(("dense", b, H, W), self._dense_fn, (x, hw)))

    def _tail_fn(self, e, geo, mask, n):
        ids, pair, st, en = self.tail(e, geo, mask)
        return ids, _chain_gpu(pair, st, en, n)

    def _tail(self, e, geo, mask, n):
        R, N = mask.shape
        if not (self.graphs and R <= GRAPH_BATCHES[-1] and N <= GRAPH_CHARS[-1]):
            return self._tail_fn(e, geo, mask, n)
        r = next(v for v in GRAPH_BATCHES if v >= R)
        c = next(v for v in GRAPH_CHARS if v >= N)
        e2 = e.new_zeros(r, c, e.shape[-1]); e2[:R, :N] = e
        g2 = geo.new_ones(r, c, 4); g2[:R, :N] = geo
        m2 = mask.new_zeros(r, c); m2[:R, :N] = mask
        n2 = n.new_zeros(r); n2[:R] = n
        ids, seq = self._run(("tail", r, c), self._tail_fn, (e2, g2, m2, n2))
        return ids[:R, :N], seq[:R, :N]

    @torch.inference_mode()
    def warmup(self):
        self.read_many([np.full((64, 32, 3), 255, np.uint8)])
        if self.graphs:
            for b in GRAPH_BATCHES:
                for h, w in GRAPH_CANVASES:
                    self._dense(torch.zeros(b, 3, h * core.CELL, w * core.CELL, dtype=torch.uint8, device=self.dev),
                                torch.full((b, 2), core.CELL, dtype=torch.long, device=self.dev))
                for c in GRAPH_CHARS:
                    self._tail(torch.zeros(b, c, self.emb_dim, device=self.dev), torch.ones(b, c, 4, device=self.dev),
                               torch.ones(b, c, dtype=torch.bool, device=self.dev), torch.full((b,), c, dtype=torch.long, device=self.dev))
        torch.cuda.synchronize(self.dev)

    def read_many(self, imgs: list) -> list[dict]:
        return self.infer([np.asarray(core.to_rgb(im), np.uint8) for im in imgs])

    def _batches(self, shapes: list):
        groups = defaultdict(list)
        for i, (h, w) in enumerate(shapes):
            groups[_canvas(h, w)].append(i)
        allowed = {(h * core.CELL, w * core.CELL) for h, w in GRAPH_CANVASES} if self.graphs else None
        cost = lambda hw, n: self.MERGE_OVERHEAD + n * hw[0] * hw[1] / core.CELL ** 2
        G = [[hw, idx] for hw, idx in groups.items()]
        while True:
            best = None
            for a in range(len(G)):
                for b in range(a + 1, len(G)):
                    (ha, ia), (hb, ib) = G[a], G[b]
                    m = (max(ha[0], hb[0]), max(ha[1], hb[1]))
                    if (allowed is not None and m not in allowed) or len(ia) + len(ib) > self.max_batch:
                        continue
                    gain = cost(ha, len(ia)) + cost(hb, len(ib)) - cost(m, len(ia) + len(ib))
                    if gain > 0 and (best is None or gain > best[0]):
                        best = (gain, a, b, m)
            if best is None:
                break
            _, a, b, m = best
            G[a] = [m, G[a][1] + G[b][1]]
            del G[b]
        return [(idx[k:k + self.max_batch], hw) for hw, idx in G for k in range(0, len(idx), self.max_batch)]

    @torch.inference_mode()
    def infer(self, arrs: list) -> list[dict]:
        out: list[dict] = [{"text": "", "chars": []} for _ in arrs]
        crops = [self.prep(a) for a in arrs]
        D, rows = [], []
        for idx, (H, W) in self._batches([x.shape[1:] for x, _ in crops]):
            d = self._decode([crops[i][0] for i in idx], H, W)
            D.append(d)
            rows += [(n, len(D) - 1, r, idx[r]) for r, n in enumerate(d["nk"]) if n > 0]
        host = [{k: d[k].cpu().numpy() for k in ("KB", "KS")} for d in D]
        rows.sort(key=lambda t: -t[0])
        k = 0
        while k < len(rows):
            nc = rows[k][0]
            j = k + 1
            while j < len(rows) and j - k < self.ROWS_PER_TAIL and (j - k + 1) * nc * nc <= self.tail_budget:
                j += 1
            part = rows[k:k + max(1, j - k)]
            k += len(part)
            R = len(part)
            e = torch.zeros(R, nc, self.emb_dim, device=self.dev)
            geo = torch.ones(R, nc, 4, device=self.dev)
            mask = torch.zeros(R, nc, dtype=torch.bool, device=self.dev)
            by_b = defaultdict(list)
            for p, (_, bi, r, _) in enumerate(part):
                by_b[bi].append((p, r))
            for bi, pr in by_b.items():
                P = torch.tensor([p for p, _ in pr], device=self.dev)
                Rr = torch.tensor([r for _, r in pr], device=self.dev)
                m = min(nc, D[bi]["E"].shape[1])
                e[P, :m] = D[bi]["E"][Rr, :m]
                geo[P, :m] = D[bi]["geo"][Rr, :m]
                mask[P, :m] = D[bi]["mask"][Rr, :m]
            nv = torch.tensor([n for n, _, _, _ in part], device=self.dev)
            ids, seq = self._tail(e, geo, mask, nv)
            ids, seq = ids.cpu().numpy(), seq.cpu().numpy()
            for p, (n, bi, r, i) in enumerate(part):
                out[i] = core.result(seq[p, :n].tolist(), ids[p, :n], host[bi]["KB"][r, :n], host[bi]["KS"][r, :n], crops[i][1], self.out_str)
        return out

    def _decode(self, xs, H, W):
        dev, B = self.dev, len(xs)
        x = torch.zeros(B, 3, H, W, dtype=torch.uint8, device=dev)
        hw = torch.empty(B, 2, dtype=torch.long)
        for r, a in enumerate(xs):
            x[r, :, :a.shape[1], :a.shape[2]] = a
            hw[r, 0], hw[r, 1] = a.shape[1], a.shape[2]
        hw_c = hw
        hw = hw.to(dev)
        heat, box, ruby, emb = self._dense(x, hw)
        if B <= self.CPU_DECODE_MAX:
            return self._decode_cpu(heat, box, ruby, emb, hw_c)
        h8, w8 = heat.shape[-2:]
        inside = (torch.arange(h8, device=dev)[None, :, None] < (hw[:, 0] // self.stride)[:, None, None]) & \
                 (torch.arange(w8, device=dev)[None, None, :] < (hw[:, 1] // self.stride)[:, None, None])
        cand = ((heat[:, 0] > self.heat_thr) & inside).nonzero()
        bi, ci, cj = cand[:, 0], cand[:, 1], cand[:, 2]
        bx = box[bi, :, ci, cj]
        sc = heat[bi, 0, ci, cj]
        rv = ruby[bi, 0, ci, cj]
        cx, cy = (cj.double() + bx[:, 0].double()) * self.stride, (ci.double() + bx[:, 1].double()) * self.stride
        w2, h2 = (torch.exp(bx[:, 2]) * self.stride / 2).double(), (torch.exp(bx[:, 3]) * self.stride / 2).double()
        bb = torch.stack((cx - w2, cy - h2, cx + w2, cy + h2), 1).float()
        o1 = torch.sort(-sc, stable=True).indices
        order = o1[torch.sort(bi[o1], stable=True).indices]
        bi_s = bi[order]
        cnt = torch.bincount(bi_s, minlength=B)
        pos = torch.arange(len(bi_s), device=dev) - (torch.cumsum(cnt, 0) - cnt)[bi_s]
        cnt_c = cnt.cpu()
        K = max(1, int(cnt_c.max()) if B else 1)
        BB = torch.zeros(B, K, 4, device=dev); BB[bi_s, pos] = bb[order]
        SC = torch.zeros(B, K, device=dev); SC[bi_s, pos] = sc[order]
        RV = torch.ones(B, K, device=dev); RV[bi_s, pos] = rv[order]
        keep = torch.zeros(B, K, dtype=torch.bool, device=dev)
        nz = torch.nonzero(cnt_c > 0, as_tuple=False).flatten().tolist()
        nz.sort(key=lambda r: -int(cnt_c[r]))
        k = 0
        while k < len(nz):
            kc = int(cnt_c[nz[k]])
            j = k + 1
            while j < len(nz) and (j - k + 1) * kc * kc <= self.nms_budget:
                j += 1
            idx = torch.tensor(nz[k:j], device=dev)
            k = j
            keep[idx, :kc] = _nms_keep(BB[idx, :kc], cnt[idx])
        keep &= RV < self.ruby_thr
        nk = keep.sum(1)
        M = max(1, int(nk.max()))
        KB = torch.zeros(B, M, 4, device=dev)
        KS = torch.zeros(B, M, device=dev)
        geo = torch.ones(B, M, 4, device=dev)
        mask = torch.arange(M, device=dev)[None] < nk[:, None]
        if keep.any():
            r_idx, c_idx = keep.nonzero(as_tuple=True)
            kpos = torch.arange(len(r_idx), device=dev) - (torch.cumsum(nk, 0) - nk)[r_idx]
            KB[r_idx, kpos] = BB[r_idx, c_idx]
            KS[r_idx, kpos] = SC[r_idx, c_idx]
            sz = torch.maximum(KB[..., 2] - KB[..., 0], KB[..., 3] - KB[..., 1])
            sz_s = torch.where(mask, sz, float("inf")).sort(1).values
            u = sz_s[torch.arange(B, device=dev), ((nk - 1) // 2).clamp(min=0)].clamp(min=1e-6)
            geo = torch.stack((
                (KB[..., 0] + KB[..., 2]) / 2 / u[:, None],
                (KB[..., 1] + KB[..., 3]) / 2 / u[:, None],
                (KB[..., 2] - KB[..., 0]).clamp(min=1) / u[:, None],
                (KB[..., 3] - KB[..., 1]).clamp(min=1) / u[:, None],
            ), -1)
        return {"KB": KB, "KS": KS, "E": self.tail.pooled(emb, KB), "geo": geo, "mask": mask, "nk": nk.cpu().tolist()}

    def _decode_cpu(self, heat, box, ruby, emb, hw_c):
        dev, B = self.dev, heat.shape[0]
        hn, bn, rn = heat.cpu().numpy(), box.cpu().numpy(), ruby.cpu().numpy()
        dets = []
        for r in range(B):
            h8, w8 = int(hw_c[r, 0]) // self.stride, int(hw_c[r, 1]) // self.stride
            dets.append(core.detect(hn[r, :, :h8, :w8], bn[r, :, :h8, :w8], rn[r, :, :h8, :w8],
                                    heat_thr=self.heat_thr, stride=self.stride, ruby_thr=self.ruby_thr))
        nk = [0 if d is None else len(d[0]) for d in dets]
        M = max(1, max(nk))
        KB = np.zeros((B, M, 4), np.float32)
        KS = np.zeros((B, M), np.float32)
        geo = np.ones((B, M, 4), np.float32)
        for r, d in enumerate(dets):
            if d is not None:
                n = len(d[0])
                KB[r, :n], KS[r, :n], geo[r, :n] = d
        KB_t = torch.from_numpy(KB).to(dev)
        geo_t = torch.from_numpy(geo).to(dev)
        mask = torch.arange(M, device=dev)[None] < torch.tensor(nk, device=dev)[:, None]
        return {"KB": KB_t, "KS": torch.from_numpy(KS).to(dev), "E": self.tail.pooled(emb, KB_t), "geo": geo_t, "mask": mask, "nk": nk}
