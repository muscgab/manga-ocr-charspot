"""Network definition of the charspot v2 models (v2-base / v2-small / v2-tiny / v2-nano), inference only.

Naming note: `models/v2.py` is the architecture of the first charspot-base ("S2"). The v2 model series extends it with

  - look-back cross-attention: tail layers attend to the features around each character and to the whole image again;
  - a mark head that adds a separate ゛ / ゜ to kana without a standard voiced form (あ゛, ん゛);
  - BatchNorm instead of channel RMSNorm in v2-small / v2-tiny / v2-nano, and a low-rank classifier in v2-nano.

Training-only heads (auxiliary heat maps, autoregressive head, re-check head) and re-parameterisation branches are not part
of the released weights.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .v2 import ChanRMSNorm, DenseV2, OrderBlockV2, RMSNorm, TailV2


class Dense(DenseV2):
    """Same layers as DenseV2; additionally returns the stride-16 features used by the look-back attention."""

    def forward(self, img: torch.Tensor):
        x = (img.float() - self.mean) / self.std
        f4, f8, f16 = self.bb(x)
        f16a = self.s16(f16)
        p8 = self.ref8(self.lat8(f8) + F.interpolate(self.lat16(f16a), size=f8.shape[-2:], mode="nearest"))
        p4 = self.ref4(self.lat4(f4) + F.interpolate(p8, size=f4.shape[-2:], mode="nearest"))
        d4 = p4 + F.silu(self.det_pw(self.det_n(self.det_dw(p4))))
        return self.heat(d4).float(), self.box(d4).float(), self.ruby(d4).float(), self.emb4(p4), self.emb8(p8), f16a


class LookbackContext(nn.Module):
    """Per-character tokens (6x6 at stride 4, 3x3 at stride 8, from a box enlarged by `scale`) and whole-image tokens."""

    def __init__(self, p4_c: int, p8_c: int, d_att: int, d_ctx: int, scale: float):
        super().__init__()
        self.proj4 = nn.Linear(p4_c, d_ctx, bias=False)
        self.proj8 = nn.Linear(p8_c, d_ctx, bias=False)
        self.proj16 = nn.Linear(d_att, d_ctx, bias=False)
        self.pos4 = nn.Parameter(torch.zeros(1, 1, 36, d_ctx))
        self.pos8 = nn.Parameter(torch.zeros(1, 1, 9, d_ctx))
        self.glb_type = nn.Parameter(torch.zeros(1, 1, d_ctx))
        self.loc_n = RMSNorm(d_ctx)
        self.glb_n = RMSNorm(d_ctx)
        for k in (6, 3):
            g = 0.5 + scale * (torch.linspace(1 / (2 * k), 1 - 1 / (2 * k), k) - 0.5)
            fy, fx = torch.meshgrid(g, g, indexing="ij")
            self.register_buffer(f"fx{k}", fx.reshape(1, 1, k * k), persistent=False)
            self.register_buffer(f"fy{k}", fy.reshape(1, 1, k * k), persistent=False)

    @staticmethod
    def _sample(feat: torch.Tensor, boxes: torch.Tensor, fx: torch.Tensor, fy: torch.Tensor, stride: int) -> torch.Tensor:
        H, W = feat.shape[-2:]
        b = boxes.float()
        px = b[..., 0:1] + fx * (b[..., 2:3] - b[..., 0:1])
        py = b[..., 1:2] + fy * (b[..., 3:4] - b[..., 1:2])
        grid = torch.stack((px / (W * stride) * 2 - 1, py / (H * stride) * 2 - 1), -1)
        s = F.grid_sample(feat.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        return s.permute(0, 2, 3, 1).to(feat.dtype)

    def forward(self, emb4, emb8, f16a, boxes):
        t4 = self.proj4(self._sample(emb4, boxes, self.fx6, self.fy6, 4))
        t8 = self.proj8(self._sample(emb8, boxes, self.fx3, self.fy3, 8))
        local = self.loc_n(torch.cat((t4 + self.pos4.to(t4.dtype), t8 + self.pos8.to(t8.dtype)), 2))
        g = self.proj16(f16a.flatten(2).transpose(1, 2))
        return local, self.glb_n(g + self.glb_type.to(g.dtype))


class LookbackAttention(nn.Module):
    """Gated cross-attention with one softmax over a character's 45 local tokens and the shared whole-image tokens."""

    def __init__(self, d: int, d_ctx: int, heads: int):
        super().__init__()
        self.h, self.hd = heads, d_ctx // heads
        self.n_q = RMSNorm(d)
        self.q_proj = nn.Linear(d, d_ctx, bias=False)
        self.kv_proj = nn.Linear(d_ctx, 2 * d_ctx, bias=False)
        self.qn = RMSNorm(self.hd)
        self.kn = RMSNorm(self.hd)
        self.out_proj = nn.Linear(d_ctx, d, bias=False)
        self.gate = nn.Parameter(torch.zeros(d))

    def forward(self, h: torch.Tensor, local: torch.Tensor, glob: torch.Tensor) -> torch.Tensor:
        B, N, _ = h.shape
        K, M, H, hd = local.shape[2], glob.shape[1], self.h, self.hd
        q = self.qn(self.q_proj(self.n_q(h)).view(B, N, H, hd))
        kl, vl = self.kv_proj(local).view(B, N, K, 2, H, hd).unbind(3)                       # [B, N, K, H, hd]
        kg, vg = self.kv_proj(glob).view(B, M, 2, H, hd).unbind(2)                           # [B, M, H, hd]
        kl, vl = self.kn(kl).permute(0, 1, 3, 2, 4), vl.permute(0, 1, 3, 2, 4)               # [B, N, H, K, hd]
        kg, vg = self.kn(kg).transpose(1, 2), vg.transpose(1, 2)                             # [B, H, M, hd]
        s_local = torch.matmul(kl, q[..., None])[..., 0]                                     # [B, N, H, K]
        s_glob = torch.matmul(q.transpose(1, 2), kg.transpose(-2, -1)).transpose(1, 2)       # [B, N, H, M]
        p = F.softmax(torch.cat((s_local.float(), s_glob.float()), -1) * hd ** -0.5, -1).to(vl.dtype)
        p_local, p_glob = p.split((K, M), -1)
        o_local = torch.matmul(p_local[..., None, :], vl)[..., 0, :]                         # [B, N, H, hd]
        o_glob = torch.matmul(p_glob.transpose(1, 2), vg).transpose(1, 2)
        return h + self.gate.to(h.dtype) * self.out_proj((o_local + o_glob).reshape(B, N, H * hd))


class OrderBlock(OrderBlockV2):
    def __init__(self, d: int, heads: int, ffn_h: int, lookback: tuple[int, int] | None):
        super().__init__(d, heads, ffn_h)
        self.lb = LookbackAttention(d, *lookback) if lookback else None

    def forward(self, h: torch.Tensor, attn_bias: torch.Tensor, ctx=None) -> torch.Tensor:
        B, N, D = h.shape
        q, k, v = self.qkv(self.n1(h)).view(B, N, 3, self.h, self.hd).permute(2, 0, 3, 1, 4).unbind(0)
        sc = torch.matmul(self.qn(q).float(), self.kn(k).float().transpose(-2, -1)) * self.hd ** -0.5 + attn_bias.float()
        a = torch.matmul(F.softmax(sc, -1).to(v.dtype), v).transpose(1, 2).reshape(B, N, D)
        h = h + self.ls1.to(h.dtype) * self.proj(a)
        if self.lb is not None:
            h = self.lb(h, *ctx)
        return h + self.ls2.to(h.dtype) * self.ffn(self.n2(h))


class LowRankLinear(nn.Module):
    def __init__(self, d_in: int, rank: int, d_out: int):
        super().__init__()
        self.down = nn.Linear(d_in, rank, bias=False)
        self.up = nn.Linear(rank, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


class MarkHead(nn.Module):
    """Three classes per character: no mark, ゛, ゜."""

    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Linear(d, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Tail(TailV2):
    def __init__(self, cfg: dict):
        E, d, n_look = cfg["emb_dim"], cfg["d"], int(cfg["lookback_layers"])
        super().__init__(p4_c=cfg["p4_emb"], p8_c=cfg["p8_emb"], emb_dim=E, d=d, layers=0, heads=cfg["theads"],
                         ffn_h=cfg["tffn"], n_out=cfg["n_out"])
        look = (cfg["lookback_d"], cfg["lookback_heads"]) if n_look else None
        self.blocks = nn.ModuleList(OrderBlock(d, cfg["theads"], cfg["tffn"], look if i < n_look else None)
                                    for i in range(cfg["layers"]))
        self.lb_ctx = LookbackContext(cfg["p4_emb"], cfg["p8_emb"], cfg["d_att"], cfg["lookback_d"],
                                      cfg["lookback_scale"]) if n_look else None
        if cfg.get("cls_rank"):
            self.cls = LowRankLinear(E + d, cfg["cls_rank"], cfg["n_out"])
        self.mark = MarkHead(E + d)

    def forward(self, emb4, emb8, f16a, boxes, geo):
        """One image with N boxes -> class logits [N, n_out], mark logits [N, 3], pair [N, N], start [N], end [N]."""
        e = self.pooled_b(emb4, emb8, boxes[None], geo[None])
        ctx = self.lb_ctx(emb4, emb8, f16a, boxes[None]) if self.lb_ctx is not None else None
        g = geo.float()[None]
        rel = torch.cat((g[:, None, :, :2] - g[:, :, None, :2],
                         torch.log(g[:, None, :, 2:].clamp(min=1e-3) / g[:, :, None, 2:].clamp(min=1e-3))), -1).to(e.dtype)
        h = self.inp(torch.cat((e, g.to(e.dtype)), -1))
        bias = self.rel_bias(rel).permute(0, 3, 1, 2)
        for blk in self.blocks:
            h = blk(h, bias, ctx)
        h = self.out_n(h)
        feat = torch.cat((e, h), -1)[0]
        pair = self.pout(F.silu(self.pa(h)[:, :, None] + self.pb(h)[:, None] + self.pc(rel)))[0, ..., 0]
        return self.cls(feat), self.mark(feat), pair, self.start(h)[0, :, 0], self.end(h)[0, :, 0]


def build(arch: dict) -> tuple[Dense, Tail]:
    dense = Dense(c=tuple(arch["c"]), n=tuple(arch["n"]), glus=tuple(arch["glus"]), d_att=arch["d_att"],
                  att_layers=arch["att_layers"], att_heads=arch["att_heads"], att_ffn=arch["att_ffn"], neck_c=arch["neck_c"],
                  p4_emb=arch["p4_emb"], p8_emb=arch["p8_emb"], reparam=False, use_bn=arch["use_bn"], use_sdpa=True)
    return dense, Tail(arch)


def load_weights(dense: Dense, tail: Tail, tensors: dict) -> None:
    """Strict load of `dense.*` / `tail.*` tensors; only BatchNorm step counters, unused at inference, may be absent."""
    for prefix, module in (("dense.", dense), ("tail.", tail)):
        r = module.load_state_dict({k[len(prefix):]: v for k, v in tensors.items() if k.startswith(prefix)}, strict=False)
        missing = [k for k in r.missing_keys if not k.endswith("num_batches_tracked")]
        if missing or r.unexpected_keys:
            raise RuntimeError(f"weights do not match the architecture: missing {missing[:5]}, unexpected {r.unexpected_keys[:5]}")


__all__ = ["build", "load_weights", "ChanRMSNorm"]
