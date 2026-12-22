"""charspot-base S2 (2026-12-21): standalone strong NAR manga OCR architecture (~44M params, ~10.8 GMACs @ 256^2, N=32).

Design highlights:
  1. BackboneV2 (PP-OCRv6 PPLCNetV4-inspired, 3 stages stride 4/8/16 = 160/320/640, blocks [2, 3, 7]):
     - Branch Stem preserving thin strokes
     - RepDWConv 3x3 (train: 3x3 + 1x1 parallel; infer: fused single DW 3x3) WITH Token Mixer residual + LayerScale
     - ChanRMSNorm (fp32 variance, no BN -> Ascend 910B3 bf16 safe & EMA-buffer-drift free)
     - s1/s2 regular 2x SiLU MLP (keep shallow MACs low); s3 ConvSwiGLU 2x (concentrate capacity at char-scale stride-16)
  2. S16Encoder (2D LightSVTR-inspired global visual Transformer, d=512, 3 layers, 8 heads hd=64):
     - 1x1 bottleneck projection (640 -> 512) + additive 1x1 CNN skip (preserves raw local stroke path)
     - 2D cross local conv (1x7 + 7x1) at entry and per-layer CPE for both vertical & horizontal manga lines
     - 2D RoPE + QK-RMSNorm + SwiGLU(1280) + LayerScale
  3. NeckDualHeads (PP-OCRv6 RepLKPAN-inspired, neck_c=192):
     - Top-down P16 -> P8 -> P4 with DilatedReparamDW7 (train: 7x7 + 5x5 + 3x3 d=2 + 3x3 d=3; infer: fused single DW 7x7)
     - P4 lightweight DW5x5 detection tower -> heat / box / ruby (stride 4)
     - Dual-scale recognition feature maps: emb4 (P4, 128 ch) + emb8 (P8, 64 ch)
  4. TailV2 (Strong sequence & reading-order head, E=320, d=384, 6 layers, 6 heads hd=64):
     - Dual-scale RoI stroke summarizer (P4 4x4 conv tower + P8 2x2 anti-aliasing) + explicit size/aspect injection
     - 6-layer OrderBlockV2 (RMSNorm, QK-RMSNorm, SwiGLU 1024, LayerScale) with 2D relative geometric attention bias
     - Full-capacity FC class head ([e; h] 704 -> 6830) with zero-extra-param visual aux slice W_vis @ e + b for training
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torch_npu
    _HAS_NPU_FUSED = all(hasattr(torch_npu, fn) for fn in ("npu_rms_norm", "npu_swiglu", "npu_rotary_mul"))
except Exception:
    torch_npu = None
    _HAS_NPU_FUSED = False

USE_NPU_FUSED = True

MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
N_CLS = 6818
N_OUT_DEFAULT = 6830  # 6818 + 12 "!?" combos


def pad_grid(height: int, width: int, budget: int = 256, snap: int = 1):
    """Same aspect-preserving grid policy as arch.pad_grid (16-px cells), with optional snap multiple."""
    lo, hi = 1e-4, 1000.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if math.ceil(height * mid / 14) * math.ceil(width * mid / 14) <= budget:
            lo = mid
        else:
            hi = mid
    gh, gw = math.ceil(height * lo / 14), math.ceil(width * lo / 14)
    if snap > 1:
        gh2 = -(-gh // snap) * snap
        gw2 = -(-gw // snap) * snap
        if gh2 * gw2 <= int(budget * 1.25):
            gh, gw = gh2, gw2
    return lo * 16.0 / 14.0, gh, gw


# ---------------------------------------------------------------------------- Norms (fp32 stats for bf16 safety)
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if USE_NPU_FUSED and _HAS_NPU_FUSED and x.device.type == "npu" and x.dtype == torch.bfloat16:
            return torch_npu.npu_rms_norm(x, self.w.to(x.dtype), self.eps)[0]
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.w.float()).to(x.dtype)


class ChanRMSNorm(nn.Module):
    def __init__(self, c: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(1, c, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if USE_NPU_FUSED and _HAS_NPU_FUSED and x.device.type == "npu" and x.dtype == torch.bfloat16:
            y = torch_npu.npu_rms_norm(x.permute(0, 2, 3, 1).contiguous(), self.w.view(-1).to(x.dtype), self.eps)[0]
            return y.permute(0, 3, 1, 2).contiguous()
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(1, keepdim=True) + self.eps)
        return (y * self.w.float()).to(x.dtype)


def make_norm2d(c: int, use_bn: bool = False) -> nn.Module:
    return nn.BatchNorm2d(c) if use_bn else ChanRMSNorm(c)


# ---------------------------------------------------------------------------- Reparameterizable Depthwise Convs
class RepDWConv3(nn.Module):
    """Train: DW3x3 + DW1x1 (linear sum before norm); infer (after fuse()): single DW3x3 with exact equivalence."""

    def __init__(self, c: int, reparam: bool = True):
        super().__init__()
        self.dw3 = nn.Conv2d(c, c, 3, 1, 1, groups=c, bias=False)
        self.dw1 = nn.Conv2d(c, c, 1, 1, 0, groups=c, bias=False) if reparam else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.dw3(x)
        if self.dw1 is not None:
            y = y + self.dw1(x)
        return y

    @torch.no_grad()
    def fuse(self):
        if self.dw1 is not None:
            self.dw3.weight[:, :, 1:2, 1:2].add_(self.dw1.weight)
            self.dw1 = None


class DilatedReparamDW7(nn.Module):
    """PP-OCRv6 RepLKPAN / UniRepLKNet style multi-branch dilated DW conv; exact linear fuse to single DW7x7."""

    def __init__(self, c: int, reparam: bool = True):
        super().__init__()
        self.dw7 = nn.Conv2d(c, c, 7, 1, 3, groups=c, bias=False)
        if reparam:
            self.dw5 = nn.Conv2d(c, c, 5, 1, 2, groups=c, bias=False)
            self.dw3d2 = nn.Conv2d(c, c, 3, 1, 2, dilation=2, groups=c, bias=False)
            self.dw3d3 = nn.Conv2d(c, c, 3, 1, 3, dilation=3, groups=c, bias=False)
        else:
            self.dw5 = self.dw3d2 = self.dw3d3 = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.dw7(x)
        if self.dw5 is not None:
            y = y + self.dw5(x) + self.dw3d2(x) + self.dw3d3(x)
        return y

    @torch.no_grad()
    def fuse(self):
        if self.dw5 is not None:
            w = self.dw7.weight
            w[:, :, 1:6, 1:6].add_(self.dw5.weight)
            w[:, :, 1:6:2, 1:6:2].add_(self.dw3d2.weight)
            w[:, :, 0:7:3, 0:7:3].add_(self.dw3d3.weight)
            self.dw5 = self.dw3d2 = self.dw3d3 = None


# ---------------------------------------------------------------------------- CNN Backbone (PP-OCRv6 PPLCNetV4 style)
class SE(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        mid = max(16, c // 4)
        self.a = nn.Conv2d(c, mid, 1)
        self.b = nn.Conv2d(mid, c, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.float().mean((2, 3), keepdim=True).to(x.dtype)
        return x * torch.sigmoid(self.b(F.silu(self.a(s))))


class StemV2(nn.Module):
    """PPLCNetV4 branch stem (stride 4): 3x3 s2 -> parallel (2x2->2x2, MaxPool2x2) -> concat -> 3x3 s2 -> 1x1."""

    def __init__(self, c: int, use_bn: bool = False):
        super().__init__()
        self.c1 = nn.Conv2d(3, c // 2, 3, 2, 1, bias=False)
        self.n1 = make_norm2d(c // 2, use_bn)
        self.b1 = nn.Conv2d(c // 2, c // 4, 2, bias=False)
        self.nb1 = make_norm2d(c // 4, use_bn)
        self.b2 = nn.Conv2d(c // 4, c // 2, 2, bias=False)
        self.nb2 = make_norm2d(c // 2, use_bn)
        self.c2 = nn.Conv2d(c, c // 2, 3, 2, 1, bias=False)
        self.n2 = make_norm2d(c // 2, use_bn)
        self.c3 = nn.Conv2d(c // 2, c, 1, bias=False)
        self.n3 = make_norm2d(c, use_bn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.n1(self.c1(x)))
        xp = F.pad(x, (0, 1, 0, 1))
        b = F.silu(self.nb1(self.b1(xp)))
        b = F.silu(self.nb2(self.b2(F.pad(b, (0, 1, 0, 1)))))
        m = F.max_pool2d(xp, 2, 1)
        y = F.silu(self.n2(self.c2(torch.cat((m, b), 1))))
        return F.silu(self.n3(self.c3(y)))


class V2Block(nn.Module):
    """LCNetV4 block with restored Token Mixer residual + LayerScale + optional ConvSwiGLU channel mixer."""

    def __init__(self, c: int, se: bool = False, glu: bool = False, mlp_ratio: float = 2.0,
                 reparam: bool = True, use_bn: bool = False, ls_init: float = 0.2):
        super().__init__()
        self.dw = RepDWConv3(c, reparam=reparam)
        self.n1 = make_norm2d(c, use_bn)
        self.se = SE(c) if se else None
        self.ls1 = nn.Parameter(torch.ones(1, c, 1, 1) * ls_init)
        self.n2 = make_norm2d(c, use_bn)
        self.glu = glu
        hid = int(round(c * mlp_ratio / 32) * 32)
        self.pw1 = nn.Conv2d(c, (2 if glu else 1) * hid, 1, bias=False)
        self.pw2 = nn.Conv2d(hid, c, 1, bias=False)
        self.ls2 = nn.Parameter(torch.ones(1, c, 1, 1) * ls_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (USE_NPU_FUSED and _HAS_NPU_FUSED and x.device.type == "npu"
                and x.dtype == torch.bfloat16 and isinstance(self.n1, ChanRMSNorm)):
            y = self.dw(x)
            yh = y.permute(0, 2, 3, 1).contiguous()
            yh = torch_npu.npu_rms_norm(yh, self.n1.w.view(-1).to(yh.dtype), self.n1.eps)[0]
            if self.se is not None:
                s = yh.float().mean((1, 2), keepdim=True).to(yh.dtype)
                s = F.linear(s, self.se.a.weight.squeeze(-1).squeeze(-1).to(s.dtype), self.se.a.bias.to(s.dtype))
                s = F.linear(F.silu(s), self.se.b.weight.squeeze(-1).squeeze(-1).to(s.dtype), self.se.b.bias.to(s.dtype))
                yh = yh * torch.sigmoid(s)
            xh = x.permute(0, 2, 3, 1).contiguous() + self.ls1.view(1, 1, 1, -1).to(yh.dtype) * yh
            zn = torch_npu.npu_rms_norm(xh, self.n2.w.view(-1).to(xh.dtype), self.n2.eps)[0]
            z = F.linear(zn, self.pw1.weight.squeeze(-1).squeeze(-1).to(zn.dtype))
            z = torch_npu.npu_swiglu(z, dim=-1) if self.glu else F.silu(z)
            z = F.linear(z, self.pw2.weight.squeeze(-1).squeeze(-1).to(z.dtype))
            xh = xh + self.ls2.view(1, 1, 1, -1).to(z.dtype) * z
            return xh.permute(0, 3, 1, 2).contiguous()
        y = self.n1(self.dw(x))
        if self.se is not None:
            y = self.se(y)
        x = x + self.ls1 * y
        z = self.pw1(self.n2(x))
        if self.glu:
            g, u = z.chunk(2, 1)
            z = F.silu(g) * u
        else:
            z = F.silu(z)
        return x + self.ls2 * self.pw2(z)


class V2Down(nn.Module):
    """Stride-2 transition block with AvgPool+1x1 shortcut for stable gradient flow without BN."""

    def __init__(self, ci: int, co: int, use_bn: bool = False):
        super().__init__()
        self.dw = nn.Conv2d(ci, ci, 3, 2, 1, groups=ci, bias=False)
        self.n1 = make_norm2d(ci, use_bn)
        self.pw1 = nn.Conv2d(ci, co, 1, bias=False)
        self.n2 = make_norm2d(co, use_bn)
        self.pw2 = nn.Conv2d(co, co, 1, bias=False)
        self.n3 = make_norm2d(co, use_bn)
        self.skip = nn.Conv2d(ci, co, 1, bias=False)
        self.ns = make_norm2d(co, use_bn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        main = self.n3(self.pw2(F.silu(self.n2(self.pw1(self.n1(self.dw(x)))))))
        sc = self.ns(self.skip(F.avg_pool2d(x, 2, 2, ceil_mode=True)))
        return main + sc


def make_stage(ci: int, co: int, n: int, down: bool, se_first: bool, glu: bool,
               reparam: bool = True, use_bn: bool = False) -> nn.Sequential:
    mods = [V2Down(ci, co, use_bn=use_bn)] if down else []
    for k in range(n - len(mods)):
        mods.append(V2Block(co, se=(k % 2 == 0) and se_first, glu=glu, reparam=reparam, use_bn=use_bn))
    return nn.Sequential(*mods)


class BackboneV2(nn.Module):
    def __init__(self, c=(160, 320, 640), n=(2, 3, 7), glus=(False, False, True),
                 reparam: bool = True, use_bn: bool = False):
        super().__init__()
        self.stem = StemV2(c[0], use_bn=use_bn)
        self.s1 = make_stage(c[0], c[0], n[0], False, True, glus[0], reparam=reparam, use_bn=use_bn)
        self.s2 = make_stage(c[0], c[1], n[1], True, False, glus[1], reparam=reparam, use_bn=use_bn)
        self.s3 = make_stage(c[1], c[2], n[2], True, True, glus[2], reparam=reparam, use_bn=use_bn)

    def forward(self, x: torch.Tensor):
        f4 = self.s1(self.stem(x))
        f8 = self.s2(f4)
        f16 = self.s3(f8)
        return f4, f8, f16


# ---------------------------------------------------------------------------- 2D RoPE + SwiGLU + S16 Visual Transformer
def rope_2d(h: int, w: int, hd: int, device: torch.device):
    """2D RoPE (half head dim for rows, half for cols), computed in fp32."""
    assert hd % 4 == 0, f"head dim {hd} must be divisible by 4 for 2D RoPE"
    q = hd // 4
    inv = 1.0 / (10000.0 ** (torch.arange(q, device=device, dtype=torch.float32) / q))
    r = torch.arange(h, device=device, dtype=torch.float32)[:, None].expand(h, w).reshape(-1)
    c = torch.arange(w, device=device, dtype=torch.float32)[None, :].expand(h, w).reshape(-1)
    emb = torch.cat((r[:, None] * inv, c[:, None] * inv), -1)  # [N, hd/2]
    emb = torch.cat((emb, emb), -1)                            # [N, hd]
    return emb.cos()[None, None], emb.sin()[None, None]        # [1, 1, N, hd]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    if USE_NPU_FUSED and _HAS_NPU_FUSED and x.device.type == "npu" and x.dtype == torch.bfloat16:
        return torch_npu.npu_rotary_mul(x, cos.to(x.dtype), sin.to(x.dtype))
    a, b = x.chunk(2, -1)
    cos = cos.to(x.dtype)
    sin = sin.to(x.dtype)
    return x * cos + torch.cat((-b, a), -1) * sin


class SwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.w12 = nn.Linear(d, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if USE_NPU_FUSED and _HAS_NPU_FUSED and x.device.type == "npu" and x.dtype == torch.bfloat16:
            return self.w3(torch_npu.npu_swiglu(self.w12(x), dim=-1))
        g, u = self.w12(x).chunk(2, -1)
        return self.w3(F.silu(g) * u)


class VisualTFBlock(nn.Module):
    def __init__(self, d: int, heads: int, ffn_h: int, ls_init: float = 0.1, use_sdpa: bool = True):
        super().__init__()
        assert d % heads == 0
        self.h = heads
        self.hd = d // heads
        self.use_sdpa = use_sdpa
        self.cpe_h = nn.Conv2d(d, d, (1, 7), 1, (0, 3), groups=d, bias=False)
        self.cpe_v = nn.Conv2d(d, d, (7, 1), 1, (3, 0), groups=d, bias=False)
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.qn = RMSNorm(self.hd)
        self.kn = RMSNorm(self.hd)
        self.proj = nn.Linear(d, d, bias=False)
        self.ls1 = nn.Parameter(torch.ones(d) * ls_init)
        self.n2 = RMSNorm(d)
        self.ffn = SwiGLU(d, ffn_h)
        self.ls2 = nn.Parameter(torch.ones(d) * ls_init)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, D, H, W = x.shape
        x = x + self.cpe_h(x) + self.cpe_v(x)
        t = x.flatten(2).transpose(1, 2)  # [B, N, D]
        N = H * W
        q, k, v = self.qkv(self.n1(t)).view(B, N, 3, self.h, self.hd).permute(2, 0, 3, 1, 4).unbind(0)
        q = apply_rope(self.qn(q), cos, sin)
        k = apply_rope(self.kn(k), cos, sin)
        if self.use_sdpa:
            a = F.scaled_dot_product_attention(q, k, v)
        else:
            sc = torch.matmul(q, k.transpose(-2, -1)) * (self.hd ** -0.5)
            a = torch.matmul(F.softmax(sc.float(), dim=-1).to(v.dtype), v)
        t = t + self.ls1.to(t.dtype) * self.proj(a.transpose(1, 2).reshape(B, N, D))
        t = t + self.ls2.to(t.dtype) * self.ffn(self.n2(t))
        return t.transpose(1, 2).reshape(B, D, H, W)


class S16Encoder(nn.Module):
    """2D LightSVTR-style bottleneck visual Transformer with additive CNN skip."""

    def __init__(self, c_in: int, d_att: int, layers: int, heads: int, ffn_h: int,
                 use_bn: bool = False, use_sdpa: bool = True):
        super().__init__()
        self.hd = d_att // heads
        self.down = nn.Conv2d(c_in, d_att, 1, bias=False)
        self.local_h = nn.Conv2d(d_att, d_att, (1, 7), 1, (0, 3), groups=d_att, bias=False)
        self.local_v = nn.Conv2d(d_att, d_att, (7, 1), 1, (3, 0), groups=d_att, bias=False)
        self.local_n = make_norm2d(d_att, use_bn)
        self.blocks = nn.ModuleList(VisualTFBlock(d_att, heads, ffn_h, use_sdpa=use_sdpa) for _ in range(layers))
        self.skip = nn.Conv2d(c_in, d_att, 1, bias=False)

    def forward(self, f16: torch.Tensor) -> torch.Tensor:
        H, W = f16.shape[-2:]
        cos, sin = rope_2d(H, W, self.hd, f16.device)
        z = self.down(f16)
        z = z + F.silu(self.local_n(self.local_h(z) + self.local_v(z)))
        for blk in self.blocks:
            z = blk(z, cos, sin)
        return z + self.skip(f16)


# ---------------------------------------------------------------------------- RepLK Neck + Detection & Dual-Scale Emb Heads
class RepLKRefine(nn.Module):
    def __init__(self, c: int, reparam: bool = True, use_bn: bool = False):
        super().__init__()
        self.dw = DilatedReparamDW7(c, reparam=reparam)
        self.n = make_norm2d(c, use_bn)
        self.pw = nn.Conv2d(c, c, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + F.silu(self.pw(self.n(self.dw(x))))


class DenseV2(nn.Module):
    def __init__(self, c=(160, 320, 640), n=(2, 3, 7), glus=(False, False, True),
                 d_att: int = 512, att_layers: int = 3, att_heads: int = 8, att_ffn: int = 1280,
                 neck_c: int = 192, p4_emb: int = 128, p8_emb: int = 64,
                 reparam: bool = True, use_bn: bool = False, use_sdpa: bool = True):
        super().__init__()
        c1, c2, c3 = c
        self.bb = BackboneV2(c, n, glus, reparam=reparam, use_bn=use_bn)
        self.s16 = S16Encoder(c3, d_att, att_layers, att_heads, att_ffn, use_bn=use_bn, use_sdpa=use_sdpa)
        self.lat16 = nn.Conv2d(d_att, neck_c, 1, bias=False)
        self.lat8 = nn.Conv2d(c2, neck_c, 1, bias=False)
        self.lat4 = nn.Conv2d(c1, neck_c, 1, bias=False) if c1 != neck_c else nn.Identity()
        self.ref8 = RepLKRefine(neck_c, reparam=reparam, use_bn=use_bn)
        self.ref4 = RepLKRefine(neck_c, reparam=reparam, use_bn=use_bn)
        # Detection tower at P4 (stride 4)
        self.det_dw = nn.Conv2d(neck_c, neck_c, 5, 1, 2, groups=neck_c, bias=False)
        self.det_n = make_norm2d(neck_c, use_bn)
        self.det_pw = nn.Conv2d(neck_c, neck_c, 1, bias=False)
        self.heat = nn.Conv2d(neck_c, 1, 1)
        self.box = nn.Conv2d(neck_c, 4, 1)
        self.ruby = nn.Conv2d(neck_c, 1, 1)
        # Focal-loss friendly prior bias (~0.1) to prevent step-1 heat/ruby loss spike
        nn.init.constant_(self.heat.bias, -2.19)
        nn.init.constant_(self.ruby.bias, -2.19)
        # Dual-scale recognition feature maps
        self.emb4 = nn.Conv2d(neck_c, p4_emb, 1, bias=False)
        self.emb8 = nn.Conv2d(neck_c, p8_emb, 1, bias=False)
        self.register_buffer("mean", torch.tensor(MEAN, dtype=torch.float32).view(1, 3, 1, 1) * 255.0)
        self.register_buffer("std", torch.tensor(STD, dtype=torch.float32).view(1, 3, 1, 1) * 255.0)

    def forward(self, img: torch.Tensor):
        x = (img.float() - self.mean) / self.std
        f4, f8, f16 = self.bb(x)
        f16a = self.s16(f16)
        p8 = self.ref8(self.lat8(f8) + F.interpolate(self.lat16(f16a), size=f8.shape[-2:], mode="nearest"))
        p4 = self.ref4(self.lat4(f4) + F.interpolate(p8, size=f4.shape[-2:], mode="nearest"))
        d4 = p4 + F.silu(self.det_pw(self.det_n(self.det_dw(p4))))
        heat_logit = self.heat(d4).float()
        box = self.box(d4).float()
        ruby_logit = self.ruby(d4).float()
        return heat_logit, box, ruby_logit, self.emb4(p4), self.emb8(p8)

    @torch.no_grad()
    def fuse_reparam(self):
        """Fold all RepDWConv3 and DilatedReparamDW7 training branches into single inference DW convs."""
        for m in self.modules():
            if isinstance(m, (RepDWConv3, DilatedReparamDW7)):
                m.fuse()


# ---------------------------------------------------------------------------- Strong Sequence & Order Tail
class OrderBlockV2(nn.Module):
    """Modern Transformer block with explicit fp32-softmax additive 2D relative geometric attention bias.
    Uses explicit matmul (tiny N<=128 -> <3 MB) to guarantee exact support for float [B, H, N, N] rel_bias on Ascend NPU.
    """

    def __init__(self, d: int, heads: int, ffn_h: int, ls_init: float = 0.1):
        super().__init__()
        assert d % heads == 0
        self.h = heads
        self.hd = d // heads
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.qn = RMSNorm(self.hd)
        self.kn = RMSNorm(self.hd)
        self.proj = nn.Linear(d, d, bias=False)
        self.ls1 = nn.Parameter(torch.ones(d) * ls_init)
        self.n2 = RMSNorm(d)
        self.ffn = SwiGLU(d, ffn_h)
        self.ls2 = nn.Parameter(torch.ones(d) * ls_init)

    def forward(self, h: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        B, N, D = h.shape
        q, k, v = self.qkv(self.n1(h)).view(B, N, 3, self.h, self.hd).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.qn(q), self.kn(k)
        sc = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (self.hd ** -0.5) + attn_bias.float()
        a = torch.matmul(F.softmax(sc, dim=-1).to(v.dtype), v).transpose(1, 2).reshape(B, N, D)
        h = h + self.ls1.to(h.dtype) * self.proj(a)
        return h + self.ls2.to(h.dtype) * self.ffn(self.n2(h))


class TailV2(nn.Module):
    def __init__(self, p4_c: int = 128, p8_c: int = 64, emb_dim: int = 320,
                 d: int = 384, layers: int = 6, heads: int = 6, ffn_h: int = 1024,
                 n_out: int = N_OUT_DEFAULT):
        super().__init__()
        self.E = emb_dim
        self.D = d
        e4_dim = emb_dim * 3 // 4   # 240
        e8_dim = emb_dim - e4_dim   # 80
        # Dual-scale RoI stroke summarizer
        self.c4_1 = nn.Conv2d(p4_c, 192, 3, 2, 1, bias=False)  # 4x4 -> 2x2
        self.n4_1 = ChanRMSNorm(192)
        self.c4_2 = nn.Conv2d(192, e4_dim, 2, 1, 0, bias=False)  # 2x2 -> 1x1
        self.p8_fc = nn.Linear(4 * p8_c, e8_dim, bias=False)
        self.fuse = nn.Linear(emb_dim, emb_dim, bias=False)
        # Explicit size/aspect injection into visual vector e (small kana / punctuation)
        self.size_mlp = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, emb_dim))
        self.roi_n = RMSNorm(emb_dim)
        # Sequence & reading-order Transformer
        self.inp = nn.Linear(emb_dim + 4, d, bias=False)
        self.rel_bias = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, heads))
        self.blocks = nn.ModuleList(OrderBlockV2(d, heads, ffn_h) for _ in range(layers))
        self.out_n = RMSNorm(d)
        # Full-capacity classification head (first E cols = visual slice W_vis)
        self.cls = nn.Linear(emb_dim + d, n_out)
        # Reading-order pairwise + start/end heads
        self.pa = nn.Linear(d, d)
        self.pb = nn.Linear(d, d, bias=False)
        self.pc = nn.Linear(4, d, bias=False)
        self.pout = nn.Linear(d, 1)
        self.start = nn.Linear(d, 1)
        self.end = nn.Linear(d, 1)
        # Precomputed sampling offsets for 4x4 and 2x2 grids
        g4 = torch.linspace(0.125, 0.875, 4)
        fy4, fx4 = torch.meshgrid(g4, g4, indexing="ij")
        self.register_buffer("fx4", fx4.reshape(1, 1, 16), persistent=False)
        self.register_buffer("fy4", fy4.reshape(1, 1, 16), persistent=False)
        g2 = torch.tensor([0.25, 0.75])
        fy2, fx2 = torch.meshgrid(g2, g2, indexing="ij")
        self.register_buffer("fx2", fx2.reshape(1, 1, 4), persistent=False)
        self.register_buffer("fy2", fy2.reshape(1, 1, 4), persistent=False)

    def _sample(self, feat: torch.Tensor, boxes: torch.Tensor, fx: torch.Tensor, fy: torch.Tensor, k: int, stride: int) -> torch.Tensor:
        # Always run grid_sample in fp32 for Ascend NPU stability and precision
        B, N = boxes.shape[:2]
        H, W = feat.shape[-2:]
        bf = boxes.float()
        px = bf[..., 0:1] + fx.float() * (bf[..., 2:3] - bf[..., 0:1])
        py = bf[..., 1:2] + fy.float() * (bf[..., 3:4] - bf[..., 1:2])
        grid = torch.stack((px / (W * stride) * 2.0 - 1.0, py / (H * stride) * 2.0 - 1.0), -1)  # [B, N, k*k, 2]
        s = F.grid_sample(feat.float(), grid, mode="bilinear", align_corners=False)             # [B, C, N, k*k]
        return s.permute(0, 2, 1, 3).reshape(B * N, feat.shape[1], k, k).to(feat.dtype)

    def pooled_b(self, emb4: torch.Tensor, emb8: torch.Tensor, boxes: torch.Tensor, geo: torch.Tensor) -> torch.Tensor:
        B, N = boxes.shape[:2]
        s4 = self._sample(emb4, boxes, self.fx4, self.fy4, 4, 4)
        s8 = self._sample(emb8, boxes, self.fx2, self.fy2, 2, 8)
        e4 = self.c4_2(F.silu(self.n4_1(self.c4_1(s4)))).flatten(1)
        e8 = self.p8_fc(s8.flatten(1))
        e = self.fuse(torch.cat((e4, e8), -1)).view(B, N, self.E)
        gf = geo.float()
        size_feat = torch.stack((gf[..., 2], gf[..., 3], gf[..., 2].clamp(min=1e-3).log(), gf[..., 3].clamp(min=1e-3).log()), -1).to(e.dtype)
        return self.roi_n(e + self.size_mlp(size_feat))

    def forward_b(self, e: torch.Tensor, geo: torch.Tensor, mask: torch.Tensor, vi: torch.Tensor, return_vis: bool = False):
        B, N, _ = e.shape
        g_in = geo.to(e.dtype)
        h = self.inp(torch.cat((e, g_in), -1))
        gf = geo.float()
        dd = torch.cat((gf[:, None, :, :2] - gf[:, :, None, :2],
                        torch.log(gf[:, None, :, 2:].clamp(min=1e-3) / gf[:, :, None, 2:].clamp(min=1e-3))), -1)
        rb = self.rel_bias(dd.to(h.dtype)).permute(0, 3, 1, 2)  # [B, H, N, N]
        attn_bias = rb.masked_fill(~mask[:, None, None, :], -1e4).contiguous()
        for blk in self.blocks:
            h = blk(h, attn_bias)
        h = self.out_n(h)
        ef = e.reshape(B * N, self.E)[vi]
        hf = h.reshape(B * N, self.D)[vi]
        logits = self.cls(torch.cat((ef, hf), -1))
        pair = self.pout(F.silu(self.pa(h)[:, :, None] + self.pb(h)[:, None] + self.pc(dd.to(h.dtype))))[..., 0]
        st = self.start(h)[..., 0]
        en = self.end(h)[..., 0]
        if return_vis:
            logits_vis = F.linear(ef, self.cls.weight[:, :self.E], self.cls.bias)
            return logits, logits_vis, pair, st, en
        return logits, pair, st, en


CONFIGS = {
    "S2": {
        "c": [160, 320, 640], "n": [2, 3, 7], "glus": [False, False, True],
        "d_att": 512, "att_layers": 3, "att_heads": 8, "att_ffn": 1280,
        "neck_c": 192, "p4_emb": 128, "p8_emb": 64,
        "emb_dim": 320, "d": 384, "layers": 6, "theads": 6, "tffn": 1024,
    },
    "S2_bn": {
        "c": [160, 320, 640], "n": [2, 3, 7], "glus": [False, False, True],
        "d_att": 512, "att_layers": 3, "att_heads": 8, "att_ffn": 1280,
        "neck_c": 192, "p4_emb": 128, "p8_emb": 64,
        "emb_dim": 320, "d": 384, "layers": 6, "theads": 6, "tffn": 1024,
        "use_bn": True,
    },
}


def build(cfg: dict, reparam: bool = True, use_sdpa: bool = True):
    dense = DenseV2(
        c=tuple(cfg["c"]), n=tuple(cfg["n"]), glus=tuple(cfg["glus"]),
        d_att=cfg["d_att"], att_layers=cfg["att_layers"], att_heads=cfg["att_heads"], att_ffn=cfg["att_ffn"],
        neck_c=cfg["neck_c"], p4_emb=cfg["p4_emb"], p8_emb=cfg["p8_emb"],
        reparam=reparam, use_bn=cfg.get("use_bn", False), use_sdpa=use_sdpa,
    )
    tail = TailV2(
        p4_c=cfg["p4_emb"], p8_c=cfg["p8_emb"], emb_dim=cfg["emb_dim"],
        d=cfg["d"], layers=cfg["layers"], heads=cfg["theads"], ffn_h=cfg["tffn"],
        n_out=cfg.get("n_out", N_OUT_DEFAULT),
    )
    return dense, tail


def count(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":
    torch.manual_seed(0)
    dense, tail = build(CONFIGS["S2"], reparam=True)
    p_train = count(dense) + count(tail)
    print(f"S2 train params: {p_train:,} (dense={count(dense):,}, tail={count(tail):,})")

    # 1. Multi-shape forward & backward test (square, tall vertical strip, wide horizontal strip)
    dense.train(); tail.train()
    for (H, W) in [(256, 256), (512, 96), (96, 512)]:
        x = torch.randint(0, 256, (2, 3, H, W), dtype=torch.float32)
        boxes = torch.tensor([[[4.0, 4.0, 28.0, 28.0], [32.0, 4.0, 56.0, 28.0], [60.0, 4.0, 84.0, 28.0]]] * 2)
        geo = torch.ones(2, 3, 4)
        mask = torch.tensor([[True, True, True], [True, True, False]])
        vi = mask.flatten().nonzero()[:, 0]
        heat, box, ruby, e4, e8 = dense(x)
        e = tail.pooled_b(e4, e8, boxes, geo)
        lg, lg_v, pair, st, en = tail.forward_b(e, geo, mask, vi, return_vis=True)
        loss = heat.mean() + box.mean() + ruby.mean() + lg.mean() + 0.1 * lg_v.mean() + pair.mean() + st.mean() + en.mean()
        loss.backward()
        assert torch.isfinite(loss), f"non-finite loss at {(H, W)}"
        assert heat.shape == (2, 1, H // 4, W // 4), f"bad heat shape {heat.shape}"
        assert lg.shape == (5, N_OUT_DEFAULT) and lg_v.shape == (5, N_OUT_DEFAULT)
    bad_g = [n for n, p in list(dense.named_parameters()) + list(tail.named_parameters()) if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not bad_g, f"missing/non-finite grads: {bad_g[:5]}"
    print("Forward/backward & all-parameter grad check PASSED across square/tall/wide shapes.")

    # 2. Exact reparameterization folding equivalence check
    dense.eval()
    x_eq = torch.randint(0, 256, (1, 3, 192, 256), dtype=torch.float32)
    with torch.no_grad():
        o_before = dense(x_eq)
    dense.fuse_reparam()
    p_infer = count(dense) + count(tail)
    with torch.no_grad():
        o_after = dense(x_eq)
    max_diffs = [float((a - b).abs().max()) for a, b in zip(o_before, o_after)]
    print(f"S2 fused params: {p_infer:,} (delta={(p_train - p_infer):,}) | max_diffs={max_diffs}")
    assert max(max_diffs) < 1e-4, f"fuse equivalence failed: {max_diffs}"
    print("Reparameterization fuse equivalence PASSED.")
