"""2026-12-22 Round-2: Ultra-fused NHWC FP16 + Triton 3.1.0 + cuBLAS addmm epilogue + zero-pad Stem for charspot-base S2."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models import v2 as model_v2
from . import triton_ops as T


def _as_nhwc(x: torch.Tensor) -> torch.Tensor:
    y = x.permute(0, 2, 3, 1)
    return y if y.is_contiguous() else y.contiguous()


def _as_cl_nchw(x_nhwc: torch.Tensor) -> torch.Tensor:
    return x_nhwc.permute(0, 3, 1, 2)


def _conv1x1_to_w2d(conv: nn.Conv2d) -> torch.Tensor:
    return conv.weight.detach().squeeze(-1).squeeze(-1).contiguous()


def _dw_to_k2c(conv: nn.Conv2d) -> torch.Tensor:
    C, _, Kh, Kw = conv.weight.shape
    return conv.weight.detach().reshape(C, Kh * Kw).transpose(0, 1).contiguous().half()


class FastStemV2(nn.Module):
    def __init__(self, orig: model_v2.StemV2):
        super().__init__()
        self.c1 = nn.Conv2d(orig.c1.in_channels, orig.c1.out_channels, 3, 2, 1, bias=False)
        self.c1.weight.data.copy_(orig.c1.weight.data)
        self.register_buffer("n1_w", orig.n1.w.detach().reshape(-1).half().contiguous())

        # Zero-pad-copy trick: Conv2d(k=2, pad=1) gives (H+1, W+1) whose [1:, 1:] equals F.pad(0,1,0,1) + Conv2d(k=2, pad=0)!
        self.b1 = nn.Conv2d(orig.b1.in_channels, orig.b1.out_channels, 2, 1, 1, bias=False)
        self.b1.weight.data.copy_(orig.b1.weight.data)
        self.register_buffer("nb1_w", orig.nb1.w.detach().reshape(-1).half().contiguous())

        self.b2 = nn.Conv2d(orig.b2.in_channels, orig.b2.out_channels, 2, 1, 1, bias=False)
        self.b2.weight.data.copy_(orig.b2.weight.data)
        self.register_buffer("nb2_w", orig.nb2.w.detach().reshape(-1).half().contiguous())

        self.c2 = nn.Conv2d(orig.c2.in_channels, orig.c2.out_channels, 3, 2, 1, bias=False)
        self.c2.weight.data.copy_(orig.c2.weight.data)
        self.register_buffer("n2_w", orig.n2.w.detach().reshape(-1).half().contiguous())

        self.register_buffer("c3_w", _conv1x1_to_w2d(orig.c3).half())
        self.register_buffer("n3_w", orig.n3.w.detach().reshape(-1).half().contiguous())
        self.eps = orig.n1.eps

    def forward(self, x_cl: torch.Tensor) -> torch.Tensor:
        x = T.rmsnorm_f16(_as_nhwc(self.c1(x_cl)), self.n1_w, self.eps, silu=True)
        b = T.rmsnorm_crop11_silu_nhwc_f16(_as_nhwc(self.b1(_as_cl_nchw(x))), self.nb1_w, self.eps)
        b = T.rmsnorm_crop11_silu_nhwc_f16(_as_nhwc(self.b2(_as_cl_nchw(b))), self.nb2_w, self.eps)
        cat_nhwc = T.stem_pool_cat_nhwc_f16(x, b)
        y = T.rmsnorm_f16(_as_nhwc(self.c2(_as_cl_nchw(cat_nhwc))), self.n2_w, self.eps, silu=True)
        out = F.linear(y, self.c3_w)
        return T.rmsnorm_f16(out, self.n3_w, self.eps, silu=True)


class FastV2Down(nn.Module):
    def __init__(self, orig: model_v2.V2Down):
        super().__init__()
        self.eps = orig.n1.eps
        self.register_buffer("dw_w", _dw_to_k2c(orig.dw))
        pw1_w = (_conv1x1_to_w2d(orig.pw1).float() * orig.n1.w.detach().float().reshape(1, -1)).half().contiguous()
        self.register_buffer("pw1_w", pw1_w)
        self.register_buffer("n2_w", orig.n2.w.detach().reshape(-1).half().contiguous())
        self.register_buffer("pw2_w", _conv1x1_to_w2d(orig.pw2).half())
        self.register_buffer("n3_w", orig.n3.w.detach().reshape(-1).half().contiguous())
        self.register_buffer("skip_w", _conv1x1_to_w2d(orig.skip).half())
        self.register_buffer("ns_w", orig.ns.w.detach().reshape(-1).half().contiguous())

    def forward(self, x_nhwc: torch.Tensor) -> torch.Tensor:
        y = T.dw3x3_rmsnorm_nhwc_f16(x_nhwc, self.dw_w, None, stride=2, eps=self.eps)
        y = T.rmsnorm_f16(F.linear(y, self.pw1_w), self.n2_w, self.eps, silu=True)
        main = F.linear(y, self.pw2_w)
        sc = F.linear(T.avgpool2_nhwc_f16(x_nhwc), self.skip_w)
        return T.dual_rmsnorm_add_f16(main, self.n3_w, sc, self.ns_w, self.eps)


class FastV2Block(nn.Module):
    def __init__(self, orig: model_v2.V2Block):
        super().__init__()
        assert orig.dw.dw1 is None, "Call dense.fuse_reparam() first"
        self.eps = orig.n1.eps
        self.glu = orig.glu
        self.has_se = orig.se is not None
        self.register_buffer("dw_w", _dw_to_k2c(orig.dw.dw3))
        if self.has_se:
            self.register_buffer("n1_w", orig.n1.w.detach().reshape(-1).half().contiguous())
            self.register_buffer("ls1", orig.ls1.detach().reshape(-1).half().contiguous())
            self.register_buffer("se_a_w", _conv1x1_to_w2d(orig.se.a).half())
            self.register_buffer("se_a_b", orig.se.a.bias.detach().half().contiguous())
            self.register_buffer("se_b_w", _conv1x1_to_w2d(orig.se.b).half())
            self.register_buffer("se_b_b", orig.se.b.bias.detach().half().contiguous())
        else:
            w1_eff = (orig.n1.w.detach().float().reshape(-1) * orig.ls1.detach().float().reshape(-1)).half().contiguous()
            self.register_buffer("w1_eff", w1_eff)
        pw1_w = (_conv1x1_to_w2d(orig.pw1).float() * orig.n2.w.detach().float().reshape(1, -1)).half().contiguous()
        pw2_w = (_conv1x1_to_w2d(orig.pw2).float() * orig.ls2.detach().float().reshape(-1, 1)).half().contiguous()
        self.register_buffer("pw1_w", pw1_w)
        self.register_buffer("pw2_w", pw2_w)

    def forward(self, x_nhwc: torch.Tensor) -> torch.Tensor:
        if self.has_se:
            yn = T.dw3x3_rmsnorm_nhwc_f16(x_nhwc, self.dw_w, self.n1_w, stride=1, eps=self.eps)
            s = yn.float().mean((1, 2)).half()
            s = F.linear(F.silu(F.linear(s, self.se_a_w, self.se_a_b), inplace=True), self.se_b_w, self.se_b_b)
            x_mid, zn = T.se_gate_res_rmsnorm_f16(x_nhwc, yn, s, self.ls1, self.eps)
        else:
            x_mid, zn = T.dw3x3_rmsnorm_res_rmsnorm_nhwc_f16(x_nhwc, self.dw_w, self.w1_eff, self.eps)
        z = F.linear(zn, self.pw1_w)
        if self.glu:
            z = T.swiglu_f16(z)
        else:
            F.silu(z, inplace=True)
        # In-place cuBLAS GEMM epilogue residual fusion: eliminates 170 DtoD Memcpy calls!
        C = x_mid.shape[-1]
        return x_mid.view(-1, C).addmm_(z.view(-1, z.shape[-1]), self.pw2_w.t()).view_as(x_mid)


class FastVisualTFBlock(nn.Module):
    def __init__(self, orig: model_v2.VisualTFBlock):
        super().__init__()
        self.h = orig.h
        self.hd = orig.hd
        self.eps = orig.n1.eps
        self.register_buffer("cpe_h_w", orig.cpe_h.weight.detach().reshape(orig.cpe_h.out_channels, 7).t().contiguous().half())
        self.register_buffer("cpe_v_w", orig.cpe_v.weight.detach().reshape(orig.cpe_v.out_channels, 7).t().contiguous().half())
        qkv_w = (orig.qkv.weight.detach().float() * orig.n1.w.detach().float().reshape(1, -1)).half().contiguous()
        proj_w = (orig.proj.weight.detach().float() * orig.ls1.detach().float().reshape(-1, 1)).half().contiguous()
        w12_w = (orig.ffn.w12.weight.detach().float() * orig.n2.w.detach().float().reshape(1, -1)).half().contiguous()
        w3_w = (orig.ffn.w3.weight.detach().float() * orig.ls2.detach().float().reshape(-1, 1)).half().contiguous()
        self.register_buffer("qkv_w", qkv_w)
        self.register_buffer("qn_w", orig.qn.w.detach().half().contiguous())
        self.register_buffer("kn_w", orig.kn.w.detach().half().contiguous())
        self.register_buffer("proj_w", proj_w)
        self.register_buffer("w12_w", w12_w)
        self.register_buffer("w3_w", w3_w)

    def forward(self, x_nhwc: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, H, W, D = x_nhwc.shape
        N = H * W
        x_res, xn = T.cross_dw7_add_rmsnorm_f16(x_nhwc, self.cpe_h_w, self.cpe_v_w, self.eps)
        t_res = x_res.view(B, N, D)
        qkv = F.linear(xn.view(B, N, D), self.qkv_w)
        q, k, v = T.qkv_qknorm_rope_f16(qkv, self.qn_w, self.kn_w, cos, sin, self.h, self.eps)
        a = F.scaled_dot_product_attention(q, k, v)
        a = a.transpose(1, 2).reshape(B * N, D)
        # In-place cuBLAS GEMM epilogue residual fusion (zero DtoD copy, zero aten::add)
        t_mid = t_res.view(B * N, D).addmm_(a, self.proj_w.t())
        tn = T.rmsnorm_f16(t_mid, None, self.eps, silu=False)
        z = T.swiglu_f16(F.linear(tn, self.w12_w))
        return t_mid.addmm_(z, self.w3_w.t()).view(B, H, W, D)


class FastS16Encoder(nn.Module):
    def __init__(self, orig: model_v2.S16Encoder):
        super().__init__()
        self.hd = orig.hd
        self.d_att = orig.down.out_channels
        self.eps = orig.local_n.eps
        self.register_buffer("down_w", _conv1x1_to_w2d(orig.down).half())
        self.register_buffer("skip_w", _conv1x1_to_w2d(orig.skip).half())
        self.register_buffer("local_h_w", orig.local_h.weight.detach().reshape(self.d_att, 7).t().contiguous().half())
        self.register_buffer("local_v_w", orig.local_v.weight.detach().reshape(self.d_att, 7).t().contiguous().half())
        self.register_buffer("local_n_w", orig.local_n.w.detach().reshape(-1).half().contiguous())
        self.blocks = nn.ModuleList(FastVisualTFBlock(b) for b in orig.blocks)
        self._rope_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_rope(self, H: int, W: int, device: torch.device):
        key = (H, W)
        cs = self._rope_cache.get(key)
        if cs is None:
            cos, sin = model_v2.rope_2d(H, W, self.hd, device)
            cs = (cos.reshape(H * W, self.hd).contiguous(), sin.reshape(H * W, self.hd).contiguous())
            self._rope_cache[key] = cs
        return cs

    def forward(self, f16_nhwc: torch.Tensor) -> torch.Tensor:
        B, H, W, C_in = f16_nhwc.shape
        cos, sin = self._get_rope(H, W, f16_nhwc.device)
        z = F.linear(f16_nhwc, self.down_w)
        z = T.cross_dw7_silu_res_f16(z, self.local_h_w, self.local_v_w, self.local_n_w, self.eps)
        for blk in self.blocks:
            z = blk(z, cos, sin)
        # Fuse skip 1x1 conv + in-place residual add into one cuBLAS addmm_!
        return z.view(-1, self.d_att).addmm_(f16_nhwc.view(-1, C_in), self.skip_w.t()).view(B, H, W, self.d_att)


class FastRepLKRefine(nn.Module):
    def __init__(self, orig: model_v2.RepLKRefine, big_dw_mode: str = "auto"):
        super().__init__()
        assert orig.dw.dw5 is None, "Call dense.fuse_reparam() first"
        self.eps = orig.n.eps
        self.big_dw_mode = big_dw_mode  # "triton" | "cudnn" | "auto" (B<=2 triton, B>2 cudnn)
        if big_dw_mode in ("cudnn", "auto"):
            c = orig.dw.dw7.in_channels
            self.dw = nn.Conv2d(c, c, 7, 1, 3, groups=c, bias=False).half()
            self.dw.weight.data.copy_(orig.dw.dw7.weight.data.half())
            self.dw.weight.data = self.dw.weight.data.contiguous(memory_format=torch.channels_last)
        if big_dw_mode in ("triton", "auto"):
            self.register_buffer("dw_w", _dw_to_k2c(orig.dw.dw7))
        pw_w = (_conv1x1_to_w2d(orig.pw).float() * orig.n.w.detach().float().reshape(1, -1)).half().contiguous()
        self.register_buffer("pw_w", pw_w)

    def forward(self, x_nhwc: torch.Tensor) -> torch.Tensor:
        use_cudnn = (self.big_dw_mode == "cudnn") or (self.big_dw_mode == "auto" and x_nhwc.shape[0] > 2)
        if use_cudnn:
            yn = T.rmsnorm_f16(_as_nhwc(self.dw(_as_cl_nchw(x_nhwc))), None, self.eps, silu=False)
        else:
            yn = T.dwkxk_rmsnorm_nhwc_f16(x_nhwc, self.dw_w, 7, self.eps)
        return T.add_silu_f16(x_nhwc, F.linear(yn, self.pw_w))


class FastDenseV2(nn.Module):
    def __init__(self, orig: model_v2.DenseV2, big_dw_mode: str = "auto"):
        super().__init__()
        orig.fuse_reparam()
        self.mean255 = tuple(float(v) for v in orig.mean.detach().cpu().view(-1))
        self.std255 = tuple(float(v) for v in orig.std.detach().cpu().view(-1))
        self.big_dw_mode = big_dw_mode

        self.stem = FastStemV2(orig.bb.stem)
        self.s1 = nn.ModuleList(FastV2Block(m) for m in orig.bb.s1)
        self.s2 = nn.ModuleList(FastV2Down(m) if isinstance(m, model_v2.V2Down) else FastV2Block(m) for m in orig.bb.s2)
        self.s3 = nn.ModuleList(FastV2Down(m) if isinstance(m, model_v2.V2Down) else FastV2Block(m) for m in orig.bb.s3)
        self.s16 = FastS16Encoder(orig.s16)

        self.register_buffer("lat16_w", _conv1x1_to_w2d(orig.lat16).half())
        self.register_buffer("lat8_w", _conv1x1_to_w2d(orig.lat8).half())
        self.has_lat4 = not isinstance(orig.lat4, nn.Identity)
        if self.has_lat4:
            self.register_buffer("lat4_w", _conv1x1_to_w2d(orig.lat4).half())

        self.ref8 = FastRepLKRefine(orig.ref8, big_dw_mode=big_dw_mode)
        self.ref4 = FastRepLKRefine(orig.ref4, big_dw_mode=big_dw_mode)

        self.det_eps = orig.det_n.eps
        if big_dw_mode in ("cudnn", "auto"):
            c = orig.det_dw.in_channels
            self.det_dw = nn.Conv2d(c, c, 5, 1, 2, groups=c, bias=False).half()
            self.det_dw.weight.data.copy_(orig.det_dw.weight.data.half())
            self.det_dw.weight.data = self.det_dw.weight.data.contiguous(memory_format=torch.channels_last)
        if big_dw_mode in ("triton", "auto"):
            self.register_buffer("det_dw_w", _dw_to_k2c(orig.det_dw))
        det_pw_w = (_conv1x1_to_w2d(orig.det_pw).float() * orig.det_n.w.detach().float().reshape(1, -1)).half().contiguous()
        self.register_buffer("det_pw_w", det_pw_w)
        hbr_w = torch.cat((_conv1x1_to_w2d(orig.heat), _conv1x1_to_w2d(orig.box), _conv1x1_to_w2d(orig.ruby)), dim=0).half().contiguous()
        hbr_b = torch.cat((orig.heat.bias.detach(), orig.box.bias.detach(), orig.ruby.bias.detach()), dim=0).half().contiguous()
        self.register_buffer("hbr_w", hbr_w)
        self.register_buffer("hbr_b", hbr_b)

        self.register_buffer("emb4_w", _conv1x1_to_w2d(orig.emb4).half())
        self.register_buffer("emb8_w", _conv1x1_to_w2d(orig.emb8).half())

        self.stem.half()
        for m in (self.stem.c1, self.stem.b1, self.stem.b2, self.stem.c2):
            m.weight.data = m.weight.data.contiguous(memory_format=torch.channels_last)

    def max_folded_weight_abs(self) -> float:
        mx = 0.0
        for p in list(self.parameters()) + list(self.buffers()):
            if p.is_floating_point():
                mx = max(mx, float(p.detach().float().abs().max()))
        return mx

    def forward_nhwc(self, img_nchw: torch.Tensor):
        """Returns physical-NHWC outputs: hbr [B, H4, W4, 6] fp32, emb4 [B, H4, W4, 128] fp16, emb8 [B, H8, W8, 64] fp16."""
        x_cl = T.img_norm_nchw_to_nhwc_f16(img_nchw, self.mean255, self.std255)
        f4 = self.stem(x_cl)
        for m in self.s1:
            f4 = m(f4)
        f8 = f4
        for m in self.s2:
            f8 = m(f8)
        f16 = f8
        for m in self.s3:
            f16 = m(f16)
        f16a = self.s16(f16)

        p8 = T.up2x_add_nhwc_f16(F.linear(f8, self.lat8_w), F.linear(f16a, self.lat16_w))
        p8 = self.ref8(p8)
        f4_lat = F.linear(f4, self.lat4_w) if self.has_lat4 else f4
        p4 = T.up2x_add_nhwc_f16(f4_lat, p8)
        p4 = self.ref4(p4)

        use_cudnn = (self.big_dw_mode == "cudnn") or (self.big_dw_mode == "auto" and p4.shape[0] > 2)
        if use_cudnn:
            dn = T.rmsnorm_f16(_as_nhwc(self.det_dw(_as_cl_nchw(p4))), None, self.det_eps, silu=False)
        else:
            dn = T.dwkxk_rmsnorm_nhwc_f16(p4, self.det_dw_w, 5, self.det_eps)
        d4 = T.add_silu_f16(p4, F.linear(dn, self.det_pw_w))
        hbr = F.linear(d4, self.hbr_w, self.hbr_b).float()
        emb4 = F.linear(p4, self.emb4_w)
        emb8 = F.linear(p8, self.emb8_w)
        return hbr, emb4, emb8

    def forward(self, img_nchw: torch.Tensor):
        hbr, emb4, emb8 = self.forward_nhwc(img_nchw)
        hbr_p = hbr.permute(0, 3, 1, 2)
        return hbr_p[:, 0:1], hbr_p[:, 1:5], hbr_p[:, 5:6], emb4.permute(0, 3, 1, 2), emb8.permute(0, 3, 1, 2)


class FastOrderBlockV2(nn.Module):
    def __init__(self, orig: model_v2.OrderBlockV2, use_sdpa: bool = True):
        super().__init__()
        self.h = orig.h
        self.hd = orig.hd
        self.eps = orig.n1.eps
        self.use_sdpa = use_sdpa
        qkv_w = (orig.qkv.weight.detach().float() * orig.n1.w.detach().float().reshape(1, -1)).half().contiguous()
        proj_w = (orig.proj.weight.detach().float() * orig.ls1.detach().float().reshape(-1, 1)).half().contiguous()
        w12_w = (orig.ffn.w12.weight.detach().float() * orig.n2.w.detach().float().reshape(1, -1)).half().contiguous()
        w3_w = (orig.ffn.w3.weight.detach().float() * orig.ls2.detach().float().reshape(-1, 1)).half().contiguous()
        self.register_buffer("qkv_w", qkv_w)
        self.register_buffer("qn_w", orig.qn.w.detach().half().contiguous())
        self.register_buffer("kn_w", orig.kn.w.detach().half().contiguous())
        self.register_buffer("proj_w", proj_w)
        self.register_buffer("w12_w", w12_w)
        self.register_buffer("w3_w", w3_w)

    def forward(self, h: torch.Tensor, h_norm: torch.Tensor, attn_bias_f16: torch.Tensor):
        B, N, D = h.shape
        qkv = F.linear(h_norm, self.qkv_w)
        q, k, v = T.qkv_qknorm_rope_f16(qkv, self.qn_w, self.kn_w, None, None, self.h, self.eps)
        if self.use_sdpa:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias_f16)
        else:
            sc = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (self.hd ** -0.5) + attn_bias_f16.float()
            a = torch.matmul(F.softmax(sc, dim=-1).half(), v)
        a = a.transpose(1, 2).reshape(B * N, D)
        h_mid = h.view(B * N, D).addmm_(a, self.proj_w.t())
        hn2 = T.rmsnorm_f16(h_mid, None, self.eps, silu=False)
        z = T.swiglu_f16(F.linear(hn2, self.w12_w))
        return h_mid.addmm_(z, self.w3_w.t()).view(B, N, D)


class FastTailV2(nn.Module):
    def __init__(self, orig: model_v2.TailV2, use_sdpa: bool = True):
        super().__init__()
        self.E = orig.E
        self.D = orig.D
        self.eps = orig.roi_n.eps
        self.c4_1 = nn.Conv2d(orig.c4_1.in_channels, orig.c4_1.out_channels, 3, 2, 1, bias=False).half()
        self.c4_1.weight.data.copy_(orig.c4_1.weight.data.half())
        self.c4_1.weight.data = self.c4_1.weight.data.contiguous(memory_format=torch.channels_last)
        self.register_buffer("n4_1_w", orig.n4_1.w.detach().reshape(-1).half().contiguous())
        self.c4_2 = nn.Conv2d(orig.c4_2.in_channels, orig.c4_2.out_channels, 2, 1, 0, bias=False).half()
        self.c4_2.weight.data.copy_(orig.c4_2.weight.data.half())
        self.c4_2.weight.data = self.c4_2.weight.data.contiguous(memory_format=torch.channels_last)

        self.register_buffer("p8_fc_w", orig.p8_fc.weight.detach().half().contiguous())
        # Reorder p8_fc columns from [C8, 4] -> [4, C8] to directly consume NHWC Triton RoI samples zero-copy!
        e8_dim = orig.p8_fc.out_features
        p8_c = orig.p8_fc.in_features // 4
        p8_w_nhwc = orig.p8_fc.weight.detach().view(e8_dim, p8_c, 4).permute(0, 2, 1).reshape(e8_dim, 4 * p8_c).half().contiguous()
        self.register_buffer("p8_fc_w_nhwc", p8_w_nhwc)
        self.p4_c = orig.c4_1.in_channels
        self.p8_c = p8_c
        self.register_buffer("fuse_w", orig.fuse.weight.detach().half().contiguous())
        self.size_mlp = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, self.E)).half()
        self.size_mlp.load_state_dict({k: v.half() for k, v in orig.size_mlp.state_dict().items()})
        self.register_buffer("roi_n_w", orig.roi_n.w.detach().half().contiguous())

        self.register_buffer("inp_w", orig.inp.weight.detach().half().contiguous())
        self.rel_bias = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, orig.blocks[0].h)).half()
        self.rel_bias.load_state_dict({k: v.half() for k, v in orig.rel_bias.state_dict().items()})
        self.blocks = nn.ModuleList(FastOrderBlockV2(b, use_sdpa=use_sdpa) for b in orig.blocks)
        self.register_buffer("out_n_w", orig.out_n.w.detach().half().contiguous())

        self.register_buffer("cls_w", orig.cls.weight.detach().half().contiguous())
        self.register_buffer("cls_b", orig.cls.bias.detach().half().contiguous())

        self.register_buffer("pa_w", orig.pa.weight.detach().half().contiguous())
        self.register_buffer("pa_b", orig.pa.bias.detach().half().contiguous())
        self.register_buffer("pb_w", orig.pb.weight.detach().half().contiguous())
        self.register_buffer("pc_w", orig.pc.weight.detach().half().contiguous())
        self.register_buffer("pout_w", orig.pout.weight.detach().half().contiguous())
        self.register_buffer("pout_b", orig.pout.bias.detach().half().contiguous())
        se_w = torch.cat((orig.start.weight.detach(), orig.end.weight.detach()), dim=0).half().contiguous()
        se_b = torch.cat((orig.start.bias.detach(), orig.end.bias.detach()), dim=0).half().contiguous()
        self.register_buffer("st_en_w", se_w)
        self.register_buffer("st_en_b", se_b)

        self.register_buffer("fx4", orig.fx4.detach().clone(), persistent=False)
        self.register_buffer("fy4", orig.fy4.detach().clone(), persistent=False)
        self.register_buffer("fx2", orig.fx2.detach().clone(), persistent=False)
        self.register_buffer("fy2", orig.fy2.detach().clone(), persistent=False)

    def _sample(self, feat: torch.Tensor, boxes: torch.Tensor, fx: torch.Tensor, fy: torch.Tensor, k: int, stride: int) -> torch.Tensor:
        B, N = boxes.shape[:2]
        H, W = feat.shape[-2:]
        bf = boxes.float()
        px = bf[..., 0:1] + fx.float() * (bf[..., 2:3] - bf[..., 0:1])
        py = bf[..., 1:2] + fy.float() * (bf[..., 3:4] - bf[..., 1:2])
        grid = torch.stack((px / (W * stride) * 2.0 - 1.0, py / (H * stride) * 2.0 - 1.0), -1)
        s = F.grid_sample(feat.float(), grid, mode="bilinear", align_corners=False)
        return s.permute(0, 2, 1, 3).reshape(B * N, feat.shape[1], k, k).half()

    def pooled_b(self, emb4: torch.Tensor, emb8: torch.Tensor, boxes: torch.Tensor, geo: torch.Tensor) -> torch.Tensor:
        B, N = boxes.shape[:2]
        s4 = self._sample(emb4, boxes, self.fx4, self.fy4, 4, 4).contiguous(memory_format=torch.channels_last)
        s8 = self._sample(emb8, boxes, self.fx2, self.fy2, 2, 8)
        e4 = T.rmsnorm_f16(_as_nhwc(self.c4_1(s4)), self.n4_1_w, self.eps, silu=True)
        e4 = self.c4_2(_as_cl_nchw(e4)).reshape(B * N, -1)
        e8 = F.linear(s8.reshape(B * N, -1), self.p8_fc_w)
        e = F.linear(torch.cat((e4, e8), -1), self.fuse_w).view(B, N, self.E)
        gf = geo.float()
        size_feat = torch.stack((gf[..., 2], gf[..., 3], gf[..., 2].clamp(min=1e-3).log(), gf[..., 3].clamp(min=1e-3).log()), -1).half()
        return T.rmsnorm_f16((e + self.size_mlp(size_feat)).contiguous(), self.roi_n_w, self.eps, silu=False)

    def forward_b(self, e: torch.Tensor, geo: torch.Tensor, mask: torch.Tensor, vi: torch.Tensor | None = None):
        B, N, _ = e.shape
        g_in = geo.half()
        h = F.linear(torch.cat((e, g_in), -1), self.inp_w)
        gf = geo.float()
        dd = torch.cat((gf[:, None, :, :2] - gf[:, :, None, :2],
                        torch.log(gf[:, None, :, 2:].clamp(min=1e-3) / gf[:, :, None, 2:].clamp(min=1e-3))), -1).half()
        rb = self.rel_bias(dd).permute(0, 3, 1, 2)
        attn_bias = rb.masked_fill(~mask[:, None, None, :], -1e4).contiguous()

        for blk in self.blocks:
            hn = T.rmsnorm_f16(h, None, self.eps, silu=False)
            h = blk(h, hn, attn_bias)
        h = T.rmsnorm_f16(h, self.out_n_w, self.eps, silu=False)

        if vi is not None:
            ef = e.reshape(B * N, self.E)[vi]
            hf = h.reshape(B * N, self.D)[vi]
            logits = F.linear(torch.cat((ef, hf), -1), self.cls_w, self.cls_b)
        else:
            logits = F.linear(torch.cat((e, h), -1), self.cls_w, self.cls_b)
        pa = F.linear(h, self.pa_w, self.pa_b)
        pb = F.linear(h, self.pb_w)
        pc = F.linear(dd, self.pc_w)
        pair = F.linear(F.silu(pa[:, :, None] + pb[:, None] + pc, inplace=True), self.pout_w, self.pout_b)[..., 0]
        se = F.linear(h, self.st_en_w, self.st_en_b)
        return logits, pair, se[..., 0], se[..., 1]

    def forward_infer(self, e: torch.Tensor, geo: torch.Tensor, mask: torch.Tensor):
        """Graph-friendly inference entry: returns argmax class ids [B, N] (int64) and packed [B, N, N+2] fp32 (pair|st|en)
        so host only needs 2 tiny D2H copies instead of 4 + 3 fp16->fp32 casts!"""
        logits, pair, st, en = self.forward_b(e, geo, mask, vi=None)
        pse = torch.cat((pair, st.unsqueeze(-1), en.unsqueeze(-1)), dim=-1).float()
        return logits.argmax(-1), pse

    def pool_from_samples(self, s4_nhwc: torch.Tensor, s8_flat: torch.Tensor, geo: torch.Tensor) -> torch.Tensor:
        """Graph-friendly pooled_b head taking pre-sampled NHWC RoI tensors (zero grid_sample, zero fp32 emb4 copy):
        s4_nhwc: [B, N, 4, 4, C4] fp16; s8_flat: [B, N, 4*C8] fp16; geo: [B, N, 4] fp32 -> e: [B, N, E] fp16."""
        B, N = geo.shape[:2]
        s4_cl = s4_nhwc.view(B * N, 4, 4, self.p4_c).permute(0, 3, 1, 2)
        e4 = T.rmsnorm_f16(_as_nhwc(self.c4_1(s4_cl)), self.n4_1_w, self.eps, silu=True)
        e4 = self.c4_2(_as_cl_nchw(e4)).reshape(B * N, -1)
        e8 = F.linear(s8_flat.view(B * N, 4 * self.p8_c), self.p8_fc_w_nhwc)
        e = F.linear(torch.cat((e4, e8), -1), self.fuse_w).view(B, N, self.E)
        gf = geo.float()
        size_feat = torch.stack((gf[..., 2], gf[..., 3], gf[..., 2].clamp(min=1e-3).log(), gf[..., 3].clamp(min=1e-3).log()), -1).half()
        return T.rmsnorm_f16((e + self.size_mlp(size_feat)).contiguous(), self.roi_n_w, self.eps, silu=False)

    def forward_from_roi(self, s4_nhwc: torch.Tensor, s8_flat: torch.Tensor, geo: torch.Tensor, mask: torch.Tensor):
        """Fuses entire pooled_b MLP/Conv head + 6-layer OrderBlocks + cls.argmax + order heads into ONE CUDA Graph!"""
        e = self.pool_from_samples(s4_nhwc, s8_flat, geo)
        return self.forward_infer(e, geo, mask)


def build_fast_s2(dense: model_v2.DenseV2, tail: model_v2.TailV2, device="cuda:0", tail_sdpa: bool = True, big_dw_mode: str = "auto"):
    fd = FastDenseV2(dense, big_dw_mode=big_dw_mode).to(device).eval()
    ft = FastTailV2(tail, use_sdpa=tail_sdpa).to(device).eval()
    return fd, ft
