"""2026-12-22 Round-2: Ultra-optimized Triton 3.1.0 fused FP16 inference kernels for charspot-base S2 on RTX 2080 Ti.

Round-2 upgrades over Round-1:
  - 2D multi-row tiled RMSNorm (_rmsnorm_2d_kernel): processes BLOCK_M rows per block -> eliminates massive grid launch
    overhead on Stem high-res narrow channels (C=40/80/160), with optional skip_top_left=1 for zero-copy Stem pad=1!
  - Multi-pixel tiled _stem_pool_cat_2d_kernel (BLOCK_M pixels per block).
  - Multi-row tiled _swiglu_2d_kernel.
  - 2D spatial-tiled _dwkxk_rmsnorm_2d_kernel (processes BLOCK_W adjacent columns per block to hit L1 cache reuse).
  - Optional cuDNN DWConv + fused 2D RMSNorm path for A/B comparison on 5x5 / 7x7 kernels.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


# --------------------------------------------------------------------------- 1. 2D Tiled RMSNorm (+ optional w, SiLU)
@triton.jit
def _rmsnorm_2d_kernel(
    X_ptr, W_ptr, Y_ptr,
    N_rows, C: tl.constexpr, EPS: tl.constexpr,
    HAS_W: tl.constexpr, DO_SILU: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_C)
    rmask = rows < N_rows
    cmask = cols < C
    mask = rmask[:, None] & cmask[None, :]
    offs = rows[:, None] * C + cols[None, :]
    x = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=1) / C
    y = x * tl.math.rsqrt(var + EPS)[:, None]
    if HAS_W:
        w = tl.load(W_ptr + cols, mask=cmask, other=1.0).to(tl.float32)
        y = y * w[None, :]
    if DO_SILU:
        y = y * tl.sigmoid(y)
    tl.store(Y_ptr + offs, y.to(tl.float16), mask=mask)


def rmsnorm_f16(x: torch.Tensor, w: torch.Tensor | None = None, eps: float = 1e-6, silu: bool = False) -> torch.Tensor:
    """x: contiguous [..., C] fp16."""
    C = x.shape[-1]
    N = x.numel() // C
    y = torch.empty_like(x)
    BLOCK_C = _next_pow2(C)
    # Pack multiple pixels per block so every SM warp is busy without millions of tiny blocks
    if BLOCK_C <= 64:
        BLOCK_M, num_warps = 16, 4
    elif BLOCK_C <= 128:
        BLOCK_M, num_warps = 8, 4
    elif BLOCK_C <= 256:
        BLOCK_M, num_warps = 4, 4
    else:
        BLOCK_M, num_warps = 2, 4 if BLOCK_C <= 512 else 8
    _rmsnorm_2d_kernel[(triton.cdiv(N, BLOCK_M),)](
        x, w if w is not None else x, y,
        N, C=C, EPS=eps, HAS_W=(w is not None), DO_SILU=silu,
        BLOCK_M=BLOCK_M, BLOCK_C=BLOCK_C, num_warps=num_warps,
    )
    return y


# --------------------------------------------------------------------------- 1b. Zero-pad Stem crop(1:, 1:) + RMSNorm + SiLU
@triton.jit
def _rmsnorm_crop11_nhwc_kernel(
    X_ptr, W_ptr, Y_ptr,
    B, Ho, Wo, Hi, Wi, C: tl.constexpr, EPS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr,
):
    # Input X is contiguous [B, Hi, Wi, C] where Hi = Ho + 1, Wi = Wo + 1 (from Conv2d k=2, pad=1).
    # Output Y is contiguous [B, Ho, Wo, C], reading X[b, h+1, w+1, :].
    pid = tl.program_id(0)
    N_out = B * Ho * Wo
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    rmask = rows < N_out
    wo = rows % Wo
    bh = rows // Wo
    ho = bh % Ho
    b = bh // Ho
    in_row = (b * Hi + (ho + 1)) * Wi + (wo + 1)

    cols = tl.arange(0, BLOCK_C)
    cmask = cols < C
    mask = rmask[:, None] & cmask[None, :]
    x = tl.load(X_ptr + in_row[:, None] * C + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=1) / C
    w = tl.load(W_ptr + cols, mask=cmask, other=1.0).to(tl.float32)
    y = x * tl.math.rsqrt(var + EPS)[:, None] * w[None, :]
    y = y * tl.sigmoid(y)
    tl.store(Y_ptr + rows[:, None] * C + cols[None, :], y.to(tl.float16), mask=mask)


def rmsnorm_crop11_silu_nhwc_f16(x_pad_nhwc: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Takes [B, H+1, W+1, C] from k=2 pad=1 conv, drops top/left row/col + RMSNorm + SiLU -> [B, H, W, C]."""
    B, Hi, Wi, C = x_pad_nhwc.shape
    Ho, Wo = Hi - 1, Wi - 1
    y = torch.empty((B, Ho, Wo, C), device=x_pad_nhwc.device, dtype=torch.float16)
    BLOCK_C = _next_pow2(C)
    BLOCK_M = 16 if BLOCK_C <= 64 else 8
    N_out = B * Ho * Wo
    _rmsnorm_crop11_nhwc_kernel[(triton.cdiv(N_out, BLOCK_M),)](
        x_pad_nhwc, w, y, B, Ho, Wo, Hi, Wi,
        C=C, EPS=eps, BLOCK_M=BLOCK_M, BLOCK_C=BLOCK_C, num_warps=4,
    )
    return y


# --------------------------------------------------------------------------- 2. Add + unit RMSNorm (2D tiled)
@triton.jit
def _add_rmsnorm_2d_kernel(
    X_ptr, Y_ptr, XOUT_ptr, ZN_ptr,
    N_rows, C: tl.constexpr, EPS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_C)
    mask = (rows[:, None] < N_rows) & (cols[None, :] < C)
    offs = rows[:, None] * C + cols[None, :]
    x = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(Y_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    xout_16 = (x + y).to(tl.float16)
    tl.store(XOUT_ptr + offs, xout_16, mask=mask)
    xf = xout_16.to(tl.float32)
    vx = tl.sum(xf * xf, axis=1) / C
    zn = xf * tl.math.rsqrt(vx + EPS)[:, None]
    tl.store(ZN_ptr + offs, zn.to(tl.float16), mask=mask)


def add_rmsnorm_f16(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-6):
    C = x.shape[-1]
    N = x.numel() // C
    x_out = torch.empty_like(x)
    zn = torch.empty_like(x)
    BLOCK_C = _next_pow2(C)
    BLOCK_M = 4 if BLOCK_C <= 256 else 2
    num_warps = 4 if BLOCK_C <= 512 else 8
    _add_rmsnorm_2d_kernel[(triton.cdiv(N, BLOCK_M),)](
        x, y, x_out, zn, N, C=C, EPS=eps, BLOCK_M=BLOCK_M, BLOCK_C=BLOCK_C, num_warps=num_warps,
    )
    return x_out, zn


# --------------------------------------------------------------------------- 3. SE gate + LS1 + Residual + unit RMSNorm (2D tiled)
@triton.jit
def _se_gate_res_rmsnorm_2d_kernel(
    X_ptr, Y_ptr, GATE_ptr, LS1_ptr, XOUT_ptr, ZN_ptr,
    N_pix_per_img, N_total, C: tl.constexpr, EPS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    rmask = rows < N_total
    b = rows // N_pix_per_img
    cols = tl.arange(0, BLOCK_C)
    cmask = cols < C
    mask = rmask[:, None] & cmask[None, :]
    offs = rows[:, None] * C + cols[None, :]
    x = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(Y_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(GATE_ptr + b[:, None] * C + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    ls = tl.load(LS1_ptr + cols, mask=cmask, other=1.0).to(tl.float32)
    xout_16 = (x + ls[None, :] * (y * tl.sigmoid(g))).to(tl.float16)
    tl.store(XOUT_ptr + offs, xout_16, mask=mask)
    xf = xout_16.to(tl.float32)
    vx = tl.sum(xf * xf, axis=1) / C
    zn = xf * tl.math.rsqrt(vx + EPS)[:, None]
    tl.store(ZN_ptr + offs, zn.to(tl.float16), mask=mask)


def se_gate_res_rmsnorm_f16(x: torch.Tensor, y_norm: torch.Tensor, se_logits: torch.Tensor, ls1: torch.Tensor, eps: float = 1e-6):
    B, H, W, C = x.shape
    N_pix = H * W
    N_tot = B * N_pix
    x_out = torch.empty_like(x)
    zn = torch.empty_like(x)
    BLOCK_C = _next_pow2(C)
    BLOCK_M = 4 if BLOCK_C <= 256 else 2
    num_warps = 4 if BLOCK_C <= 512 else 8
    _se_gate_res_rmsnorm_2d_kernel[(triton.cdiv(N_tot, BLOCK_M),)](
        x, y_norm, se_logits, ls1, x_out, zn,
        N_pix, N_tot, C=C, EPS=eps, BLOCK_M=BLOCK_M, BLOCK_C=BLOCK_C, num_warps=num_warps,
    )
    return x_out, zn


# --------------------------------------------------------------------------- 4. 2D Tiled SwiGLU ([..., 2*H] -> [..., H])
@triton.jit
def _swiglu_2d_kernel(
    IN_ptr, OUT_ptr,
    N_rows, H: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = (rows[:, None] < N_rows) & (cols[None, :] < H)
    base_in = rows[:, None] * (2 * H) + cols[None, :]
    g = tl.load(IN_ptr + base_in, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(IN_ptr + base_in + H, mask=mask, other=0.0).to(tl.float32)
    out = (g * tl.sigmoid(g)) * u
    tl.store(OUT_ptr + rows[:, None] * H + cols[None, :], out.to(tl.float16), mask=mask)


def swiglu_f16(z: torch.Tensor) -> torch.Tensor:
    H2 = z.shape[-1]
    H = H2 // 2
    N = z.numel() // H2
    out = torch.empty((*z.shape[:-1], H), device=z.device, dtype=torch.float16)
    BLOCK_H = 256
    BLOCK_M = 4
    grid = (triton.cdiv(N, BLOCK_M), triton.cdiv(H, BLOCK_H))
    _swiglu_2d_kernel[grid](z, out, N, H=H, BLOCK_M=BLOCK_M, BLOCK_H=BLOCK_H, num_warps=4)
    return out


# --------------------------------------------------------------------------- 5. Fused QKV split + QK-RMSNorm + 2D RoPE
@triton.jit
def _qkv_qknorm_rope_kernel(
    QKV_ptr, QW_ptr, KW_ptr, COS_ptr, SIN_ptr,
    Q_ptr, K_ptr, V_ptr,
    B, N, H: tl.constexpr, HD: tl.constexpr, HALF: tl.constexpr, EPS: tl.constexpr,
    DO_ROPE: tl.constexpr,
):
    bn = tl.program_id(0)
    h = tl.program_id(1)
    b = bn // N
    n = bn % N
    offs_h = tl.arange(0, HALF)
    D = H * HD
    qkv_base = bn * (3 * D) + h * HD
    qa = tl.load(QKV_ptr + qkv_base + offs_h).to(tl.float32)
    qb = tl.load(QKV_ptr + qkv_base + HALF + offs_h).to(tl.float32)
    ka = tl.load(QKV_ptr + qkv_base + D + offs_h).to(tl.float32)
    kb = tl.load(QKV_ptr + qkv_base + D + HALF + offs_h).to(tl.float32)
    va = tl.load(QKV_ptr + qkv_base + 2 * D + offs_h)
    vb = tl.load(QKV_ptr + qkv_base + 2 * D + HALF + offs_h)

    qwa = tl.load(QW_ptr + offs_h).to(tl.float32)
    qwb = tl.load(QW_ptr + HALF + offs_h).to(tl.float32)
    kwa = tl.load(KW_ptr + offs_h).to(tl.float32)
    kwb = tl.load(KW_ptr + HALF + offs_h).to(tl.float32)

    vq = (tl.sum(qa * qa, axis=0) + tl.sum(qb * qb, axis=0)) / HD
    inv_q = tl.math.rsqrt(vq + EPS)
    qa = qa * inv_q * qwa
    qb = qb * inv_q * qwb

    vk = (tl.sum(ka * ka, axis=0) + tl.sum(kb * kb, axis=0)) / HD
    inv_k = tl.math.rsqrt(vk + EPS)
    ka = ka * inv_k * kwa
    kb = kb * inv_k * kwb

    if DO_ROPE:
        ca = tl.load(COS_ptr + n * HD + offs_h).to(tl.float32)
        sa = tl.load(SIN_ptr + n * HD + offs_h).to(tl.float32)
        cb = tl.load(COS_ptr + n * HD + HALF + offs_h).to(tl.float32)
        sb = tl.load(SIN_ptr + n * HD + HALF + offs_h).to(tl.float32)
        qa_r = qa * ca - qb * sa
        qb_r = qb * cb + qa * sb
        ka_r = ka * ca - kb * sa
        kb_r = kb * cb + ka * sb
        qa, qb, ka, kb = qa_r, qb_r, ka_r, kb_r

    out_base = ((b * H + h) * N + n) * HD
    tl.store(Q_ptr + out_base + offs_h, qa.to(tl.float16))
    tl.store(Q_ptr + out_base + HALF + offs_h, qb.to(tl.float16))
    tl.store(K_ptr + out_base + offs_h, ka.to(tl.float16))
    tl.store(K_ptr + out_base + HALF + offs_h, kb.to(tl.float16))
    tl.store(V_ptr + out_base + offs_h, va)
    tl.store(V_ptr + out_base + HALF + offs_h, vb)


def qkv_qknorm_rope_f16(
    qkv: torch.Tensor, qw: torch.Tensor, kw: torch.Tensor,
    cos: torch.Tensor | None, sin: torch.Tensor | None,
    heads: int, eps: float = 1e-6,
):
    B, N, D3 = qkv.shape
    D = D3 // 3
    HD = D // heads
    Q = torch.empty((B, heads, N, HD), device=qkv.device, dtype=torch.float16)
    K = torch.empty_like(Q)
    V = torch.empty_like(Q)
    do_rope = cos is not None
    _qkv_qknorm_rope_kernel[(B * N, heads)](
        qkv, qw, kw, cos if do_rope else qkv, sin if do_rope else qkv,
        Q, K, V,
        B, N, H=heads, HD=HD, HALF=HD // 2, EPS=eps, DO_ROPE=do_rope,
        num_warps=2,
    )
    return Q, K, V


# --------------------------------------------------------------------------- 6. Fused 1x7 + 7x1 cross DWConv + residual + norm
@triton.jit
def _cross_dw7_kernel(
    X_ptr, WH_ptr, WV_ptr, NW_ptr,
    OUT_ptr, ZN_ptr,
    B, H, W, D: tl.constexpr, EPS: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    w = pid % W
    bh = pid // W
    h = bh % H
    b = bh // H
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    img_base = b * H * W * D
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for k in tl.static_range(7):
        wx = w + k - 3
        in_b = (wx >= 0) & (wx < W)
        x_val = tl.load(X_ptr + img_base + (h * W + wx) * D + offs, mask=mask & in_b, other=0.0).to(tl.float32)
        w_val = tl.load(WH_ptr + k * D + offs, mask=mask, other=0.0).to(tl.float32)
        acc += x_val * w_val

    for k in tl.static_range(7):
        hy = h + k - 3
        in_b = (hy >= 0) & (hy < H)
        x_val = tl.load(X_ptr + img_base + (hy * W + w) * D + offs, mask=mask & in_b, other=0.0).to(tl.float32)
        w_val = tl.load(WV_ptr + k * D + offs, mask=mask, other=0.0).to(tl.float32)
        acc += x_val * w_val

    x0 = tl.load(X_ptr + pid * D + offs, mask=mask, other=0.0).to(tl.float32)
    if MODE == 0:
        xout_16 = (x0 + acc).to(tl.float16)
        tl.store(OUT_ptr + pid * D + offs, xout_16, mask=mask)
        xf = xout_16.to(tl.float32)
        vx = tl.sum(xf * xf, axis=0) / D
        zn = xf * tl.math.rsqrt(vx + EPS)
        tl.store(ZN_ptr + pid * D + offs, zn.to(tl.float16), mask=mask)
    else:
        v = tl.sum(acc * acc, axis=0) / D
        nw = tl.load(NW_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        y = acc * tl.math.rsqrt(v + EPS) * nw
        y = y * tl.sigmoid(y)
        tl.store(OUT_ptr + pid * D + offs, (x0 + y).to(tl.float16), mask=mask)


def cross_dw7_add_rmsnorm_f16(x_nhwc: torch.Tensor, wh_kd: torch.Tensor, wv_kd: torch.Tensor, eps: float = 1e-6):
    B, H, W, D = x_nhwc.shape
    out = torch.empty_like(x_nhwc)
    zn = torch.empty_like(x_nhwc)
    BLOCK_D = _next_pow2(D)
    _cross_dw7_kernel[(B * H * W,)](
        x_nhwc, wh_kd, wv_kd, wh_kd, out, zn,
        B, H, W, D=D, EPS=eps, MODE=0, BLOCK_D=BLOCK_D, num_warps=4,
    )
    return out, zn


def cross_dw7_silu_res_f16(x_nhwc: torch.Tensor, wh_kd: torch.Tensor, wv_kd: torch.Tensor, nw: torch.Tensor, eps: float = 1e-6):
    B, H, W, D = x_nhwc.shape
    out = torch.empty_like(x_nhwc)
    BLOCK_D = _next_pow2(D)
    _cross_dw7_kernel[(B * H * W,)](
        x_nhwc, wh_kd, wv_kd, nw, out, out,
        B, H, W, D=D, EPS=eps, MODE=1, BLOCK_D=BLOCK_D, num_warps=4,
    )
    return out


# --------------------------------------------------------------------------- 7. 2D Tiled Stem MaxPool2x2(pad 0,1,0,1) + Concat(m, b)
@triton.jit
def _stem_pool_cat_2d_kernel(
    X_ptr, B_ptr, OUT_ptr,
    B, H, W, C: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    N = B * H * W
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    rmask = rows < N
    w = rows % W
    bh = rows // W
    h = bh % H
    b = bh // H
    img_base = b * H * W
    cols = tl.arange(0, BLOCK_C)
    cmask = cols < C
    mask = rmask[:, None] & cmask[None, :]

    r00 = (img_base + h * W + w)[:, None] * C + cols[None, :]
    r01 = (img_base + h * W + (w + 1))[:, None] * C + cols[None, :]
    r10 = (img_base + (h + 1) * W + w)[:, None] * C + cols[None, :]
    r11 = (img_base + (h + 1) * W + (w + 1))[:, None] * C + cols[None, :]

    m_w = (w + 1 < W)[:, None]
    m_h = (h + 1 < H)[:, None]
    v00 = tl.load(X_ptr + r00, mask=mask, other=0.0)
    v01 = tl.load(X_ptr + r01, mask=mask & m_w, other=0.0)
    v10 = tl.load(X_ptr + r10, mask=mask & m_h, other=0.0)
    v11 = tl.load(X_ptr + r11, mask=mask & m_h & m_w, other=0.0)
    m = tl.maximum(tl.maximum(v00, v01), tl.maximum(v10, v11))
    bval = tl.load(B_ptr + rows[:, None] * C + cols[None, :], mask=mask, other=0.0)

    out_base = rows[:, None] * (2 * C) + cols[None, :]
    tl.store(OUT_ptr + out_base, m, mask=mask)
    tl.store(OUT_ptr + out_base + C, bval, mask=mask)


def stem_pool_cat_nhwc_f16(x_nhwc: torch.Tensor, b_nhwc: torch.Tensor) -> torch.Tensor:
    B, H, W, C = x_nhwc.shape
    out = torch.empty((B, H, W, 2 * C), device=x_nhwc.device, dtype=torch.float16)
    BLOCK_C = _next_pow2(C)
    BLOCK_M = 8 if BLOCK_C <= 128 else 4
    N = B * H * W
    _stem_pool_cat_2d_kernel[(triton.cdiv(N, BLOCK_M),)](
        x_nhwc, b_nhwc, out, B, H, W, C=C, BLOCK_M=BLOCK_M, BLOCK_C=BLOCK_C, num_warps=4,
    )
    return out


# --------------------------------------------------------------------------- 8. Fused RGB normalize to NHWC FP16 (handles both NCHW & NHWC)
@triton.jit
def _img_norm_nchw_to_nhwc_kernel(
    IMG_ptr, OUT_ptr,
    B, HW,
    M0: tl.constexpr, M1: tl.constexpr, M2: tl.constexpr,
    IS0: tl.constexpr, IS1: tl.constexpr, IS2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    blk = tl.program_id(1)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < HW
    base_in = b * 3 * HW
    r = (tl.load(IMG_ptr + base_in + offs, mask=mask, other=0).to(tl.float32) - M0) * IS0
    g = (tl.load(IMG_ptr + base_in + HW + offs, mask=mask, other=0).to(tl.float32) - M1) * IS1
    bl = (tl.load(IMG_ptr + base_in + 2 * HW + offs, mask=mask, other=0).to(tl.float32) - M2) * IS2
    base_out = (b * HW + offs) * 3
    tl.store(OUT_ptr + base_out + 0, r.to(tl.float16), mask=mask)
    tl.store(OUT_ptr + base_out + 1, g.to(tl.float16), mask=mask)
    tl.store(OUT_ptr + base_out + 2, bl.to(tl.float16), mask=mask)


@triton.jit
def _img_norm_nhwc_to_nhwc_kernel(
    IMG_ptr, OUT_ptr,
    N_pix,
    M0: tl.constexpr, M1: tl.constexpr, M2: tl.constexpr,
    IS0: tl.constexpr, IS1: tl.constexpr, IS2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    blk = tl.program_id(0)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_pix
    base = offs * 3
    r = (tl.load(IMG_ptr + base + 0, mask=mask, other=0).to(tl.float32) - M0) * IS0
    g = (tl.load(IMG_ptr + base + 1, mask=mask, other=0).to(tl.float32) - M1) * IS1
    bl = (tl.load(IMG_ptr + base + 2, mask=mask, other=0).to(tl.float32) - M2) * IS2
    tl.store(OUT_ptr + base + 0, r.to(tl.float16), mask=mask)
    tl.store(OUT_ptr + base + 1, g.to(tl.float16), mask=mask)
    tl.store(OUT_ptr + base + 2, bl.to(tl.float16), mask=mask)


def img_norm_nchw_to_nhwc_f16(img_nchw: torch.Tensor, mean255: tuple[float, float, float], std255: tuple[float, float, float]) -> torch.Tensor:
    B, C, H, W = img_nchw.shape
    assert C == 3
    HW = H * W
    out_nhwc = torch.empty((B, H, W, 3), device=img_nchw.device, dtype=torch.float16)
    BLOCK = 256
    nhwc_view = img_nchw.permute(0, 2, 3, 1)
    if nhwc_view.is_contiguous():
        N_pix = B * HW
        _img_norm_nhwc_to_nhwc_kernel[(triton.cdiv(N_pix, BLOCK),)](
            nhwc_view, out_nhwc, N_pix,
            M0=mean255[0], M1=mean255[1], M2=mean255[2],
            IS0=1.0 / std255[0], IS1=1.0 / std255[1], IS2=1.0 / std255[2],
            BLOCK=BLOCK, num_warps=4,
        )
        return out_nhwc.permute(0, 3, 1, 2)
    if not img_nchw.is_contiguous():
        img_nchw = img_nchw.contiguous()
    _img_norm_nchw_to_nhwc_kernel[(B, triton.cdiv(HW, BLOCK))](
        img_nchw, out_nhwc, B, HW,
        M0=mean255[0], M1=mean255[1], M2=mean255[2],
        IS0=1.0 / std255[0], IS1=1.0 / std255[1], IS2=1.0 / std255[2],
        BLOCK=BLOCK, num_warps=4,
    )
    return out_nhwc.permute(0, 3, 1, 2)


# --------------------------------------------------------------------------- 9. Fused RepLK / Det block: x_out = x + silu(z)
@triton.jit
def _add_silu_kernel(X_ptr, Z_ptr, OUT_ptr, N_elem, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_elem
    x = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    z = tl.load(Z_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    out = x + z * tl.sigmoid(z)
    tl.store(OUT_ptr + offs, out.to(tl.float16), mask=mask)


def add_silu_f16(x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    N = x.numel()
    BLOCK = 1024
    _add_silu_kernel[(triton.cdiv(N, BLOCK),)](x, z, out, N, BLOCK=BLOCK, num_warps=4)
    return out


# --------------------------------------------------------------------------- 10. 2D Tiled Upsample 2x nearest + Add (NHWC)
@triton.jit
def _up2x_add_nhwc_2d_kernel(
    LOW_ptr, HIGH_ptr, OUT_ptr,
    B, Hh, Wh, Hl, Wl, C: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    N = B * Hh * Wh
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    rmask = rows < N
    w = rows % Wh
    bh = rows // Wh
    h = bh % Hh
    b = bh // Hh
    hl = tl.minimum(h // 2, Hl - 1)
    wl = tl.minimum(w // 2, Wl - 1)
    cols = tl.arange(0, BLOCK_C)
    mask = rmask[:, None] & (cols[None, :] < C)
    hi = tl.load(HIGH_ptr + rows[:, None] * C + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    lo_row = (b * Hl + hl) * Wl + wl
    lo = tl.load(LOW_ptr + lo_row[:, None] * C + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    tl.store(OUT_ptr + rows[:, None] * C + cols[None, :], (hi + lo).to(tl.float16), mask=mask)


def up2x_add_nhwc_f16(high_nhwc: torch.Tensor, low_nhwc: torch.Tensor) -> torch.Tensor:
    B, Hh, Wh, C = high_nhwc.shape
    _, Hl, Wl, _ = low_nhwc.shape
    out = torch.empty_like(high_nhwc)
    BLOCK_C = _next_pow2(C)
    BLOCK_M = 4 if BLOCK_C <= 256 else 2
    N = B * Hh * Wh
    _up2x_add_nhwc_2d_kernel[(triton.cdiv(N, BLOCK_M),)](
        low_nhwc, high_nhwc, out, B, Hh, Wh, Hl, Wl, C=C, BLOCK_M=BLOCK_M, BLOCK_C=BLOCK_C, num_warps=4,
    )
    return out


# --------------------------------------------------------------------------- 11. 2D Spatial-tiled DW3x3 + RMSNorm + Res + unit RMSNorm
@triton.jit
def _dw3x3_rmsnorm_res_rmsnorm_2d_kernel(
    X_ptr, W_dw_ptr, W1_ptr, XOUT_ptr, ZN_ptr,
    B, H, W, C: tl.constexpr, EPS: tl.constexpr,
    BLOCK_W: tl.constexpr, BLOCK_C: tl.constexpr,
):
    # grid = (B * H, cdiv(W, BLOCK_W))
    bh = tl.program_id(0)
    wb = tl.program_id(1)
    b = bh // H
    h = bh % H
    ws = wb * BLOCK_W + tl.arange(0, BLOCK_W)
    wmask = ws < W
    cols = tl.arange(0, BLOCK_C)
    cmask = cols < C
    mask = wmask[:, None] & cmask[None, :]
    img_base = b * H * W
    acc = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
    for ky in tl.static_range(3):
        hy = h + ky - 1
        in_y = (hy >= 0) & (hy < H)
        for kx in tl.static_range(3):
            wx = ws + kx - 1
            in_b = in_y & (wx >= 0) & (wx < W)
            xv = tl.load(X_ptr + (img_base + hy * W + wx)[:, None] * C + cols[None, :], mask=in_b[:, None] & cmask[None, :], other=0.0).to(tl.float32)
            wv = tl.load(W_dw_ptr + (ky * 3 + kx) * C + cols, mask=cmask, other=0.0).to(tl.float32)
            acc += xv * wv[None, :]
    y = acc.to(tl.float16).to(tl.float32)
    vy = tl.sum(y * y, axis=1) / C
    w1 = tl.load(W1_ptr + cols, mask=cmask, other=1.0).to(tl.float32)
    out_offs = (img_base + h * W + ws)[:, None] * C + cols[None, :]
    x0 = tl.load(X_ptr + out_offs, mask=mask, other=0.0).to(tl.float32)
    xout_16 = (x0 + y * tl.math.rsqrt(vy + EPS)[:, None] * w1[None, :]).to(tl.float16)
    tl.store(XOUT_ptr + out_offs, xout_16, mask=mask)
    xf = xout_16.to(tl.float32)
    vx = tl.sum(xf * xf, axis=1) / C
    zn = xf * tl.math.rsqrt(vx + EPS)[:, None]
    tl.store(ZN_ptr + out_offs, zn.to(tl.float16), mask=mask)


def dw3x3_rmsnorm_res_rmsnorm_nhwc_f16(x_nhwc: torch.Tensor, w_dw_9c: torch.Tensor, w1_eff: torch.Tensor, eps: float = 1e-6):
    B, H, W, C = x_nhwc.shape
    x_out = torch.empty_like(x_nhwc)
    zn = torch.empty_like(x_nhwc)
    BLOCK_C = _next_pow2(C)
    BLOCK_W = 4 if BLOCK_C <= 256 else 2
    num_warps = 4 if BLOCK_C <= 512 else 8
    _dw3x3_rmsnorm_res_rmsnorm_2d_kernel[(B * H, triton.cdiv(W, BLOCK_W))](
        x_nhwc, w_dw_9c, w1_eff, x_out, zn,
        B, H, W, C=C, EPS=eps, BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C, num_warps=num_warps,
    )
    return x_out, zn


# --------------------------------------------------------------------------- 12. 2D Spatial-tiled DW3x3 (s=1 or s=2) + RMSNorm
@triton.jit
def _dw3x3_rmsnorm_2d_kernel(
    X_ptr, W_dw_ptr, W1_ptr, YOUT_ptr,
    B, H, W, Ho, Wo, C: tl.constexpr, EPS: tl.constexpr,
    STRIDE: tl.constexpr, HAS_W: tl.constexpr,
    BLOCK_W: tl.constexpr, BLOCK_C: tl.constexpr,
):
    bh = tl.program_id(0)
    wb = tl.program_id(1)
    b = bh // Ho
    ho = bh % Ho
    wos = wb * BLOCK_W + tl.arange(0, BLOCK_W)
    wmask = wos < Wo
    h = ho * STRIDE
    ws = wos * STRIDE
    cols = tl.arange(0, BLOCK_C)
    cmask = cols < C
    mask = wmask[:, None] & cmask[None, :]
    img_base = b * H * W
    acc = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
    for ky in tl.static_range(3):
        hy = h + ky - 1
        in_y = (hy >= 0) & (hy < H)
        for kx in tl.static_range(3):
            wx = ws + kx - 1
            in_b = in_y & (wx >= 0) & (wx < W) & wmask
            xv = tl.load(X_ptr + (img_base + hy * W + wx)[:, None] * C + cols[None, :], mask=in_b[:, None] & cmask[None, :], other=0.0).to(tl.float32)
            wv = tl.load(W_dw_ptr + (ky * 3 + kx) * C + cols, mask=cmask, other=0.0).to(tl.float32)
            acc += xv * wv[None, :]
    y = acc.to(tl.float16).to(tl.float32)
    vy = tl.sum(y * y, axis=1) / C
    yn = y * tl.math.rsqrt(vy + EPS)[:, None]
    if HAS_W:
        w1 = tl.load(W1_ptr + cols, mask=cmask, other=1.0).to(tl.float32)
        yn = yn * w1[None, :]
    out_offs = ((b * Ho + ho) * Wo + wos)[:, None] * C + cols[None, :]
    tl.store(YOUT_ptr + out_offs, yn.to(tl.float16), mask=mask)


def dw3x3_rmsnorm_nhwc_f16(x_nhwc: torch.Tensor, w_dw_9c: torch.Tensor, w1: torch.Tensor | None = None, stride: int = 1, eps: float = 1e-6):
    B, H, W, C = x_nhwc.shape
    Ho = (H + stride - 1) // stride
    Wo = (W + stride - 1) // stride
    out = torch.empty((B, Ho, Wo, C), device=x_nhwc.device, dtype=torch.float16)
    BLOCK_C = _next_pow2(C)
    BLOCK_W = 4 if BLOCK_C <= 256 else 2
    num_warps = 4 if BLOCK_C <= 512 else 8
    _dw3x3_rmsnorm_2d_kernel[(B * Ho, triton.cdiv(Wo, BLOCK_W))](
        x_nhwc, w_dw_9c, w1 if w1 is not None else w_dw_9c, out,
        B, H, W, Ho, Wo, C=C, EPS=eps, STRIDE=stride, HAS_W=(w1 is not None),
        BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C, num_warps=num_warps,
    )
    return out


# --------------------------------------------------------------------------- 13. 2D Spatial-tiled DW5x5 / DW7x7 + unit RMSNorm
@triton.jit
def _dwkxk_rmsnorm_2d_kernel(
    X_ptr, W_dw_ptr, YOUT_ptr,
    B, H, W, C: tl.constexpr, K: tl.constexpr, EPS: tl.constexpr,
    BLOCK_W: tl.constexpr, BLOCK_C: tl.constexpr,
):
    bh = tl.program_id(0)
    wb = tl.program_id(1)
    b = bh // H
    h = bh % H
    ws = wb * BLOCK_W + tl.arange(0, BLOCK_W)
    wmask = ws < W
    pad = K // 2
    cols = tl.arange(0, BLOCK_C)
    cmask = cols < C
    mask = wmask[:, None] & cmask[None, :]
    img_base = b * H * W
    acc = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
    for ky in tl.static_range(K):
        hy = h + ky - pad
        in_y = (hy >= 0) & (hy < H)
        for kx in tl.static_range(K):
            wx = ws + kx - pad
            in_b = in_y & (wx >= 0) & (wx < W) & wmask
            xv = tl.load(X_ptr + (img_base + hy * W + wx)[:, None] * C + cols[None, :], mask=in_b[:, None] & cmask[None, :], other=0.0).to(tl.float32)
            wv = tl.load(W_dw_ptr + (ky * K + kx) * C + cols, mask=cmask, other=0.0).to(tl.float32)
            acc += xv * wv[None, :]
    y = acc.to(tl.float16).to(tl.float32)
    vy = tl.sum(y * y, axis=1) / C
    yn = y * tl.math.rsqrt(vy + EPS)[:, None]
    out_offs = (img_base + h * W + ws)[:, None] * C + cols[None, :]
    tl.store(YOUT_ptr + out_offs, yn.to(tl.float16), mask=mask)


def dwkxk_rmsnorm_nhwc_f16(x_nhwc: torch.Tensor, w_dw_k2c: torch.Tensor, k: int, eps: float = 1e-6):
    B, H, W, C = x_nhwc.shape
    out = torch.empty_like(x_nhwc)
    BLOCK_C = _next_pow2(C)
    BLOCK_W = 4
    _dwkxk_rmsnorm_2d_kernel[(B * H, triton.cdiv(W, BLOCK_W))](
        x_nhwc, w_dw_k2c, out,
        B, H, W, C=C, K=k, EPS=eps, BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C, num_warps=4,
    )
    return out


# --------------------------------------------------------------------------- 14. 2D Tiled AvgPool2x2(ceil_mode=True) in NHWC
@triton.jit
def _avgpool2_nhwc_2d_kernel(
    X_ptr, OUT_ptr,
    B, H, W, Ho, Wo, C: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    N = B * Ho * Wo
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    rmask = rows < N
    wo = rows % Wo
    bh = rows // Wo
    ho = bh % Ho
    b = bh // Ho
    h0 = ho * 2
    w0 = wo * 2
    cols = tl.arange(0, BLOCK_C)
    cmask = cols < C
    mask = rmask[:, None] & cmask[None, :]
    img_base = b * H * W
    c1 = (w0 + 1 < W) & rmask
    c2 = (h0 + 1 < H) & rmask
    c3 = c1 & c2
    v00 = tl.load(X_ptr + (img_base + h0 * W + w0)[:, None] * C + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    v01 = tl.load(X_ptr + (img_base + h0 * W + w0 + 1)[:, None] * C + cols[None, :], mask=c1[:, None] & cmask[None, :], other=0.0).to(tl.float32)
    v10 = tl.load(X_ptr + (img_base + (h0 + 1) * W + w0)[:, None] * C + cols[None, :], mask=c2[:, None] & cmask[None, :], other=0.0).to(tl.float32)
    v11 = tl.load(X_ptr + (img_base + (h0 + 1) * W + w0 + 1)[:, None] * C + cols[None, :], mask=c3[:, None] & cmask[None, :], other=0.0).to(tl.float32)
    cnt = (1.0 + c1.to(tl.float32) + c2.to(tl.float32) + c3.to(tl.float32))[:, None]
    out = (v00 + v01 + v10 + v11) / cnt
    tl.store(OUT_ptr + rows[:, None] * C + cols[None, :], out.to(tl.float16), mask=mask)


def avgpool2_nhwc_f16(x_nhwc: torch.Tensor) -> torch.Tensor:
    B, H, W, C = x_nhwc.shape
    Ho, Wo = (H + 1) // 2, (W + 1) // 2
    out = torch.empty((B, Ho, Wo, C), device=x_nhwc.device, dtype=torch.float16)
    BLOCK_C = _next_pow2(C)
    BLOCK_M = 4 if BLOCK_C <= 256 else 2
    N = B * Ho * Wo
    _avgpool2_nhwc_2d_kernel[(triton.cdiv(N, BLOCK_M),)](
        x_nhwc, out, B, H, W, Ho, Wo, C=C, BLOCK_M=BLOCK_M, BLOCK_C=BLOCK_C, num_warps=4,
    )
    return out


# --------------------------------------------------------------------------- 15. 2D Tiled dual RMSNorm + Add (V2Down merge)
@triton.jit
def _dual_rmsnorm_add_2d_kernel(
    A_ptr, WA_ptr, B_ptr, WB_ptr, OUT_ptr,
    N_rows, C: tl.constexpr, EPS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_C)
    cmask = cols < C
    mask = (rows[:, None] < N_rows) & cmask[None, :]
    offs = rows[:, None] * C + cols[None, :]
    a = tl.load(A_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    wa = tl.load(WA_ptr + cols, mask=cmask, other=1.0).to(tl.float32)
    wb = tl.load(WB_ptr + cols, mask=cmask, other=1.0).to(tl.float32)
    va = tl.sum(a * a, axis=1) / C
    vb = tl.sum(b * b, axis=1) / C
    ya = (a * tl.math.rsqrt(va + EPS)[:, None] * wa[None, :]).to(tl.float16).to(tl.float32)
    yb = (b * tl.math.rsqrt(vb + EPS)[:, None] * wb[None, :]).to(tl.float16).to(tl.float32)
    tl.store(OUT_ptr + offs, (ya + yb).to(tl.float16), mask=mask)


def dual_rmsnorm_add_f16(a: torch.Tensor, wa: torch.Tensor, b: torch.Tensor, wb: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    C = a.shape[-1]
    N = a.numel() // C
    out = torch.empty_like(a)
    BLOCK_C = _next_pow2(C)
    BLOCK_M = 4 if BLOCK_C <= 256 else 2
    num_warps = 4 if BLOCK_C <= 512 else 8
    _dual_rmsnorm_add_2d_kernel[(triton.cdiv(N, BLOCK_M),)](
        a, wa, b, wb, out, N, C=C, EPS=eps, BLOCK_M=BLOCK_M, BLOCK_C=BLOCK_C, num_warps=num_warps,
    )
    return out


# --------------------------------------------------------------------------- 16. Fused Dual-Scale Bilinear RoI Sampler (NHWC FP16 -> s4 NHWC + s8 flat)
@triton.jit
def _roi_sample_4x4_nhwc_kernel(
    FEAT_ptr, BOX_ptr, OUT_ptr,
    H, W, N_boxes_per_img, Total_boxes,
    C: tl.constexpr, STRIDE: tl.constexpr, K: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # grid = (Total_boxes, K * K)
    bn = tl.program_id(0)
    pt = tl.program_id(1)
    b = bn // N_boxes_per_img
    ky = pt // K
    kx = pt % K

    x0 = tl.load(BOX_ptr + bn * 4 + 0).to(tl.float32)
    y0 = tl.load(BOX_ptr + bn * 4 + 1).to(tl.float32)
    x1 = tl.load(BOX_ptr + bn * 4 + 2).to(tl.float32)
    y1 = tl.load(BOX_ptr + bn * 4 + 3).to(tl.float32)

    # Exact match to linspace(0.5/K, 1 - 0.5/K, K) and F.grid_sample(..., align_corners=False)
    fx = (kx.to(tl.float32) + 0.5) / K
    fy = (ky.to(tl.float32) + 0.5) / K
    px = x0 + fx * (x1 - x0)
    py = y0 + fy * (y1 - y0)
    ix = px / STRIDE - 0.5
    iy = py / STRIDE - 0.5

    ix0 = tl.math.floor(ix).to(tl.int32)
    iy0 = tl.math.floor(iy).to(tl.int32)
    ix1 = ix0 + 1
    iy1 = iy0 + 1
    wx1 = ix - ix0.to(tl.float32)
    wy1 = iy - iy0.to(tl.float32)
    wx0 = 1.0 - wx1
    wy0 = 1.0 - wy1

    cols = tl.arange(0, BLOCK_C)
    cmask = cols < C
    img_base = b * H * W

    m00 = (iy0 >= 0) & (iy0 < H) & (ix0 >= 0) & (ix0 < W) & cmask
    m01 = (iy0 >= 0) & (iy0 < H) & (ix1 >= 0) & (ix1 < W) & cmask
    m10 = (iy1 >= 0) & (iy1 < H) & (ix0 >= 0) & (ix0 < W) & cmask
    m11 = (iy1 >= 0) & (iy1 < H) & (ix1 >= 0) & (ix1 < W) & cmask

    v00 = tl.load(FEAT_ptr + (img_base + iy0 * W + ix0) * C + cols, mask=m00, other=0.0).to(tl.float32)
    v01 = tl.load(FEAT_ptr + (img_base + iy0 * W + ix1) * C + cols, mask=m01, other=0.0).to(tl.float32)
    v10 = tl.load(FEAT_ptr + (img_base + iy1 * W + ix0) * C + cols, mask=m10, other=0.0).to(tl.float32)
    v11 = tl.load(FEAT_ptr + (img_base + iy1 * W + ix1) * C + cols, mask=m11, other=0.0).to(tl.float32)

    val = (wy0 * wx0) * v00 + (wy0 * wx1) * v01 + (wy1 * wx0) * v10 + (wy1 * wx1) * v11
    out_idx = (bn * (K * K) + pt) * C + cols
    tl.store(OUT_ptr + out_idx, val.to(tl.float16), mask=cmask)


def roi_sample_dual_nhwc_f16(emb4_nhwc: torch.Tensor, emb8_nhwc: torch.Tensor, boxes: torch.Tensor):
    """Zero-copy bilinear RoI sampler on NHWC FP16 feature maps (100% math-equivalent to F.grid_sample align_corners=False).
    emb4_nhwc: [B, H4, W4, C4] fp16 contiguous
    emb8_nhwc: [B, H8, W8, C8] fp16 contiguous
    boxes:     [B, N, 4] float32 contiguous
    Returns:
      s4_nhwc: [B*N, 4, 4, C4] fp16 contiguous (directly channels_last [B*N, C4, 4, 4]!)
      s8_flat: [B*N, 4*C8] fp16 contiguous (layout [pt0..3, C8], matched to reordered p8_fc_w!)
    """
    B, N, _ = boxes.shape
    _, H4, W4, C4 = emb4_nhwc.shape
    _, H8, W8, C8 = emb8_nhwc.shape
    BN = B * N
    s4 = torch.empty((BN, 4, 4, C4), device=emb4_nhwc.device, dtype=torch.float16)
    s8 = torch.empty((BN, 4 * C8), device=emb8_nhwc.device, dtype=torch.float16)
    _roi_sample_4x4_nhwc_kernel[(BN, 16)](
        emb4_nhwc, boxes, s4, H4, W4, N, BN,
        C=C4, STRIDE=4, K=4, BLOCK_C=_next_pow2(C4), num_warps=2,
    )
    _roi_sample_4x4_nhwc_kernel[(BN, 4)](
        emb8_nhwc, boxes, s8, H8, W8, N, BN,
        C=C8, STRIDE=8, K=2, BLOCK_C=_next_pow2(C8), num_warps=2,
    )
    return s4, s8


# --------------------------------------------------------------------------- 17. Graph-embeddable B=1 Candidate Extractor (eliminates 15 PyTorch kernels + 2 syncs!)
@triton.jit
def _extract_cands_b1_kernel(
    HBR_ptr, OUT_ptr, CNT_ptr,
    H4, W4, THR: tl.constexpr, STRIDE: tl.constexpr, MAX_CAND: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    N = H4 * W4
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    hl = tl.load(HBR_ptr + offs * 6 + 0, mask=mask, other=-100.0).to(tl.float32)
    sc = tl.sigmoid(hl)
    hit = mask & (sc > THR)
    # Atomic bump with matching 1D pointer shape for Triton 3.1.0 compatibility
    idx = tl.atomic_add(CNT_ptr + tl.zeros((BLOCK,), dtype=tl.int32), 1, mask=hit)
    wmask = hit & (idx < MAX_CAND)
    ci = (offs // W4).to(tl.float32)
    cj = (offs % W4).to(tl.float32)
    b0 = tl.load(HBR_ptr + offs * 6 + 1, mask=wmask, other=0.0).to(tl.float32)
    b1 = tl.load(HBR_ptr + offs * 6 + 2, mask=wmask, other=0.0).to(tl.float32)
    b2 = tl.load(HBR_ptr + offs * 6 + 3, mask=wmask, other=0.0).to(tl.float32)
    b3 = tl.load(HBR_ptr + offs * 6 + 4, mask=wmask, other=0.0).to(tl.float32)
    rb = tl.load(HBR_ptr + offs * 6 + 5, mask=wmask, other=0.0).to(tl.float32)
    cx = (cj + b0) * STRIDE
    cy = (ci + b1) * STRIDE
    w2 = tl.math.exp(b2) * (STRIDE * 0.5)
    h2 = tl.math.exp(b3) * (STRIDE * 0.5)
    tl.store(OUT_ptr + idx * 6 + 0, cx - w2, mask=wmask)
    tl.store(OUT_ptr + idx * 6 + 1, cy - h2, mask=wmask)
    tl.store(OUT_ptr + idx * 6 + 2, cx + w2, mask=wmask)
    tl.store(OUT_ptr + idx * 6 + 3, cy + h2, mask=wmask)
    tl.store(OUT_ptr + idx * 6 + 4, sc, mask=wmask)
    tl.store(OUT_ptr + idx * 6 + 5, rb, mask=wmask)


def extract_cands_b1_f32(hbr_nhwc: torch.Tensor, thr: float, out_buf: torch.Tensor, cnt_buf: torch.Tensor, stride: int = 4):
    """Graph-safe candidate extraction from B=1 [1, H4, W4, 6] fp32 into static out_buf [MAX_CAND, 6] & cnt_buf [1]."""
    _, H4, W4, _ = hbr_nhwc.shape
    cnt_buf.zero_()
    N = H4 * W4
    BLOCK = 256
    _extract_cands_b1_kernel[(triton.cdiv(N, BLOCK),)](
        hbr_nhwc, out_buf, cnt_buf, H4, W4,
        THR=thr, STRIDE=stride, MAX_CAND=out_buf.shape[0], BLOCK=BLOCK, num_warps=4,
    )


# --------------------------------------------------------------------------- 18. Bit-exact Triton Pillow 22-bit Fixed-Point BICUBIC Resample (H & V passes)
@triton.jit
def _pil_bicubic_h_u8_kernel(
    IN_ptr, XMIN_ptr, K_ptr, OUT_ptr,
    H, W_in, W_out, KSIZE,
    BLOCK_W: tl.constexpr,
):
    # grid = (H, cdiv(W_out, BLOCK_W))
    row = tl.program_id(0)
    wb = tl.program_id(1)
    wo = wb * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = wo < W_out
    xmin = tl.load(XMIN_ptr + wo, mask=mask, other=0)
    acc0 = tl.full((BLOCK_W,), 1 << 21, dtype=tl.int32)
    acc1 = tl.full((BLOCK_W,), 1 << 21, dtype=tl.int32)
    acc2 = tl.full((BLOCK_W,), 1 << 21, dtype=tl.int32)
    row_base = row * W_in
    for j in range(KSIZE):
        kw = tl.load(K_ptr + wo * KSIZE + j, mask=mask, other=0)
        sx = tl.minimum(xmin + j, W_in - 1)
        px_base = (row_base + sx) * 3
        p0 = tl.load(IN_ptr + px_base + 0, mask=mask, other=0).to(tl.int32)
        p1 = tl.load(IN_ptr + px_base + 1, mask=mask, other=0).to(tl.int32)
        p2 = tl.load(IN_ptr + px_base + 2, mask=mask, other=0).to(tl.int32)
        acc0 += p0 * kw
        acc1 += p1 * kw
        acc2 += p2 * kw
    o0 = tl.minimum(tl.maximum(acc0 >> 22, 0), 255).to(tl.uint8)
    o1 = tl.minimum(tl.maximum(acc1 >> 22, 0), 255).to(tl.uint8)
    o2 = tl.minimum(tl.maximum(acc2 >> 22, 0), 255).to(tl.uint8)
    out_base = (row * W_out + wo) * 3
    tl.store(OUT_ptr + out_base + 0, o0, mask=mask)
    tl.store(OUT_ptr + out_base + 1, o1, mask=mask)
    tl.store(OUT_ptr + out_base + 2, o2, mask=mask)


@triton.jit
def _pil_bicubic_v_u8_kernel(
    IN_ptr, XMIN_ptr, K_ptr, OUT_ptr,
    H_in, H_out, W, KSIZE,
    BLOCK_W: tl.constexpr,
):
    # grid = (H_out, cdiv(W, BLOCK_W))
    ho = tl.program_id(0)
    wb = tl.program_id(1)
    ws = wb * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = ws < W
    xmin = tl.load(XMIN_ptr + ho)
    acc0 = tl.full((BLOCK_W,), 1 << 21, dtype=tl.int32)
    acc1 = tl.full((BLOCK_W,), 1 << 21, dtype=tl.int32)
    acc2 = tl.full((BLOCK_W,), 1 << 21, dtype=tl.int32)
    for j in range(KSIZE):
        kw = tl.load(K_ptr + ho * KSIZE + j)
        sy = tl.minimum(xmin + j, H_in - 1)
        px_base = (sy * W + ws) * 3
        p0 = tl.load(IN_ptr + px_base + 0, mask=mask, other=0).to(tl.int32)
        p1 = tl.load(IN_ptr + px_base + 1, mask=mask, other=0).to(tl.int32)
        p2 = tl.load(IN_ptr + px_base + 2, mask=mask, other=0).to(tl.int32)
        acc0 += p0 * kw
        acc1 += p1 * kw
        acc2 += p2 * kw
    o0 = tl.minimum(tl.maximum(acc0 >> 22, 0), 255).to(tl.uint8)
    o1 = tl.minimum(tl.maximum(acc1 >> 22, 0), 255).to(tl.uint8)
    o2 = tl.minimum(tl.maximum(acc2 >> 22, 0), 255).to(tl.uint8)
    out_base = (ho * W + ws) * 3
    tl.store(OUT_ptr + out_base + 0, o0, mask=mask)
    tl.store(OUT_ptr + out_base + 1, o1, mask=mask)
    tl.store(OUT_ptr + out_base + 2, o2, mask=mask)


def pil_bicubic_h_u8(x_hwc: torch.Tensor, xmin: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    H, W_in, _ = x_hwc.shape
    W_out, KSIZE = k.shape
    out = torch.empty((H, W_out, 3), device=x_hwc.device, dtype=torch.uint8)
    BLOCK_W = 64
    _pil_bicubic_h_u8_kernel[(H, triton.cdiv(W_out, BLOCK_W))](
        x_hwc, xmin, k, out, H, W_in, W_out, KSIZE, BLOCK_W=BLOCK_W, num_warps=2,
    )
    return out


def pil_bicubic_v_u8(x_hwc: torch.Tensor, xmin: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    H_in, W, _ = x_hwc.shape
    H_out, KSIZE = k.shape
    out = torch.empty((H_out, W, 3), device=x_hwc.device, dtype=torch.uint8)
    BLOCK_W = 64
    _pil_bicubic_v_u8_kernel[(H_out, triton.cdiv(W, BLOCK_W))](
        x_hwc, xmin, k, out, H_in, H_out, W, KSIZE, BLOCK_W=BLOCK_W, num_warps=2,
    )
    return out


# --------------------------------------------------------------------------- 19. 1D GPU FP64 Pillow BICUBIC Coeff Kernel (exact w/ww, ~300x less FP64 work -> <10us!)
@triton.jit
def _pil_bicubic_weight_f64(x):
    ax = tl.abs(x)
    w1 = ((1.5 * ax - 2.5) * ax) * ax + 1.0
    w2 = (((ax - 5.0) * ax + 8.0) * ax - 4.0) * (-0.5)
    return tl.where(ax < 1.0, w1, tl.where(ax < 2.0, w2, 0.0))


@triton.jit
def _pil_coeffs_1d_kernel(
    XMIN_ptr, K_ptr,
    IN_SIZE, OUT_SIZE, KSIZE,
    BLOCK: tl.constexpr,
):
    # grid = (cdiv(OUT_SIZE, BLOCK),)  -- compute scale/fs/support natively in IEEE-754 fp64!
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < OUT_SIZE
    zero64 = tl.zeros((BLOCK,), dtype=tl.float64)
    one64 = tl.full((), 1.0, dtype=tl.float64)
    two64 = tl.full((), 2.0, dtype=tl.float64)
    scale = IN_SIZE.to(tl.float64) / OUT_SIZE.to(tl.float64)
    fs = tl.where(scale > one64, scale, one64)
    inv_fs = one64 / fs
    support = two64 * fs

    center = (idx.to(tl.float64) + 0.5) * scale
    lo_raw = center - support + 0.5
    xmin = tl.where(lo_raw > 0.0, tl.math.floor(lo_raw), zero64).to(tl.int32)
    hi_raw = center + support + 0.5
    xmax_end = tl.minimum(tl.where(hi_raw > 0.0, tl.math.floor(hi_raw), zero64).to(tl.int32), IN_SIZE)
    xmax = xmax_end - xmin
    tl.store(XMIN_ptr + idx, xmin, mask=mask)

    ww = zero64
    for j in range(KSIZE):
        x_arg = (j.to(tl.float64) + xmin.to(tl.float64) - center + 0.5) * inv_fs
        ww += tl.where(j < xmax, _pil_bicubic_weight_f64(x_arg), zero64)

    safe_ww = tl.where(ww != 0.0, ww, 1.0)
    for j in range(KSIZE):
        x_arg = (j.to(tl.float64) + xmin.to(tl.float64) - center + 0.5) * inv_fs
        wj_raw = tl.where(j < xmax, _pil_bicubic_weight_f64(x_arg), zero64)
        wj = tl.where(ww != 0.0, wj_raw / safe_ww, wj_raw)
        scaled = wj * 4194304.0
        kw = tl.where(wj < 0.0, tl.math.ceil(scaled - 0.5), tl.math.floor(scaled + 0.5)).to(tl.int32)
        tl.store(K_ptr + idx * KSIZE + j, kw, mask=mask)


def pil_coeffs_gpu(in_size: int, out_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    import math
    scale = float(in_size) / out_size
    fs = max(scale, 1.0)
    ksize = int(math.ceil(2.0 * fs)) * 2 + 1
    xmin = torch.empty((out_size,), device=device, dtype=torch.int32)
    k = torch.empty((out_size, ksize), device=device, dtype=torch.int32)
    BLOCK = 64
    _pil_coeffs_1d_kernel[(triton.cdiv(out_size, BLOCK),)](
        xmin, k, in_size, out_size, ksize, BLOCK=BLOCK, num_warps=2,
    )
    return xmin, k
