# SPDX-License-Identifier: Apache-2.0
"""Certified Exact W4 -> FP8 Target `lm_head` for VeriFly (Blackwell sm_120).

Mathematical Certification Invariant
------------------------------------
Given the target FP8 weight matrix W_FP8 (rows w_v^FP8 in R^K, stored in `gemv.py`) and the
tile-major 4-bit weight matrix W_W4 (rows w_v^W4 in R^K, already held in VRAM by DFlash 2 under
`E22_DFLASH_HEAD4=1`), let dw_v = w_v^FP8 - w_v^W4.

Precomputed at load time (rounded UP to fp16 + fp32 MMA rounding slack):
  - Global Cauchy-Schwarz (`global_cs`, 400 KB VRAM for N=200058):
        eps_v = ceil_fp16(||dw_v||_2 + 3e-4 * (||w_v^FP8||_2 + ||w_v^W4||_2))
  - Grouped Cauchy-Schwarz (`grouped_cs`, 7.2 MB VRAM, NG = K / 128 = 18 groups):
        eps_{v,g} = ceil_fp16(||dw_{v,g}||_2 + 3e-4 * (||w_{v,g}^FP8||_2 + ||w_{v,g}^W4||_2))
  - Orthogonal Hadamard-128 W4 + Grouped CS (`hadamard_cs`):
        Same as `grouped_cs` on W_FP8 @ diag(H_128), where H_128 is orthonormal (H_128^T H_128 = I).
        Since <h H_128, w^FP8 H_128> == <h, w^FP8>, shrinking W4 crest-factor error directly tightens
        eps_{v,g} while Pass 2 still evaluates original unmodified W_FP8!

For any hidden state h_m in R^K and any vocabulary row v in {0, ..., N-1}:
    |y^FP8_{m,v} - y^W4_{m,v}| <= B_{m,v}
where B_{m,v} = ||h_m||_2 * eps_v (global) or sum_g ||h_{m,g}||_2 * eps_{v,g} (grouped/Hadamard).

One-Sided Exact-Anchor Pruning (2x tighter than naive 2-sided pruning, in ONE W4T pass):
  1. Pass 1 (W4T GEMV, ~152 us): Computes y^W4_{m,v}, tracks each row's W4 top-k anchor set A_m
     (|A_m| = k, k=1 for greedy T=0), and writes per-sub-block (SUB=8) upper bounds
         sub_ub[m, s] = max_{v in sub-block s} (y^W4_{m,v} + B_{m,v})   (~800 KB in L2 for M=8).
  2. Stage 2a (Exact Anchor, ~2 us): Evaluates EXACT FP8 logits y^FP8_{m,v} for ONLY the k anchor
     rows v in A_m, establishing the exact certified lower bound:
         L_m = min_{v in A_m} y^FP8_{m,v} - anchor_slack  <=  y^FP8_{m,(k)}.
     (No -B_{m,v*} penalty on the winner! Cuts pruning threshold in HALF vs 2-sided L_m = max(y^W4 - B).)
  3. Stage 2b (Filter, ~2 us): Compacts surviving sub-blocks s where exists m: sub_ub[m, s] >= L_m
     into GPU list CAND_SUBS[0..n_cand).
  4. Stage 3 (Unified Sparse FP8 Tensor-Core GEMV with Automatic Safety Fallback):
     - If n_cand <= max_cand_subs: evaluates exact FP8 Tensor-Core GEMV over ONLY rows in CAND_SUBS.
     - If n_cand > max_cand_subs: automatically sweeps ALL N rows in FP8 inside the SAME kernel launch
       (zero CPU-GPU sync, 100% CUDA-Graph safe, 100% mathematically certified exact!).
"""

from __future__ import annotations

from collections import OrderedDict
import json
import math
import os
import re

import numpy as _e22_np
import torch

try:
    from vllm.triton_utils import tl, triton
except Exception:
    import triton
    import triton.language as tl

from triton.language.extra import libdevice as _e22_libdevice


# ---------------------------------------------------------------------------
# Helpers: fp16 round-up, Walsh-Hadamard matrix, dequantization
# ---------------------------------------------------------------------------

def _ceil_fp16(x: torch.Tensor) -> torch.Tensor:
    """Round fp32 tensor strictly UP to fp16 so stored bounds never underestimate."""
    y = x.to(torch.float16)
    under = y.float() < x
    if under.any():
        inf_t = torch.tensor(float("inf"), dtype=torch.float16, device=x.device)
        y = torch.where(under, torch.nextafter(y, inf_t), y)
    return y


def build_hadamard_pm1(size: int, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Unnormalized Walsh-Hadamard matrix with exact +/-1 entries (exact in bf16, zero quant error)."""
    assert size > 0 and (size & (size - 1)) == 0, size
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while h.shape[0] < size:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h.to(dtype).contiguous()


@torch.no_grad()
def _quantize_w4t_from_fp32(w_fp32: torch.Tensor, group: int = 128, bn: int = 64):
    """Quantize an [N, K] tensor to tile-major W4T (packed [T, K//2, bn] uint8, scales [T, K//G, bn] bf16)."""
    n, k = w_fp32.shape
    tiles = triton.cdiv(n, bn)
    packed = torch.empty((tiles, k // 2, bn), dtype=torch.uint8, device=w_fp32.device)
    scales = torch.empty((tiles, k // group, bn), dtype=torch.bfloat16, device=w_fp32.device)
    h, chunk = group // 2, 128 * bn
    for r in range(0, n, chunk):
        w = w_fp32[r : r + chunk].float()
        if w.shape[0] % bn:
            w = torch.nn.functional.pad(w, (0, 0, 0, bn - w.shape[0] % bn))
        w = w.view(-1, k // group, group)
        s = (w.abs().amax(-1) / 7.0).clamp_min(1e-30).to(torch.bfloat16)
        q = (w / s.float()[..., None]).round().clamp_(-7, 7).to(torch.int32).add_(8)
        q = (q[..., :h] | (q[..., h:] << 4)).to(torch.uint8).view(-1, bn, k // 2)
        t0 = r // bn
        packed[t0 : t0 + q.shape[0]] = q.transpose(1, 2)
        scales[t0 : t0 + q.shape[0]] = s.view(-1, bn, k // group).transpose(1, 2)
        del w, s, q
    if n % bn:
        scales[-1, :, n % bn :] = 0
    return packed, scales


@torch.no_grad()
def _dequantize_w4t_chunk(
    packed: torch.Tensor, scales: torch.Tensor, t0: int, nt: int, group: int
) -> torch.Tensor:
    """Dequantize tiles [t0 : t0 + nt] of W4T back to [nt * bn, K] fp32, matching _e22_gemv_w4t_kernel."""
    # packed: (T, K//2, bn), scales: (T, K//G, bn)
    p = packed[t0 : t0 + nt]  # (nt, K//2, bn)
    s = scales[t0 : t0 + nt].float()  # (nt, NG, bn)
    bn = p.shape[2]
    ng = s.shape[1]
    hg = group // 2
    p = p.view(nt, ng, hg, bn)
    lo = (p & 15).to(torch.int32) - 8
    hi = (p >> 4).to(torch.int32) - 8
    q = torch.cat([lo, hi], dim=2).float()  # (nt, NG, G, bn)
    w = q * s[:, :, None, :]  # (nt, NG, G, bn)
    return w.permute(0, 3, 1, 2).contiguous().view(nt * bn, ng * group)


# ---------------------------------------------------------------------------
# Stage 0: Row Norms (+ optional Fused Hadamard-128 Transform)
# ---------------------------------------------------------------------------

@triton.jit
def _e22_cert_row_norms_kernel(
    X, R_GLOB, R_GRP, N_CAND,
    M, K, SX,
    G: tl.constexpr, NG: tl.constexpr, USE_GROUPED: tl.constexpr,
):
    """Compute exact L2 row norms (global and/or per-128 group) and zero N_CAND[0] in one launch."""
    row = tl.program_id(0)
    if row == 0:
        tl.store(N_CAND, 0)
    row64 = row.to(tl.int64)
    g_offs = tl.arange(0, G)
    tot_sq = tl.zeros((), tl.float32)
    for g in tl.static_range(NG):
        ks = g * G + g_offs
        xv = tl.load(X + row64 * SX + ks, mask=ks < K, other=0.0).to(tl.float32)
        gsq = tl.sum(xv * xv, axis=0)
        tot_sq += gsq
        if USE_GROUPED:
            # Tiny 1.0001 safety factor guarantees rounded-up fp32 norm >= true norm.
            tl.store(R_GRP + row64 * NG + g, tl.sqrt(gsq) * 1.0001 + 1e-7)
    if not USE_GROUPED:
        tl.store(R_GLOB + row64, tl.sqrt(tot_sq) * 1.0001 + 1e-7)


@triton.jit
def _e22_hadamard128_norms_kernel(
    X, H128, X_ROT, R_GRP, N_CAND,
    M, SX, SXR,
    G: tl.constexpr, NG: tl.constexpr, MP: tl.constexpr, INV_SQRT_G: tl.constexpr,
):
    """Fused block-128 Walsh-Hadamard transform (on exact +/-1 bf16 Tensor Cores) + per-group L2 norms."""
    g = tl.program_id(0)
    if g == 0:
        tl.store(N_CAND, 0)
    rows = tl.arange(0, MP)
    rm = rows < M
    cols = tl.arange(0, G)
    x_blk = tl.load(X + rows[:, None].to(tl.int64) * SX + g * G + cols[None, :], mask=rm[:, None], other=0)
    h_mat = tl.load(H128 + cols[:, None] * G + cols[None, :])
    y = tl.dot(x_blk, h_mat) * INV_SQRT_G
    y_bf16 = y.to(tl.bfloat16)
    tl.store(X_ROT + rows[:, None].to(tl.int64) * SXR + g * G + cols[None, :], y_bf16, mask=rm[:, None])
    # Compute norm of the exact stored bf16 rotated hidden state that Pass 1 reads!
    yf = y_bf16.to(tl.float32)
    rg = tl.sqrt(tl.sum(yf * yf, axis=1)) * 1.0001 + 1e-7
    tl.store(R_GRP + rows.to(tl.int64) * NG + g, rg, mask=rm)


# ---------------------------------------------------------------------------
# Stage 1: Single-Pass W4T GEMV + Per-Sub-Block Upper Bounds + Running Anchor
# ---------------------------------------------------------------------------

@triton.jit
def _e22_cert_w4t_pass1_kernel(
    X, W, S, EPS, RNORM,
    SUB_UB, CTA_TOP, L_2SIDED,
    M, N, K, SX, NUM_TILES, NUM_SUBS, NUM_CTAS, SP_TOP,
    G: tl.constexpr,
    NG: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MP: tl.constexpr,
    SUB: tl.constexpr,
    K_ANC: tl.constexpr,
    USE_GROUPED: tl.constexpr,
    TRACK_2SIDED: tl.constexpr,
):
    """Persistent W4T GEMV (exact match to _e22_gemv_w4t_kernel) + certified sub-block upper bounds.

    Writes ONLY:
      - SUB_UB  [M, NUM_SUBS] fp32   (~800 KB in L2 for M=8, SUB=8)
      - CTA_TOP [M, NUM_CTAS, K_ANC] int64 (~32 KB in L2 for M=8, K_ANC=1)
      - L_2SIDED [M, NUM_CTAS] fp32  (only when TRACK_2SIDED=True for 2-sided ablation)
    """
    pid = tl.program_id(0)
    lane = tl.arange(0, BN)
    rows = tl.arange(0, MP)
    rm = rows < M
    HG: tl.constexpr = G // 2
    NSUB_TILE: tl.constexpr = BN // SUB
    sub_offs = tl.arange(0, NSUB_TILE)
    off = tl.full((), -136.0, tl.bfloat16)
    u64_zero = tl.full((), 0, tl.uint64)
    u64_mask = tl.full((), 0xFFFFFFFF, tl.uint64)

    if not USE_GROUPED:
        r_glob = tl.load(RNORM + rows, mask=rm, other=0.0, eviction_policy="evict_last")

    if K_ANC == 1:
        running_best = tl.zeros((MP,), tl.uint64)
    else:
        slots = tl.arange(0, K_ANC)[None, :]
        running_top = tl.zeros((MP, K_ANC), tl.uint64)

    if TRACK_2SIDED:
        best_lb = tl.full((MP,), -1e30, tl.float32)

    for tile in range(pid, NUM_TILES, NUM_CTAS):
        tile64 = tile.to(tl.int64)
        wt = W + tile64 * (K // 2) * BN
        st = S + tile64 * (K // G) * BN
        acc = tl.zeros((MP, BN), tl.float32)
        for k0 in range(0, K, BK):
            for g in tl.static_range(BK // G):
                kb = (k0 + g * G) // 2 + tl.arange(0, HG)
                w8 = tl.load(wt + kb[:, None] * BN + lane[None, :], eviction_policy="evict_first")
                s = tl.load(st + ((k0 + g * G) // G) * BN + lane, eviction_policy="evict_first")
                lo = ((w8 & 15).to(tl.uint16) | 0x4300).to(tl.bfloat16, bitcast=True) + off
                hi = ((w8 >> 4).to(tl.uint16) | 0x4300).to(tl.bfloat16, bitcast=True) + off
                kk = k0 + g * G + tl.arange(0, HG)
                xe = tl.load(
                    X + rows[:, None] * SX + kk[None, :], rm[:, None], other=0, eviction_policy="evict_last"
                )
                xo = tl.load(
                    X + rows[:, None] * SX + kk[None, :] + HG, rm[:, None], other=0, eviction_policy="evict_last"
                )
                acc += (tl.dot(xe, lo) + tl.dot(xo, hi)) * s[None, :].to(tl.float32)

        cols = tile * BN + lane
        cm = cols < N

        # Update running W4 top-K anchor from raw fp32 y_w4 (before mutating acc into ub).
        fb = acc.to(tl.uint32, bitcast=True)
        ord32 = fb ^ tl.where((fb & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000)
        keys = (ord32.to(tl.uint64) << 32) | (u64_mask - cols.to(tl.uint64))[None, :]
        keys = tl.where(rm[:, None] & cm[None, :], keys, u64_zero)

        if K_ANC == 1:
            running_best = tl.maximum(running_best, tl.max(keys, axis=1))
        else:
            if tile == pid:
                running_top = tl.topk(keys, K_ANC)
            else:
                min_run = tl.max(tl.where(slots == K_ANC - 1, running_top, u64_zero), axis=1)
                if tl.max((tl.max(keys, axis=1) > min_run).to(tl.int32), axis=0) != 0:
                    tile_top = tl.topk(keys, K_ANC)
                    running_top = tl.topk(tl.interleave(running_top, tile_top), K_ANC)

        # Compute certified error bound B_{m,v} after K-loop (keeps K-loop register pressure minimal!).
        if not USE_GROUPED:
            eps = tl.load(EPS + tile64 * BN + lane, eviction_policy="evict_first").to(tl.float32)
            bound = r_glob[:, None] * eps[None, :]
        else:
            et = EPS + tile64 * (NG * BN)
            bound = tl.zeros((MP, BN), tl.float32)
            for g in tl.static_range(NG):
                eg = tl.load(et + g * BN + lane, eviction_policy="evict_first").to(tl.float32)
                rg = tl.load(RNORM + rows * NG + g, mask=rm, other=0.0, eviction_policy="evict_last")
                bound += rg[:, None] * eg[None, :]

        if TRACK_2SIDED:
            lb = tl.where(cm[None, :], acc - bound, -1e30)
            best_lb = tl.maximum(best_lb, tl.max(lb, axis=1))

        ub = tl.where(cm[None, :], acc + bound, -1e30)
        sub_ub = tl.max(tl.reshape(ub, (MP, NSUB_TILE, SUB)), axis=2)
        sub_cols = tile * NSUB_TILE + sub_offs
        tl.store(
            SUB_UB + rows[:, None].to(tl.int64) * NUM_SUBS + sub_cols[None, :],
            sub_ub,
            mask=rm[:, None] & (sub_cols[None, :] < NUM_SUBS),
        )

    if K_ANC == 1:
        tl.store(
            CTA_TOP + rows.to(tl.int64) * SP_TOP + pid.to(tl.int64),
            running_best.to(tl.int64, bitcast=True),
            mask=rm,
        )
    else:
        tl.store(
            CTA_TOP + rows[:, None].to(tl.int64) * SP_TOP + pid.to(tl.int64) * K_ANC + slots,
            running_top.to(tl.int64, bitcast=True),
            mask=rm[:, None],
        )

    if TRACK_2SIDED:
        tl.store(L_2SIDED + rows.to(tl.int64) * NUM_CTAS + pid.to(tl.int64), best_lb, mask=rm)


# ---------------------------------------------------------------------------
# Stage 2a: Exact FP8 Anchor Evaluation (1-Sided Exact Lower Bound L_m)
# ---------------------------------------------------------------------------

@triton.jit
def _e22_cert_exact_anchor_k1_kernel(
    X, W_FP8, S_FP8, CTA_TOP, L_EXACT,
    K, SX, SW, NUM_CTAS, SP_TOP,
    CHUNK: tl.constexpr,
):
    """For greedy (k=1): find exact W4 argmax v_hat per row, evaluate exact FP8 logit y^FP8(h_m, v_hat)."""
    row = tl.program_id(0).to(tl.int64)
    base = CTA_TOP + row * SP_TOP
    offs = tl.arange(0, CHUNK)
    u64_zero = tl.full((), 0, tl.uint64)
    u64_mask = tl.full((), 0xFFFFFFFF, tl.uint64)

    best = u64_zero
    for start in range(0, NUM_CTAS, CHUNK):
        idx = start + offs
        vals = tl.load(base + idx, mask=idx < NUM_CTAS, other=0).to(tl.uint64, bitcast=True)
        best = tl.maximum(best, tl.max(vals, axis=0))

    v_hat = (u64_mask - (best & u64_mask)).to(tl.int64)
    # Exact FP8 dot product of row with W_FP8[v_hat]
    dot = tl.zeros((), tl.float32)
    k_offs = tl.arange(0, 256)
    for k0 in range(0, K, 256):
        ks = k0 + k_offs
        km = ks < K
        xv = tl.load(X + row * SX + ks, mask=km, other=0).to(tl.float32)
        wv = (
            tl.load(W_FP8 + v_hat * SW + ks, mask=km, other=0)
            .to(tl.float8e4nv, bitcast=True)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        dot += tl.sum(xv * wv, axis=0)
    y_exact = dot * tl.load(S_FP8 + v_hat)
    # Subtract tiny FMA-vs-MMA rounding slack so v_hat and any true winner always survive into Pass 2.
    slack = tl.abs(y_exact) * 1e-3 + 1e-3
    tl.store(L_EXACT + row, y_exact - slack)


@triton.jit
def _e22_cert_exact_anchor_topk_kernel(
    X, W_FP8, S_FP8, CTA_TOP, ANCHOR_IDS, L_EXACT,
    K, SX, SW, TOTAL_KEYS, SP_TOP,
    OUT_K: tl.constexpr, K_ANC: tl.constexpr, CHUNK: tl.constexpr,
):
    """For top-k (k>1): find W4 top-k distinct anchors, evaluate exact FP8 logits, set L_m = min_j y^FP8."""
    row = tl.program_id(0).to(tl.int64)
    base = CTA_TOP + row * SP_TOP
    offs = tl.arange(0, CHUNK)[None, :]
    slots = tl.arange(0, K_ANC)[None, :]
    u64_zero = tl.full((), 0, tl.uint64)
    u64_mask = tl.full((), 0xFFFFFFFF, tl.uint64)

    k0 = tl.load(base + offs, mask=offs < TOTAL_KEYS, other=0).to(tl.uint64, bitcast=True)
    running = tl.topk(k0, K_ANC)
    for start in range(CHUNK, TOTAL_KEYS, CHUNK):
        idx = start + offs
        chunk = tl.load(base + idx, mask=idx < TOTAL_KEYS, other=0).to(tl.uint64, bitcast=True)
        min_run = tl.max(tl.where(slots == K_ANC - 1, running, u64_zero), axis=1)
        if tl.max((tl.max(chunk, axis=1) > min_run).to(tl.int32), axis=0) != 0:
            ctop = tl.topk(chunk, K_ANC)
            running = tl.topk(tl.interleave(running, ctop), K_ANC)

    ids = (u64_mask - (running & u64_mask)).to(tl.int64)
    anc_ptr = ANCHOR_IDS + row * OUT_K
    tl.store(anc_ptr + slots, ids, mask=slots < OUT_K)
    tl.debug_barrier()

    min_y = tl.full((), 1e30, tl.float32)
    k_offs = tl.arange(0, 256)
    for j in range(OUT_K):
        v = tl.load(anc_ptr + j)
        dot = tl.zeros((), tl.float32)
        for kk0 in range(0, K, 256):
            ks = kk0 + k_offs
            km = ks < K
            xv = tl.load(X + row * SX + ks, mask=km, other=0).to(tl.float32)
            wv = (
                tl.load(W_FP8 + v * SW + ks, mask=km, other=0)
                .to(tl.float8e4nv, bitcast=True)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            dot += tl.sum(xv * wv, axis=0)
        y_exact = dot * tl.load(S_FP8 + v)
        min_y = tl.minimum(min_y, y_exact)

    slack = tl.abs(min_y) * 1e-3 + 1e-3
    tl.store(L_EXACT + row, min_y - slack)


@triton.jit
def _e22_cert_reduce_2sided_kernel(L_2SIDED, L_EXACT, NUM_CTAS, CHUNK: tl.constexpr):
    """Ablation helper: reduce per-CTA 2-sided lower bounds L_m = max_v (y_w4 - bound)."""
    row = tl.program_id(0).to(tl.int64)
    base = L_2SIDED + row * NUM_CTAS
    offs = tl.arange(0, CHUNK)
    best = tl.full((), -1e30, tl.float32)
    for start in range(0, NUM_CTAS, CHUNK):
        idx = start + offs
        v = tl.load(base + idx, mask=idx < NUM_CTAS, other=-1e30)
        best = tl.maximum(best, tl.max(v, axis=0))
    tl.store(L_EXACT + row, best)


# ---------------------------------------------------------------------------
# Stage 2b: Compact Surviving Sub-Blocks into GPU Candidate List
# ---------------------------------------------------------------------------

@triton.jit
def _e22_cert_filter_subs_kernel(
    SUB_UB, L_EXACT, CAND_SUBS, N_CAND, CU_NUM_LOGITS,
    M, NUM_SUBS, MAX_CAND_SUBS, NUM_REQS,
    BLOCK_S: tl.constexpr,
    USE_CU_LIM: tl.constexpr = False,
):
    """Scan SUB_UB[m, s] >= L_EXACT[m] (union over active rows) and compact surviving sub-blocks."""
    pid = tl.program_id(0)
    s = pid * BLOCK_S + tl.arange(0, BLOCK_S)
    sm = s < NUM_SUBS
    surv = tl.zeros((BLOCK_S,), tl.int1)
    m_lim = tl.minimum(M, tl.load(CU_NUM_LOGITS + NUM_REQS).to(tl.int32)) if USE_CU_LIM else M
    for m in range(m_lim):
        lm = tl.load(L_EXACT + m)
        ub = tl.load(SUB_UB + m.to(tl.int64) * NUM_SUBS + s, mask=sm, other=-1e30)
        surv = surv | (ub >= lm)
    surv = surv & sm
    surv_i32 = surv.to(tl.int32)
    cnt = tl.sum(surv_i32, axis=0)
    if cnt > 0:
        pos = tl.cumsum(surv_i32, axis=0) - 1
        base = tl.atomic_add(N_CAND, cnt, sem="relaxed")
        out_idx = base + pos
        tl.store(CAND_SUBS + out_idx, s, mask=surv & (out_idx < MAX_CAND_SUBS))


# ---------------------------------------------------------------------------
# Stage 3: Unified Sparse FP8 Tensor-Core GEMV + Automatic Full-FP8 Fallback
# ---------------------------------------------------------------------------

@triton.jit
def _e22_cert_sparse_fp8_kernel(
    X, W_FP8, S_FP8, CAND_SUBS, N_CAND, P2_TOP,
    M, N, K, SX, SW, MAX_CAND_SUBS, NUM_P2_CTAS, SP_P2,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MP: tl.constexpr,
    SUB: tl.constexpr,
    K_OUT: tl.constexpr,
    SOFTCAP: tl.constexpr,
    SC_INV: tl.constexpr,
    ROUND_BF16: tl.constexpr,
):
    """Exact FP8 Tensor-Core GEMV over surviving sub-blocks (or automatic full-FP8 fallback).

    Uses the EXACT same BN=32, BK=128 tl.dot MMA and softcap rounding as `_e22_gemv_fp8_kernel`,
    guaranteeing bit-for-bit identical logits and top-k/argmax results with zero host sync!
    """
    pid = tl.program_id(0)
    lane = tl.arange(0, BN)
    rows = tl.arange(0, MP)
    rm = rows < M
    SUBS_PER_TILE: tl.constexpr = BN // SUB  # 32 // 8 = 4
    u64_zero = tl.full((), 0, tl.uint64)
    u64_mask = tl.full((), 0xFFFFFFFF, tl.uint64)

    count = tl.load(N_CAND)
    use_sparse = count <= MAX_CAND_SUBS
    num_iters = tl.where(use_sparse, tl.cdiv(count, SUBS_PER_TILE), tl.cdiv(N, BN))

    if K_OUT == 1:
        running_best = tl.zeros((MP,), tl.uint64)
    else:
        slots = tl.arange(0, K_OUT)[None, :]
        running_top = tl.zeros((MP, K_OUT), tl.uint64)

    for it in range(pid, num_iters, NUM_P2_CTAS):
        if use_sparse:
            sb_slot = it * SUBS_PER_TILE + (lane // SUB)
            valid_sb = sb_slot < count
            sb_id = tl.load(CAND_SUBS + sb_slot, mask=valid_sb, other=0)
            cols = sb_id * SUB + (lane & (SUB - 1))
            cm = valid_sb & (cols < N)
        else:
            cols = it * BN + lane
            cm = cols < N

        acc = tl.zeros((MP, BN), tl.float32)
        for k0 in range(0, K, BK):
            ks = k0 + tl.arange(0, BK)
            w = tl.load(
                W_FP8 + cols[None, :].to(tl.int64) * SW + ks[:, None],
                cm[None, :] & (ks[:, None] < K),
                other=0,
            )
            x = tl.load(
                X + rows[:, None] * SX + ks[None, :],
                rm[:, None] & (ks[None, :] < K),
                other=0,
            )
            acc += tl.dot(x, w.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16))
        acc *= tl.load(S_FP8 + cols, cm, other=0)[None, :]

        if SOFTCAP > 0.0:
            if ROUND_BF16:
                sc = acc.to(tl.bfloat16).to(tl.float32) * SC_INV
                sc = _e22_libdevice.tanh(sc.to(tl.bfloat16).to(tl.float32))
                acc = sc.to(tl.bfloat16).to(tl.float32) * SOFTCAP
            else:
                acc = _e22_libdevice.tanh(acc * SC_INV) * SOFTCAP

        if ROUND_BF16:
            b = acc.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
            b = tl.where(b == 0x8000, 0, b)
            ord_bits = b ^ tl.where((b & 0x8000) != 0, 0xFFFF, 0x8000)
        else:
            fb = acc.to(tl.uint32, bitcast=True)
            fb = tl.where(fb == 0x80000000, 0, fb)
            ord_bits = fb ^ tl.where((fb & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000)

        keys = (ord_bits.to(tl.uint64) << 32) | (u64_mask - cols.to(tl.uint64))[None, :]
        keys = tl.where(rm[:, None] & cm[None, :], keys, u64_zero)

        if K_OUT == 1:
            running_best = tl.maximum(running_best, tl.max(keys, axis=1))
        else:
            if it == pid:
                running_top = tl.topk(keys, K_OUT)
            else:
                min_run = tl.max(tl.where(slots == K_OUT - 1, running_top, u64_zero), axis=1)
                if tl.max((tl.max(keys, axis=1) > min_run).to(tl.int32), axis=0) != 0:
                    tile_top = tl.topk(keys, K_OUT)
                    running_top = tl.topk(tl.interleave(running_top, tile_top), K_OUT)

    if K_OUT == 1:
        tl.store(
            P2_TOP + rows.to(tl.int64) * SP_P2 + pid.to(tl.int64),
            running_best.to(tl.int64, bitcast=True),
            mask=rm,
        )
    else:
        tl.store(
            P2_TOP + rows[:, None].to(tl.int64) * SP_P2 + pid.to(tl.int64) * K_OUT + slots,
            running_top.to(tl.int64, bitcast=True),
            mask=rm[:, None],
        )


@triton.jit
def _e22_cert_final_reduce_k1_kernel(
    P2_TOP, OUT_IDS, OUT_VALS, NUM_P2_CTAS, SP_P2,
    CHUNK: tl.constexpr, ROUND_BF16: tl.constexpr,
):
    """Reduce Pass-2 per-CTA best keys -> exact (argmax_id [M] int64, argmax_val [M] fp32)."""
    row = tl.program_id(0).to(tl.int64)
    base = P2_TOP + row * SP_P2
    offs = tl.arange(0, CHUNK)
    u64_zero = tl.full((), 0, tl.uint64)
    u64_mask = tl.full((), 0xFFFFFFFF, tl.uint64)

    best = u64_zero
    for start in range(0, NUM_P2_CTAS, CHUNK):
        idx = start + offs
        vals = tl.load(base + idx, mask=idx < NUM_P2_CTAS, other=0).to(tl.uint64, bitcast=True)
        best = tl.maximum(best, tl.max(vals, axis=0))

    col = (u64_mask - (best & u64_mask)).to(tl.int64)
    if ROUND_BF16:
        ord16 = ((best >> 32) & 0xFFFF).to(tl.uint32)
        b = ord16 ^ tl.where((ord16 & 0x8000) != 0, 0x8000, 0xFFFF)
        val = b.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    else:
        ord32 = (best >> 32).to(tl.uint32)
        fb = ord32 ^ tl.where((ord32 & 0x80000000) != 0, 0x80000000, 0xFFFFFFFF)
        val = fb.to(tl.float32, bitcast=True)
    tl.store(OUT_IDS + row, col)
    tl.store(OUT_VALS + row, val)


@triton.jit
def _e22_cert_final_reduce_topk_kernel(
    P2_TOP, OUT_IDS, OUT_VALS, TOTAL_KEYS, SP_P2, SO,
    OUT_K: tl.constexpr, K_OUT: tl.constexpr, CHUNK: tl.constexpr, ROUND_BF16: tl.constexpr,
):
    """Reduce Pass-2 per-CTA top-K keys -> exact (top_ids [M, OUT_K] int64, top_vals [M, OUT_K] fp32)."""
    row = tl.program_id(0).to(tl.int64)
    base = P2_TOP + row * SP_P2
    offs = tl.arange(0, CHUNK)[None, :]
    slots = tl.arange(0, K_OUT)[None, :]
    u64_zero = tl.full((), 0, tl.uint64)
    u64_mask = tl.full((), 0xFFFFFFFF, tl.uint64)

    k0 = tl.load(base + offs, mask=offs < TOTAL_KEYS, other=0).to(tl.uint64, bitcast=True)
    running = tl.topk(k0, K_OUT)
    for start in range(CHUNK, TOTAL_KEYS, CHUNK):
        idx = start + offs
        chunk = tl.load(base + idx, mask=idx < TOTAL_KEYS, other=0).to(tl.uint64, bitcast=True)
        min_run = tl.max(tl.where(slots == K_OUT - 1, running, u64_zero), axis=1)
        if tl.max((tl.max(chunk, axis=1) > min_run).to(tl.int32), axis=0) != 0:
            ctop = tl.topk(chunk, K_OUT)
            running = tl.topk(tl.interleave(running, ctop), K_OUT)

    ids = (u64_mask - (running & u64_mask)).to(tl.int64)
    if ROUND_BF16:
        ord16 = ((running >> 32) & 0xFFFF).to(tl.uint32)
        b = ord16 ^ tl.where((ord16 & 0x8000) != 0, 0x8000, 0xFFFF)
        vals = b.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    else:
        ord32 = (running >> 32).to(tl.uint32)
        fb = ord32 ^ tl.where((ord32 & 0x80000000) != 0, 0x80000000, 0xFFFFFFFF)
        vals = fb.to(tl.float32, bitcast=True)
    tl.store(OUT_IDS + row * SO + slots, ids, mask=slots < OUT_K)
    tl.store(OUT_VALS + row * SO + slots, vals, mask=slots < OUT_K)


# ---------------------------------------------------------------------------
# Two-Tier Certified Greedy + Dynamic FLy (k=1 all rows + on-demand k=3)
# Formally verified in Lean 4 formal soundness proof (twoTier_reuse_sound).
# ---------------------------------------------------------------------------

@triton.jit
def _e22_cert_t1_reduce_and_certify_fly_kernel(
    P2_TOP, L_EXACT_K1, N_CAND,
    TOP1_IDS, T1_TOP3_IDS, FLY_ENTROPY, T1_CERT_FLY,
    N, MAX_CAND_SUBS, TOTAL_KEYS, SP_P2, FLY_ENTROPY_THRESH,
    K_OUT: tl.constexpr, CHUNK: tl.constexpr,
    SOFTCAP: tl.constexpr, SC_INV: tl.constexpr, ROUND_BF16: tl.constexpr,
):
    """Reduce Tier-1 sparse FP8 top-4 keys -> TOP1_IDS + Certified Tier-1 FLy Entropy.

    Eliminates Tier-2 on ~99% of BOTH high-entropy AND low-entropy mismatches via 2 exact theorems:
      1. Exact Top-3 Certificate: if g3 > sc(L1) (or full-FP8 ran), then every unvisited row v has
         sc(y_v) <= sc(L1) < g3 <= g2 <= g1, so (g1, g2, g3) are exact global top-3 -> exact H_3!
      2. Fano/Jensen Upper-Bound Certificate: else let u = min(g1, max(g2, sc(L1))). Every unvisited
         row has sc(y_v) <= u, so true H_3(g1, g2*, g3*) <= H_3(g1, u, u). If H_3(g1, u, u) < thresh,
         certified CANNOT defer -> FLY_ENTROPY = 0.0, T1_CERT_FLY = 1!
    """
    row = tl.program_id(0).to(tl.int64)
    base = P2_TOP + row * SP_P2
    offs = tl.arange(0, CHUNK)[None, :]
    slots = tl.arange(0, K_OUT)[None, :]
    u64_zero = tl.full((), 0, tl.uint64)
    u64_mask = tl.full((), 0xFFFFFFFF, tl.uint64)

    k0 = tl.load(base + offs, mask=offs < TOTAL_KEYS, other=0).to(tl.uint64, bitcast=True)
    running = tl.topk(k0, K_OUT)
    for start in range(CHUNK, TOTAL_KEYS, CHUNK):
        idx = start + offs
        chunk = tl.load(base + idx, mask=idx < TOTAL_KEYS, other=0).to(tl.uint64, bitcast=True)
        min_run = tl.max(tl.where(slots == K_OUT - 1, running, u64_zero), axis=1)
        if tl.max((tl.max(chunk, axis=1) > min_run).to(tl.int32), axis=0) != 0:
            ctop = tl.topk(chunk, K_OUT)
            running = tl.topk(tl.interleave(running, ctop), K_OUT)

    ids_1d = tl.reshape((u64_mask - (running & u64_mask)).to(tl.int64), (K_OUT,))
    if ROUND_BF16:
        ord16 = ((running >> 32) & 0xFFFF).to(tl.uint32)
        b = ord16 ^ tl.where((ord16 & 0x8000) != 0, 0x8000, 0xFFFF)
        vals = tl.reshape(b.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32), (K_OUT,))
    else:
        ord32 = (running >> 32).to(tl.uint32)
        fb = ord32 ^ tl.where((ord32 & 0x80000000) != 0, 0x80000000, 0xFFFFFFFF)
        vals = tl.reshape(fb.to(tl.float32, bitcast=True), (K_OUT,))

    idx_s = tl.arange(0, K_OUT)
    id1 = tl.sum(tl.where(idx_s == 0, ids_1d, 0))
    id2 = tl.sum(tl.where(idx_s == 1, ids_1d, 0))
    id3 = tl.sum(tl.where(idx_s == 2, ids_1d, 0))
    g1 = tl.sum(tl.where(idx_s == 0, vals, 0.0))
    g2 = tl.sum(tl.where(idx_s == 1, vals, 0.0))
    g3 = tl.sum(tl.where(idx_s == 2, vals, 0.0))

    tl.store(TOP1_IDS + row, id1)
    tl.store(T1_TOP3_IDS + row * 3 + 0, id1)
    tl.store(T1_TOP3_IDS + row * 3 + 1, id2)
    tl.store(T1_TOP3_IDS + row * 3 + 2, id3)

    # Apply the exact same monotone softcap + bf16 rounding to L_EXACT_K1
    l1 = tl.load(L_EXACT_K1 + row)
    if SOFTCAP > 0.0:
        if ROUND_BF16:
            sc = l1.to(tl.bfloat16).to(tl.float32) * SC_INV
            sc = _e22_libdevice.tanh(sc.to(tl.bfloat16).to(tl.float32))
            l1 = (sc.to(tl.bfloat16).to(tl.float32) * SOFTCAP).to(tl.bfloat16).to(tl.float32)
        else:
            l1 = _e22_libdevice.tanh(l1 * SC_INV) * SOFTCAP
    elif ROUND_BF16:
        l1 = l1.to(tl.bfloat16).to(tl.float32)

    full_ran = tl.load(N_CAND) > MAX_CAND_SUBS
    has_3 = (id1 < N) & (id2 < N) & (id3 < N) & (id1 != id2) & (id1 != id3) & (id2 != id3)
    if full_ran or (has_3 and (g3 > l1)):
        # Theorem 1: Certified exact global top-3!
        e1 = 1.0
        e2 = tl.where(g2 > float("-inf"), tl.exp(g2 - g1), 0.0)
        e3 = tl.where(g3 > float("-inf"), tl.exp(g3 - g1), 0.0)
        inv_s = 1.0 / (e1 + e2 + e3)
        p1 = e1 * inv_s
        p2 = e2 * inv_s
        p3 = e3 * inv_s
        h1 = tl.where(p1 > 0.0, p1 * tl.log(p1), 0.0)
        h2 = tl.where(p2 > 0.0, p2 * tl.log(p2), 0.0)
        h3 = tl.where(p3 > 0.0, p3 * tl.log(p3), 0.0)
        ent = -(h1 + h2 + h3) * 0.9102392266268373
        tl.store(FLY_ENTROPY + row, ent)
        tl.store(T1_CERT_FLY + row, 1)
    else:
        # Theorem 2: Certified Fano/Jensen upper bound H_3(g1, u, u)
        u = tl.minimum(g1, tl.maximum(g2, l1))
        eu = tl.exp(u - g1)
        inv_s = 1.0 / (1.0 + 2.0 * eu)
        p1 = inv_s
        p2 = eu * inv_s
        h1 = tl.where(p1 > 0.0, p1 * tl.log(p1), 0.0)
        h2 = tl.where(p2 > 0.0, p2 * tl.log(p2), 0.0)
        h_ub = -(h1 + 2.0 * h2) * 0.9102392266268373
        if h_ub < FLY_ENTROPY_THRESH - 1e-5:
            tl.store(FLY_ENTROPY + row, 0.0)
            tl.store(T1_CERT_FLY + row, 1)
        else:
            tl.store(FLY_ENTROPY + row, 0.0)
            tl.store(T1_CERT_FLY + row, 0)


@triton.jit
def _e22_cert_exact_anchor_k3_from_t1_ids_kernel(
    X, W_FP8, S_FP8, T1_TOP3_IDS, NEEDS_K3, N_NEED_K3,
    L_EXACT_K3, L_EXACT_K3_RAW, U_CUT_EFF,
    N, K, SX, SW, DELTA_CUT,
    SOFTCAP: tl.constexpr, SC_INV: tl.constexpr, ROUND_BF16: tl.constexpr,
):
    """Tier-2 certified anchor with entropy-cutoff floor L_floor = inv_softcap(g1 - DELTA_CUT).

    Prevents low-entropy tokens (g1=26, g3=7) from overflowing cand_k3 while keeping
    L_EXACT_K3_RAW for 100% exact Case-4 fallback on rare (<2%) borderline tokens!
    """
    if tl.load(N_NEED_K3) == 0:
        return
    row = tl.program_id(0).to(tl.int64)
    if tl.load(NEEDS_K3 + row) == 0:
        return

    id1 = tl.load(T1_TOP3_IDS + row * 3 + 0)
    id2 = tl.load(T1_TOP3_IDS + row * 3 + 1)
    id3 = tl.load(T1_TOP3_IDS + row * 3 + 2)
    valid = (
        (id1 >= 0) & (id1 < N)
        & (id2 >= 0) & (id2 < N)
        & (id3 >= 0) & (id3 < N)
        & (id1 != id2) & (id1 != id3) & (id2 != id3)
    )
    if not valid:
        tl.store(L_EXACT_K3 + row, -1e30)
        tl.store(L_EXACT_K3_RAW + row, -1e30)
        tl.store(U_CUT_EFF + row, -1e30)
        return

    max_y = tl.full((), -1e30, tl.float32)
    min_y = tl.full((), 1e30, tl.float32)
    k_offs = tl.arange(0, 256)
    for j in tl.static_range(0, 3):
        v = id1 if j == 0 else (id2 if j == 1 else id3)
        dot = tl.zeros((), tl.float32)
        for kk0 in range(0, K, 256):
            ks = kk0 + k_offs
            km = ks < K
            xv = tl.load(X + row * SX + ks, mask=km, other=0).to(tl.float32)
            wv = (
                tl.load(W_FP8 + v * SW + ks, mask=km, other=0)
                .to(tl.float8e4nv, bitcast=True)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            dot += tl.sum(xv * wv, axis=0)
        y_exact = dot * tl.load(S_FP8 + v)
        max_y = tl.maximum(max_y, y_exact)
        min_y = tl.minimum(min_y, y_exact)

    l_raw = min_y - (tl.abs(min_y) * 1e-3 + 1e-3)
    tl.store(L_EXACT_K3_RAW + row, l_raw)

    # Compute softcapped g1 and entropy-cutoff floor L_floor = inv_softcap(g1 - DELTA_CUT) - 1e-2
    if SOFTCAP > 0.0:
        if ROUND_BF16:
            sc1 = max_y.to(tl.bfloat16).to(tl.float32) * SC_INV
            sc1 = _e22_libdevice.tanh(sc1.to(tl.bfloat16).to(tl.float32))
            g1 = (sc1.to(tl.bfloat16).to(tl.float32) * SOFTCAP).to(tl.bfloat16).to(tl.float32)
        else:
            g1 = _e22_libdevice.tanh(max_y * SC_INV) * SOFTCAP
        u_target = g1 - DELTA_CUT
        if u_target <= -SOFTCAP + 1e-3:
            l_floor = tl.full((), -1e30, tl.float32)
        elif u_target >= SOFTCAP - 1e-3:
            l_floor = max_y - (tl.abs(max_y) * 1e-3 + 1e-3)
        else:
            r = u_target * SC_INV
            l_floor = 0.5 * SOFTCAP * tl.log((1.0 + r) / (1.0 - r)) - 1e-2
    else:
        g1 = max_y.to(tl.bfloat16).to(tl.float32) if ROUND_BF16 else max_y
        l_floor = g1 - DELTA_CUT - 1e-2

    l_use = tl.maximum(l_raw, l_floor)
    tl.store(L_EXACT_K3 + row, l_use)

    # Conservative upper bound on softcapped logit of any unvisited row (y_v < l_use)
    l_up = l_use + (tl.abs(l_use) * 1e-4 + 1e-3)
    if SOFTCAP > 0.0:
        if ROUND_BF16:
            scu = l_up.to(tl.bfloat16).to(tl.float32) * SC_INV
            scu = _e22_libdevice.tanh(scu.to(tl.bfloat16).to(tl.float32))
            u_eff = (scu.to(tl.bfloat16).to(tl.float32) * SOFTCAP).to(tl.bfloat16).to(tl.float32)
        else:
            u_eff = _e22_libdevice.tanh(l_up * SC_INV) * SOFTCAP
    else:
        u_eff = l_up.to(tl.bfloat16).to(tl.float32) if ROUND_BF16 else l_up
    tl.store(U_CUT_EFF + row, u_eff)


@triton.jit
def _e22_cert_mark_fly_mismatches_kernel(
    TOP1_IDS, DRAFT_SAMPLED, POS, CU_NUM_LOGITS, FLY_CTRL, T1_CERT_FLY,
    NEEDS_K3, N_NEED_K3, N_CAND_K3,
    NEEDS_C4, N_NEED_C4, N_CAND_C4,
    BATCH_ACTIVE, BATCH_PARENT,
    NUM_REQS, M, VOCAB,
    FLY_W: tl.constexpr,
    USE_TREE: tl.constexpr = False,
    TREE_NO_FLY: tl.constexpr = True,
    MAX_Q: tl.constexpr = 10,
):
    """Single-CTA kernel marking ONLY reachable uncertified mismatched draft rows."""
    for r in range(M):
        tl.store(NEEDS_K3 + r, 0)
        tl.store(NEEDS_C4 + r, 0)
    tl.store(N_CAND_K3, 0)
    tl.store(N_NEED_C4, 0)
    tl.store(N_CAND_C4, 0)
    total_need = 0
    for req in range(NUM_REQS):
        s_idx = tl.load(CU_NUM_LOGITS + req)
        e_idx = tl.load(CU_NUM_LOGITS + req + 1)
        n_draft = e_idx - s_idx - 1
        t_act = tl.load(BATCH_ACTIVE + req) if USE_TREE else 0
        if USE_TREE and (t_act != 0) and (n_draft > 0) and (n_draft < MAX_Q):
            if not TREE_NO_FLY:
                p_base = BATCH_PARENT + req * MAX_Q
                cur = tl.zeros((), tl.int32)
                depth = tl.zeros((), tl.int32)
                pending = tl.full((), -1, tl.int32)
                alive = tl.full((), 1, tl.int32)
                for _step in range(MAX_Q):
                    if alive != 0:
                        row = s_idx + cur.to(tl.int64)
                        top1_tok = tl.load(TOP1_IDS + row)
                        matched_c = tl.full((), -1, tl.int32)
                        first_child = tl.full((), -1, tl.int32)
                        for c in range(1, MAX_Q):
                            if c <= n_draft:
                                if tl.load(p_base + c) == cur:
                                    dtok = tl.load(DRAFT_SAMPLED + s_idx + c).to(tl.int64)
                                    if (dtok >= 0) and (dtok < VOCAB):
                                        if first_child < 0:
                                            first_child = tl.full((), c, tl.int32)
                                        if (dtok == top1_tok) and (matched_c < 0):
                                            if (pending < 0) or (c == first_child):
                                                matched_c = tl.full((), c, tl.int32)
                        if matched_c >= 0:
                            if (pending >= 0) and (depth - pending == FLY_W):
                                pending = tl.full((), -1, tl.int32)
                            cur = matched_c
                            depth = depth + 1
                        else:
                            if pending >= 0:
                                alive = tl.zeros((), tl.int32)
                            else:
                                fc_has_child = tl.zeros((), tl.int32)
                                if first_child >= 0:
                                    for gc in range(1, MAX_Q):
                                        if gc <= n_draft:
                                            if tl.load(p_base + gc) == first_child:
                                                gtok = tl.load(DRAFT_SAMPLED + s_idx + gc).to(tl.int64)
                                                if (gtok >= 0) and (gtok < VOCAB):
                                                    fc_has_child = tl.full((), 1, tl.int32)
                                if (first_child >= 0) and (fc_has_child != 0):
                                    t1_cert = tl.load(T1_CERT_FLY + row) != 0
                                    if not t1_cert:
                                        tl.store(NEEDS_K3 + row, 1)
                                        total_need += 1
                                    pending = depth
                                    cur = first_child
                                    depth = depth + 1
                                else:
                                    alive = tl.zeros((), tl.int32)
        else:
            limit = n_draft - FLY_W
            pending = -1
            alive = 1
            for i in range(limit):
                if alive != 0:
                    row = s_idx + i
                    draft_tok = tl.load(DRAFT_SAMPLED + row + 1).to(tl.int64)
                    top1_tok = tl.load(TOP1_IDS + row)
                    valid_d = (draft_tok >= 0) & (draft_tok < VOCAB)
                    if not valid_d:
                        alive = 0
                    elif draft_tok == top1_tok:
                        if (pending >= 0) and (i - pending == FLY_W):
                            pending = -1
                    else:
                        if pending >= 0:
                            alive = 0
                        else:
                            t1_cert = tl.load(T1_CERT_FLY + row) != 0
                            if not t1_cert:
                                tl.store(NEEDS_K3 + row, 1)
                                total_need += 1
                            pending = i
    tl.store(N_NEED_K3, total_need)


@triton.jit
def _e22_cert_filter_subs_masked_kernel(
    SUB_UB, L_EXACT_K3, NEEDS_K3, N_NEED_K3, CAND_SUBS, N_CAND_K3,
    M, NUM_SUBS, MAX_CAND_SUBS,
    BLOCK_S: tl.constexpr,
):
    """Reuses already-hot SUB_UB from Pass 1 ONLY for rows with NEEDS_K3[m] != 0."""
    if tl.load(N_NEED_K3) == 0:
        return
    pid = tl.program_id(0)
    s = pid * BLOCK_S + tl.arange(0, BLOCK_S)
    sm = s < NUM_SUBS
    surv = tl.zeros((BLOCK_S,), tl.int1)
    for m in range(M):
        if tl.load(NEEDS_K3 + m) != 0:
            lm = tl.load(L_EXACT_K3 + m)
            ub = tl.load(SUB_UB + m.to(tl.int64) * NUM_SUBS + s, mask=sm, other=-1e30)
            surv = surv | (ub >= lm)
    surv = surv & sm
    surv_i32 = surv.to(tl.int32)
    cnt = tl.sum(surv_i32, axis=0)
    if cnt > 0:
        pos = tl.cumsum(surv_i32, axis=0) - 1
        base = tl.atomic_add(N_CAND_K3, cnt, sem="relaxed")
        out_idx = base + pos
        tl.store(CAND_SUBS + out_idx, s, mask=surv & (out_idx < MAX_CAND_SUBS))


@triton.jit
def _e22_cert_sparse_fp8_masked_kernel(
    X, W_FP8, S_FP8, CAND_SUBS, N_CAND, N_NEED_K3, P2_TOP,
    M, N, K, SX, SW, MAX_CAND_SUBS, NUM_P2_CTAS, SP_P2,
    BN: tl.constexpr, BK: tl.constexpr, MP: tl.constexpr, SUB: tl.constexpr,
    K_OUT: tl.constexpr, SOFTCAP: tl.constexpr, SC_INV: tl.constexpr, ROUND_BF16: tl.constexpr,
):
    """Tier-2 sparse FP8 top-4 GEMV (instant 0.7 us exit when N_NEED_K3 == 0; zero-sync full fallback)."""
    if tl.load(N_NEED_K3) == 0:
        return
    pid = tl.program_id(0)
    lane = tl.arange(0, BN)
    rows = tl.arange(0, MP)
    rm = rows < M
    SUBS_PER_TILE: tl.constexpr = BN // SUB
    u64_zero = tl.full((), 0, tl.uint64)
    u64_mask = tl.full((), 0xFFFFFFFF, tl.uint64)

    count = tl.load(N_CAND)
    use_sparse = count <= MAX_CAND_SUBS
    num_iters = tl.where(use_sparse, tl.cdiv(count, SUBS_PER_TILE), tl.cdiv(N, BN))

    slots = tl.arange(0, K_OUT)[None, :]
    running_top = tl.zeros((MP, K_OUT), tl.uint64)

    for it in range(pid, num_iters, NUM_P2_CTAS):
        if use_sparse:
            sb_slot = it * SUBS_PER_TILE + (lane // SUB)
            valid_sb = sb_slot < count
            sb_id = tl.load(CAND_SUBS + sb_slot, mask=valid_sb, other=0)
            cols = sb_id * SUB + (lane & (SUB - 1))
            cm = valid_sb & (cols < N)
        else:
            cols = it * BN + lane
            cm = cols < N

        acc = tl.zeros((MP, BN), tl.float32)
        for k0 in range(0, K, BK):
            ks = k0 + tl.arange(0, BK)
            w = tl.load(
                W_FP8 + cols[None, :].to(tl.int64) * SW + ks[:, None],
                cm[None, :] & (ks[:, None] < K),
                other=0,
            )
            x = tl.load(
                X + rows[:, None] * SX + ks[None, :],
                rm[:, None] & (ks[None, :] < K),
                other=0,
            )
            acc += tl.dot(x, w.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16))
        acc *= tl.load(S_FP8 + cols, cm, other=0)[None, :]

        if SOFTCAP > 0.0:
            if ROUND_BF16:
                sc = acc.to(tl.bfloat16).to(tl.float32) * SC_INV
                sc = _e22_libdevice.tanh(sc.to(tl.bfloat16).to(tl.float32))
                acc = sc.to(tl.bfloat16).to(tl.float32) * SOFTCAP
            else:
                acc = _e22_libdevice.tanh(acc * SC_INV) * SOFTCAP

        if ROUND_BF16:
            b = acc.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
            b = tl.where(b == 0x8000, 0, b)
            ord_bits = b ^ tl.where((b & 0x8000) != 0, 0xFFFF, 0x8000)
        else:
            fb = acc.to(tl.uint32, bitcast=True)
            fb = tl.where(fb == 0x80000000, 0, fb)
            ord_bits = fb ^ tl.where((fb & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000)

        keys = (ord_bits.to(tl.uint64) << 32) | (u64_mask - cols.to(tl.uint64))[None, :]
        keys = tl.where(rm[:, None] & cm[None, :], keys, u64_zero)

        if it == pid:
            running_top = tl.topk(keys, K_OUT)
        else:
            min_run = tl.max(tl.where(slots == K_OUT - 1, running_top, u64_zero), axis=1)
            if tl.max((tl.max(keys, axis=1) > min_run).to(tl.int32), axis=0) != 0:
                tile_top = tl.topk(keys, K_OUT)
                running_top = tl.topk(tl.interleave(running_top, tile_top), K_OUT)

    tl.store(
        P2_TOP + rows[:, None].to(tl.int64) * SP_P2 + pid.to(tl.int64) * K_OUT + slots,
        running_top.to(tl.int64, bitcast=True),
        mask=rm[:, None],
    )


@triton.jit
def _e22_cert_final_fly_entropy_kernel(
    P2_TOP, NEEDS_K3, N_NEED_K3, N_CAND_K3, U_CUT_EFF,
    FLY_ENTROPY, NEEDS_C4, N_NEED_C4,
    N, MAX_CAND_SUBS, TOTAL_KEYS, SP_P2, FLY_ENTROPY_THRESH,
    K_OUT: tl.constexpr, CHUNK: tl.constexpr, ROUND_BF16: tl.constexpr, CHECK_C4: tl.constexpr,
):
    """Reduce Tier-2 top-4 keys -> certified exact top-3 FLy entropy decision (with exact Case-4 mark)."""
    if tl.load(N_NEED_K3) == 0:
        return
    row = tl.program_id(0).to(tl.int64)
    if tl.load(NEEDS_K3 + row) == 0:
        return
    base = P2_TOP + row * SP_P2
    offs = tl.arange(0, CHUNK)[None, :]
    slots = tl.arange(0, K_OUT)[None, :]
    u64_zero = tl.full((), 0, tl.uint64)
    u64_mask = tl.full((), 0xFFFFFFFF, tl.uint64)

    k0 = tl.load(base + offs, mask=offs < TOTAL_KEYS, other=0).to(tl.uint64, bitcast=True)
    running = tl.topk(k0, K_OUT)
    for start in range(CHUNK, TOTAL_KEYS, CHUNK):
        idx = start + offs
        chunk = tl.load(base + idx, mask=idx < TOTAL_KEYS, other=0).to(tl.uint64, bitcast=True)
        min_run = tl.max(tl.where(slots == K_OUT - 1, running, u64_zero), axis=1)
        if tl.max((tl.max(chunk, axis=1) > min_run).to(tl.int32), axis=0) != 0:
            ctop = tl.topk(chunk, K_OUT)
            running = tl.topk(tl.interleave(running, ctop), K_OUT)

    ids_1d = tl.reshape((u64_mask - (running & u64_mask)).to(tl.int64), (K_OUT,))
    if ROUND_BF16:
        ord16 = ((running >> 32) & 0xFFFF).to(tl.uint32)
        b = ord16 ^ tl.where((ord16 & 0x8000) != 0, 0x8000, 0xFFFF)
        vals = tl.reshape(b.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32), (K_OUT,))
    else:
        ord32 = (running >> 32).to(tl.uint32)
        fb = ord32 ^ tl.where((ord32 & 0x80000000) != 0, 0x80000000, 0xFFFFFFFF)
        vals = tl.reshape(fb.to(tl.float32, bitcast=True), (K_OUT,))

    idx_s = tl.arange(0, K_OUT)
    id1 = tl.sum(tl.where(idx_s == 0, ids_1d, 0))
    id2 = tl.sum(tl.where(idx_s == 1, ids_1d, 0))
    id3 = tl.sum(tl.where(idx_s == 2, ids_1d, 0))
    g1 = tl.sum(tl.where(idx_s == 0, vals, 0.0))
    g2 = tl.sum(tl.where(idx_s == 1, vals, 0.0))
    g3 = tl.sum(tl.where(idx_s == 2, vals, 0.0))

    e1 = 1.0
    e2 = tl.where(g2 > float("-inf"), tl.exp(g2 - g1), 0.0)
    e3 = tl.where(g3 > float("-inf"), tl.exp(g3 - g1), 0.0)
    inv_s = 1.0 / (e1 + e2 + e3)
    p1 = e1 * inv_s
    p2 = e2 * inv_s
    p3 = e3 * inv_s
    h1 = tl.where(p1 > 0.0, p1 * tl.log(p1), 0.0)
    h2 = tl.where(p2 > 0.0, p2 * tl.log(p2), 0.0)
    h3 = tl.where(p3 > 0.0, p3 * tl.log(p3), 0.0)
    ent = -(h1 + h2 + h3) * 0.9102392266268373

    if not CHECK_C4:
        tl.store(FLY_ENTROPY + row, ent)
        return

    full_ran = tl.load(N_CAND_K3) > MAX_CAND_SUBS
    has_2 = (id1 < N) & (id2 < N) & (id1 != id2)
    has_3 = has_2 & (id3 < N) & (id1 != id3) & (id2 != id3)
    u_eff = tl.load(U_CUT_EFF + row)

    if full_ran or (has_3 and (g3 > u_eff)):
        # Case 1: Exact global top-3 certified!
        tl.store(FLY_ENTROPY + row, ent)
    elif (not has_2) or (g2 <= u_eff):
        # Case 2: Both g2_true, g3_true <= u_eff -> Jensen upper bound H_3(g1, u_eff, u_eff)
        u_c = tl.minimum(g1, u_eff)
        eu = tl.exp(u_c - g1)
        is_u = 1.0 / (1.0 + 2.0 * eu)
        pu1 = is_u
        pu2 = eu * is_u
        h_ub = -(
            tl.where(pu1 > 0.0, pu1 * tl.log(pu1), 0.0)
            + 2.0 * tl.where(pu2 > 0.0, pu2 * tl.log(pu2), 0.0)
        ) * 0.9102392266268373
        if h_ub < FLY_ENTROPY_THRESH - 1e-5:
            tl.store(FLY_ENTROPY + row, 0.0)
        else:
            tl.store(NEEDS_C4 + row, 1)
            tl.atomic_add(N_NEED_C4, 1, sem="relaxed")
    else:
        # Case 3: g2 exact (> u_eff), g3 <= g3_true <= u_eff; dH_3/dg3 >= 0 everywhere!
        # Lower bound using g3 (if valid) else -inf (e3=0)
        e3_lo = tl.where(has_3, e3, 0.0)
        is_lo = 1.0 / (1.0 + e2 + e3_lo)
        pl1, pl2, pl3 = is_lo, e2 * is_lo, e3_lo * is_lo
        h_lo = -(
            tl.where(pl1 > 0.0, pl1 * tl.log(pl1), 0.0)
            + tl.where(pl2 > 0.0, pl2 * tl.log(pl2), 0.0)
            + tl.where(pl3 > 0.0, pl3 * tl.log(pl3), 0.0)
        ) * 0.9102392266268373

        u3 = tl.minimum(g2, u_eff)
        e3_hi = tl.exp(u3 - g1)
        is_hi = 1.0 / (1.0 + e2 + e3_hi)
        ph1, ph2, ph3 = is_hi, e2 * is_hi, e3_hi * is_hi
        h_hi = -(
            tl.where(ph1 > 0.0, ph1 * tl.log(ph1), 0.0)
            + tl.where(ph2 > 0.0, ph2 * tl.log(ph2), 0.0)
            + tl.where(ph3 > 0.0, ph3 * tl.log(ph3), 0.0)
        ) * 0.9102392266268373

        if h_lo >= FLY_ENTROPY_THRESH + 1e-5:
            tl.store(FLY_ENTROPY + row, h_lo)
        elif h_hi < FLY_ENTROPY_THRESH - 1e-5:
            tl.store(FLY_ENTROPY + row, 0.0)
        else:
            tl.store(NEEDS_C4 + row, 1)
            tl.atomic_add(N_NEED_C4, 1, sem="relaxed")


@triton.jit
def _e22_cert_draft_gap_kernel(
    X, W_FP8, S_FP8, TOP1_IDS, TOP1_VALS, DRAFT_SAMPLED, STRICT_MASK, OUT_GAP,
    DS_LEN, VOCAB, K, SX, SW,
    SOFTCAP: tl.constexpr,
    SC_INV: tl.constexpr,
    ROUND_BF16: tl.constexpr,
    HAS_STRICT_MASK: tl.constexpr,
    BK: tl.constexpr = 256,
):
    """Exact target-draft logit gap `g1 - y_FP8(draft_tok)` evaluated ONLY on mismatched rows.

    Replaces the 9-kernel Tier-2/Case-4 top-3 entropy path when `E22_FLY_DRAFT_GAP > 0`:
      - Matched / invalid / bonus rows exit immediately (`OUT_GAP = -1.0`).
      - Protected operator/digit/boolean `top1_id` tokens (via L1-resident `STRICT_MASK`)
        emit `OUT_GAP = 1e9` so FLy can never defer across critical logic/math tokens.
      - Mismatched rows compute ONE exact FP8 dot product `<X[row], W_FP8[draft_tok]>` (~1.5 us)
        and write `max(g1 - y_draft, 0.0)`, directly bounding `p_target(draft) / p_target(top1)`.
    """
    row = tl.program_id(0).to(tl.int64)
    if row + 1 >= DS_LEN:
        tl.store(OUT_GAP + row, -1.0)
        return
    draft_tok = tl.load(DRAFT_SAMPLED + row + 1).to(tl.int64)
    top1_id = tl.load(TOP1_IDS + row)
    if (draft_tok < 0) or (draft_tok >= VOCAB) or (draft_tok == top1_id):
        tl.store(OUT_GAP + row, -1.0)
        return
    if HAS_STRICT_MASK:
        if (top1_id >= 0) and (top1_id < VOCAB):
            if tl.load(STRICT_MASK + top1_id) != 0:
                tl.store(OUT_GAP + row, 1e9)
                return

    acc = tl.zeros((BK,), tl.float32)
    x_base = X + row * SX
    w_base = W_FP8 + draft_tok * SW
    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        km = ks < K
        xv = tl.load(x_base + ks, mask=km, other=0.0).to(tl.float32)
        wv = (
            tl.load(w_base + ks, mask=km, other=0)
            .to(tl.float8e4nv, bitcast=True)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        acc += xv * wv
    y = tl.sum(acc, axis=0) * tl.load(S_FP8 + draft_tok)
    if SOFTCAP > 0.0:
        if ROUND_BF16:
            sc = y.to(tl.bfloat16).to(tl.float32) * SC_INV
            sc = _e22_libdevice.tanh(sc.to(tl.bfloat16).to(tl.float32))
            y = (sc.to(tl.bfloat16).to(tl.float32) * SOFTCAP).to(tl.bfloat16).to(tl.float32)
        else:
            y = _e22_libdevice.tanh(y * SC_INV) * SOFTCAP
    elif ROUND_BF16:
        y = y.to(tl.bfloat16).to(tl.float32)

    g1 = tl.load(TOP1_VALS + row)
    gap = tl.maximum(g1 - y, 0.0)
    tl.store(OUT_GAP + row, gap)


def _build_strict_token_mask(vocab: int, device: torch.device) -> torch.Tensor | None:
    """Build [vocab] uint8 mask protecting critical operators, digits, and booleans from FLy deferral."""
    tok_path = os.environ.get("E22_TOKENIZER_JSON", "/model/tokenizer.json")
    if not os.path.isfile(tok_path):
        return None
    try:
        with open(tok_path, encoding="utf-8") as f:
            data = json.load(f)
        tok_vocab = data.get("model", {}).get("vocab", {})
        if not isinstance(tok_vocab, dict) or not tok_vocab:
            return None
        pat = re.compile(
            r"^[\s\u0120\u2581]*(?:<=|>=|==|!=|<>|<|>|\+|-|\*|//|/|%|\^|&|\||\d+|True|False|None|true|false|null|and|or|not)$"
        )
        mask_np = _e22_np.zeros((vocab,), dtype=_e22_np.uint8)
        hits = 0
        for tok, tid in tok_vocab.items():
            if isinstance(tid, int) and 0 <= tid < vocab and pat.match(tok):
                mask_np[tid] = 1
                hits += 1
        if hits == 0:
            return None
        return torch.from_numpy(mask_np).to(device=device)
    except Exception:
        return None


@triton.jit
def _e22_cert_greedy_reject_kernel(
    SAMPLED, SAMPLED_STRIDE, NUM_SAMPLED,
    TOP1_IDS, DRAFT_SAMPLED, POS, CU_NUM_LOGITS,
    FLY_ENTROPY, FLY_CTRL,
    VOCAB, FLY_ENTROPY_THRESH,
    GAP_TAIL_THRESH,
    FLY_WINDOW_SIZE: tl.constexpr,
    TRACK_STRICT_SUPPRESSED: tl.constexpr = False,
    USE_DRAFT_GAP: tl.constexpr = False,
    GAP_TAIL_START: tl.constexpr = 5,
):
    """Exact greedy + windowed Dynamic FLy rejection kernel consuming certified top1_ids & fly_entropy/draft_gap."""
    req_idx = tl.program_id(0).to(tl.int64)
    start_idx = tl.load(CU_NUM_LOGITS + req_idx)
    end_idx = tl.load(CU_NUM_LOGITS + req_idx + 1)
    num_draft_tokens = end_idx - start_idx - 1

    accepted_length = tl.full((), 0, tl.int64)
    pending_rejection = tl.full((), -1, tl.int64)
    rejected_argmax = tl.full((), 0, tl.int64)
    verifying = True

    for i in range(num_draft_tokens):
        if verifying:
            logit_idx = start_idx + i
            draft_tok = tl.load(DRAFT_SAMPLED + logit_idx + 1).to(tl.int64)
            is_valid = (draft_tok >= 0) & (draft_tok < VOCAB)
            target_argmax = tl.load(TOP1_IDS + logit_idx)
            accepted = is_valid & (target_argmax == draft_tok)

            if FLY_WINDOW_SIZE > 0:
                if pending_rejection >= 0:
                    verifying = accepted
                    if accepted and (i - pending_rejection == FLY_WINDOW_SIZE):
                        accepted_length = (i + 1).to(tl.int64)
                        pending_rejection = tl.full((), -1, tl.int64)
                elif accepted:
                    accepted_length = (i + 1).to(tl.int64)
                else:
                    rejected_argmax = target_argmax
                    metric = tl.load(FLY_ENTROPY + logit_idx)
                    pos_v = tl.load(POS + logit_idx)
                    strict_start = tl.load(FLY_CTRL + 0)
                    strict_until = tl.load(FLY_CTRL + 1)
                    in_strict = (pos_v >= strict_start) & (pos_v < strict_until)
                    if USE_DRAFT_GAP:
                        lim = tl.where(i >= GAP_TAIL_START, GAP_TAIL_THRESH, FLY_ENTROPY_THRESH)
                        metric_ok = (metric >= 0.0) & (metric <= lim)
                    else:
                        metric_ok = metric >= FLY_ENTROPY_THRESH
                    want_defer = (
                        is_valid
                        and (i + FLY_WINDOW_SIZE < num_draft_tokens)
                        and metric_ok
                    )
                    verifying = want_defer and (not in_strict)
                    if want_defer:
                        if verifying:
                            pending_rejection = i.to(tl.int64)
                            tl.atomic_add(FLY_CTRL + 17, 1)
                        else:
                            tl.atomic_add(FLY_CTRL + 16, 1)
                tl.store(SAMPLED + req_idx * SAMPLED_STRIDE + i, draft_tok)
            else:
                verifying = accepted
                accepted_length += accepted
                if TRACK_STRICT_SUPPRESSED and (not accepted) and is_valid:
                    tl.atomic_add(FLY_CTRL + 16, 1)
                tl.store(
                    SAMPLED + req_idx * SAMPLED_STRIDE + i,
                    tl.where(accepted, draft_tok, target_argmax),
                )

    if FLY_WINDOW_SIZE > 0 and accepted_length < num_draft_tokens:
        tl.store(SAMPLED + req_idx * SAMPLED_STRIDE + accepted_length, rejected_argmax)

    if accepted_length == num_draft_tokens:
        bonus_argmax = tl.load(TOP1_IDS + start_idx + num_draft_tokens)
        tl.store(SAMPLED + req_idx * SAMPLED_STRIDE + num_draft_tokens, bonus_argmax)

    tl.store(NUM_SAMPLED + req_idx, accepted_length + 1)


@triton.jit
def _e22_cert_greedy_tree_reject_kernel(
    SAMPLED, SAMPLED_STRIDE, NUM_SAMPLED,
    TOP1_IDS, DRAFT_SAMPLED, POS, CU_NUM_LOGITS,
    FLY_ENTROPY, FLY_CTRL,
    BATCH_ACTIVE, BATCH_PARENT, WIN_PATH, WIN_LEN, NEEDS_COMPACT,
    VOCAB, FLY_ENTROPY_THRESH,
    GAP_TAIL_THRESH,
    FLY_WINDOW_SIZE: tl.constexpr,
    TRACK_STRICT_SUPPRESSED: tl.constexpr = False,
    TREE_NO_FLY: tl.constexpr = True,
    MAX_Q: tl.constexpr = 10,
    USE_DRAFT_GAP: tl.constexpr = False,
    GAP_TAIL_START: tl.constexpr = 5,
):
    """Exact Q<=10 Tree Verification greedy + windowed Dynamic FLy rejection kernel."""
    req_idx = tl.program_id(0).to(tl.int64)
    start_idx = tl.load(CU_NUM_LOGITS + req_idx).to(tl.int64)
    end_idx = tl.load(CU_NUM_LOGITS + req_idx + 1).to(tl.int64)
    num_draft_tokens = end_idx - start_idx - 1

    t_act = tl.load(BATCH_ACTIVE + req_idx)
    if (t_act == 0) or (num_draft_tokens <= 0) or (num_draft_tokens >= MAX_Q):
        tl.store(NEEDS_COMPACT + req_idx, 0)
        tl.store(WIN_LEN + req_idx, 0)
        accepted_length = tl.full((), 0, tl.int64)
        pending_rejection = tl.full((), -1, tl.int64)
        rejected_argmax = tl.full((), 0, tl.int64)
        verifying = True
        for i in range(num_draft_tokens):
            if verifying:
                logit_idx = start_idx + i
                draft_tok = tl.load(DRAFT_SAMPLED + logit_idx + 1).to(tl.int64)
                is_valid = (draft_tok >= 0) & (draft_tok < VOCAB)
                target_argmax = tl.load(TOP1_IDS + logit_idx)
                accepted = is_valid & (target_argmax == draft_tok)
                if FLY_WINDOW_SIZE > 0:
                    if pending_rejection >= 0:
                        verifying = accepted
                        if accepted and (i - pending_rejection == FLY_WINDOW_SIZE):
                            accepted_length = (i + 1).to(tl.int64)
                            pending_rejection = tl.full((), -1, tl.int64)
                    elif accepted:
                        accepted_length = (i + 1).to(tl.int64)
                    else:
                        rejected_argmax = target_argmax
                        metric = tl.load(FLY_ENTROPY + logit_idx)
                        pos_v = tl.load(POS + logit_idx)
                        strict_start = tl.load(FLY_CTRL + 0)
                        strict_until = tl.load(FLY_CTRL + 1)
                        in_strict = (pos_v >= strict_start) & (pos_v < strict_until)
                        if USE_DRAFT_GAP:
                            lim = tl.where(i >= GAP_TAIL_START, GAP_TAIL_THRESH, FLY_ENTROPY_THRESH)
                            metric_ok = (metric >= 0.0) & (metric <= lim)
                        else:
                            metric_ok = metric >= FLY_ENTROPY_THRESH
                        want_defer = (
                            is_valid
                            and (i + FLY_WINDOW_SIZE < num_draft_tokens)
                            and metric_ok
                        )
                        verifying = want_defer and (not in_strict)
                        if want_defer:
                            if verifying:
                                pending_rejection = i.to(tl.int64)
                                tl.atomic_add(FLY_CTRL + 17, 1)
                            else:
                                tl.atomic_add(FLY_CTRL + 16, 1)
                    tl.store(SAMPLED + req_idx * SAMPLED_STRIDE + i, draft_tok)
                else:
                    verifying = accepted
                    accepted_length += accepted
                    if TRACK_STRICT_SUPPRESSED and (not accepted) and is_valid:
                        tl.atomic_add(FLY_CTRL + 16, 1)
                    tl.store(
                        SAMPLED + req_idx * SAMPLED_STRIDE + i,
                        tl.where(accepted, draft_tok, target_argmax),
                    )
        if FLY_WINDOW_SIZE > 0 and accepted_length < num_draft_tokens:
            tl.store(SAMPLED + req_idx * SAMPLED_STRIDE + accepted_length, rejected_argmax)
        if accepted_length == num_draft_tokens:
            bonus_argmax = tl.load(TOP1_IDS + start_idx + num_draft_tokens)
            tl.store(SAMPLED + req_idx * SAMPLED_STRIDE + num_draft_tokens, bonus_argmax)
        tl.store(NUM_SAMPLED + req_idx, accepted_length + 1)
        return

    p_base = BATCH_PARENT + req_idx * MAX_Q
    w_base = WIN_PATH + req_idx * MAX_Q
    tl.store(w_base + 0, 0)

    cur = tl.zeros((), tl.int32)
    depth = tl.zeros((), tl.int32)
    pending_depth = tl.full((), -1, tl.int32)
    pending_rejected_argmax = tl.zeros((), tl.int64)
    keep_going = True

    for _step in range(MAX_Q):
        if keep_going:
            logit_idx = start_idx + cur.to(tl.int64)
            target_argmax = tl.load(TOP1_IDS + logit_idx)
            matched_c = tl.full((), -1, tl.int32)
            first_child = tl.full((), -1, tl.int32)
            for c in range(1, MAX_Q):
                if c <= num_draft_tokens:
                    if tl.load(p_base + c) == cur:
                        tok_c = tl.load(DRAFT_SAMPLED + start_idx + c).to(tl.int64)
                        if (tok_c >= 0) and (tok_c < VOCAB):
                            if first_child < 0:
                                first_child = tl.full((), c, tl.int32)
                            if (tok_c == target_argmax) and (matched_c < 0):
                                if (pending_depth < 0) or (c == first_child):
                                    matched_c = tl.full((), c, tl.int32)

            if matched_c >= 0:
                tl.store(SAMPLED + req_idx * SAMPLED_STRIDE + depth, target_argmax)
                if (pending_depth >= 0) and (depth - pending_depth == FLY_WINDOW_SIZE):
                    pending_depth = tl.full((), -1, tl.int32)
                depth = depth + 1
                tl.store(w_base + depth, matched_c)
                cur = matched_c
            else:
                if (FLY_WINDOW_SIZE > 0) and (not TREE_NO_FLY):
                    if pending_depth >= 0:
                        depth = pending_depth
                        tl.store(
                            SAMPLED + req_idx * SAMPLED_STRIDE + depth,
                            pending_rejected_argmax,
                        )
                        keep_going = False
                    else:
                        pos_v = tl.load(POS + logit_idx)
                        entropy = tl.load(FLY_ENTROPY + logit_idx)
                        strict_start = tl.load(FLY_CTRL + 0)
                        strict_until = tl.load(FLY_CTRL + 1)
                        in_strict = (pos_v >= strict_start) & (pos_v < strict_until)
                        fc_has_child = tl.zeros((), tl.int32)
                        if first_child >= 0:
                            for gc in range(1, MAX_Q):
                                if gc <= num_draft_tokens:
                                    if tl.load(p_base + gc) == first_child:
                                        gtok = tl.load(DRAFT_SAMPLED + start_idx + gc).to(tl.int64)
                                        if (gtok >= 0) and (gtok < VOCAB):
                                            fc_has_child = tl.full((), 1, tl.int32)
                        want_defer = (
                            (first_child >= 0)
                            and (fc_has_child != 0)
                            and (entropy >= FLY_ENTROPY_THRESH)
                        )
                        if want_defer and (not in_strict):
                            tok_fc = tl.load(
                                DRAFT_SAMPLED + start_idx + first_child.to(tl.int64)
                            ).to(tl.int64)
                            pending_depth = depth
                            pending_rejected_argmax = target_argmax
                            tl.store(SAMPLED + req_idx * SAMPLED_STRIDE + depth, tok_fc)
                            depth = depth + 1
                            tl.store(w_base + depth, first_child)
                            cur = first_child
                            tl.atomic_add(FLY_CTRL + 17, 1)
                        else:
                            if want_defer:
                                tl.atomic_add(FLY_CTRL + 16, 1)
                            tl.store(SAMPLED + req_idx * SAMPLED_STRIDE + depth, target_argmax)
                            keep_going = False
                else:
                    if TRACK_STRICT_SUPPRESSED and (first_child >= 0):
                        tl.atomic_add(FLY_CTRL + 16, 1)
                    tl.store(SAMPLED + req_idx * SAMPLED_STRIDE + depth, target_argmax)
                    keep_going = False

    tl.store(NUM_SAMPLED + req_idx, depth + 1)
    tl.store(WIN_LEN + req_idx, depth + 1)
    needs_cmp = tl.zeros((), tl.int32)
    for d in range(1, MAX_Q):
        if d <= depth:
            if tl.load(w_base + d) != d:
                needs_cmp = tl.full((), 1, tl.int32)
    tl.store(NEEDS_COMPACT + req_idx, needs_cmp)


# ---------------------------------------------------------------------------
# Public Runtime Wrapper: CertW4FP8Head
# ---------------------------------------------------------------------------

def _solve_delta_cut(fly_entropy_threshold: float) -> float:
    """Solve delta > 0 such that H_3(0, -delta, -delta) <= 0.80 * fly_entropy_threshold."""
    target = max(1e-4, min(0.95, 0.80 * float(fly_entropy_threshold)))
    lo, hi = 0.5, 12.0
    inv_ln3 = 1.0 / math.log(3.0)
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        eu = math.exp(-mid)
        p1 = 1.0 / (1.0 + 2.0 * eu)
        p2 = eu * p1
        h = -(p1 * math.log(p1) + 2.0 * p2 * math.log(max(p2, 1e-30))) * inv_ln3
        if h > target:
            lo = mid
        else:
            hi = mid
    return hi


class CertW4FP8Head:
    """Zero-VRAM Certified Exact W4 -> FP8 Target `lm_head`.

    Reuses `gemv.py`'s FP8 weight copy `(codes_fp8, scale_fp8)` and DFlash 2's tile-major W4T copy
    `(w4_packed, w4_scales)` (zero additional weight VRAM for `global_cs` and `grouped_cs`), adding
    only the tiny precomputed error-norm table (`400 KB` for `global_cs`, `7.2 MB` for `grouped_cs`).
    """

    def __init__(
        self,
        codes_fp8: torch.Tensor,
        scale_fp8: torch.Tensor,
        w4_packed: torch.Tensor,
        w4_scales: torch.Tensor,
        eps: torch.Tensor,
        vocab: int,
        k: int,
        group: int = 128,
        bn: int = 64,
        mode: str = "global_cs",
        h128_pm1: torch.Tensor | None = None,
        max_cand_rows: int = 32768,
        sub_size: int = 8,
    ) -> None:
        assert mode in ("global_cs", "grouped_cs", "hadamard_cs"), mode
        assert sub_size in (8, 16) and bn % sub_size == 0 and 32 % sub_size == 0
        self.codes_fp8 = codes_fp8
        self.scale_fp8 = scale_fp8
        self.w4_packed = w4_packed
        self.w4_scales = w4_scales
        self.eps = eps
        self.vocab = vocab
        self.k = k
        self.group = group
        self.ng = k // group
        self.bn = bn
        self.bk = 128 if group <= 128 and k % 128 == 0 else group
        self.mode = mode
        self.use_grouped = mode in ("grouped_cs", "hadamard_cs")
        self.h128_pm1 = h128_pm1
        self.sub_size = sub_size
        self.num_tiles = triton.cdiv(vocab, bn)
        self.num_subs = triton.cdiv(vocab, sub_size)
        self.max_cand_subs = max(1, max_cand_rows // sub_size)
        self.device = codes_fp8.device

        # Pre-allocate fixed scratch buffers for M <= 32 (covers 1s..4s decode, ~4 MB total in L2!).
        self._max_m = 32
        self._p1_ctas = min(510, self.num_tiles)
        self._p2_ctas = 340
        self._r_glob = torch.empty((self._max_m,), dtype=torch.float32, device=self.device)
        self._r_grp = torch.empty((self._max_m, self.ng), dtype=torch.float32, device=self.device)
        self._x_rot = (
            torch.empty((self._max_m, k), dtype=torch.bfloat16, device=self.device)
            if mode == "hadamard_cs"
            else None
        )
        self._sub_ub = torch.empty((self._max_m, self.num_subs), dtype=torch.float32, device=self.device)
        self._l_exact = torch.empty((self._max_m,), dtype=torch.float32, device=self.device)
        self._n_cand = torch.empty((1,), dtype=torch.int32, device=self.device)
        self._cand_subs = torch.empty((self.max_cand_subs,), dtype=torch.int32, device=self.device)
        self._cta_top_k1 = torch.empty((self._max_m, self._p1_ctas), dtype=torch.int64, device=self.device)
        self._cta_top_k16 = torch.empty((self._max_m, self._p1_ctas, 16), dtype=torch.int64, device=self.device)
        self._anchor_ids = torch.empty((self._max_m, 16), dtype=torch.int64, device=self.device)
        self._l_2sided = torch.empty((self._max_m, self._p1_ctas), dtype=torch.float32, device=self.device)
        self._p2_top_k1 = torch.empty((self._max_m, self._p2_ctas), dtype=torch.int64, device=self.device)
        self._p2_top_k16 = torch.empty((self._max_m, self._p2_ctas, 16), dtype=torch.int64, device=self.device)
        # Two-Tier greedy + Dynamic FLy scratch buffers (~100 KB total)
        self._cta_top_k4 = torch.empty((self._max_m, self._p1_ctas, 4), dtype=torch.int64, device=self.device)
        self._p2_top_k4 = torch.empty((self._max_m, self._p2_ctas, 4), dtype=torch.int64, device=self.device)
        self._l_exact_k3 = torch.empty((self._max_m,), dtype=torch.float32, device=self.device)
        self._l_exact_k3_raw = torch.empty((self._max_m,), dtype=torch.float32, device=self.device)
        self._u_cut_eff = torch.empty((self._max_m,), dtype=torch.float32, device=self.device)
        self._top1_ids = torch.empty((self._max_m,), dtype=torch.int64, device=self.device)
        self._top1_vals = torch.empty((self._max_m,), dtype=torch.float32, device=self.device)
        self._t1_top3_ids = torch.empty((self._max_m, 3), dtype=torch.int64, device=self.device)
        self._t1_cert_fly = torch.empty((self._max_m,), dtype=torch.int32, device=self.device)
        self._needs_k3 = torch.empty((self._max_m,), dtype=torch.int32, device=self.device)
        self._n_need_k3 = torch.empty((1,), dtype=torch.int32, device=self.device)
        self._n_cand_k3 = torch.empty((1,), dtype=torch.int32, device=self.device)
        self._cand_subs_k3 = torch.empty((self.max_cand_subs,), dtype=torch.int32, device=self.device)
        self._needs_c4 = torch.empty((self._max_m,), dtype=torch.int32, device=self.device)
        self._n_need_c4 = torch.empty((1,), dtype=torch.int32, device=self.device)
        self._n_cand_c4 = torch.empty((1,), dtype=torch.int32, device=self.device)
        self._cand_subs_c4 = torch.empty((self.max_cand_subs,), dtype=torch.int32, device=self.device)
        self._fly_entropy = torch.empty((self._max_m,), dtype=torch.float32, device=self.device)
        self._zero_fly_ctrl = torch.zeros((32,), dtype=torch.int64, device=self.device)
        self._delta_cache: dict[float, float] = {}
        # Per-shape CUDA graphs for 1-call replay of verify_greedy_spec (eliminates ~15 eager Triton launches!)
        self._verify_graphs: OrderedDict[tuple, tuple] = OrderedDict()
        self._verify_warmup_seen: set[tuple] = set()
        self._verify_graph_cap = int(os.environ.get("E22_CERT_W4_GRAPH_CAP", "256"))
        self._use_cudagraph = os.environ.get("E22_CERT_W4_GRAPH", "1") == "1"
        # Draft-Logit-Gap FLy gate (`g1 - y_FP8(draft) <= delta`): deletes 9 Tier-2/Case-4 kernels,
        # unlocks M <= 32 for 4s/8s FLy, and prevents deferring low-probability wrong tokens.
        self._draft_gap_thresh = float(os.environ.get("E22_FLY_DRAFT_GAP", "0.0") or "0.0")
        self._use_draft_gap = self._draft_gap_thresh > 0.0
        self._draft_gap_tail = float(
            os.environ.get("E22_FLY_DRAFT_GAP_TAIL", str(self._draft_gap_thresh))
            or str(self._draft_gap_thresh)
        )
        self._draft_gap_tail_start = int(os.environ.get("E22_FLY_DRAFT_GAP_TAIL_START", "5") or "5")
        use_strict_mask = os.environ.get("E22_FLY_STRICT_TOKEN_MASK", "1") == "1"
        self._strict_token_mask = (
            _build_strict_token_mask(self.vocab, self.device)
            if (self._use_draft_gap and use_strict_mask)
            else None
        )

    @property
    def extra_vram_bytes(self) -> int:
        extra = self.eps.numel() * self.eps.element_size()
        if self.h128_pm1 is not None:
            extra += self.h128_pm1.numel() * self.h128_pm1.element_size()
        return extra

    @classmethod
    @torch.no_grad()
    def from_weights(
        cls,
        codes_fp8: torch.Tensor,
        scale_fp8: torch.Tensor,
        w4_packed: torch.Tensor | None,
        w4_scales: torch.Tensor | None,
        vocab: int,
        group: int = 128,
        bn: int = 64,
        mode: str = "global_cs",
        max_cand_rows: int = 32768,
        sub_size: int = 8,
        mma_slack: float = 3e-4,
    ) -> "CertW4FP8Head":
        """Precompute certified error-norm table in bounded row chunks (~400 KB global / 7.2 MB grouped)."""
        assert mode in ("global_cs", "grouped_cs", "hadamard_cs"), mode
        device = codes_fp8.device
        n_pad, k = codes_fp8.shape
        ng = k // group
        num_tiles = triton.cdiv(vocab, bn)
        h128_pm1 = build_hadamard_pm1(group, device, dtype=torch.bfloat16) if mode == "hadamard_cs" else None
        h128_f32 = (h128_pm1.float() / math.sqrt(group)) if h128_pm1 is not None else None

        if mode == "hadamard_cs":
            # Build W4H on H128-rotated FP8 weights (same 242 MB size as W4T; replaces W4T when shared).
            w4_packed = torch.empty((num_tiles, k // 2, bn), dtype=torch.uint8, device=device)
            w4_scales = torch.empty((num_tiles, ng, bn), dtype=torch.bfloat16, device=device)
        else:
            assert w4_packed is not None and w4_scales is not None

        if mode == "global_cs":
            eps = torch.zeros((num_tiles, bn), dtype=torch.float16, device=device)
        else:
            eps = torch.zeros((num_tiles, ng, bn), dtype=torch.float16, device=device)

        chunk_tiles = 64  # 4096 rows per chunk -> bounded fp32 temporaries (< 100 MB)
        hg = group // 2
        for t0 in range(0, num_tiles, chunk_tiles):
            nt = min(chunk_tiles, num_tiles - t0)
            r0 = t0 * bn
            r1 = min(r0 + nt * bn, n_pad)
            rows_n = r1 - r0

            # Exact dequantized FP8 weights matching `_e22_gemv_fp8_kernel` (e4m3 -> bf16 -> fp32 * scale)
            w_fp8 = (
                codes_fp8[r0:r1].view(torch.float8_e4m3fn).to(torch.bfloat16).float()
                * scale_fp8[r0:r1, None]
            )
            if rows_n < nt * bn:
                w_fp8 = torch.nn.functional.pad(w_fp8, (0, 0, 0, nt * bn - rows_n))

            if mode == "hadamard_cs":
                w_fp8_g = w_fp8.view(nt * bn, ng, group) @ h128_f32  # (nt*bn, ng, group)
                s = (w_fp8_g.abs().amax(-1) / 7.0).clamp_min(1e-30).to(torch.bfloat16)
                q = (w_fp8_g / s.float()[..., None]).round().clamp_(-7, 7).to(torch.int32)
                w_w4_g = q.float() * s.float()[..., None]
                q_off = q + 8
                p_u8 = (q_off[..., :hg] | (q_off[..., hg:] << 4)).to(torch.uint8).view(nt, bn, k // 2)
                w4_packed[t0 : t0 + nt] = p_u8.transpose(1, 2)
                w4_scales[t0 : t0 + nt] = s.view(nt, bn, ng).transpose(1, 2)
                dw_g = w_fp8_g - w_w4_g
                # Include 4.5e-3 * ||w_fp8_g||_2 to strictly cover bf16 rounding of x_rot (half-ULP 2^-8 = 3.91e-3).
                norm_g = (
                    dw_g.norm(dim=-1)
                    + (mma_slack + 4.5e-3) * w_fp8_g.norm(dim=-1)
                    + mma_slack * w_w4_g.norm(dim=-1)
                )
                eps[t0 : t0 + nt] = _ceil_fp16(norm_g.view(nt, bn, ng).transpose(1, 2))
            else:
                w_w4 = _dequantize_w4t_chunk(w4_packed, w4_scales, t0, nt, group)
                dw = w_fp8 - w_w4
                if mode == "global_cs":
                    norm = dw.norm(dim=-1) + mma_slack * (w_fp8.norm(dim=-1) + w_w4.norm(dim=-1))
                    eps[t0 : t0 + nt] = _ceil_fp16(norm.view(nt, bn))
                else:
                    dw_g = dw.view(nt * bn, ng, group)
                    w_fp8_g = w_fp8.view(nt * bn, ng, group)
                    w_w4_g = w_w4.view(nt * bn, ng, group)
                    norm_g = dw_g.norm(dim=-1) + mma_slack * (w_fp8_g.norm(dim=-1) + w_w4_g.norm(dim=-1))
                    eps[t0 : t0 + nt] = _ceil_fp16(norm_g.view(nt, bn, ng).transpose(1, 2))
            del w_fp8

        if vocab % bn:
            if mode == "global_cs":
                eps[-1, vocab % bn :] = 0
            else:
                eps[-1, :, vocab % bn :] = 0
            if mode == "hadamard_cs":
                w4_scales[-1, :, vocab % bn :] = 0

        torch.cuda.empty_cache()
        return cls(
            codes_fp8=codes_fp8,
            scale_fp8=scale_fp8,
            w4_packed=w4_packed,
            w4_scales=w4_scales,
            eps=eps,
            vocab=vocab,
            k=k,
            group=group,
            bn=bn,
            mode=mode,
            h128_pm1=h128_pm1,
            max_cand_rows=max_cand_rows,
            sub_size=sub_size,
        )

    def _run_certified(
        self,
        x: torch.Tensor,
        top_k: int = 1,
        softcap: float = 0.0,
        round_bf16: bool = True,
        two_sided: bool = False,
        out_ids: torch.Tensor | None = None,
        out_vals: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Execute 100% CUDA-Graph-safe Certified Exact W4 -> FP8 argmax (k=1) or top-k (k<=16)."""
        m, k = x.shape
        assert 0 < m <= self._max_m and k == self.k and x.dtype == torch.bfloat16 and x.stride(-1) == 1
        assert 1 <= top_k <= 16

        mp = 16 if m <= 16 else 32
        nw_p1 = 2 if m <= 16 else 4

        # Stage 0: row norms (+ fused Hadamard-128 if hadamard_cs) & zero N_CAND
        if self.mode == "hadamard_cs":
            x_p1 = self._x_rot[:m]
            _e22_hadamard128_norms_kernel[(self.ng,)](
                x, self.h128_pm1, x_p1, self._r_grp, self._n_cand,
                m, x.stride(0), x_p1.stride(0),
                G=self.group, NG=self.ng, MP=mp, INV_SQRT_G=1.0 / math.sqrt(self.group),
                num_warps=4,
            )
            rnorm = self._r_grp
        else:
            x_p1 = x
            _e22_cert_row_norms_kernel[(m,)](
                x, self._r_glob, self._r_grp, self._n_cand,
                m, k, x.stride(0),
                G=self.group, NG=self.ng, USE_GROUPED=self.use_grouped,
                num_warps=4,
            )
            rnorm = self._r_grp if self.use_grouped else self._r_glob

        # Stage 1: Single-pass W4T GEMV + sub-block upper bounds + running W4 anchor
        k_anc = 1 if top_k == 1 else 16
        cta_top = self._cta_top_k1 if k_anc == 1 else self._cta_top_k16
        sp_top = self._p1_ctas * k_anc
        _e22_cert_w4t_pass1_kernel[(self._p1_ctas,)](
            x_p1, self.w4_packed, self.w4_scales, self.eps, rnorm,
            self._sub_ub, cta_top, self._l_2sided,
            m, self.vocab, k, x_p1.stride(0), self.num_tiles, self.num_subs, self._p1_ctas, sp_top,
            G=self.group, NG=self.ng, BN=self.bn, BK=self.bk, MP=mp, SUB=self.sub_size,
            K_ANC=k_anc, USE_GROUPED=self.use_grouped, TRACK_2SIDED=two_sided,
            num_warps=nw_p1, num_stages=3,
        )

        # Stage 2a: Exact FP8 anchor threshold L_m (or 2-sided ablation threshold)
        if two_sided:
            assert top_k == 1, "2-sided ablation only applies to k=1"
            _e22_cert_reduce_2sided_kernel[(m,)](
                self._l_2sided, self._l_exact, self._p1_ctas, CHUNK=256, num_warps=4
            )
        elif top_k == 1:
            _e22_cert_exact_anchor_k1_kernel[(m,)](
                x, self.codes_fp8, self.scale_fp8, cta_top, self._l_exact,
                k, x.stride(0), self.codes_fp8.stride(0), self._p1_ctas, sp_top,
                CHUNK=256, num_warps=4,
            )
        else:
            _e22_cert_exact_anchor_topk_kernel[(m,)](
                x, self.codes_fp8, self.scale_fp8, cta_top, self._anchor_ids, self._l_exact,
                k, x.stride(0), self.codes_fp8.stride(0), sp_top, sp_top,
                OUT_K=top_k, K_ANC=k_anc, CHUNK=256, num_warps=4,
            )

        # Stage 2b: Filter surviving sub-blocks into compact GPU list CAND_SUBS
        block_s = 256
        _e22_cert_filter_subs_kernel[(triton.cdiv(self.num_subs, block_s),)](
            self._sub_ub, self._l_exact, self._cand_subs, self._n_cand, self._n_cand,
            m, self.num_subs, self.max_cand_subs, 0,
            BLOCK_S=block_s, USE_CU_LIM=False, num_warps=4,
        )

        # Stage 3: Unified Sparse FP8 Tensor-Core GEMV (with automatic CUDA-Graph-safe full-FP8 fallback)
        k_out = 1 if top_k == 1 else 16
        p2_top = self._p2_top_k1 if k_out == 1 else self._p2_top_k16
        sp_p2 = self._p2_ctas * k_out
        sc_inv = float(_e22_np.float32(1.0) / _e22_np.float32(softcap)) if softcap > 0.0 else 0.0
        _e22_cert_sparse_fp8_kernel[(self._p2_ctas,)](
            x, self.codes_fp8, self.scale_fp8, self._cand_subs, self._n_cand, p2_top,
            m, self.vocab, k, x.stride(0), self.codes_fp8.stride(0),
            self.max_cand_subs, self._p2_ctas, sp_p2,
            BN=32, BK=128, MP=mp, SUB=self.sub_size, K_OUT=k_out,
            SOFTCAP=float(softcap), SC_INV=sc_inv, ROUND_BF16=round_bf16,
            num_warps=4, num_stages=3,
        )

        # Final tiny reduce [M, NUM_P2_CTAS, K_OUT] -> [M] or [M, top_k]
        if top_k == 1:
            ids = out_ids if out_ids is not None else torch.empty((m,), dtype=torch.int64, device=self.device)
            vals = out_vals if out_vals is not None else torch.empty((m,), dtype=torch.float32, device=self.device)
            _e22_cert_final_reduce_k1_kernel[(m,)](
                p2_top, ids, vals, self._p2_ctas, sp_p2, CHUNK=256, ROUND_BF16=round_bf16, num_warps=4
            )
            return ids, vals
        else:
            ids = out_ids if out_ids is not None else torch.empty((m, top_k), dtype=torch.int64, device=self.device)
            vals = (
                out_vals
                if out_vals is not None
                else torch.empty((m, top_k), dtype=torch.float32, device=self.device)
            )
            _e22_cert_final_reduce_topk_kernel[(m,)](
                p2_top, ids, vals, sp_p2, sp_p2, ids.stride(0),
                OUT_K=top_k, K_OUT=k_out, CHUNK=256, ROUND_BF16=round_bf16, num_warps=4,
            )
            return ids, vals

    def argmax(
        self,
        x: torch.Tensor,
        softcap: float = 0.0,
        round_bf16: bool = True,
        two_sided: bool = False,
        out_ids: torch.Tensor | None = None,
        out_vals: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Certified 100% exact FP8 greedy (T=0) argmax: returns (token_ids [M], logits [M])."""
        return self._run_certified(
            x, top_k=1, softcap=softcap, round_bf16=round_bf16, two_sided=two_sided,
            out_ids=out_ids, out_vals=out_vals,
        )

    def topk(
        self,
        x: torch.Tensor,
        k: int = 16,
        softcap: float = 0.0,
        round_bf16: bool = True,
        out_ids: torch.Tensor | None = None,
        out_vals: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Certified 100% exact FP8 top-k (k <= 16): returns (token_ids [M, k], logits [M, k])."""
        return self._run_certified(
            x, top_k=k, softcap=softcap, round_bf16=round_bf16, two_sided=False,
            out_ids=out_ids, out_vals=out_vals,
        )

    def _verify_greedy_spec_impl(
        self,
        x: torch.Tensor,
        draft_sampled: torch.Tensor,
        pos: torch.Tensor,
        cu_num_logits: torch.Tensor,
        sampled: torch.Tensor,
        num_sampled: torch.Tensor,
        num_reqs: int,
        fly_window_size: int,
        fly_entropy_threshold: float,
        ctrl: torch.Tensor,
        softcap: float,
        round_bf16: bool,
        track_strict_suppressed: bool = False,
    ) -> None:
        m, k = x.shape
        mp = 16 if m <= 16 else 32
        nw_p1 = 2 if m <= 16 else 4
        sc_inv = float(_e22_np.float32(1.0) / _e22_np.float32(softcap)) if softcap > 0.0 else 0.0
        block_s = 256

        # Stage 0: row norms & zero N_CAND
        if self.mode == "hadamard_cs":
            x_p1 = self._x_rot[:m]
            _e22_hadamard128_norms_kernel[(self.ng,)](
                x, self.h128_pm1, x_p1, self._r_grp, self._n_cand,
                m, x.stride(0), x_p1.stride(0),
                G=self.group, NG=self.ng, MP=mp, INV_SQRT_G=1.0 / math.sqrt(self.group),
                num_warps=4,
            )
            rnorm = self._r_grp
        else:
            x_p1 = x
            _e22_cert_row_norms_kernel[(m,)](
                x, self._r_glob, self._r_grp, self._n_cand,
                m, k, x.stride(0),
                G=self.group, NG=self.ng, USE_GROUPED=self.use_grouped,
                num_warps=4,
            )
            rnorm = self._r_grp if self.use_grouped else self._r_glob

        # Stage 1 + Stage 2a: ALWAYS run the fastest K_ANC=1 W4T pass (zero tl.topk in Pass 1!)
        sp_top = self._p1_ctas
        _e22_cert_w4t_pass1_kernel[(self._p1_ctas,)](
            x_p1, self.w4_packed, self.w4_scales, self.eps, rnorm,
            self._sub_ub, self._cta_top_k1, self._l_2sided,
            m, self.vocab, k, x_p1.stride(0), self.num_tiles, self.num_subs, self._p1_ctas, sp_top,
            G=self.group, NG=self.ng, BN=self.bn, BK=self.bk, MP=mp, SUB=self.sub_size,
            K_ANC=1, USE_GROUPED=self.use_grouped, TRACK_2SIDED=False,
            num_warps=nw_p1, num_stages=3,
        )
        _e22_cert_exact_anchor_k1_kernel[(m,)](
            x, self.codes_fp8, self.scale_fp8, self._cta_top_k1, self._l_exact,
            k, x.stride(0), self.codes_fp8.stride(0), self._p1_ctas, sp_top,
            CHUNK=256, num_warps=4,
        )

        # Tier 1: sparse FP8 over ~2,800 surviving rows (K_OUT=1 for W=0 or Draft-Logit-Gap FLy;
        # K_OUT=4 + Tier-2/Case-4 only for legacy H_3 entropy FLy).
        use_tree = os.environ.get("E22_DFLASH_TREE", "0") == "1"
        use_tree_no_fly = True
        if use_tree:
            from vllm.v1.worker.gpu.spec_decode.dflash2.tree_state import tree_no_fly

            use_tree_no_fly = bool(tree_no_fly())
        use_draft_gap = (
            fly_window_size > 0
            and self._use_draft_gap
            and (not use_tree or use_tree_no_fly)
        )
        use_cu_lim = os.environ.get("E22_AV_GPU_FRESH", "0") == "1" and num_reqs == 1
        _e22_cert_filter_subs_kernel[(triton.cdiv(self.num_subs, block_s),)](
            self._sub_ub, self._l_exact, self._cand_subs, self._n_cand, cu_num_logits,
            m, self.num_subs, self.max_cand_subs, num_reqs,
            BLOCK_S=block_s, USE_CU_LIM=use_cu_lim, num_warps=4,
        )
        if fly_window_size > 0 and not use_draft_gap:
            sp_p2_k4 = self._p2_ctas * 4
            _e22_cert_sparse_fp8_kernel[(self._p2_ctas,)](
                x, self.codes_fp8, self.scale_fp8, self._cand_subs, self._n_cand, self._p2_top_k4,
                m, self.vocab, k, x.stride(0), self.codes_fp8.stride(0),
                self.max_cand_subs, self._p2_ctas, sp_p2_k4,
                BN=32, BK=128, MP=mp, SUB=self.sub_size, K_OUT=4,
                SOFTCAP=float(softcap), SC_INV=sc_inv, ROUND_BF16=round_bf16,
                num_warps=4, num_stages=3,
            )
            _e22_cert_t1_reduce_and_certify_fly_kernel[(m,)](
                self._p2_top_k4, self._l_exact, self._n_cand,
                self._top1_ids, self._t1_top3_ids, self._fly_entropy, self._t1_cert_fly,
                self.vocab, self.max_cand_subs, sp_p2_k4, sp_p2_k4, float(fly_entropy_threshold),
                K_OUT=4, CHUNK=256,
                SOFTCAP=float(softcap), SC_INV=sc_inv, ROUND_BF16=round_bf16,
                num_warps=4,
            )
            # Tier 2: Certified entropy-cutoff floor L_floor = inv_softcap(g1 - delta_cut)
            # eliminates low-entropy cand_k3 overflow; rare (<2%) Case-4 fallback guarantees 100% exactness!
            ft_f = float(fly_entropy_threshold)
            delta_cut = self._delta_cache.get(ft_f)
            if delta_cut is None:
                delta_cut = _solve_delta_cut(ft_f)
                self._delta_cache[ft_f] = delta_cut
            use_tree = os.environ.get("E22_DFLASH_TREE", "0") == "1"
            if use_tree:
                from vllm.v1.worker.gpu.spec_decode.dflash2.tree_state import (
                    MAX_TREE_Q,
                    get_tree_state,
                    tree_no_fly,
                )

                _ts_mark = get_tree_state(self.device)
                _e22_cert_mark_fly_mismatches_kernel[(1,)](
                    self._top1_ids, draft_sampled, pos, cu_num_logits, ctrl, self._t1_cert_fly,
                    self._needs_k3, self._n_need_k3, self._n_cand_k3,
                    self._needs_c4, self._n_need_c4, self._n_cand_c4,
                    _ts_mark.batch_active, _ts_mark.batch_parent,
                    num_reqs, m, self.vocab,
                    FLY_W=fly_window_size, USE_TREE=True, TREE_NO_FLY=tree_no_fly(),
                    MAX_Q=MAX_TREE_Q, num_warps=1,
                )
            else:
                _e22_cert_mark_fly_mismatches_kernel[(1,)](
                    self._top1_ids, draft_sampled, pos, cu_num_logits, ctrl, self._t1_cert_fly,
                    self._needs_k3, self._n_need_k3, self._n_cand_k3,
                    self._needs_c4, self._n_need_c4, self._n_cand_c4,
                    cu_num_logits, cu_num_logits,
                    num_reqs, m, self.vocab,
                    FLY_W=fly_window_size, USE_TREE=False, num_warps=1,
                )
            _e22_cert_exact_anchor_k3_from_t1_ids_kernel[(m,)](
                x, self.codes_fp8, self.scale_fp8, self._t1_top3_ids,
                self._needs_k3, self._n_need_k3,
                self._l_exact_k3, self._l_exact_k3_raw, self._u_cut_eff,
                self.vocab, k, x.stride(0), self.codes_fp8.stride(0), float(delta_cut),
                SOFTCAP=float(softcap), SC_INV=sc_inv, ROUND_BF16=round_bf16,
                num_warps=4,
            )
            _e22_cert_filter_subs_masked_kernel[(triton.cdiv(self.num_subs, block_s),)](
                self._sub_ub, self._l_exact_k3, self._needs_k3, self._n_need_k3,
                self._cand_subs_k3, self._n_cand_k3,
                m, self.num_subs, self.max_cand_subs,
                BLOCK_S=block_s, num_warps=4,
            )
            _e22_cert_sparse_fp8_masked_kernel[(self._p2_ctas,)](
                x, self.codes_fp8, self.scale_fp8, self._cand_subs_k3, self._n_cand_k3,
                self._n_need_k3, self._p2_top_k4,
                m, self.vocab, k, x.stride(0), self.codes_fp8.stride(0),
                self.max_cand_subs, self._p2_ctas, sp_p2_k4,
                BN=32, BK=128, MP=mp, SUB=self.sub_size, K_OUT=4,
                SOFTCAP=float(softcap), SC_INV=sc_inv, ROUND_BF16=round_bf16,
                num_warps=4, num_stages=3,
            )
            _e22_cert_final_fly_entropy_kernel[(m,)](
                self._p2_top_k4, self._needs_k3, self._n_need_k3, self._n_cand_k3, self._u_cut_eff,
                self._fly_entropy, self._needs_c4, self._n_need_c4,
                self.vocab, self.max_cand_subs, sp_p2_k4, sp_p2_k4, ft_f,
                K_OUT=4, CHUNK=256, ROUND_BF16=round_bf16, CHECK_C4=True, num_warps=4,
            )
            # Case-4 exact unfiltered fallback (0.5 us early-exit when N_NEED_C4 == 0, ~98.3% of steps!)
            _e22_cert_filter_subs_masked_kernel[(triton.cdiv(self.num_subs, block_s),)](
                self._sub_ub, self._l_exact_k3_raw, self._needs_c4, self._n_need_c4,
                self._cand_subs_c4, self._n_cand_c4,
                m, self.num_subs, self.max_cand_subs,
                BLOCK_S=block_s, num_warps=4,
            )
            _e22_cert_sparse_fp8_masked_kernel[(self._p2_ctas,)](
                x, self.codes_fp8, self.scale_fp8, self._cand_subs_c4, self._n_cand_c4,
                self._n_need_c4, self._p2_top_k4,
                m, self.vocab, k, x.stride(0), self.codes_fp8.stride(0),
                self.max_cand_subs, self._p2_ctas, sp_p2_k4,
                BN=32, BK=128, MP=mp, SUB=self.sub_size, K_OUT=4,
                SOFTCAP=float(softcap), SC_INV=sc_inv, ROUND_BF16=round_bf16,
                num_warps=4, num_stages=3,
            )
            _e22_cert_final_fly_entropy_kernel[(m,)](
                self._p2_top_k4, self._needs_c4, self._n_need_c4, self._n_cand_c4, self._u_cut_eff,
                self._fly_entropy, self._needs_c4, self._n_need_c4,
                self.vocab, self.max_cand_subs, sp_p2_k4, sp_p2_k4, ft_f,
                K_OUT=4, CHUNK=256, ROUND_BF16=round_bf16, CHECK_C4=False, num_warps=4,
            )
        else:
            _e22_cert_sparse_fp8_kernel[(self._p2_ctas,)](
                x, self.codes_fp8, self.scale_fp8, self._cand_subs, self._n_cand, self._p2_top_k1,
                m, self.vocab, k, x.stride(0), self.codes_fp8.stride(0),
                self.max_cand_subs, self._p2_ctas, self._p2_ctas,
                BN=32, BK=128, MP=mp, SUB=self.sub_size, K_OUT=1,
                SOFTCAP=float(softcap), SC_INV=sc_inv, ROUND_BF16=round_bf16,
                num_warps=4, num_stages=3,
            )
            _e22_cert_final_reduce_k1_kernel[(m,)](
                self._p2_top_k1, self._top1_ids, self._top1_vals,
                self._p2_ctas, self._p2_ctas, CHUNK=256, ROUND_BF16=round_bf16, num_warps=4,
            )
            if use_draft_gap:
                has_sm = self._strict_token_mask is not None
                sm_ptr = self._strict_token_mask if has_sm else self._zero_fly_ctrl
                _e22_cert_draft_gap_kernel[(m,)](
                    x, self.codes_fp8, self.scale_fp8,
                    self._top1_ids, self._top1_vals, draft_sampled, sm_ptr, self._fly_entropy,
                    draft_sampled.shape[0], self.vocab, k, x.stride(0), self.codes_fp8.stride(0),
                    SOFTCAP=float(softcap), SC_INV=sc_inv, ROUND_BF16=round_bf16,
                    HAS_STRICT_MASK=has_sm, BK=256, num_warps=4,
                )

        # Stage 5: Exact greedy + windowed Dynamic FLy rejection kernel (linear or Q<=10 Tree)
        eff_thresh = float(self._draft_gap_thresh if use_draft_gap else fly_entropy_threshold)
        eff_tail = float(self._draft_gap_tail if use_draft_gap else fly_entropy_threshold)
        if use_tree:
            from vllm.v1.worker.gpu.spec_decode.dflash2.tree_state import (
                MAX_TREE_Q,
                get_tree_state,
            )

            _ts = get_tree_state(self.device)
            _e22_cert_greedy_tree_reject_kernel[(num_reqs,)](
                sampled, sampled.stride(0), num_sampled,
                self._top1_ids, draft_sampled, pos, cu_num_logits,
                self._fly_entropy, ctrl,
                _ts.batch_active, _ts.batch_parent, _ts.win_path, _ts.win_len, _ts.needs_compact,
                self.vocab, eff_thresh, eff_tail,
                FLY_WINDOW_SIZE=fly_window_size,
                TRACK_STRICT_SUPPRESSED=track_strict_suppressed,
                TREE_NO_FLY=use_tree_no_fly,
                MAX_Q=MAX_TREE_Q,
                USE_DRAFT_GAP=use_draft_gap,
                GAP_TAIL_START=self._draft_gap_tail_start,
                num_warps=1,
            )
            _ts.clear_batch()
        else:
            _e22_cert_greedy_reject_kernel[(num_reqs,)](
                sampled, sampled.stride(0), num_sampled,
                self._top1_ids, draft_sampled, pos, cu_num_logits,
                self._fly_entropy, ctrl,
                self.vocab, eff_thresh, eff_tail,
                FLY_WINDOW_SIZE=fly_window_size,
                TRACK_STRICT_SUPPRESSED=track_strict_suppressed,
                USE_DRAFT_GAP=use_draft_gap,
                GAP_TAIL_START=self._draft_gap_tail_start,
                num_warps=1,
            )

    def verify_greedy_spec(
        self,
        x: torch.Tensor,
        draft_sampled: torch.Tensor,
        pos: torch.Tensor,
        cu_num_logits: torch.Tensor,
        num_speculative_steps: int,
        fly_window_size: int = 0,
        fly_entropy_threshold: float = 0.30,
        fly_ctrl: torch.Tensor | None = None,
        softcap: float = 30.0,
        round_bf16: bool = True,
        track_strict_suppressed: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Two-Tier Certified Exact W4 -> FP8 greedy (+ optional Dynamic FLy) speculative verification.

        Replaces full FP8 `lm_head` + `_compute_local_logits_stats_kernel` + `_rejection_kernel`
        for greedy (`T=0`) batches (`M <= 32` for exact/strict, `M <= 16` for active FLy). Uses
        internal CUDA-graph capture so all kernels replay in 1 single `cudaGraphLaunch`.
        """
        m, k = x.shape
        num_reqs = cu_num_logits.shape[0] - 1
        assert 0 < m <= self._max_m and k == self.k and x.dtype == torch.bfloat16
        if x.stride(-1) != 1:
            x = x.contiguous()
        ctrl = fly_ctrl if fly_ctrl is not None else self._zero_fly_ctrl
        ds_len = draft_sampled.shape[0]

        use_tree = os.environ.get("E22_DFLASH_TREE", "0") == "1"
        use_tree_no_fly = False
        if use_tree:
            from vllm.v1.worker.gpu.spec_decode.dflash2.tree_state import tree_no_fly

            use_tree_no_fly = bool(tree_no_fly())
        if self._use_cudagraph and not torch.cuda.is_current_stream_capturing():
            g_key = (
                m, ds_len, num_reqs, int(num_speculative_steps), int(fly_window_size),
                round(float(fly_entropy_threshold), 6), round(float(softcap), 4),
                bool(round_bf16), bool(track_strict_suppressed), bool(use_tree),
                use_tree_no_fly,
                bool(self._use_draft_gap), round(self._draft_gap_thresh, 4),
                round(self._draft_gap_tail, 4), int(self._draft_gap_tail_start),
                int(ctrl.data_ptr()),
                draft_sampled.dtype, pos.dtype, cu_num_logits.dtype,
            )
            entry = self._verify_graphs.get(g_key)
            if entry is not None:
                self._verify_graphs.move_to_end(g_key)
                g, g_x, g_draft, g_pos, g_cu, out_s, out_n = entry
                g_x.copy_(x)
                g_draft.copy_(draft_sampled)
                g_pos.copy_(pos)
                g_cu.copy_(cu_num_logits)
                g.replay()
                return out_s.clone(), out_n.clone()

            if g_key in self._verify_warmup_seen and self._verify_graph_cap > 0:
                # Kernels are already JIT-compiled from the 1st eager call -> capture now!
                if len(self._verify_graphs) >= self._verify_graph_cap:
                    self._verify_graphs.popitem(last=False)
                g_x = x.clone()
                g_draft = draft_sampled.clone()
                g_pos = pos.clone()
                g_cu = cu_num_logits.clone()
                out_s = torch.empty((num_reqs, num_speculative_steps + 1), dtype=torch.int64, device=self.device)
                out_n = torch.empty((num_reqs,), dtype=torch.int32, device=self.device)
                # Preserve ctrl & tree batch_active across capture (restore after capture, then replay for real output!)
                saved_ctrl = ctrl.clone()
                saved_ba = None
                _ts_cap = None
                if use_tree:
                    from vllm.v1.worker.gpu.spec_decode.dflash2.tree_state import get_tree_state
                    _ts_cap = get_tree_state(self.device)
                    saved_ba = _ts_cap.batch_active[:num_reqs].clone()
                g = torch.cuda.CUDAGraph()
                torch.cuda.synchronize()
                with torch.cuda.graph(g):
                    self._verify_greedy_spec_impl(
                        g_x, g_draft, g_pos, g_cu,
                        out_s, out_n, num_reqs, fly_window_size, fly_entropy_threshold,
                        ctrl, softcap, round_bf16, track_strict_suppressed,
                    )
                ctrl.copy_(saved_ctrl)
                if saved_ba is not None and _ts_cap is not None:
                    _ts_cap.batch_active[:num_reqs].copy_(saved_ba)
                self._verify_graphs[g_key] = (g, g_x, g_draft, g_pos, g_cu, out_s, out_n)
                g.replay()
                return out_s.clone(), out_n.clone()
            self._verify_warmup_seen.add(g_key)

        sampled = torch.empty(
            (num_reqs, num_speculative_steps + 1), dtype=torch.int64, device=self.device
        )
        num_sampled = torch.empty((num_reqs,), dtype=torch.int32, device=self.device)
        self._verify_greedy_spec_impl(
            x, draft_sampled, pos, cu_num_logits, sampled, num_sampled,
            num_reqs, fly_window_size, fly_entropy_threshold, ctrl, softcap, round_bf16,
            track_strict_suppressed,
        )
        return sampled, num_sampled

    def last_cand_stats(self) -> tuple[int, int, bool]:
        """Read GPU candidate counter (for diagnostics/benchmarks only; syncs device)."""
        n_subs = int(self._n_cand.item())
        return n_subs, min(n_subs * self.sub_size, self.vocab), n_subs > self.max_cand_subs


@torch.no_grad()
def _quantize_w4t_from_fp8(
    codes_fp8: torch.Tensor, scale_fp8: torch.Tensor, vocab: int, group: int = 128, bn: int = 64
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize FP8 codes+scales directly to tile-major W4T in bounded row chunks."""
    n_pad, k = codes_fp8.shape
    n = min(vocab, n_pad)
    tiles = triton.cdiv(n, bn)
    packed = torch.empty((tiles, k // 2, bn), dtype=torch.uint8, device=codes_fp8.device)
    scales = torch.empty((tiles, k // group, bn), dtype=torch.bfloat16, device=codes_fp8.device)
    h, chunk = group // 2, 64 * bn
    for r in range(0, n, chunk):
        r1 = min(r + chunk, n)
        w = (
            codes_fp8[r:r1].view(torch.float8_e4m3fn).to(torch.bfloat16).float()
            * scale_fp8[r:r1, None]
        )
        if w.shape[0] % bn:
            w = torch.nn.functional.pad(w, (0, 0, 0, bn - w.shape[0] % bn))
        w = w.view(-1, k // group, group)
        s = (w.abs().amax(-1) / 7.0).clamp_min(1e-30).to(torch.bfloat16)
        q = (w / s.float()[..., None]).round().clamp_(-7, 7).to(torch.int32).add_(8)
        q = (q[..., :h] | (q[..., h:] << 4)).to(torch.uint8).view(-1, bn, k // 2)
        t0 = r // bn
        packed[t0 : t0 + q.shape[0]] = q.transpose(1, 2)
        scales[t0 : t0 + q.shape[0]] = s.view(-1, bn, k // group).transpose(1, 2)
        del w, s, q
    if n % bn:
        scales[-1, :, n % bn :] = 0
    return packed, scales


_CAPTURED_W4T: dict[str, tuple[torch.Tensor, torch.Tensor, int, int]] = {}
_CERT_HOOK_INSTALLED = False
_CERT_FAST_PATH_CALLS = 0


def e22_build_cert_lm_head(target_model, draft_model=None, mode: str | None = None) -> CertW4FP8Head | None:
    """Attach Certified Exact W4 -> FP8 head to target_model (reusing DFlash W4T when full-vocab).

    Env gates:
      - E22_CERT_W4_HEAD=1 (enable)
      - E22_CERT_W4_MODE=global_cs | grouped_cs | hadamard_cs (default: global_cs)
      - E22_CERT_MAX_CAND=16384 (automatic full-FP8 fallback cap in rows)
    """
    if os.environ.get("E22_CERT_W4_HEAD", "0") != "1":
        return None
    from vllm.models.inkling2.nvidia.ops.gemv import _e22_full_entry

    lm = target_model.get_language_model() if hasattr(target_model, "get_language_model") else target_model
    lm_head = getattr(lm, "lm_head", None)
    lp = getattr(lm, "logits_processor", None)
    if lm_head is None or lp is None:
        return None
    if getattr(lm_head, "tp_size", 1) != 1 or getattr(lm_head, "bias", None) is not None:
        return None
    if getattr(lp, "logits_as_input", False) or float(getattr(lp, "scale", 1.0)) != 1.0:
        return None
    fp8_entry = _e22_full_entry(lm_head.weight)
    if fp8_entry is None:
        return None
    codes_fp8, scale_fp8, off, rows = fp8_entry
    if off != 0:
        return None

    vocab = int(getattr(lp, "org_vocab_size", rows))
    chosen_mode = mode or os.environ.get("E22_CERT_W4_MODE", "global_cs")
    max_cand = int(os.environ.get("E22_CERT_MAX_CAND", "32768"))
    group = 128
    bn = 64

    reused = False
    w4_packed = w4_scales = None
    cap = _CAPTURED_W4T.get("entry")
    if cap is not None and chosen_mode != "hadamard_cs":
        c_packed, c_scales, c_group, c_bn = cap
        if (
            c_packed.device == codes_fp8.device
            and c_packed.shape[0] * c_bn >= vocab
            and c_packed.shape[1] * 2 == codes_fp8.shape[1]
        ):
            w4_packed, w4_scales, group, bn = c_packed, c_scales, c_group, c_bn
            reused = True

    if chosen_mode != "hadamard_cs" and w4_packed is None:
        w4_packed, w4_scales = _quantize_w4t_from_fp8(
            codes_fp8, scale_fp8, vocab=vocab, group=group, bn=bn
        )

    cert_head = CertW4FP8Head.from_weights(
        codes_fp8=codes_fp8,
        scale_fp8=scale_fp8,
        w4_packed=w4_packed,
        w4_scales=w4_scales,
        vocab=vocab,
        group=group,
        bn=bn,
        mode=chosen_mode,
        max_cand_rows=max_cand,
    )
    cert_head._softcap = float(getattr(lp, "soft_cap", None) or 0.0)
    head_dtype = getattr(lp, "head_dtype", None)
    cert_head._round_bf16 = head_dtype is None or head_dtype == torch.bfloat16
    object.__setattr__(lm, "_e22_cert_head", cert_head)
    total_mb = (
        cert_head.extra_vram_bytes
        + (0 if reused else (w4_packed.numel() + 2 * w4_scales.numel()))
    ) / 1e6
    sm_cnt = int(cert_head._strict_token_mask.sum().item()) if cert_head._strict_token_mask is not None else 0
    print(
        f"[cert-w4-head] Ready: mode={chosen_mode}, vocab={vocab}, reused_w4t={reused}, "
        f"extra_vram={total_mb:.2f} MB, softcap={cert_head._softcap}, "
        f"round_bf16={cert_head._round_bf16}, draft_gap={cert_head._draft_gap_thresh}/{cert_head._draft_gap_tail}@{cert_head._draft_gap_tail_start}, "
        f"strict_mask={sm_cnt}",
        flush=True,
    )
    return cert_head


def _install_sample_hook() -> None:
    """Install GPUModelRunner.sample wrapper inside the GPU worker process."""
    from vllm.v1.worker.gpu import model_runner as mr_mod
    from vllm.v1.worker.gpu.sample.output import SamplerOutput
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
        gather_draft_sampled,
        get_num_sampled_and_rejected,
    )
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import _get_fly_ctrl_tensor

    if getattr(mr_mod.GPUModelRunner.sample, "_e22_cert_wrapped", False):
        return
    orig_sample = mr_mod.GPUModelRunner.sample

    def _is_fly_all_strict() -> bool:
        try:
            import pass3_fly_sidecar  # type: ignore[import-not-found]
            return bool(pass3_fly_sidecar.is_all_strict())
        except Exception:
            return False

    def _patched_sample(self, hidden_states, input_batch, grammar_output):
        global _CERT_FAST_PATH_CALLS
        if os.environ.get("E22_AV_GPU_FRESH", "0") == "1" and input_batch.num_tokens <= 16:
            from vllm.models.inkling2.nvidia.ops.moe import get_active_tokens_buf

            get_active_tokens_buf(hidden_states.device).fill_(65536)
        lm = self.model.get_language_model() if hasattr(self.model, "get_language_model") else self.model
        cert_head = getattr(lm, "_e22_cert_head", None)
        all_strict = (
            self.rejection_sampler is not None
            and self.rejection_sampler.fly_window_size > 0
            and _is_fly_all_strict()
        )
        eff_fly_w = (
            0
            if (self.rejection_sampler is None or self.rejection_sampler.fly_window_size == 0 or all_strict)
            else self.rejection_sampler.fly_window_size
        )
        if (
            cert_head is not None
            and self.batch_sharder is None
            and grammar_output is None
            and input_batch.num_reqs > 0
            and input_batch.num_draft_tokens > 0
            and self.rejection_sampler is not None
            and self.sampler is not None
            and 0 < input_batch.logits_indices.shape[0] <= (
                cert_head._max_m if (eff_fly_w == 0 or cert_head._use_draft_gap) else min(16, cert_head._max_m)
            )
        ):
            smp = self.sampler
            rej = self.rejection_sampler
            idx_np = input_batch.idx_mapping_np
            if (
                not _e22_np.any(smp.needs_logits_processing[idx_np])
                and _e22_np.all(smp.sampling_states.temperature.np[idx_np] == 0.0)
                and smp.get_logprobs_dims(idx_np) is None
                and not smp.compute_nans
                and not smp.return_sampling_mask
                and smp.trace_replay_state is None
                and rej.watermark_key is None
                and rej.synthetic_conditional_rates is None
                and not rej.use_block_verification
                and (rej.fly_window_size == 0 or rej.fly_entropy_top_k == 3)
            ):
                sample_hidden = hidden_states[input_batch.logits_indices]
                if sample_hidden.dtype == torch.bfloat16 and sample_hidden.shape[1] == cert_head.k:
                    draft_sampled, pos = gather_draft_sampled(
                        input_batch.input_ids,
                        input_batch.positions,
                        input_batch.logits_indices,
                        input_batch.expanded_idx_mapping,
                        input_batch.expanded_local_pos,
                        smp.req_states.prefill_len.gpu,
                    )
                    sampled, num_sampled = cert_head.verify_greedy_spec(
                        x=sample_hidden,
                        draft_sampled=draft_sampled,
                        pos=pos,
                        cu_num_logits=input_batch.cu_num_logits,
                        num_speculative_steps=rej.num_speculative_steps,
                        fly_window_size=eff_fly_w,
                        fly_entropy_threshold=rej.fly_entropy_threshold,
                        fly_ctrl=_get_fly_ctrl_tensor(sample_hidden.device),
                        track_strict_suppressed=all_strict,
                        softcap=cert_head._softcap,
                        round_bf16=cert_head._round_bf16,
                    )
                    num_sampled, num_rejected = get_num_sampled_and_rejected(
                        num_sampled,
                        input_batch.seq_lens,
                        input_batch.cu_num_logits,
                        input_batch.idx_mapping,
                        smp.req_states.prefill_len.gpu,
                    )
                    _CERT_FAST_PATH_CALLS += 1
                    if _CERT_FAST_PATH_CALLS == 1:
                        print(
                            f"[cert-w4-head] Active on live decode! "
                            f"(M={sample_hidden.shape[0]}, W={rej.fly_window_size})",
                            flush=True,
                        )
                    out = SamplerOutput(
                        sampled_token_ids=sampled,
                        logprobs_tensors=None,
                        num_nans=None,
                        num_sampled=num_sampled,
                        num_rejected=num_rejected,
                        sampling_mask_tensors=None,
                    )
                    return out, out.num_sampled, out.num_rejected

        return orig_sample(self, hidden_states, input_batch, grammar_output)

    _patched_sample._e22_cert_wrapped = True
    mr_mod.GPUModelRunner.sample = _patched_sample


def install_cert_head_hooks() -> None:
    """Install non-invasive runtime hooks for Certified Exact W4 -> FP8 Target `lm_head`."""
    global _CERT_HOOK_INSTALLED
    if _CERT_HOOK_INSTALLED or os.environ.get("E22_CERT_W4_HEAD", "0") != "1":
        return

    try:
        from vllm.models.inkling2.nvidia.ops import gemv as gemv_mod
    except Exception:
        return

    # 1. Capture DFlash 2's W4T head if full-vocab (zero extra weight VRAM).
    try:
        from vllm.model_executor.models import qwen3_dflash2 as dflash_mod

        orig_q_w4t = dflash_mod._e22_quantize_w4t

        def _capturing_quant_w4t(weight: torch.Tensor, group: int, bn: int = 64):
            packed, scales = orig_q_w4t(weight, group, bn)
            if weight.shape[0] >= 100_000:
                _CAPTURED_W4T["entry"] = (packed, scales, int(group), int(bn))
            return packed, scales

        dflash_mod._e22_quantize_w4t = _capturing_quant_w4t
    except Exception:
        pass

    # 2. Build CertW4FP8Head right inside e22_fp8_finalize (before KV cache profiling!).
    orig_finalize = gemv_mod.e22_fp8_finalize

    def _patched_finalize(*models):
        res = orig_finalize(*models)
        if models and models[0] is not None:
            try:
                head = e22_build_cert_lm_head(models[0], models[1] if len(models) > 1 else None)
                if head is not None:
                    _install_sample_hook()
            except Exception as exc:
                print(f"[cert-w4-head] Build failed (falling back to full FP8): {exc}", flush=True)
        return res

    gemv_mod.e22_fp8_finalize = _patched_finalize
    _CERT_HOOK_INSTALLED = True
