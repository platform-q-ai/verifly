# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Platform Q.ai
"""Zero-initialized Cross-Pass Context Trajectory Graft for DFlash-2.

Enriches DFlash-2's `combine_hidden_states(aux)` output right before `hidden_norm`
using Inkling-2-Mini's native inter-pass trajectory `(u_23, u_41, u_41 - u_23, u_48 - u_41)`
(where `aux = concat([L5, L23, L41, L48])`).

Because only the draft model's context K/V representation is modified while the
target model stays 100% frozen, standard rejection sampling remains strictly
lossless (`KL = 0.00e+00`).

Fused Triton path (`E22_DFLASH_CTX_GRAFT_KERNEL=fused`, default; `eager` fallback;
`fused_fp8` optional E4M3 weight mode):
  1. Algebraically folds `in_norm` affine params `(gamma, beta)` and linear trajectory
     differences (`u41 - u23`, `u48 - u41`, `u23 - u5`) into `fc1` weights, reducing
     `fc1` K-dim by 25% (`in_mult=4`: 9216 -> 6912) or 42.9% (`in_mult=7`: 16128 -> 9216).
  2. Single-pass Triton prep kernel computes per-chunk RMS normalization, exact `in_norm`
     mean/rstd, scaled inputs, and `tanh(alpha) * gate_scale * rms(base_h)` in 1 launch.
  3. Decode (`M <= 32`, CUDAGraph-safe): 4-kernel pipeline with wave-aligned Split-K
     `fc1` GEMV, fused `fc1` reduce + bias/shift + exact GELU + `mid_norm` + `fc_mid` +
     GELU + residual, and fused `fc_out` + scaled residual epilogue (with PDL on SM90+).
  4. Prefill (`M > 32`): fused Triton prep/epilogues paired with folded BF16 `F.linear`.
"""
from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from vllm.triton_utils import tl, triton
    from triton.language.extra import libdevice as _triton_libdevice
    _HAS_TRITON = True
except Exception:
    try:
        import triton
        import triton.language as tl
        from triton.language.extra import libdevice as _triton_libdevice
        _HAS_TRITON = True
    except Exception:
        triton = None  # type: ignore[assignment]
        tl = None  # type: ignore[assignment]
        _triton_libdevice = None  # type: ignore[assignment]
        _HAS_TRITON = False

_EPS = 1e-6
_DECODE_MAX_M = 32
_PDL_SUPPORT_CACHE: dict[int, bool] = {}


def _supports_pdl(device: torch.device) -> bool:
    if not _HAS_TRITON or device.type != "cuda":
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _PDL_SUPPORT_CACHE.get(idx)
    if cached is None:
        major, _ = torch.cuda.get_device_capability(idx)
        cached = major >= 9 and hasattr(tl.extra.cuda, "gdc_wait")
        _PDL_SUPPORT_CACHE[idx] = cached
    return cached


def _select_split_k(n: int, k: int, bn: int = 16, bk: int = 256) -> int:
    n_tiles = max(1, (n + bn - 1) // bn)
    k_tiles = max(1, (k + bk - 1) // bk)
    max_sk = min(k_tiles, 12, max(1, 160 // n_tiles))
    if max_sk < 2:
        return 1
    divisors = [s for s in range(2, max_sk + 1) if k_tiles % s == 0]
    if divisors and divisors[-1] * n_tiles >= int(0.80 * max_sk * n_tiles):
        return divisors[-1]
    return max_sk


if _HAS_TRITON:

    @triton.jit
    def _gelu_exact(x):
        return 0.5 * x * (1.0 + _triton_libdevice.erf(x * 0.7071067811865475))

    @triton.jit
    def _ctx_prep_1pass_kernel(
        AUX,
        BASE_H,
        ALPHA,
        GATE_TENSOR,
        U_OUT,
        NEG_MEAN_RSTD,
        OUT_SCALE,
        gate_scale_f,
        stride_aux,
        stride_base,
        stride_u,
        D: tl.constexpr,
        USE_ALL_4: tl.constexpr,
        HAS_GATE_TENSOR: tl.constexpr,
        EPS_RMS: tl.constexpr,
        EPS_LN: tl.constexpr,
        BLOCK_D: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        row = tl.program_id(0).to(tl.int64)
        aux_row = AUX + row * stride_aux
        base_row = BASE_H + row * stride_base
        u_row = U_OUT + row * stride_u

        c = tl.arange(0, BLOCK_D)
        m = c < D

        x23 = tl.load(aux_row + D + c, mask=m, other=0.0).to(tl.float32)
        x41 = tl.load(aux_row + 2 * D + c, mask=m, other=0.0).to(tl.float32)
        x48 = tl.load(aux_row + 3 * D + c, mask=m, other=0.0).to(tl.float32)
        xb = tl.load(base_row + c, mask=m, other=0.0).to(tl.float32)

        s23 = tl.sum(x23, axis=0)
        ss23 = tl.sum(x23 * x23, axis=0)
        s41 = tl.sum(x41, axis=0)
        ss41 = tl.sum(x41 * x41, axis=0)
        s48 = tl.sum(x48, axis=0)
        ss48 = tl.sum(x48 * x48, axis=0)
        d23_41 = tl.sum(x23 * x41, axis=0)
        d41_48 = tl.sum(x41 * x48, axis=0)
        ss_base = tl.sum(xb * xb, axis=0)

        inv_d = 1.0 / D
        inv23 = tl.rsqrt(ss23 * inv_d + EPS_RMS)
        inv41 = tl.rsqrt(ss41 * inv_d + EPS_RMS)
        inv48 = tl.rsqrt(ss48 * inv_d + EPS_RMS)
        rms_b = tl.sqrt(ss_base * inv_d + EPS_RMS)

        su23 = s23 * inv23
        su41 = s41 * inv41
        su48 = s48 * inv48
        ssu23 = ss23 * (inv23 * inv23)
        ssu41 = ss41 * (inv41 * inv41)
        ssu48 = ss48 * (inv48 * inv48)
        dot23_41 = d23_41 * (inv23 * inv41)
        dot41_48 = d41_48 * (inv41 * inv48)

        if USE_ALL_4:
            x5 = tl.load(aux_row + c, mask=m, other=0.0).to(tl.float32)
            ss5 = tl.sum(x5 * x5, axis=0)
            d5_23 = tl.sum(x5 * x23, axis=0)
            inv5 = tl.rsqrt(ss5 * inv_d + EPS_RMS)
            ssu5 = ss5 * (inv5 * inv5)
            dot5_23 = d5_23 * (inv5 * inv23)
            in_dim_inv = 1.0 / (7.0 * D)
            # sum([u5, u23, u41, u48, u23-u5, u41-u23, u48-u41]) = u23 + u41 + 2*u48
            mean = (su23 + su41 + 2.0 * su48) * in_dim_inv
            sum_sq = (
                2.0 * ssu5
                + 3.0 * ssu23
                + 3.0 * ssu41
                + 2.0 * ssu48
                - 2.0 * dot5_23
                - 2.0 * dot23_41
                - 2.0 * dot41_48
            )
        else:
            in_dim_inv = 1.0 / (4.0 * D)
            # sum([u23, u41, u41-u23, u48-u41]) = u41 + u48
            mean = (su41 + su48) * in_dim_inv
            sum_sq = (
                2.0 * ssu23
                + 3.0 * ssu41
                + ssu48
                - 2.0 * dot23_41
                - 2.0 * dot41_48
            )

        var = tl.maximum(sum_sq * in_dim_inv - mean * mean, 0.0)
        rstd = tl.rsqrt(var + EPS_LN)

        alpha_val = tl.load(ALPHA).to(tl.float32)
        gs = tl.load(GATE_TENSOR).to(tl.float32) if HAS_GATE_TENSOR else gate_scale_f
        g = _triton_libdevice.tanh(alpha_val) * gs
        tl.store(NEG_MEAN_RSTD + row, -mean * rstd)
        tl.store(OUT_SCALE + row, g * rms_b)

        sc23 = inv23 * rstd
        sc41 = inv41 * rstd
        sc48 = inv48 * rstd
        if USE_ALL_4:
            sc5 = inv5 * rstd
            tl.store(u_row + c, (x5 * sc5).to(U_OUT.dtype.element_ty), mask=m)
            tl.store(u_row + D + c, (x23 * sc23).to(U_OUT.dtype.element_ty), mask=m)
            tl.store(u_row + 2 * D + c, (x41 * sc41).to(U_OUT.dtype.element_ty), mask=m)
            tl.store(u_row + 3 * D + c, (x48 * sc48).to(U_OUT.dtype.element_ty), mask=m)
        else:
            tl.store(u_row + c, (x23 * sc23).to(U_OUT.dtype.element_ty), mask=m)
            tl.store(u_row + D + c, (x41 * sc41).to(U_OUT.dtype.element_ty), mask=m)
            tl.store(u_row + 2 * D + c, (x48 * sc48).to(U_OUT.dtype.element_ty), mask=m)

        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _fc1_splitk_kernel(
        X,
        W,
        Partial,
        M,
        N,
        K,
        SX,
        SW,
        SP_K,
        SP_M,
        BN: tl.constexpr,
        BK: tl.constexpr,
        MP: tl.constexpr,
        SPLIT_K: tl.constexpr,
        IS_FP8: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        cols = pid_n * BN + tl.arange(0, BN)
        num_k_tiles = tl.cdiv(K, BK)
        base_tiles = num_k_tiles // SPLIT_K
        rem_tiles = num_k_tiles % SPLIT_K
        k_tile_start = pid_k * base_tiles + tl.minimum(pid_k, rem_tiles)
        k_tile_count = base_tiles + (pid_k < rem_tiles).to(tl.int32)
        k_start = k_tile_start * BK
        k_end = tl.minimum((k_tile_start + k_tile_count) * BK, K)

        rows = tl.arange(0, MP)
        acc = tl.zeros((MP, BN), tl.float32)
        for k0 in range(k_start, k_end, BK):
            ks = k0 + tl.arange(0, BK)
            w = tl.load(
                W + cols[None, :].to(tl.int64) * SW + ks[:, None],
                (cols[None, :] < N) & (ks[:, None] < k_end),
                other=0,
            )
            x = tl.load(
                X + rows[:, None] * SX + ks[None, :],
                (rows[:, None] < M) & (ks[None, :] < k_end),
                other=0,
            )
            if IS_FP8:
                w = w.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)
            acc += tl.dot(x, w)

        p_base = Partial + pid_k.to(tl.int64) * SP_K
        tl.store(
            p_base + rows[:, None].to(tl.int64) * SP_M + cols[None, :],
            acc,
            (rows[:, None] < M) & (cols[None, :] < N),
        )
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _fc1_reduce_mid_tiled_kernel(
        Partial,
        W1_SCALE,
        B1_EFF,
        W1_ROW_SUM,
        NEG_MEAN_RSTD,
        MID_NORM_W,
        MID_NORM_B,
        W_MID,
        B_MID,
        H2_OUT,
        SP_K,
        SP_M,
        SW_MID,
        SH2,
        D_BOT: tl.constexpr,
        D_BOT_PAD: tl.constexpr,
        SPLIT_K: tl.constexpr,
        HAS_W1_SCALE: tl.constexpr,
        EPS_MID: tl.constexpr,
        BLOCK_O: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        row = tl.program_id(0).to(tl.int64)
        pid_o = tl.program_id(1)
        c = tl.arange(0, D_BOT_PAD)
        cm = c < D_BOT

        acc = tl.zeros((D_BOT_PAD,), tl.float32)
        base = Partial + row * SP_M + c
        for s in tl.static_range(SPLIT_K):
            acc += tl.load(base + s * SP_K, mask=cm, other=0.0)
        if HAS_W1_SCALE:
            acc *= tl.load(W1_SCALE + c, mask=cm, other=0.0)
        b1 = tl.load(B1_EFF + c, mask=cm, other=0.0)
        rsum = tl.load(W1_ROW_SUM + c, mask=cm, other=0.0)
        nmr = tl.load(NEG_MEAN_RSTD + row)
        h1 = tl.where(cm, _gelu_exact(acc + b1 + nmr * rsum), 0.0)

        inv_bot = 1.0 / D_BOT
        mean = tl.sum(h1, axis=0) * inv_bot
        diff = tl.where(cm, h1 - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) * inv_bot
        rstd = tl.rsqrt(var + EPS_MID)
        mw = tl.load(MID_NORM_W + c, mask=cm, other=0.0).to(tl.float32)
        mb = tl.load(MID_NORM_B + c, mask=cm, other=0.0).to(tl.float32)
        h1_norm = tl.where(cm, (diff * rstd * mw + mb).to(tl.bfloat16).to(tl.float32), 0.0)

        o = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
        om = o < D_BOT
        w = tl.load(
            W_MID + o[:, None].to(tl.int64) * SW_MID + c[None, :],
            mask=om[:, None] & cm[None, :],
            other=0.0,
        ).to(tl.float32)
        dot = tl.sum(w * h1_norm[None, :], axis=1)
        bm = tl.load(B_MID + o, mask=om, other=0.0).to(tl.float32)
        mid_g = _gelu_exact(dot + bm)

        h1_s = tl.zeros((BLOCK_O,), tl.float32)
        sb = Partial + row * SP_M + o
        for s in tl.static_range(SPLIT_K):
            h1_s += tl.load(sb + s * SP_K, mask=om, other=0.0)
        if HAS_W1_SCALE:
            h1_s *= tl.load(W1_SCALE + o, mask=om, other=0.0)
        h1_s = _gelu_exact(
            h1_s
            + tl.load(B1_EFF + o, mask=om, other=0.0)
            + nmr * tl.load(W1_ROW_SUM + o, mask=om, other=0.0)
        )
        tl.store(
            H2_OUT + row * SH2 + o,
            (h1_s + mid_g).to(H2_OUT.dtype.element_ty),
            mask=om,
        )
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _fc_out_epilogue_kernel(
        H2,
        W_OUT,
        W_OUT_S,
        B_OUT,
        BASE_H,
        OUT_SCALE,
        OUT,
        M,
        N,
        SH2,
        SW,
        SB,
        SO,
        D_BOT: tl.constexpr,
        D_BOT_PAD: tl.constexpr,
        BN: tl.constexpr,
        MP: tl.constexpr,
        IS_FP8: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        pid = tl.program_id(0)
        rows = tl.arange(0, MP)
        rm = rows < M
        cols = pid * BN + tl.arange(0, BN)
        cm = cols < N
        ks = tl.arange(0, D_BOT_PAD)
        km = ks < D_BOT

        x = tl.load(
            H2 + rows[:, None].to(tl.int64) * SH2 + ks[None, :],
            mask=rm[:, None] & km[None, :],
            other=0.0,
        )
        w = tl.load(
            W_OUT + cols[None, :].to(tl.int64) * SW + ks[:, None],
            mask=cm[None, :] & km[:, None],
            other=0,
        )
        if IS_FP8:
            w = w.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)
        delta = tl.dot(x, w)
        if IS_FP8:
            delta = delta * tl.load(W_OUT_S + cols, mask=cm, other=0.0)[None, :]
        delta = delta + tl.load(B_OUT + cols, mask=cm, other=0.0).to(tl.float32)[None, :]

        sc = tl.load(OUT_SCALE + rows, mask=rm, other=0.0)[:, None]
        bh = tl.load(
            BASE_H + rows[:, None].to(tl.int64) * SB + cols[None, :],
            mask=rm[:, None] & cm[None, :],
            other=0.0,
        )
        out = tl.where(
            sc == 0.0,
            bh,
            (bh.to(tl.float32) + sc * delta).to(OUT.dtype.element_ty),
        )
        tl.store(
            OUT + rows[:, None].to(tl.int64) * SO + cols[None, :],
            out,
            mask=rm[:, None] & cm[None, :],
        )

    @triton.jit
    def _prefill_mid_epilogue_kernel(
        FC1_OUT,
        B1_EFF,
        W1_ROW_SUM,
        NEG_MEAN_RSTD,
        MID_W,
        MID_B,
        H1_OUT,
        H1_NORM_OUT,
        S_IN,
        S_OUT,
        D_BOT: tl.constexpr,
        D_BOT_PAD: tl.constexpr,
        EPS_MID: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        c = tl.arange(0, D_BOT_PAD)
        cm = c < D_BOT
        acc = tl.load(FC1_OUT + row * S_IN + c, mask=cm, other=0.0).to(tl.float32)
        b1 = tl.load(B1_EFF + c, mask=cm, other=0.0)
        rsum = tl.load(W1_ROW_SUM + c, mask=cm, other=0.0)
        nmr = tl.load(NEG_MEAN_RSTD + row)
        h1 = tl.where(cm, _gelu_exact(acc + b1 + nmr * rsum), 0.0)
        tl.store(H1_OUT + row * S_OUT + c, h1.to(H1_OUT.dtype.element_ty), mask=cm)

        inv_bot = 1.0 / D_BOT
        mean = tl.sum(h1, axis=0) * inv_bot
        diff = tl.where(cm, h1 - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) * inv_bot
        rstd = tl.rsqrt(var + EPS_MID)
        mw = tl.load(MID_W + c, mask=cm, other=0.0).to(tl.float32)
        mb = tl.load(MID_B + c, mask=cm, other=0.0).to(tl.float32)
        tl.store(
            H1_NORM_OUT + row * S_OUT + c,
            (diff * rstd * mw + mb).to(H1_NORM_OUT.dtype.element_ty),
            mask=cm,
        )

    @triton.jit
    def _prefill_gelu_add_kernel(
        MID_OUT,
        H1,
        H2_OUT,
        S_IN,
        S_H1,
        S_OUT,
        D_BOT: tl.constexpr,
        D_BOT_PAD: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        c = tl.arange(0, D_BOT_PAD)
        cm = c < D_BOT
        x = tl.load(MID_OUT + row * S_IN + c, mask=cm, other=0.0).to(tl.float32)
        h1 = tl.load(H1 + row * S_H1 + c, mask=cm, other=0.0).to(tl.float32)
        tl.store(
            H2_OUT + row * S_OUT + c,
            (h1 + _gelu_exact(x)).to(H2_OUT.dtype.element_ty),
            mask=cm,
        )

    @triton.jit
    def _prefill_out_epilogue_kernel(
        DELTA,
        BASE_H,
        OUT_SCALE,
        OUT,
        SD,
        SB,
        SO,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        c = tl.arange(0, BLOCK_D)
        m = c < D
        sc = tl.load(OUT_SCALE + row)
        bh = tl.load(BASE_H + row * SB + c, mask=m, other=0.0)
        d = tl.load(DELTA + row * SD + c, mask=m, other=0.0).to(tl.float32)
        out = tl.where(
            sc == 0.0,
            bh,
            (bh.to(tl.float32) + sc * d).to(OUT.dtype.element_ty),
        )
        tl.store(OUT + row * SO + c, out, mask=m)


def _rms_norm_unit(
    x: torch.Tensor, eps: float = _EPS
) -> tuple[torch.Tensor, torch.Tensor]:
    xf = x.float()
    rms = torch.sqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return xf / rms, rms


class ContextTrajectoryGraft(nn.Module):
    """Position-agnostic zero-init residual trajectory adapter (~3.04M params)."""

    def __init__(
        self,
        d_model: int = 2304,
        d_bot: int = 256,
        use_all_4_layers: bool = False,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_bot = d_bot
        self.use_all_4_layers = use_all_4_layers
        self.compute_dtype = compute_dtype
        in_mult = 7 if use_all_4_layers else 4
        in_dim = in_mult * d_model
        self.in_norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, d_bot)
        self.mid_norm = nn.LayerNorm(d_bot)
        self.fc_mid = nn.Linear(d_bot, d_bot)
        self.fc_out = nn.Linear(d_bot, d_model)
        nn.init.normal_(self.fc_out.weight, std=1e-2)
        nn.init.zeros_(self.fc_out.bias)
        self.alpha = nn.Parameter(torch.zeros(1))
        self.gate_scale: float | torch.Tensor = 1.0
        self.kernel_mode: str | None = None
        self._fused_cache: dict[str, Any] | None = None
        self._fused_cache_key: tuple[Any, ...] | None = None

    def _weight_cache_key(self, use_fp8: bool) -> tuple[Any, ...]:
        return (
            self.fc1.weight.device,
            use_fp8,
            self.in_norm.weight.data_ptr(),
            self.in_norm.weight._version,
            self.in_norm.bias.data_ptr(),
            self.in_norm.bias._version,
            self.fc1.weight.data_ptr(),
            self.fc1.weight._version,
            self.fc1.bias.data_ptr(),
            self.fc1.bias._version,
            self.mid_norm.weight.data_ptr(),
            self.mid_norm.weight._version,
            self.mid_norm.bias.data_ptr(),
            self.mid_norm.bias._version,
            self.fc_mid.weight.data_ptr(),
            self.fc_mid.weight._version,
            self.fc_mid.bias.data_ptr(),
            self.fc_mid.bias._version,
            self.fc_out.weight.data_ptr(),
            self.fc_out.weight._version,
            self.fc_out.bias.data_ptr(),
            self.fc_out.bias._version,
        )

    @torch.no_grad()
    def prepare_fused(self, *, use_fp8: bool | None = None) -> dict[str, Any]:
        """Precompute algebraically folded weights for the fused Triton path.

        Call once after loading / moving weights (before CUDAGraph capture) so
        capture performs zero persistent allocations or host synchronization.
        """
        if use_fp8 is None:
            mode = self._resolve_kernel_mode()
            use_fp8 = mode == "fused_fp8"
        key = self._weight_cache_key(use_fp8)
        if self._fused_cache is not None and self._fused_cache_key == key:
            return self._fused_cache

        gamma = self.in_norm.weight.float()
        beta = self.in_norm.bias.float()
        w1 = self.fc1.weight.float()
        b1 = self.fc1.bias.float()
        w1g = w1 * gamma[None, :]
        b1_eff = (b1 + w1 @ beta).contiguous()
        w1_row_sum = w1g.sum(dim=-1).contiguous()

        if self.use_all_4_layers:
            # feat = [u5, u23, u41, u48, u23-u5, u41-u23, u48-u41]
            w0, w1_, w2, w3, w4, w5, w6 = w1g.chunk(7, dim=-1)
            w1_folded_f = torch.cat(
                [w0 - w4, w1_ + w4 - w5, w2 + w5 - w6, w3 + w6], dim=-1
            ).contiguous()
        else:
            # feat = [u23, u41, u41-u23, u48-u41]
            w0, w1_, w2, w3 = w1g.chunk(4, dim=-1)
            w1_folded_f = torch.cat(
                [w0 - w2, w1_ + w2 - w3, w3], dim=-1
            ).contiguous()

        w1_bf16 = w1_folded_f.to(torch.bfloat16).contiguous()
        w_mid_bf16 = self.fc_mid.weight.to(torch.bfloat16).contiguous()
        b_mid_bf16 = self.fc_mid.bias.to(torch.bfloat16).contiguous()
        w_out_bf16 = self.fc_out.weight.to(torch.bfloat16).contiguous()
        b_out_bf16 = self.fc_out.bias.to(torch.bfloat16).contiguous()

        cache: dict[str, Any] = {
            "w1_bf16": w1_bf16,
            "b1_eff": b1_eff,
            "w1_row_sum": w1_row_sum,
            "mid_w": self.mid_norm.weight.float().contiguous(),
            "mid_b": self.mid_norm.bias.float().contiguous(),
            "w_mid": w_mid_bf16,
            "b_mid": b_mid_bf16,
            "w_out": w_out_bf16,
            "b_out": b_out_bf16,
            "use_fp8": use_fp8,
            "w1_q": w1_bf16,
            "w1_s": b1_eff,
            "wout_q": w_out_bf16,
            "wout_s": b_out_bf16,
        }
        if use_fp8:
            def _quant_e4m3(wf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                s = (wf.abs().amax(dim=-1) / 448.0).clamp_min(1e-30).contiguous()
                q = (
                    (wf / s[:, None])
                    .clamp_(-448.0, 448.0)
                    .to(torch.float8_e4m3fn)
                    .view(torch.uint8)
                    .contiguous()
                )
                return q, s

            w1_q, w1_s = _quant_e4m3(w1_folded_f)
            wout_q, wout_s = _quant_e4m3(self.fc_out.weight.float())
            cache["w1_q"] = w1_q
            cache["w1_s"] = w1_s
            cache["wout_q"] = wout_q
            cache["wout_s"] = wout_s

        self._fused_cache = cache
        self._fused_cache_key = key
        return cache

    def _resolve_kernel_mode(self) -> str:
        if self.kernel_mode is not None:
            return self.kernel_mode
        return os.environ.get("E22_DFLASH_CTX_GRAFT_KERNEL", "fused").strip().lower()

    def _build_features(self, aux: torch.Tensor) -> torch.Tensor:
        l5, l23, l41, l48 = aux.chunk(4, dim=-1)
        u23, _ = _rms_norm_unit(l23)
        u41, _ = _rms_norm_unit(l41)
        u48, _ = _rms_norm_unit(l48)
        if self.use_all_4_layers:
            u5, _ = _rms_norm_unit(l5)
            return torch.cat(
                [u5, u23, u41, u48, u23 - u5, u41 - u23, u48 - u41], dim=-1
            )
        return torch.cat([u23, u41, u41 - u23, u48 - u41], dim=-1)

    def forward_eager(self, aux: torch.Tensor, base_h: torch.Tensor) -> torch.Tensor:
        # aux: [T, 4 * d_model], base_h: [T, d_model]
        feat = self._build_features(aux)
        if self.compute_dtype != torch.float32:
            feat = feat.to(self.compute_dtype)
        h = F.gelu(self.fc1(self.in_norm(feat)))
        h = h + F.gelu(self.fc_mid(self.mid_norm(h)))
        delta = self.fc_out(h)
        _, rms_b = _rms_norm_unit(base_h)
        g = torch.tanh(self.alpha.float()) * self.gate_scale
        return (base_h.float() + g * rms_b * delta.float()).to(base_h.dtype)

    def _forward_fused(
        self, aux: torch.Tensor, base_h: torch.Tensor, *, use_fp8: bool
    ) -> torch.Tensor:
        m = aux.shape[0]
        if m == 0:
            return base_h.clone()

        if aux.stride(-1) != 1:
            aux = aux.contiguous()
        if base_h.stride(-1) != 1:
            base_h = base_h.contiguous()

        key = self._weight_cache_key(use_fp8)
        if self._fused_cache is not None and self._fused_cache_key == key:
            cache = self._fused_cache
        elif torch.cuda.is_current_stream_capturing():
            return self.forward_eager(aux, base_h)
        else:
            cache = self.prepare_fused(use_fp8=use_fp8)

        d_model = self.d_model
        d_bot = self.d_bot
        d_bot_pad = triton.next_power_of_2(d_bot)
        block_d = triton.next_power_of_2(d_model)
        k_eff = (4 if self.use_all_4_layers else 3) * d_model
        is_decode = m <= _DECODE_MAX_M
        use_pdl = is_decode and _supports_pdl(aux.device)

        has_gate_tensor = isinstance(self.gate_scale, torch.Tensor)
        gate_tensor = self.gate_scale if has_gate_tensor else self.alpha
        gate_scale_f = 0.0 if has_gate_tensor else float(self.gate_scale)

        u_scaled = torch.empty((m, k_eff), device=aux.device, dtype=torch.bfloat16)
        neg_mean_rstd = torch.empty((m,), device=aux.device, dtype=torch.float32)
        out_scale = torch.empty((m,), device=aux.device, dtype=torch.float32)

        _ctx_prep_1pass_kernel[(m,)](
            aux,
            base_h,
            self.alpha,
            gate_tensor,
            u_scaled,
            neg_mean_rstd,
            out_scale,
            gate_scale_f,
            aux.stride(0),
            base_h.stride(0),
            u_scaled.stride(0),
            D=d_model,
            USE_ALL_4=self.use_all_4_layers,
            HAS_GATE_TENSOR=has_gate_tensor,
            EPS_RMS=_EPS,
            EPS_LN=self.in_norm.eps,
            BLOCK_D=block_d,
            USE_PDL=use_pdl,
            num_warps=8,
            launch_pdl=use_pdl,
        )

        if not is_decode:
            fc1_out = F.linear(u_scaled, cache["w1_bf16"])
            h1 = torch.empty((m, d_bot), device=aux.device, dtype=torch.bfloat16)
            h1_norm = torch.empty((m, d_bot), device=aux.device, dtype=torch.bfloat16)
            _prefill_mid_epilogue_kernel[(m,)](
                fc1_out,
                cache["b1_eff"],
                cache["w1_row_sum"],
                neg_mean_rstd,
                cache["mid_w"],
                cache["mid_b"],
                h1,
                h1_norm,
                fc1_out.stride(0),
                h1.stride(0),
                D_BOT=d_bot,
                D_BOT_PAD=d_bot_pad,
                EPS_MID=self.mid_norm.eps,
                num_warps=2,
            )
            mid_out = F.linear(h1_norm, cache["w_mid"], cache["b_mid"])
            h2 = torch.empty((m, d_bot), device=aux.device, dtype=torch.bfloat16)
            _prefill_gelu_add_kernel[(m,)](
                mid_out,
                h1,
                h2,
                mid_out.stride(0),
                h1.stride(0),
                h2.stride(0),
                D_BOT=d_bot,
                D_BOT_PAD=d_bot_pad,
                num_warps=2,
            )
            delta = F.linear(h2, cache["w_out"], cache["b_out"])
            out = torch.empty_like(base_h)
            _prefill_out_epilogue_kernel[(m,)](
                delta,
                base_h,
                out_scale,
                out,
                delta.stride(0),
                base_h.stride(0),
                out.stride(0),
                D=d_model,
                BLOCK_D=block_d,
                num_warps=8,
            )
            return out

        mp = 16 if m <= 16 else 32
        bn1 = 16
        bk1 = 256
        sk = _select_split_k(d_bot, k_eff, bn=bn1, bk=bk1)
        partial = torch.empty((sk, m, d_bot), device=aux.device, dtype=torch.float32)

        w1_ptr = cache["w1_q"] if use_fp8 else cache["w1_bf16"]
        _fc1_splitk_kernel[(triton.cdiv(d_bot, bn1), sk)](
            u_scaled,
            w1_ptr,
            partial,
            m,
            d_bot,
            k_eff,
            u_scaled.stride(0),
            w1_ptr.stride(0),
            m * d_bot,
            d_bot,
            BN=bn1,
            BK=bk1,
            MP=mp,
            SPLIT_K=sk,
            IS_FP8=use_fp8,
            USE_PDL=use_pdl,
            num_warps=4,
            num_stages=3,
            launch_pdl=use_pdl,
        )

        block_o = 32 if m <= 20 else 64
        if block_o > d_bot_pad:
            block_o = d_bot_pad
        h2 = torch.empty((m, d_bot), device=aux.device, dtype=torch.bfloat16)
        _fc1_reduce_mid_tiled_kernel[(m, triton.cdiv(d_bot, block_o))](
            partial,
            cache["w1_s"],
            cache["b1_eff"],
            cache["w1_row_sum"],
            neg_mean_rstd,
            cache["mid_w"],
            cache["mid_b"],
            cache["w_mid"],
            cache["b_mid"],
            h2,
            m * d_bot,
            d_bot,
            cache["w_mid"].stride(0),
            h2.stride(0),
            D_BOT=d_bot,
            D_BOT_PAD=d_bot_pad,
            SPLIT_K=sk,
            HAS_W1_SCALE=use_fp8,
            EPS_MID=self.mid_norm.eps,
            BLOCK_O=block_o,
            USE_PDL=use_pdl,
            num_warps=4,
            launch_pdl=use_pdl,
        )

        out = torch.empty_like(base_h)
        wout_ptr = cache["wout_q"] if use_fp8 else cache["w_out"]
        bn_out = 16
        _fc_out_epilogue_kernel[(triton.cdiv(d_model, bn_out),)](
            h2,
            wout_ptr,
            cache["wout_s"],
            cache["b_out"],
            base_h,
            out_scale,
            out,
            m,
            d_model,
            h2.stride(0),
            wout_ptr.stride(0),
            base_h.stride(0),
            out.stride(0),
            D_BOT=d_bot,
            D_BOT_PAD=d_bot_pad,
            BN=bn_out,
            MP=mp,
            IS_FP8=use_fp8,
            USE_PDL=use_pdl,
            num_warps=4,
            launch_pdl=use_pdl,
        )
        return out

    def forward(self, aux: torch.Tensor, base_h: torch.Tensor) -> torch.Tensor:
        # aux: [T, 4 * d_model], base_h: [T, d_model]
        mode = self._resolve_kernel_mode()
        if (
            _HAS_TRITON
            and mode in ("fused", "fused_bf16", "fused_fp8")
            and aux.is_cuda
            and base_h.is_cuda
            and not self.training
            and not (torch.is_grad_enabled() and (aux.requires_grad or base_h.requires_grad))
            and self.d_model <= 4096
            and self.d_bot <= 512
        ):
            return self._forward_fused(aux, base_h, use_fp8=(mode == "fused_fp8"))
        return self.forward_eager(aux, base_h)


def load_ctx_graft(
    ckpt_path: str,
    device: torch.device,
    *,
    scale: float = 1.0,
    dtype: torch.dtype = torch.bfloat16,
) -> ContextTrajectoryGraft:
    raw: dict[str, Any] = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    # Accept nested dict (`{"ctx_graft": ...}` / `{"state_dict": ...}`),
    # prefixed state dict (`ctx_graft.*` / `ctx.*`), or bare state dict.
    if isinstance(raw.get("ctx_graft"), dict):
        raw = raw["ctx_graft"]
    elif isinstance(raw.get("state_dict"), dict):
        raw = raw["state_dict"]
    if any(k.startswith("ctx_graft.") for k in raw):
        sd = {k[len("ctx_graft."):]: v for k, v in raw.items() if k.startswith("ctx_graft.")}
    elif any(k.startswith("ctx.") for k in raw):
        sd = {k[len("ctx."):]: v for k, v in raw.items() if k.startswith("ctx.")}
    else:
        sd = raw
    in_dim = int(sd["fc1.weight"].shape[1])
    d_bot = int(sd["fc1.weight"].shape[0])
    d_model = int(sd["fc_out.weight"].shape[0])
    use_all_4 = (in_dim == 7 * d_model)
    assert in_dim in (4 * d_model, 7 * d_model), f"Unexpected ctx_graft in_dim={in_dim} for d_model={d_model}"

    graft = ContextTrajectoryGraft(
        d_model=d_model,
        d_bot=d_bot,
        use_all_4_layers=use_all_4,
        compute_dtype=dtype,
    )
    graft.load_state_dict(sd, strict=True)
    graft.gate_scale = float(scale)
    graft = graft.to(device=device, dtype=dtype).eval()
    # Keep alpha in fp32 for exact tanh scaling
    graft.alpha.data = graft.alpha.data.float()
    if _HAS_TRITON and device.type == "cuda" and graft._resolve_kernel_mode() != "eager":
        graft.prepare_fused()
    return graft


def attach_ctx_graft(
    model: nn.Module,
    ckpt_path: str,
    *,
    scale: float = 1.0,
    dtype: torch.dtype | None = None,
) -> ContextTrajectoryGraft:
    if dtype is None:
        dtype_name = os.environ.get("E22_DFLASH_CTX_GRAFT_DTYPE", "bf16").lower()
        dtype = torch.float32 if dtype_name in ("fp32", "float32") else torch.bfloat16
    device = next(model.parameters()).device
    graft = load_ctx_graft(ckpt_path, device, scale=scale, dtype=dtype)
    model._e22_ctx_graft = graft
    orig_combine = model.combine_hidden_states

    def grafted_combine(hidden_states: torch.Tensor) -> torch.Tensor:
        base_h = orig_combine(hidden_states)
        if not getattr(model.model, "use_aux_hidden_state", True):
            return base_h
        needs_squeeze = hidden_states.dim() == 1
        aux = hidden_states.unsqueeze(0) if needs_squeeze else hidden_states
        bh = base_h.unsqueeze(0) if needs_squeeze else base_h
        out = graft(aux, bh)
        return out.squeeze(0) if needs_squeeze else out

    model.combine_hidden_states = grafted_combine
    return graft
