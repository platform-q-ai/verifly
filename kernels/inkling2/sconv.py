# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 short convolution over a paged sliding-window conv-state cache.

The cache (`[num_blocks, H, N, D]`, see `InklingConvState` in
`vllm/models/inkling2/nvidia/sconv.py`) stores each stream's conv input at every
absolute position. Per token, one launch writes the current input to its slot
and convolves the `W` taps ending at its position: taps inside this forward
are read from `x`, earlier taps from the paged cache, and taps before
position 0 are zero.

Static convolution (fp32 accumulate, oldest tap first)::

    y = (sum_k w[c, k] * x[t - (W - 1) + k] + x[t]) * (W + 1) ** -0.5

Dynamic convolution (newest tap first, per-token per-head tap weights)::

    y = (sum_l (static_w[l, c] + dyn[t, head(c), l]) * x[t - l] + x[t])
        * (2 * W + 1) ** -0.5

`y` is rounded to the input dtype. The K/V variant then L2-clips K and
RMS-normalizes V per head and writes both to the paged KV cache.
"""

import torch

from vllm.models.inkling2.nvidia.ops.norm import qr_clip_rel_tokens, rsqrt
from vllm.triton_utils import tl, triton

_E22_PRO_PREWAIT = __import__("os").environ.get("E22_PRO_PREWAIT", "0")
assert _E22_PRO_PREWAIT in ("0", "1"), f"E22_PRO_PREWAIT must be 0 or 1, got {_E22_PRO_PREWAIT!r}"
_E22_PRO_PREWAIT = tl.constexpr(_E22_PRO_PREWAIT == "1")

_E22_SCONV_PREW = __import__("os").environ.get("E22_SCONV_PREW", "0")
assert _E22_SCONV_PREW in ("0", "1"), f"E22_SCONV_PREW must be 0 or 1, got {_E22_SCONV_PREW!r}"
_E22_SCONV_PREW = tl.constexpr(_E22_SCONV_PREW == "1")

_E22_SCONV_TILE = __import__("os").environ.get("E22_SCONV_TILE", "")
_E22_SCONV_TILE = tuple(int(v) for v in _E22_SCONV_TILE.split(",")) if _E22_SCONV_TILE else None
assert _E22_SCONV_TILE is None or (len(_E22_SCONV_TILE) == 2 and _E22_SCONV_TILE[0] in (1, 2, 4)
                                   and _E22_SCONV_TILE[1] in (128, 256, 512, 1024, 2048)), _E22_SCONV_TILE
_E22_SCONV_TILE_MID = __import__("os").environ.get("E22_SCONV_TILE_MID", "")
_E22_SCONV_TILE_MID = tuple(int(v) for v in _E22_SCONV_TILE_MID.split(",")) if _E22_SCONV_TILE_MID else None
assert _E22_SCONV_TILE_MID is None or len(_E22_SCONV_TILE_MID) == 2, _E22_SCONV_TILE_MID
from vllm.models.inkling2.nvidia.ops.e22b_flags import PDL as _E22B_PDL
from vllm.models.inkling2.nvidia.ops.e22b_flags import PDL_CHAIN as _E22B_PDL_CHAIN_PY
from vllm.models.inkling2.nvidia.ops.e22b_flags import PDL_CHAIN_CX as _E22B_PDL_CHAIN

_E22_DFLASH_TREE_PY = __import__("os").environ.get("E22_DFLASH_TREE", "0") == "1"


@triton.jit
def _tree_load_lags(
    toff,
    qstart,
    req,
    valid,
    tree_active_ptr,
    tree_lag_ptr,
    USE_TREE: tl.constexpr,
    MAX_Q: tl.constexpr = 16,
):
    """Load tree_active and lags 1..3 ONCE per tile (lag 0 is always self / intra)."""
    if USE_TREE:
        tok = toff - qstart
        t_act = (tl.load(tree_active_ptr + req, mask=valid, other=0) != 0) & (tok >= 0) & (tok < MAX_Q)
        tok_c = tl.minimum(tl.maximum(tok, 0), MAX_Q - 1)
        base = tree_lag_ptr + req * (MAX_Q * 4) + tok_c * 4
        p1 = tl.load(base + 1, mask=t_act, other=0)
        p2 = tl.load(base + 2, mask=t_act, other=0)
        p3 = tl.load(base + 3, mask=t_act, other=0)
        return t_act, p1, p2, p3
    z = tl.zeros(toff.shape, dtype=tl.int32)
    return z != 0, z, z, z


@triton.jit
def _tree_lag_resolve_hoisted(
    pos,
    toff,
    qstart,
    valid,
    t_act,
    p_lag,
    lag: tl.constexpr,
    USE_TREE: tl.constexpr,
):
    if lag == 0:
        return pos, toff, valid, valid & False
    src = pos - lag
    row = toff - lag
    in_win = valid & (src >= 0)
    intra = in_win & (row >= qstart)
    cached = in_win & (row < qstart)
    if USE_TREE:
        past = pos - (toff - qstart)
        t_intra = valid & (p_lag >= 0)
        t_row = qstart + tl.maximum(p_lag, 0)
        t_src = past + p_lag
        t_cached = valid & (p_lag < 0) & (t_src >= 0)
        src = tl.where(t_act, t_src, src)
        row = tl.where(t_act, t_row, row)
        intra = tl.where(t_act, t_intra, intra)
        cached = tl.where(t_act, t_cached, cached)
    return src, row, intra, cached


@triton.jit
def _cached_taps(
    cache_ptr,
    cache_col,
    stride_c_blk,
    stride_c_n,
    N,
    c_mask,
    block_table_ptr,
    stride_bt,
    max_blocks,
    req,
    src,
    cached,
):
    safe_src = tl.maximum(src, 0)
    lblk = tl.minimum(safe_src // N, max_blocks - 1)
    blk = tl.load(block_table_ptr + req * stride_bt + lblk, mask=cached, other=0)
    return tl.load(
        cache_ptr
        + blk.to(tl.int64)[:, None] * stride_c_blk
        + (safe_src % N)[:, None] * stride_c_n
        + cache_col[None, :],
        mask=c_mask[None, :] & cached[:, None],
        other=0.0,
    ).to(tl.float32)


@triton.jit
def _cached_tap(
    cache_ptr,
    cache_col,
    stride_c_blk,
    stride_c_n,
    N,
    c_mask,
    block_table_ptr,
    stride_bt,
    max_blocks,
    req,
    pos,
    toff,
    qstart,
    valid,
    lag: tl.constexpr,
    t_act=None,
    p_lag=None,
    USE_TREE: tl.constexpr = False,
):
    if lag == 0:
        return tl.zeros((toff.shape[0], cache_col.shape[0]), dtype=tl.float32)
    src, _, _, cached = _tree_lag_resolve_hoisted(
        pos, toff, qstart, valid, t_act, p_lag, lag, USE_TREE
    )
    return _cached_taps(
        cache_ptr,
        cache_col,
        stride_c_blk,
        stride_c_n,
        N,
        c_mask,
        block_table_ptr,
        stride_bt,
        max_blocks,
        req,
        src,
        cached,
    )


@triton.jit
def _e22_src_rows(src2dst_ptr, rows, row_mask, TOPK: tl.constexpr):
    """E22_COMBINE_CONV: each token's top-k `down` rows (-1: none, or masked)."""
    slots = tl.arange(0, TOPK)[None, :]
    r = tl.load(src2dst_ptr + rows.to(tl.int64)[:, None] * TOPK + slots, mask=row_mask[:, None], other=-1)
    return r.to(tl.int64)


@triton.jit
def _e22_combine(down_ptr, stride_x, r, coff, mask, TOPK: tl.constexpr):
    """E22_COMBINE_CONV: `_combine_kernel`'s bf16 rows: the fp32 sum of the `down` rows `r`
    (-1 counts 0) in slot order, rounded once."""
    acc = tl.zeros(mask.shape, tl.float32)
    slots = tl.arange(0, TOPK)[None, :]
    for slot in tl.static_range(TOPK):
        rs = tl.sum(tl.where(slots == slot, r, 0), axis=1)
        acc += tl.load(
            down_ptr + rs[:, None] * stride_x + coff[None, :], mask=mask & (rs >= 0)[:, None], other=0
        ).to(tl.float32)
    return acc.to(tl.bfloat16)


@triton.jit
def _tap_sum(
    x_ptr,
    stride_x,
    cache_ptr,
    cache_col,
    stride_c_blk,
    stride_c_n,
    N,
    weight_ptr,
    stride_w0,
    stride_w1,
    block_table_ptr,
    stride_bt,
    max_blocks,
    toff,
    coff,
    c_mask,
    tc_mask,
    pos,
    req,
    qstart,
    valid,
    cur,
    W: tl.constexpr,
    dyn_ptr,
    stride_dyn,
    HEAD_DIM: tl.constexpr,
    preloaded=None,
    READ_CACHE: tl.constexpr = False,
    preloaded_w=None,
    pre_rows=None,
    TOPK: tl.constexpr = 0,
    t_act=None,
    p1=None,
    p2=None,
    p3=None,
    USE_TREE: tl.constexpr = False,
):
    """Weighted sum of the W taps; earlier steps' taps come from
    `preloaded` or, with READ_CACHE, from the cache (else they are zero)."""
    dtype = cache_ptr.dtype.element_ty
    acc = tl.zeros(cur.shape, dtype=tl.float32)
    for k in tl.static_range(W):
        lag = k if dyn_ptr is not None else W - 1 - k
        if lag == 0:
            xt = tl.where(c_mask[None, :] & valid[:, None], cur.to(tl.float32), 0.0)
        else:
            p_lag = p1 if lag == 1 else (p2 if lag == 2 else p3)
            src, row, intra, cached = _tree_lag_resolve_hoisted(
                pos, toff, qstart, valid, t_act, p_lag, lag, USE_TREE
            )
            if TOPK == 0:
                xt = (
                    tl.load(
                        x_ptr + tl.maximum(row, 0)[:, None] * stride_x + coff[None, :],
                        mask=c_mask[None, :] & intra[:, None],
                        other=0.0,
                    )
                    .to(dtype)
                    .to(tl.float32)
                )
            else:  # E22_COMBINE_CONV: the static conv's lag W - 1 - k row, indices loaded before the wait
                xt = (
                    _e22_combine(x_ptr, stride_x, pre_rows[W - 1 - k], coff, c_mask[None, :] & intra[:, None], TOPK)
                    .to(dtype)
                    .to(tl.float32)
                )
            if preloaded is not None:
                xt += preloaded[k]
            elif READ_CACHE:
                xt += _cached_taps(
                    cache_ptr,
                    cache_col,
                    stride_c_blk,
                    stride_c_n,
                    N,
                    c_mask,
                    block_table_ptr,
                    stride_bt,
                    max_blocks,
                    req,
                    src,
                    cached,
                )
        value = xt
        if dyn_ptr is not None:
            w = tl.load(
                weight_ptr + lag * stride_w0 + coff * stride_w1, mask=c_mask, other=0
            ).to(tl.float32)
            dyn = tl.load(
                dyn_ptr
                + toff[:, None] * stride_dyn
                + (coff // HEAD_DIM)[None, :] * W
                + lag,
                mask=tc_mask,
                other=0,
            ).to(tl.float32)
            w = w[None, :] + dyn
        elif preloaded_w is not None:  # E22_SCONV_PREW: loaded before the PDL wait
            w = preloaded_w[k]
        else:
            w = tl.load(
                weight_ptr + coff * stride_w0 + k * stride_w1, mask=c_mask, other=0
            )
            w = w.to(dtype).to(tl.float32)[None, :]
        acc = value * w if dyn_ptr is not None and k == 0 else tl.fma(value, w, acc)
    return acc


@triton.jit
def _conv(
    x_ptr,  # [T, C] current-token inputs (also the residual)
    stride_x,
    cache_ptr,  # [num_blocks, H, N, D] paged conv-state cache
    cache_col,  # [C] offset of each channel within a cache block row
    stride_c_blk,
    stride_c_n,
    N,
    weight_ptr,  # static: [C, W]; dynamic: [W, C]
    stride_w0,
    stride_w1,
    pos_ptr,  # [T] absolute positions
    seq_idx_ptr,  # [T] request of each token
    slot_ptr,  # [T] flat cache slot (< 0: padding)
    block_table_ptr,  # [num_reqs, max_blocks]
    stride_bt,
    max_blocks,
    qstart_ptr,  # [T] first row of each token's request
    scale,
    toff,
    coff,
    t_mask,
    c_mask,
    W: tl.constexpr,
    dyn_ptr=None,  # dynamic: [T, C // HEAD_DIM, W]
    stride_dyn=0,
    HEAD_DIM: tl.constexpr = 1,
    SKIP_IDLE_CACHE: tl.constexpr = False,
    CACHE_FIRST: tl.constexpr = False,
    tile_reads_cache=True,
    CACHE_FIRST_DYN: tl.constexpr = False,
    src2dst_ptr=None,
    TOPK: tl.constexpr = 0,
    tree_active_ptr=None,
    tree_lag_ptr=None,
    USE_TREE: tl.constexpr = False,
    MAX_Q: tl.constexpr = 16,
):
    """Store the current inputs to the cache; return `y` in fp32.

    With `CACHE_FIRST` (static W=4 conv), the taps from earlier steps are
    loaded before waiting on the producer of `x` (PDL).
    """
    tc_mask = t_mask[:, None] & c_mask[None, :]
    slot = tl.load(slot_ptr + toff, mask=t_mask, other=-1)
    valid = slot >= 0
    pos = tl.load(pos_ptr + toff, mask=t_mask, other=0)
    req = tl.load(seq_idx_ptr + toff, mask=t_mask, other=0)
    qstart = tl.load(qstart_ptr + toff, mask=t_mask, other=0)
    t_act, p1, p2, p3 = _tree_load_lags(
        toff, qstart, req, valid, tree_active_ptr, tree_lag_ptr, USE_TREE, MAX_Q
    )
    if CACHE_FIRST:
        tl.static_assert(W == 4 and dyn_ptr is None)
        taps = (
            cache_ptr,
            cache_col,
            stride_c_blk,
            stride_c_n,
            N,
            c_mask,
            block_table_ptr,
            stride_bt,
            max_blocks,
            req,
            pos,
            toff,
            qstart,
            valid,
        )
        cached0 = _cached_tap(*taps, 3, t_act, p3, USE_TREE)
        cached1 = _cached_tap(*taps, 2, t_act, p2, USE_TREE)
        cached2 = _cached_tap(*taps, 1, t_act, p1, USE_TREE)
        cached3 = tl.zeros((toff.shape[0], cache_col.shape[0]), dtype=tl.float32)
        if _E22_SCONV_PREW:  # static weights, as _tap_sum loads them
            wdt = cache_ptr.dtype.element_ty
            pw0 = tl.load(weight_ptr + coff * stride_w0, mask=c_mask, other=0).to(wdt).to(tl.float32)[None, :]
            pw1 = tl.load(weight_ptr + coff * stride_w0 + stride_w1, mask=c_mask, other=0).to(wdt).to(tl.float32)[None, :]
            pw2 = tl.load(weight_ptr + coff * stride_w0 + 2 * stride_w1, mask=c_mask, other=0).to(wdt).to(tl.float32)[None, :]
            pw3 = tl.load(weight_ptr + coff * stride_w0 + 3 * stride_w1, mask=c_mask, other=0).to(wdt).to(tl.float32)[None, :]
        e22_rows = None
        if TOPK > 0:  # E22_COMBINE_CONV: route wrote src2dst before the down GEMM started (as its tiles)
            _, r1, i1, _ = _tree_lag_resolve_hoisted(pos, toff, qstart, valid, t_act, p1, 1, USE_TREE)
            _, r2, i2, _ = _tree_lag_resolve_hoisted(pos, toff, qstart, valid, t_act, p2, 2, USE_TREE)
            _, r3, i3, _ = _tree_lag_resolve_hoisted(pos, toff, qstart, valid, t_act, p3, 3, USE_TREE)
            e22_rows = (
                _e22_src_rows(src2dst_ptr, toff, t_mask, TOPK),
                _e22_src_rows(src2dst_ptr, tl.maximum(r1, 0), i1, TOPK),
                _e22_src_rows(src2dst_ptr, tl.maximum(r2, 0), i2, TOPK),
                _e22_src_rows(src2dst_ptr, tl.maximum(r3, 0), i3, TOPK),
            )
        tl.extra.cuda.gdc_wait()

    if CACHE_FIRST_DYN:  # E22_PRO_PREWAIT: earlier steps' taps, in _tap_sum's k order, before the wait
        tl.static_assert(W == 4)
        dtaps = (
            cache_ptr, cache_col, stride_c_blk, stride_c_n, N, c_mask, block_table_ptr, stride_bt,
            max_blocks, req, pos, toff, qstart, valid,
        )
        z_tap = tl.zeros((toff.shape[0], cache_col.shape[0]), dtype=tl.float32)
        if dyn_ptr is not None:  # lag = k
            dcached = (
                z_tap,
                _cached_tap(*dtaps, 1, t_act, p1, USE_TREE),
                _cached_tap(*dtaps, 2, t_act, p2, USE_TREE),
                _cached_tap(*dtaps, 3, t_act, p3, USE_TREE),
            )
        else:  # lag = W - 1 - k
            dcached = (
                _cached_tap(*dtaps, 3, t_act, p3, USE_TREE),
                _cached_tap(*dtaps, 2, t_act, p2, USE_TREE),
                _cached_tap(*dtaps, 1, t_act, p1, USE_TREE),
                z_tap,
            )
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()  # the attention kernel still launches after the wait
    dtype = cache_ptr.dtype.element_ty
    if TOPK == 0:
        cur = tl.load(x_ptr + toff[:, None] * stride_x + coff[None, :], mask=tc_mask)
    else:  # E22_COMBINE_CONV (CACHE_FIRST tiles only)
        tl.static_assert(CACHE_FIRST and not CACHE_FIRST_DYN and dyn_ptr is None)
        cur = _e22_combine(x_ptr, stride_x, e22_rows[0], coff, tc_mask, TOPK)
    cur = cur.to(dtype)
    safe_slot = tl.maximum(slot, 0)
    dst = (
        cache_ptr
        + (safe_slot // N)[:, None] * stride_c_blk
        + (safe_slot % N)[:, None] * stride_c_n
        + cache_col[None, :]
    )
    tl.store(dst, cur, mask=tc_mask & valid[:, None])

    tap_args = (
        x_ptr,
        stride_x,
        cache_ptr,
        cache_col,
        stride_c_blk,
        stride_c_n,
        N,
        weight_ptr,
        stride_w0,
        stride_w1,
        block_table_ptr,
        stride_bt,
        max_blocks,
        toff,
        coff,
        c_mask,
        tc_mask,
        pos,
        req,
        qstart,
        valid,
        cur,
    )
    # Only tiles with a token among the first W - 1 of a request read taps
    # from the cache; SKIP_IDLE_CACHE branches around the others' loads once.
    if CACHE_FIRST_DYN:
        acc = _tap_sum(*tap_args, W, dyn_ptr, stride_dyn, HEAD_DIM, dcached, t_act=t_act, p1=p1, p2=p2, p3=p3, USE_TREE=USE_TREE)
    elif CACHE_FIRST:
        preloaded = (cached0, cached1, cached2, cached3)
        if _E22_SCONV_PREW:
            acc = _tap_sum(
                *tap_args, W, dyn_ptr, stride_dyn, HEAD_DIM, preloaded, preloaded_w=(pw0, pw1, pw2, pw3),
                pre_rows=e22_rows, TOPK=TOPK, t_act=t_act, p1=p1, p2=p2, p3=p3, USE_TREE=USE_TREE,
            )
        else:
            acc = _tap_sum(
                *tap_args, W, dyn_ptr, stride_dyn, HEAD_DIM, preloaded, pre_rows=e22_rows, TOPK=TOPK,
                t_act=t_act, p1=p1, p2=p2, p3=p3, USE_TREE=USE_TREE,
            )
    elif not SKIP_IDLE_CACHE or tile_reads_cache:
        acc = _tap_sum(*tap_args, W, dyn_ptr, stride_dyn, HEAD_DIM, READ_CACHE=True, t_act=t_act, p1=p1, p2=p2, p3=p3, USE_TREE=USE_TREE)
    else:
        acc = _tap_sum(*tap_args, W, dyn_ptr, stride_dyn, HEAD_DIM, t_act=t_act, p1=p1, p2=p2, p3=p3, USE_TREE=USE_TREE)
    return (acc + cur.to(tl.float32)) * scale


@triton.jit
def _sconv_kernel(
    x_ptr,
    cache_ptr,
    weight_ptr,
    out_ptr,  # [T, C]
    res_ptr,  # [T, C] optional residual base, added before addend
    addend_ptr,  # [T, C] optional
    pos_ptr,
    seq_idx_ptr,
    slot_ptr,
    block_table_ptr,
    qstart_ptr,
    T,
    stride_x,
    stride_c_blk,
    stride_c_h,
    stride_c_n,
    stride_w0,
    stride_w1,
    stride_bt,
    max_blocks,
    N,
    scale,
    W: tl.constexpr,
    OFF: tl.constexpr,
    WS: tl.constexpr,
    H: tl.constexpr,
    HAS_RES: tl.constexpr,
    HAS_ADDEND: tl.constexpr,
    BT: tl.constexpr,
    BLOCK_C: tl.constexpr,
    SKIP_IDLE_CACHE: tl.constexpr,
    src2dst_ptr=None,
    TOPK: tl.constexpr = 0,
    tree_active_ptr=None,
    tree_lag_ptr=None,
    USE_TREE: tl.constexpr = False,
    MAX_Q: tl.constexpr = 16,
):
    if _E22B_PDL_CHAIN:
        tl.extra.cuda.gdc_launch_dependents()
    first = tl.program_id(0) * BT
    tile_reads_cache = True
    if SKIP_IDLE_CACHE:
        tl.extra.cuda.gdc_wait()
        # Request starts are non-decreasing: no token of the tile is among the
        # first W - 1 of its request unless the last token's request starts
        # after first - (W - 1).
        last = tl.minimum(first + BT, T) - 1
        tile_reads_cache = tl.load(qstart_ptr + last) > first - (W - 1)
    toff = first + tl.arange(0, BT)
    coff = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    C = H * WS
    t_mask = toff < T
    c_mask = coff < C
    y = _conv(
        x_ptr,
        stride_x,
        cache_ptr,
        tl.minimum(coff // WS, H - 1) * stride_c_h + OFF + coff % WS,
        stride_c_blk,
        stride_c_n,
        N,
        weight_ptr,
        stride_w0,
        stride_w1,
        pos_ptr,
        seq_idx_ptr,
        slot_ptr,
        block_table_ptr,
        stride_bt,
        max_blocks,
        qstart_ptr,
        scale,
        toff,
        coff,
        t_mask,
        c_mask,
        W,
        SKIP_IDLE_CACHE=SKIP_IDLE_CACHE,
        CACHE_FIRST=not SKIP_IDLE_CACHE,
        tile_reads_cache=tile_reads_cache,
        src2dst_ptr=src2dst_ptr,
        TOPK=TOPK,
        tree_active_ptr=tree_active_ptr,
        tree_lag_ptr=tree_lag_ptr,
        USE_TREE=USE_TREE,
        MAX_Q=MAX_Q,
    ).to(out_ptr.dtype.element_ty)
    offs = toff[:, None] * C + coff[None, :]
    mask = t_mask[:, None] & c_mask[None, :]
    if HAS_ADDEND:
        # Residual update in the reference order: (res + addend) + y in fp32.
        acc = tl.load(addend_ptr + offs, mask, other=0).to(tl.float32)
        if HAS_RES:
            acc = tl.load(res_ptr + offs, mask, other=0).to(tl.float32) + acc
        y = (acc + y.to(tl.float32)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs, y, mask=mask)


def short_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    cache: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    seq_idx: torch.Tensor,
    slot_mapping: torch.Tensor,
    query_start: torch.Tensor,
    stream_offset: int,
    stream_width: int,
    addend: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    src2dst: torch.Tensor | None = None,
    topk: int = 0,
) -> torch.Tensor:
    """Insert `x` (rounded to the cache dtype) into the conv-state cache and
    return the static convolution with `(C, W)` taps `weight`.

    With `addend`, returns `(residual + addend) + y` accumulated in fp32
    (`residual` may alias `out`).
    """
    num_tokens, channels = x.shape
    if src2dst is not None:  # E22_COMBINE_CONV: x is the MoE down rows, combined in the kernel
        num_tokens = src2dst.numel() // topk
        assert topk > 0 and src2dst.numel() == num_tokens * topk and 0 < num_tokens <= 256
        assert x.dtype == torch.bfloat16 and x.stride(0) == channels and src2dst.is_contiguous()
    if out is None:
        out = torch.empty((num_tokens, channels), dtype=cache.dtype, device=x.device)
    assert x.stride(1) == 1 and cache.stride(3) == 1 and out.is_contiguous()
    assert residual is None or addend is not None
    for t in (addend, residual):
        assert t is None or (t.is_contiguous() and t.shape == out.shape)
    num_heads = cache.shape[1]
    assert channels == num_heads * stream_width
    width = weight.shape[1]
    # Prefill tiles skip the cache reads they never need.
    prefill = num_tokens > 256
    if num_tokens <= 8:
        block_t, block_c = 1, 1024
        if _E22_SCONV_TILE:
            block_t, block_c = _E22_SCONV_TILE
    else:
        block_t, block_c = (4, 256) if prefill else (2, 512)
        if _E22_SCONV_TILE_MID and not prefill:
            block_t, block_c = _E22_SCONV_TILE_MID
    block_c = min(triton.next_power_of_2(channels), block_c)
    grid = (triton.cdiv(num_tokens, block_t), triton.cdiv(channels, block_c))
    max_tree_q = 16
    use_tree = False
    if _E22_DFLASH_TREE_PY:
        from vllm.v1.worker.gpu.spec_decode.dflash2.tree_state import (
            MAX_TREE_Q,
            get_tree_state,
            tree_max_batch_tokens,
        )

        max_tree_q = MAX_TREE_Q
        use_tree = num_tokens <= tree_max_batch_tokens()
    if use_tree:
        _ts = get_tree_state(cache.device)
        tree_active, tree_lag = _ts.batch_active, _ts.batch_lag
    else:
        tree_active = tree_lag = seq_idx
    _sconv_kernel[grid](
        x,
        cache,
        weight,
        out,
        residual,
        addend,
        positions,
        seq_idx,
        slot_mapping,
        block_table,
        query_start,
        num_tokens,
        x.stride(0),
        cache.stride(0),
        cache.stride(1),
        cache.stride(2),
        weight.stride(0),
        weight.stride(1),
        block_table.stride(0),
        block_table.shape[1],
        cache.shape[2],
        (width + 1) ** -0.5,
        W=width,
        OFF=stream_offset,
        WS=stream_width,
        H=num_heads,
        HAS_RES=residual is not None,
        HAS_ADDEND=addend is not None,
        BT=block_t,
        BLOCK_C=block_c,
        SKIP_IDLE_CACHE=prefill,
        src2dst_ptr=src2dst,
        TOPK=0 if src2dst is None else topk,
        tree_active_ptr=tree_active,
        tree_lag_ptr=tree_lag,
        USE_TREE=use_tree,
        MAX_Q=max_tree_q,
        num_warps=4,
        enable_fp_fusion=False,
        launch_pdl=True,
    )
    return out


# Columns of shift_rel_proj beyond the extent, 256 on either side.
_SHIFT_PAD = 512


def shift_rel_proj(rel_proj: torch.Tensor, is_local: bool) -> torch.Tensor:
    """Return the `(8, d_rel + 1, extent + 512)` table `attention_prologue`
    reads the `(d_rel, extent)` relative projection from, so that every
    sheared output column block is an aligned slice of one of 8 shifts.

    `out[s, :d_rel, y]` is `rel_proj[:, d]` for distance `d = s + extent
    + 256 - y`, or zero out of range; row `d_rel` is the padding added to
    the logits: -inf for negative distances and, if `is_local`, those past
    the extent, else zero.
    """
    d_rel, extent = rel_proj.shape
    shift = torch.arange(8, device=rel_proj.device)[:, None]
    y = torch.arange(extent + _SHIFT_PAD, device=rel_proj.device)
    dist = shift + extent + 256 - y
    outside = (dist < 0) | (dist >= extent)
    proj = rel_proj[:, dist.clamp(0, extent - 1)].transpose(0, 1)
    pad = (dist >= extent) if is_local else torch.zeros_like(outside)
    pad = (dist < 0) | pad
    pad = torch.zeros_like(proj[:, :1]).masked_fill(pad[:, None], float("-inf"))
    return torch.cat([proj.masked_fill(outside[:, None], 0), pad], 1).contiguous()


@triton.jit
def _attn_prologue_kernel(
    k_ptr,  # [T, H * D] K projection
    v_ptr,  # [T, H * D] V projection
    wk_ptr,  # static: [H * D, W]; dynamic: [W, H * D]
    wv_ptr,
    dk_ptr,  # dynamic: [T, H, W] per-token K tap deltas
    dv_ptr,
    cache_ptr,
    key_cache_ptr,  # [num_blocks, block_size, H, D]
    value_cache_ptr,
    kv_slot_ptr,  # [T] KV cache slot (< 0: skip)
    pos_ptr,
    seq_idx_ptr,
    slot_ptr,
    block_table_ptr,
    qstart_ptr,
    T,
    stride_k,
    stride_v,
    stride_w0,
    stride_w1,
    stride_dk,
    stride_dv,
    stride_c_blk,
    stride_c_h,
    stride_c_n,
    stride_kv_blk,
    stride_kv_n,
    stride_kv_h,
    kv_block_size,
    stride_bt,
    max_blocks,
    N,
    scale,
    clip_threshold,
    clip_eps,
    norm_eps,
    q_ptr,  # [T, HQ, D] query projection (row-strided)
    r_ptr,  # [T, HQ, D_REL] relative-query projection (row-strided)
    q_scale_ptr,
    r_scale_ptr,
    tau_ptr,
    rel_proj_ptr,
    q_out_ptr,
    rel_out_ptr,
    cu_seqlens_q_ptr,
    seq_lens_ptr,
    stride_q,
    stride_r,
    rel_threshold,
    W: tl.constexpr,
    D: tl.constexpr,
    DYNAMIC: tl.constexpr,
    BT: tl.constexpr,
    HQ: tl.constexpr,
    D_REL: tl.constexpr,
    E: tl.constexpr,
    SHIFT_W: tl.constexpr,
    HAS_TAU: tl.constexpr,
    BLOCK_HQ: tl.constexpr,
    BLOCK_E: tl.constexpr,
    QR_TOKENS: tl.constexpr,
    FUSE_QR: tl.constexpr,
    tree_active_ptr=None,
    tree_lag_ptr=None,
    USE_TREE: tl.constexpr = False,
    MAX_Q: tl.constexpr = 16,
):
    if _E22_PRO_PREWAIT:  # the K/V programs wait inside _conv, after loading their cached taps
        if FUSE_QR and tl.program_id(2) >= 2:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
    else:
        tl.extra.cuda.gdc_wait()
        # The decode attention kernel prefetches cached keys meanwhile.
        tl.extra.cuda.gdc_launch_dependents()
    # Programs (tile, head, 0 | 1) run the K | V conv of one KV head; programs
    # (tile, head, 2) clip q of QR_TOKENS of the tile's tokens and programs
    # (tile, head, 3 + c) their r and column block c of the relative logits.
    if FUSE_QR and tl.program_id(2) >= 2:
        if tl.program_id(1) * QR_TOKENS < BT:
            qr_clip_rel_tokens(
                tl.program_id(0) * BT + tl.program_id(1) * QR_TOKENS,
                QR_TOKENS,
                tl.program_id(2) - 3,
                T,
                q_ptr,
                r_ptr,
                q_scale_ptr,
                r_scale_ptr,
                tau_ptr,
                rel_proj_ptr,
                q_out_ptr,
                rel_out_ptr,
                seq_idx_ptr,
                cu_seqlens_q_ptr,
                seq_lens_ptr,
                stride_q,
                stride_r,
                clip_threshold,
                rel_threshold,
                clip_eps,
                HQ,
                D,
                D_REL,
                E,
                SHIFT_W,
                HAS_TAU,
                BLOCK_HQ,
                BLOCK_E,
            )
    else:
        _kv_conv_tile(
            k_ptr,
            v_ptr,
            wk_ptr,
            wv_ptr,
            dk_ptr,
            dv_ptr,
            cache_ptr,
            key_cache_ptr,
            value_cache_ptr,
            kv_slot_ptr,
            pos_ptr,
            seq_idx_ptr,
            slot_ptr,
            block_table_ptr,
            qstart_ptr,
            T,
            stride_k,
            stride_v,
            stride_w0,
            stride_w1,
            stride_dk,
            stride_dv,
            stride_c_blk,
            stride_c_h,
            stride_c_n,
            stride_kv_blk,
            stride_kv_n,
            stride_kv_h,
            kv_block_size,
            stride_bt,
            max_blocks,
            N,
            scale,
            clip_threshold,
            clip_eps,
            norm_eps,
            W,
            D,
            DYNAMIC,
            BT,
            tree_active_ptr=tree_active_ptr,
            tree_lag_ptr=tree_lag_ptr,
            USE_TREE=USE_TREE,
            MAX_Q=MAX_Q,
        )


@triton.jit
def _qr_rel_kernel(
    q_ptr,
    r_ptr,
    q_scale_ptr,
    r_scale_ptr,
    tau_ptr,
    rel_proj_ptr,
    q_out_ptr,
    rel_out_ptr,
    seq_idx_ptr,
    cu_seqlens_q_ptr,
    seq_lens_ptr,
    T,
    stride_q,
    stride_r,
    clip_threshold,
    rel_threshold,
    clip_eps,
    HQ: tl.constexpr,
    D: tl.constexpr,
    D_REL: tl.constexpr,
    E: tl.constexpr,
    SHIFT_W: tl.constexpr,
    HAS_TAU: tl.constexpr,
    BLOCK_HQ: tl.constexpr,
    BLOCK_E: tl.constexpr,
    QR_TOKENS: tl.constexpr,
):
    # Runs alongside the K/V conv launch (`_attn_prologue_kernel` without
    # FUSE_QR), which started it after its own grid dependency wait; waiting
    # for that launch before exiting keeps the KV cache written for the
    # attention that follows.
    qr_clip_rel_tokens(
        tl.program_id(0) * QR_TOKENS,
        QR_TOKENS,
        tl.program_id(1) - 1,
        T,
        q_ptr,
        r_ptr,
        q_scale_ptr,
        r_scale_ptr,
        tau_ptr,
        rel_proj_ptr,
        q_out_ptr,
        rel_out_ptr,
        seq_idx_ptr,
        cu_seqlens_q_ptr,
        seq_lens_ptr,
        stride_q,
        stride_r,
        clip_threshold,
        rel_threshold,
        clip_eps,
        HQ,
        D,
        D_REL,
        E,
        SHIFT_W,
        HAS_TAU,
        BLOCK_HQ,
        BLOCK_E,
    )
    tl.extra.cuda.gdc_wait()


@triton.jit
def _kv_conv_tile(
    k_ptr,
    v_ptr,
    wk_ptr,
    wv_ptr,
    dk_ptr,
    dv_ptr,
    cache_ptr,
    key_cache_ptr,
    value_cache_ptr,
    kv_slot_ptr,
    pos_ptr,
    seq_idx_ptr,
    slot_ptr,
    block_table_ptr,
    qstart_ptr,
    T,
    stride_k,
    stride_v,
    stride_w0,
    stride_w1,
    stride_dk,
    stride_dv,
    stride_c_blk,
    stride_c_h,
    stride_c_n,
    stride_kv_blk,
    stride_kv_n,
    stride_kv_h,
    kv_block_size,
    stride_bt,
    max_blocks,
    N,
    scale,
    clip_threshold,
    clip_eps,
    norm_eps,
    W: tl.constexpr,
    D: tl.constexpr,
    DYNAMIC: tl.constexpr,
    BT: tl.constexpr,
    tree_active_ptr=None,
    tree_lag_ptr=None,
    USE_TREE: tl.constexpr = False,
    MAX_Q: tl.constexpr = 16,
):
    toff = tl.program_id(0) * BT + tl.arange(0, BT)
    head = tl.program_id(1)
    is_v = tl.program_id(2) == 1
    d_idx = tl.arange(0, D)
    coff = head * D + d_idx
    t_mask = toff < T
    if is_v:
        x_ptr = v_ptr
        w_ptr = wv_ptr
        dyn_ptr = dv_ptr
        stride_x = stride_v
        stride_dyn = stride_dv
    else:
        x_ptr = k_ptr
        w_ptr = wk_ptr
        dyn_ptr = dk_ptr
        stride_x = stride_k
        stride_dyn = stride_dk
    y = _conv(
        x_ptr,
        stride_x,
        cache_ptr,
        head * stride_c_h + tl.program_id(2) * D + d_idx,
        stride_c_blk,
        stride_c_n,
        N,
        w_ptr,
        stride_w0,
        stride_w1,
        pos_ptr,
        seq_idx_ptr,
        slot_ptr,
        block_table_ptr,
        stride_bt,
        max_blocks,
        qstart_ptr,
        scale,
        toff,
        coff,
        t_mask,
        d_idx < D,
        W,
        dyn_ptr if DYNAMIC else None,
        stride_dyn,
        D,
        CACHE_FIRST_DYN=_E22_PRO_PREWAIT,
        tree_active_ptr=tree_active_ptr,
        tree_lag_ptr=tree_lag_ptr,
        USE_TREE=USE_TREE,
        MAX_Q=MAX_Q,
    )
    y = y.to(k_ptr.dtype.element_ty).to(tl.float32)
    sum_sq = tl.sum(y * y, axis=1)
    if is_v:
        y = y * rsqrt(tl.div_rn(sum_sq, D) + norm_eps)[:, None]
        cache = value_cache_ptr
    else:
        norm = tl.where(sum_sq > 0, sum_sq * rsqrt(sum_sq), 0.0)
        y = y * tl.minimum(tl.div_rn(clip_threshold, norm + clip_eps), 1.0)[:, None]
        cache = key_cache_ptr
    kv_slot = tl.load(kv_slot_ptr + toff, mask=t_mask, other=-1)
    safe = tl.maximum(kv_slot, 0)
    dst = (
        cache
        + (safe // kv_block_size)[:, None] * stride_kv_blk
        + (safe % kv_block_size)[:, None] * stride_kv_n
        + head * stride_kv_h
        + d_idx[None, :]
    )
    tl.store(dst, y.to(cache.dtype.element_ty), mask=(kv_slot >= 0)[:, None])


# From this many tokens, q/r run in their own launch (8 tokens per program)
# beside the K/V convs (8 per program): the fused launch's one-token q/r
# programs dominate prefill.
_PROLOGUE_SPLIT_MIN_TOKENS = int(__import__("os").environ.get("E22_PROLOGUE_SPLIT", "2048"))
assert _PROLOGUE_SPLIT_MIN_TOKENS > 32, f"E22_PROLOGUE_SPLIT must exceed 32, got {_PROLOGUE_SPLIT_MIN_TOKENS}"


def _prologue_block_t(num_tokens: int) -> int:
    return 8 if num_tokens >= _PROLOGUE_SPLIT_MIN_TOKENS else 4


def _prologue_qr_tokens(num_tokens: int) -> int:
    """Tokens per program of the separate q/r launch, or 0 to run q/r in the
    K/V conv launch."""
    return 8 if num_tokens >= _PROLOGUE_SPLIT_MIN_TOKENS else 0


def attention_prologue(
    q: torch.Tensor,
    r: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_scale: torch.Tensor,
    r_scale: torch.Tensor,
    tau: torch.Tensor | None,
    rel_proj: torch.Tensor,
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    k_dynamic: torch.Tensor | None,
    v_dynamic: torch.Tensor | None,
    cache: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    seq_idx: torch.Tensor,
    slot_mapping: torch.Tensor,
    query_start: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    kv_slot_mapping: torch.Tensor,
    q_out: torch.Tensor,
    rel_out: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    clip_threshold: float,
    rel_threshold: float,
    norm_eps: float,
    clip_eps: float = 1e-6,
) -> None:
    """Attention input processing in one launch.

    Writes the L2-clipped `q * q_scale` to `q_out` and the relative logits
    of the clipped `r * r_scale` to `rel_out` (with `tau`, clipped values
    are rounded, then scaled by the fp32 per-token `tau`). `rel_proj` is
    the `shift_rel_proj` table; the logits come out sheared as tml_fa4 reads
    them for a varlen launch over all tokens (`(T + 128, HQ, extent +
    256)`) from the per-request `cu_seqlens_q` and `seq_lens`. Runs the
    K/V short convolutions, clips K, RMS-normalizes V and inserts both into
    the KV cache (tokens with `kv_slot_mapping < 0` skip the write).

    `q` `(T, HQ, D)`, `r` `(T, HQ, D_rel)` and `k`/`v`
    `(T, H * D)` may be row-strided; K and V occupy `[0, D)` and
    `[D, 2 * D)` of each conv-state head. Conv weights are static
    `(H * D, W)` taps, or with `(T, H * W)` per-token deltas
    `k/v_dynamic` the `(W, H * D)` static part.
    """
    num_tokens = kv_slot_mapping.shape[0]
    num_heads, head_dim = key_cache.shape[2:]
    num_q_heads, d_rel = r.shape[1:]
    extent = rel_proj.shape[2] - _SHIFT_PAD
    assert rel_proj.shape[:2] == (8, d_rel + 1)
    assert k.stride(1) == v.stride(1) == 1 and cache.stride(3) == 1
    assert key_cache.stride() == value_cache.stride() and key_cache.stride(3) == 1
    assert k_weight.stride() == v_weight.stride()
    assert q.shape[1:] == (num_q_heads, head_dim)
    assert q_out.shape == q.shape
    assert rel_out.shape == (q.shape[0] + 128, num_q_heads, extent + 256)
    assert q.stride(2) == 1 and q.stride(1) == head_dim
    assert r.stride(2) == 1 and r.stride(1) == d_rel
    assert q_out.is_contiguous() and rel_out.is_contiguous()
    assert q_scale.is_contiguous() and r_scale.is_contiguous()
    assert rel_proj.is_contiguous() and d_rel >= 16
    block_e = min(extent, 256)
    for size in (head_dim, d_rel, block_e):
        assert size & (size - 1) == 0, "tile sizes must be powers of 2"
    assert extent % block_e == 0
    dynamic = k_dynamic is not None
    if dynamic:
        assert k_dynamic is not None and v_dynamic is not None
        width = k_weight.shape[0]
        assert k_dynamic.stride(1) == v_dynamic.stride(1) == 1
        dyn_strides = (k_dynamic.stride(0), v_dynamic.stride(0))
    else:
        width = k_weight.shape[1]
        dyn_strides = (0, 0)
    block_t = _prologue_block_t(num_tokens)
    qr_tokens = _prologue_qr_tokens(num_tokens)
    qr_blocks = 1 + (extent + 256) // block_e
    grid = (
        triton.cdiv(num_tokens, block_t),
        num_heads,
        2 + (0 if qr_tokens else qr_blocks),
    )
    max_tree_q = 16
    use_tree = False
    if _E22_DFLASH_TREE_PY:
        from vllm.v1.worker.gpu.spec_decode.dflash2.tree_state import (
            MAX_TREE_Q,
            get_tree_state,
            tree_max_batch_tokens,
        )

        max_tree_q = MAX_TREE_Q
        use_tree = num_tokens <= tree_max_batch_tokens()
    if use_tree:
        _ts = get_tree_state(cache.device)
        tree_active, tree_lag = _ts.batch_active, _ts.batch_lag
    else:
        tree_active = tree_lag = seq_idx
    _attn_prologue_kernel[grid](
        k,
        v,
        k_weight,
        v_weight,
        # Unused placeholders for static convs keep both branches typed alike.
        k_dynamic if dynamic else k_weight,
        v_dynamic if dynamic else v_weight,
        cache,
        key_cache,
        value_cache,
        kv_slot_mapping,
        positions,
        seq_idx,
        slot_mapping,
        block_table,
        query_start,
        num_tokens,
        k.stride(0),
        v.stride(0),
        k_weight.stride(0),
        k_weight.stride(1),
        *dyn_strides,
        cache.stride(0),
        cache.stride(1),
        cache.stride(2),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        key_cache.shape[1],
        block_table.stride(0),
        block_table.shape[1],
        cache.shape[2],
        (width * (2 if dynamic else 1) + 1) ** -0.5,
        clip_threshold,
        clip_eps,
        norm_eps,
        q,
        r,
        q_scale,
        r_scale,
        tau,
        rel_proj,
        q_out,
        rel_out,
        cu_seqlens_q,
        seq_lens,
        q.stride(0),
        r.stride(0),
        rel_threshold,
        W=width,
        D=head_dim,
        DYNAMIC=dynamic,
        BT=block_t,
        HQ=num_q_heads,
        D_REL=d_rel,
        E=extent,
        SHIFT_W=rel_proj.shape[2],
        HAS_TAU=tau is not None,
        BLOCK_HQ=max(triton.next_power_of_2(num_q_heads), 16),
        BLOCK_E=block_e,
        QR_TOKENS=triton.cdiv(block_t, num_heads),
        FUSE_QR=not qr_tokens,
        tree_active_ptr=tree_active,
        tree_lag_ptr=tree_lag,
        USE_TREE=use_tree,
        MAX_Q=max_tree_q,
        num_warps=4,
        enable_fp_fusion=False,
        launch_pdl=True,
    )
    if qr_tokens:
        _qr_rel_kernel[(triton.cdiv(num_tokens, qr_tokens), qr_blocks)](
            q,
            r,
            q_scale,
            r_scale,
            tau,
            rel_proj,
            q_out,
            rel_out,
            seq_idx,
            cu_seqlens_q,
            seq_lens,
            num_tokens,
            q.stride(0),
            r.stride(0),
            clip_threshold,
            rel_threshold,
            clip_eps,
            HQ=num_q_heads,
            D=head_dim,
            D_REL=d_rel,
            E=extent,
            SHIFT_W=rel_proj.shape[2],
            HAS_TAU=tau is not None,
            BLOCK_HQ=max(triton.next_power_of_2(num_q_heads), 16),
            BLOCK_E=block_e,
            QR_TOKENS=qr_tokens,
            num_warps=4,
            enable_fp_fusion=False,
            launch_pdl=True,
        )
