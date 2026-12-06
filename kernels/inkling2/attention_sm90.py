# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 relative-bias paged attention for Hopper and SM12x (Triton).

Stands in for tml_fa4 (prefill) and the tcgen05 decode/verify kernel of
`ops/attention.py`, reading the same sheared relative logits of
`attention_prologue`: column `c` of token `t` holds key
`c + cdiv(past + tile_end, 128) * 128 - (E + 256)`, where `tile_end` ends
the token's 128-row query tile (see `qr_clip_rel_tokens`).

A program owns `BLOCK_M` rows (tokens x GQA group) of one request and KV
head, and one KV split: split `s` of `S` takes key blocks `s, s + S, ...`
of the rows' visible range, so a split count that depends only on the batch
holds for every replay of a CUDA graph.
"""

import torch

from vllm.triton_utils import tl, triton

_E22_ATTN_PREFETCH = __import__("os").environ.get("E22_ATTN_PREFETCH", "0")
assert _E22_ATTN_PREFETCH in ("0", "1"), f"E22_ATTN_PREFETCH must be 0 or 1, got {_E22_ATTN_PREFETCH!r}"
_E22_ATTN_PREFETCH = tl.constexpr(_E22_ATTN_PREFETCH == "1")

_E22_ATTN_EARLY_EXIT = __import__("os").environ.get("E22_ATTN_EARLY_EXIT", "0")
assert _E22_ATTN_EARLY_EXIT in ("0", "1"), f"E22_ATTN_EARLY_EXIT must be 0 or 1, got {_E22_ATTN_EARLY_EXIT!r}"
_E22_ATTN_EARLY_EXIT = tl.constexpr(_E22_ATTN_EARLY_EXIT == "1")
from vllm.models.inkling2.nvidia.ops.e22b_flags import PDL as _E22B_PDL
from vllm.models.inkling2.nvidia.ops.e22b_flags import PDL_CHAIN as _E22B_PDL_CHAIN_PY
from vllm.models.inkling2.nvidia.ops.e22b_flags import PDL_CHAIN_CX as _E22B_PDL_CHAIN

_E22_DFLASH_TREE_PY = __import__("os").environ.get("E22_DFLASH_TREE", "0") == "1"

# The query tile of tml_fa4 that shears the relative logits.
_SHEAR_TILE = tl.constexpr(128)

# Output of `_rel_attention_kernel`: fp32 output and natural-log LSE (the
# tml_fa4 replacement), the gated bf16 output, or fp32 split partials with
# log2 LSEs (merged by `_rel_decode_combine_kernel`).
MODE_OUT_LSE = 0
MODE_GATED = 1
MODE_PARTIAL = 2


@triton.jit
def _sigmoid(x):
    return 1.0 / (1.0 + tl.exp2(-x * 1.4426950408889634))


@triton.jit
def _load_fp8_kv(ptr, offsets, mask, dtype: tl.constexpr, D: tl.constexpr):
    # Load each E4M3 pair once, retaining 16-bit packing for BF16 MMA order.
    half = tl.arange(0, D // 2)
    pair = tl.load(
        ptr.to(tl.pointer_type(tl.uint16))
        + tl.multiple_of(offsets // 2, D // 2)[:, None]
        + half[None, :],
        mask=mask[:, None],
        other=0,
    )
    lo, hi = tl.inline_asm_elementwise(
        "{ .reg .b32 pair; cvt.rn.f16x2.e4m3x2 pair, $2; mov.b32 {$0, $1}, pair; }",
        "=h,=h,h",
        [pair],
        dtype=(tl.float16, tl.float16),
        is_pure=True,
        pack=1,
    )
    return tl.interleave(lo, hi).to(dtype)


@triton.jit
def _rel_attention_kernel(
    Q,
    K,
    V,
    Rel,
    BlockTable,
    SeqLens,
    CuSeqlensQ,
    Out,
    Lse,
    Gate,
    Sink,
    softmax_scale,
    num_tokens,
    num_splits,
    stride_q_t,
    stride_q_h,
    stride_kv_blk,
    stride_kv_slot,
    stride_kv_h,
    stride_rel_t,
    stride_bt,
    stride_out_t,
    stride_out_h,
    stride_lse_h,
    stride_lse_t,
    stride_gate,
    stride_sink,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    PAGE: tl.constexpr,
    WINDOW: tl.constexpr,
    DRAFT: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TreeActive=None,
    TreeDepth=None,
    TreeLeafId=None,
    TreeLeafSlot=None,
    TreeLeafLen=None,
    TreeNumLeaves=None,
    TreeMaxDepth=None,
    USE_TREE: tl.constexpr = False,
    MAX_Q: tl.constexpr = 16,
    MAX_LEAVES: tl.constexpr = 4,
):
    if _E22B_PDL_CHAIN:
        # E22 track B: PDL-launched; the K/V rows of this step come from the prologue, so wait for it.
        tl.extra.cuda.gdc_launch_dependents()
        if not _E22_ATTN_EARLY_EXIT and not _E22_ATTN_PREFETCH:
            tl.extra.cuda.gdc_wait()
    TOKENS: tl.constexpr = BLOCK_M // G
    E_PAD: tl.constexpr = E + 256
    LOG2E: tl.constexpr = 1.4426950408889634
    m_tile = tl.program_id(0)
    kv_head = tl.program_id(1) // num_splits
    split = tl.program_id(1) % num_splits
    req = tl.program_id(2)
    if _E22B_PDL_CHAIN and _E22_ATTN_PREFETCH:
        # E22: earlier steps' K/V of this program's first two key blocks -> L2 while the prologue runs.
        pq_start = tl.load(CuSeqlensQ + req)
        pq_len = tl.load(CuSeqlensQ + req + 1) - pq_start
        pfirst = m_tile * TOKENS
        if pfirst < pq_len:
            pseq = tl.load(SeqLens + req)
            ppast = pseq - pq_len
            if DRAFT:
                plo = pseq - 1
            else:
                plo = ppast + pfirst
            pn_lo = 0
            if WINDOW > 0:
                pn_lo = tl.maximum(plo - (WINDOW - 1), 0) // BLOCK_N
            pbt = BlockTable + req.to(tl.int64) * stride_bt
            LINE: tl.constexpr = 1024 // K.dtype.element_ty.primitive_bitwidth
            NLINES: tl.constexpr = (D + LINE - 1) // LINE
            plines = tl.arange(0, NLINES) * LINE
            for pi in tl.static_range(2):
                pkeys = (pn_lo + split + pi * num_splits) * BLOCK_N + tl.arange(0, BLOCK_N)
                pmask = pkeys < ppast
                ppage = tl.load(pbt + pkeys // PAGE, mask=pmask, other=0)
                pptr = (
                    ppage.to(tl.int64) * stride_kv_blk
                    + (pkeys % PAGE) * stride_kv_slot
                    + kv_head * stride_kv_h
                )[:, None] + plines[None, :]
                pon = (pmask[:, None] & (plines[None, :] < D)).to(tl.int32)
                tl.inline_asm_elementwise(
                    "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p prefetch.global.L2 [$1]; mov.b32 $0, 0; }",
                    "=r,l,r",
                    [K + pptr, pon],
                    dtype=tl.int32,
                    is_pure=False,
                    pack=1,
                )
                tl.inline_asm_elementwise(
                    "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p prefetch.global.L2 [$1]; mov.b32 $0, 0; }",
                    "=r,l,r",
                    [V + pptr, pon],
                    dtype=tl.int32,
                    is_pure=False,
                    pack=1,
                )
        tl.extra.cuda.gdc_wait()  # every program, padding included, before any exit
    q_start = tl.load(CuSeqlensQ + req)
    q_len = tl.load(CuSeqlensQ + req + 1) - q_start
    first_tok = m_tile * TOKENS
    if first_tok >= q_len:
        return
    if _E22B_PDL_CHAIN and _E22_ATTN_EARLY_EXIT:
        tl.extra.cuda.gdc_wait()  # after the padding exit, which reads only the step metadata
    seqlen_k = tl.load(SeqLens + req)
    past = seqlen_k - q_len

    rows = tl.arange(0, BLOCK_M)
    tok = first_tok + rows // G
    row_valid = (rows < TOKENS * G) & (tok < q_len)
    head = kv_head * G + rows % G
    token = (q_start + tok).to(tl.int64)
    is_tree = False
    tok_depth = tok
    row_leaf = tl.zeros([BLOCK_M], tl.int32)
    b_num_leaves = tl.zeros((), tl.int32)
    tree_blk_lo = past // BLOCK_N
    if USE_TREE:
        is_tree = (tl.load(TreeActive + req) != 0) & (q_len <= MAX_Q)
    if DRAFT:
        pos = tl.zeros([BLOCK_M], tl.int32) + seqlen_k - 1
        pos_lo = seqlen_k - 1
        pos_hi = seqlen_k - 1
    else:
        pos = past + tok
        pos_lo = past + first_tok
        pos_hi = past + tl.minimum(first_tok + TOKENS, q_len) - 1
        if USE_TREE:
            tok_c = tl.minimum(tl.maximum(tok, 0), MAX_Q - 1)
            td = tl.load(TreeDepth + req * MAX_Q + tok_c, mask=row_valid & is_tree, other=0)
            tok_depth = tl.where(is_tree, td, tok)
            row_leaf = tl.load(TreeLeafId + req * MAX_Q + tok_c, mask=row_valid & is_tree, other=0)
            b_num_leaves = tl.load(TreeNumLeaves + req)
            b_max_depth = tl.load(TreeMaxDepth + req)
            pos = past + tok_depth
            pos_lo = tl.where(is_tree, past, pos_lo)
            pos_hi = tl.where(is_tree, past + b_max_depth, pos_hi)
    # Visible key blocks of the tile, split `split` taking every
    # `num_splits`-th of them.
    n_lo = 0
    if WINDOW > 0:
        n_lo = tl.maximum(pos_lo - (WINDOW - 1), 0) // BLOCK_N
    n_hi = tl.minimum(pos_hi + 1, seqlen_k)
    n_hi = (n_hi + BLOCK_N - 1) // BLOCK_N
    num_iters = tl.maximum(n_hi - n_lo - split + num_splits - 1, 0) // num_splits

    offs_d = tl.arange(0, D)
    q = tl.load(
        Q + token[:, None] * stride_q_t + head[:, None] * stride_q_h + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )
    if not DRAFT:
        tile_end = tl.minimum((tok // _SHEAR_TILE + 1) * _SHEAR_TILE, q_len)
        rel_base = (past + tile_end + 127) // 128 * 128 - E_PAD
        rel_row = Rel + token * stride_rel_t + head * E_PAD - rel_base
        if USE_TREE:
            rel_row = rel_row + tl.where(is_tree, tok - tok_depth, 0)

    qk_scale = softmax_scale * LOG2E
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    block_table = BlockTable + req.to(tl.int64) * stride_bt
    kv_off = kv_head * stride_kv_h
    n_lin_hi = tl.where(is_tree, tl.minimum(n_hi, tree_blk_lo), n_hi) if USE_TREE else n_hi
    num_lin = tl.maximum(n_lin_hi - n_lo - split + num_splits - 1, 0) // num_splits

    # Loop 1: Pure linear innermost loop (100% of non-tree steps AND 100% of < past context blocks
    # in tree mode). Keeping this loop free of nested loops preserves full num_stages software pipelining!
    for i in range(num_lin):
        n = n_lo + split + i * num_splits
        keys = n * BLOCK_N + tl.arange(0, BLOCK_N)
        key_valid = keys < seqlen_k
        page = tl.load(block_table + keys // PAGE, mask=key_valid, other=0)
        kv_ptrs = (
            page.to(tl.int64) * stride_kv_blk + (keys % PAGE) * stride_kv_slot + kv_off
        )
        if K.dtype.element_ty.primitive_bitwidth == 8:
            k = _load_fp8_kv(K, kv_ptrs, key_valid, q.dtype, D).T
        else:
            k = tl.load(
                K + kv_ptrs[None, :] + offs_d[:, None],
                mask=key_valid[None, :],
                other=0.0,
            ).to(q.dtype)
        s = tl.dot(q, k) * qk_scale
        dist = pos[:, None] - keys[None, :]
        visible = (dist >= 0) & key_valid[None, :]
        if WINDOW > 0:
            visible &= dist < WINDOW
        if not DRAFT:
            in_extent = visible & (dist < E) & row_valid[:, None]
            bias = tl.load(rel_row[:, None] + keys[None, :], mask=in_extent, other=0.0)
            s += bias.to(tl.float32) * LOG2E
        s = tl.where(visible, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        if V.dtype.element_ty.primitive_bitwidth == 8:
            v = _load_fp8_kv(V, kv_ptrs, key_valid, q.dtype, D)
        else:
            v = tl.load(
                V + kv_ptrs[:, None] + offs_d[None, :],
                mask=key_valid[:, None],
                other=0.0,
            ).to(q.dtype)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    # Loop 2: 0-ULP Leaf-Remapped Last-Block Tree Attention (ONLY 1-2 blocks when is_tree=True;
    # skipped completely on FLy / non-tree steps!).
    if USE_TREE:
        if is_tree:
            for ti in range(num_lin, num_iters):
                n = n_lo + split + ti * num_splits
                keys = n * BLOCK_N + tl.arange(0, BLOCK_N)
                for b in range(b_num_leaves):
                    row_in_b = row_valid & (row_leaf == b)
                    b_len = tl.load(TreeLeafLen + req * MAX_LEAVES + b)
                    if (tl.sum(row_in_b.to(tl.int32), axis=0) > 0) & (
                        n * BLOCK_N < past + b_len
                    ):
                        b_key_valid = keys < (past + b_len)
                        in_t = (keys >= past) & b_key_valid
                        d_off = tl.minimum(tl.maximum(keys - past, 0), MAX_Q - 1)
                        slot_j = tl.load(
                            TreeLeafSlot + req * (MAX_LEAVES * MAX_Q) + b * MAX_Q + d_off,
                            mask=in_t,
                            other=0,
                        )
                        phys_keys = tl.where(in_t, past + slot_j, keys)
                        page = tl.load(
                            block_table + phys_keys // PAGE, mask=b_key_valid, other=0
                        )
                        kv_ptrs = (
                            page.to(tl.int64) * stride_kv_blk
                            + (phys_keys % PAGE) * stride_kv_slot
                            + kv_off
                        )
                        if K.dtype.element_ty.primitive_bitwidth == 8:
                            k = _load_fp8_kv(K, kv_ptrs, b_key_valid, q.dtype, D).T
                        else:
                            k = tl.load(
                                K + kv_ptrs[None, :] + offs_d[:, None],
                                mask=b_key_valid[None, :],
                                other=0.0,
                            ).to(q.dtype)
                        s = tl.dot(q, k) * qk_scale
                        dist = pos[:, None] - keys[None, :]
                        visible = (dist >= 0) & b_key_valid[None, :]
                        if WINDOW > 0:
                            visible &= dist < WINDOW
                        if not DRAFT:
                            in_extent = visible & (dist < E) & row_valid[:, None]
                            bias = tl.load(
                                rel_row[:, None] + keys[None, :],
                                mask=in_extent,
                                other=0.0,
                            )
                            s += bias.to(tl.float32) * LOG2E
                        s = tl.where(visible, s, float("-inf"))
                        m_new = tl.maximum(m_i, tl.max(s, 1))
                        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
                        alpha = tl.exp2(m_i - m_safe)
                        p = tl.exp2(s - m_safe[:, None])
                        if V.dtype.element_ty.primitive_bitwidth == 8:
                            v = _load_fp8_kv(V, kv_ptrs, b_key_valid, q.dtype, D)
                        else:
                            v = tl.load(
                                V + kv_ptrs[:, None] + offs_d[None, :],
                                mask=b_key_valid[:, None],
                                other=0.0,
                            ).to(q.dtype)
                        l_new = l_i * alpha + tl.sum(p, 1)
                        acc_new = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
                        m_i = tl.where(row_in_b, m_new, m_i)
                        l_i = tl.where(row_in_b, l_new, l_i)
                        acc = tl.where(row_in_b[:, None], acc_new, acc)

    empty = l_i == 0.0
    o = acc / tl.where(empty, 1.0, l_i)[:, None]
    lse2 = tl.where(empty, float("-inf"), m_i + tl.log2(tl.where(empty, 1.0, l_i)))
    if MODE == 0:
        tl.store(
            Out
            + token[:, None] * stride_out_t
            + head[:, None] * stride_out_h
            + offs_d[None, :],
            o,
            mask=row_valid[:, None],
        )
        tl.store(
            Lse + head * stride_lse_h + token * stride_lse_t,
            lse2 * 0.6931471805599453,
            mask=row_valid,
        )
    elif MODE == 1:
        cols = head[:, None] * D + offs_d[None, :]
        if not DRAFT:
            gate = tl.load(
                Gate + token[:, None] * stride_gate + cols,
                mask=row_valid[:, None],
                other=0.0,
            )
            sink = tl.load(Sink + token * stride_sink + head, mask=row_valid, other=0.0)
            o = o * _sigmoid(gate.to(tl.float32))
            o = o * _sigmoid(lse2 * 0.6931471805599453 - sink.to(tl.float32))[:, None]
        tl.store(
            Out + token[:, None] * stride_out_t + cols,
            o.to(Out.dtype.element_ty),
            mask=row_valid[:, None],
        )
    else:
        part = (split * num_tokens + token) * H + head
        tl.store(Lse + part, lse2, mask=row_valid)
        tl.store(Out + part[:, None] * D + offs_d[None, :], o, mask=row_valid[:, None])


def _block_m(max_query_len: int, group: int) -> int:
    rows = max_query_len * group
    return 16 if rows <= 16 else 32 if rows <= 32 else 64 if rows <= 64 else 128


def rel_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor | None,
    rel_logits: torch.Tensor | None,
    gate: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    softmax_scale: float,
    window: int,
    num_splits: int,
    mode: int,
) -> None:
    """Launch `_rel_attention_kernel` over the requests of `cu_seqlens_q`.

    `rel_logits` (sheared, `(T + 128, H, extent + 256)`) is None for the
    DSpark draft: plain block attention with all queries of a request at
    its last position. `window` (keys up to a query's position, inclusive) is
    0 for full layers. `mode` selects the output: `MODE_OUT_LSE` writes the
    fp32 `out` `(T, H, D)` and natural-log `lse` `(H, T)`; `MODE_GATED`
    the bf16 `(T, H * D)` `out` (gated by `gate` and `sinks` unless
    drafting; a single split); `MODE_PARTIAL` the fp32 `out`
    `(S, T, H, D)` and log2 `lse` `(S, T, H)` partials.
    """
    num_tokens, num_heads, head_dim = q.shape
    page, num_kv_heads = key_cache.shape[1:3]
    group = num_heads // num_kv_heads
    assert key_cache.stride() == value_cache.stride() and key_cache.stride(3) == 1
    assert q.stride(2) == 1
    assert mode != MODE_GATED or num_splits == 1
    draft = rel_logits is None
    extent = 0
    if rel_logits is not None:
        extent = rel_logits.shape[2] - 256
        assert rel_logits.stride(1) == rel_logits.shape[2]
        assert rel_logits.stride(2) == 1
    if mode == MODE_GATED and not draft:
        assert gate is not None and sinks is not None
        assert gate.stride(1) == sinks.stride(1) == 1
    # Unused pointers keep the launches typed alike.
    rel = q if rel_logits is None else rel_logits
    gate = q if gate is None else gate
    sinks = q if sinks is None else sinks
    if lse is None:
        lse = out
    block_m = _block_m(max_query_len, group)
    pf_opt = max_query_len > 32 and block_m >= 64
    if pf_opt:
        block_m = 32
    elif (not draft) and max_query_len <= 16 and block_m == 64:
        # Keep BLOCK_M=32, BLOCK_N=128 for Q=11..16 decode/tree verify so
        # (a) online-softmax BLOCK_N=128 stays 0-ULP bit-exact vs Q=1..10 linear decode, and
        # (b) 4s/8s varlen decode batches (q_len<=8) keep identical BLOCK_M=32, BLOCK_N=128
        #     with m_tile=1 exiting immediately on first_tok >= q_len.
        block_m = 32
    tokens_per_tile = block_m // group
    num_reqs = cache_seqlens.shape[0]
    grid = (
        triton.cdiv(max_query_len, tokens_per_tile),
        num_kv_heads * num_splits,
        num_reqs,
    )
    if mode == MODE_OUT_LSE:
        out_strides = (out.stride(0), out.stride(1), lse.stride(0), lse.stride(1))
    elif mode == MODE_GATED:
        assert out.is_contiguous()
        out_strides = (out.stride(0), 0, 0, 0)
    else:
        assert out.is_contiguous() and lse.is_contiguous()
        out_strides = (0, 0, 0, 0)
    max_tree_q = 16
    max_tree_leaves = 4
    use_tree = False
    if _E22_DFLASH_TREE_PY and (not draft) and (not pf_opt):
        from vllm.v1.worker.gpu.spec_decode.dflash2.tree_state import (
            MAX_TREE_LEAVES,
            MAX_TREE_Q,
            get_tree_state,
            tree_max_batch_tokens,
        )

        max_tree_q = MAX_TREE_Q
        max_tree_leaves = MAX_TREE_LEAVES
        use_tree = (max_query_len <= MAX_TREE_Q) and (num_tokens <= tree_max_batch_tokens())
    if use_tree:
        _ts = get_tree_state(q.device)
        tree_active = _ts.batch_active
        tree_depth = _ts.batch_depth
        tree_leaf_id = _ts.batch_leaf_id
        tree_leaf_slot = _ts.batch_leaf_slot
        tree_leaf_len = _ts.batch_leaf_len
        tree_num_leaves = _ts.batch_num_leaves
        tree_max_depth = _ts.batch_max_depth
    else:
        tree_active = tree_depth = tree_leaf_id = tree_leaf_slot = tree_leaf_len = tree_num_leaves = tree_max_depth = q
    _rel_attention_kernel[grid](
        q,
        key_cache,
        value_cache,
        rel,
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        out,
        lse,
        gate,
        sinks,
        softmax_scale,
        num_tokens,
        num_splits,
        q.stride(0),
        q.stride(1),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        rel.stride(0),
        block_table.stride(0),
        *out_strides,
        gate.stride(0),
        sinks.stride(0),
        H=num_heads,
        G=group,
        D=head_dim,
        E=extent,
        PAGE=page,
        WINDOW=window,
        DRAFT=draft,
        MODE=mode,
        BLOCK_M=block_m,
        BLOCK_N=64 if (pf_opt or block_m >= 128) else 128 if block_m <= 32 else 64,
        TreeActive=tree_active,
        TreeDepth=tree_depth,
        TreeLeafId=tree_leaf_id,
        TreeLeafSlot=tree_leaf_slot,
        TreeLeafLen=tree_leaf_len,
        TreeNumLeaves=tree_num_leaves,
        TreeMaxDepth=tree_max_depth,
        USE_TREE=use_tree,
        MAX_Q=max_tree_q,
        MAX_LEAVES=max_tree_leaves,
        num_warps=4 if pf_opt else (8 if block_m >= 128 else 4),
        num_stages=3 if pf_opt else 2,
        launch_pdl=_E22B_PDL_CHAIN_PY,
    )
