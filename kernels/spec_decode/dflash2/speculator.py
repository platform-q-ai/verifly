# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax, spec_step_seed
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.draft_logits import (
    DraftLogitsCache,
    draft_logits_row,
)


@triton.jit
def _selector_walk_kernel(
    scores_ptr,
    candidate_ptr,
    sample_pos_ptr,
    req_state_ptr,
    temperature_ptr,
    seeds_ptr,
    tokens_ptr,
    tokens_stride_0,
    realized_scores_ptr,
    num_steps: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SAMPLE_PROBABILISTIC: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < top_k
    req_state = tl.load(req_state_ptr + row * num_steps)
    valid = req_state >= 0
    temperature = tl.load(temperature_ptr + req_state, mask=valid, other=0.0)
    seed = tl.load(seeds_ptr + req_state, mask=valid, other=0)
    previous = 0
    for step in range(num_steps):
        flat = row * num_steps + step
        score_base = (flat * top_k + previous) * top_k
        scores = tl.load(
            scores_ptr + score_base + offsets,
            mask=mask & valid,
            other=float("-inf"),
        ).to(tl.float64 if USE_FP64 else tl.float32)
        candidate_base = flat * top_k
        candidates = tl.load(
            candidate_ptr + candidate_base + offsets,
            mask=mask & valid,
            other=0,
        )

        # sample_pos is the predicted token's position P. Sampling keys a draw
        # by the position before the sampled token, P-1.
        sample_pos = tl.load(sample_pos_ptr + flat) - 1
        _, index = gumbel_noised_argmax(
            scores,
            candidates,
            mask & valid,
            spec_step_seed(seed, step),
            sample_pos,
            temperature if SAMPLE_PROBABILISTIC else 0.0,
            IS_DRAFTING=True,
            USE_FP64=USE_FP64,
        )

        tl.store(
            realized_scores_ptr + candidate_base + offsets,
            scores,
            mask=mask & valid,
        )
        token = tl.load(candidate_ptr + candidate_base + index, mask=valid, other=0)
        tl.store(tokens_ptr + row * tokens_stride_0 + step, token, mask=valid)
        previous = index


@triton.jit
def _cache_draft_logits_kernel(
    draft_logits_ptr,
    cached_candidate_ptr,
    candidate_ptr,
    scores_ptr,
    req_state_ptr,
    draft_logits_row_mapping_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    num_steps: tl.constexpr,
    max_steps: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    flat = tl.program_id(0)
    req_state = tl.load(req_state_ptr + flat)
    step = flat % num_steps
    offsets = tl.arange(0, BLOCK_K)
    row = draft_logits_row(req_state, draft_logits_row_mapping_ptr)
    mask = (row >= 0) & (offsets < top_k)
    candidate_base = flat * top_k
    cache_base = (row * max_steps + step) * top_k
    old_token_ids = tl.load(cached_candidate_ptr + cache_base + offsets, mask=mask)
    logits_base = (
        draft_logits_ptr + row * draft_logits_stride_0 + step * draft_logits_stride_1
    )
    tl.store(logits_base + old_token_ids, -float("inf"), mask=mask)
    token_ids = tl.load(candidate_ptr + candidate_base + offsets, mask=mask)
    scores = tl.load(scores_ptr + candidate_base + offsets, mask=mask)
    tl.store(logits_base + token_ids, scores, mask=mask)
    tl.store(cached_candidate_ptr + cache_base + offsets, token_ids, mask=mask)


@triton.jit
def _tree_build_kernel(
    scores_ptr,          # [num_reqs, num_steps, top_k, top_k] fp32
    candidate_ptr,       # [num_reqs, num_steps, top_k] int64
    req_state_ptr,       # [num_reqs * num_steps] int32
    temperature_ptr,     # [max_num_reqs] fp32
    tokens_ptr,          # [max_num_reqs, max_steps] int32/int64
    tokens_stride_0,
    conf_ptr,            # [max_num_reqs, max_steps] fp32 (optional)
    conf_stride_0,
    req_active_ptr,      # [MAX_TREE_REQS] int32
    req_parent_ptr,      # [MAX_TREE_REQS, MAX_Q] int32
    req_depth_ptr,       # [MAX_TREE_REQS, MAX_Q] int32
    req_anc_mask_ptr,    # [MAX_TREE_REQS, MAX_Q] int32
    req_lag_ptr,         # [MAX_TREE_REQS, MAX_Q, 4] int32
    req_leaf_id_ptr,     # [MAX_TREE_REQS, MAX_Q] int32
    req_leaf_slot_ptr,   # [MAX_TREE_REQS, MAX_LEAVES_BUF, MAX_Q] int32
    req_leaf_len_ptr,    # [MAX_TREE_REQS, MAX_LEAVES_BUF] int32
    req_num_leaves_ptr,  # [MAX_TREE_REQS] int32
    fly_ctrl_ptr,        # [32] int64 fixed-address FLy control tensor
    inv_tau,             # fp32 = 1.0 / tau
    p0_max_branch,       # fp32: only branch when max(p0) < p0_max_branch (0.0 disables)
    num_steps: tl.constexpr,
    max_steps: tl.constexpr,
    tree_nodes: tl.constexpr,
    spine_len: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
    WRITE_CONF: tl.constexpr,
    STRICT_ONLY: tl.constexpr,
    MAX_REQS: tl.constexpr,
    MAX_Q: tl.constexpr = 16,
    MAX_LEAVES_BUF: tl.constexpr = 4,
    MAX_LEAVES: tl.constexpr = 4,
):
    """1-warp register-only Best-First Q<=16 Tree Builder over DFlash-2's [K, 16, 16] scores.

    Activates for greedy requests (temperature == 0.0) when root top-1 calibrated probability
    is below `p0_max_branch` (and when `STRICT_ONLY` is set, only while global strict mode is
    active in `fly_ctrl_ptr`); confident or probabilistic requests set `req_active = 0` and
    retain the full-depth linear chain from `_selector_walk_kernel`.
    Nodes are emitted in decreasing joint probability P(path) order so parent[j] < j
    and every prefix 0..M truncated by AdaptiveVerification is a valid optimal subtree.
    Can build up to `tree_nodes <= MAX_Q - 1` (e.g. 15 nodes for Q=16) across up to
    `MAX_LEAVES` (<= 4) root-to-leaf paths from a single `num_steps` (e.g. K=9) DFlash-2 pass.
    """
    row = tl.program_id(0)
    req_state = tl.load(req_state_ptr + row * num_steps)
    if req_state < 0 or req_state >= MAX_REQS:
        return
    if STRICT_ONLY:
        s_start = tl.load(fly_ctrl_ptr + 0)
        s_until = tl.load(fly_ctrl_ptr + 1)
        if not ((s_start == 0) and (s_until >= 344064)):
            tl.store(req_active_ptr + req_state, 0)
            return
    temp = tl.load(temperature_ptr + req_state)
    if (temp > 0.0) or (p0_max_branch <= 0.0):
        tl.store(req_active_ptr + req_state, 0)
        return

    # Frontier of 32 slots in registers (1 warp = 32 lanes)
    f_idx = tl.arange(0, 32)
    k_offs = tl.arange(0, BLOCK_K)
    k_mask = k_offs < top_k

    # Seed frontier slots 0..15 with step=0, prev=0 softmax probabilities
    sc0_base = (row * num_steps * top_k) * top_k
    sc0 = tl.load(scores_ptr + sc0_base + k_offs, mask=k_mask, other=float("-inf")).to(tl.float32) * inv_tau
    m0 = tl.max(sc0, axis=0)
    f_in0 = f_idx < top_k
    sc0_32 = tl.load(scores_ptr + sc0_base + f_idx, mask=f_in0, other=float("-inf")).to(tl.float32) * inv_tau
    e0_32 = tl.where(f_in0, tl.exp(sc0_32 - m0), 0.0)
    p0_sum = tl.maximum(tl.sum(e0_32, axis=0), 1e-12)
    f_prob = tl.where(f_in0, e0_32 / p0_sum, -1.0)

    # Confidence gate: stay full-depth linear chain on high-confidence steps
    p0_top1 = tl.max(f_prob, axis=0)
    if p0_top1 >= p0_max_branch:
        tl.store(req_active_ptr + req_state, 0)
        return

    tl.store(req_active_ptr + req_state, 1)
    # Initialize root node 0: parent=-1, depth=0, anc_mask=1, lag=[0, -1, -2, -3]
    p_base = req_parent_ptr + req_state * MAX_Q
    d_base = req_depth_ptr + req_state * MAX_Q
    a_base = req_anc_mask_ptr + req_state * MAX_Q
    l_base = req_lag_ptr + req_state * (MAX_Q * 4)
    li_base = req_leaf_id_ptr + req_state * MAX_Q
    ls_base = req_leaf_slot_ptr + req_state * (MAX_LEAVES_BUF * MAX_Q)
    ll_base = req_leaf_len_ptr + req_state * MAX_LEAVES_BUF
    tl.store(p_base + 0, -1)
    tl.store(d_base + 0, 0)
    tl.store(a_base + 0, 1)
    tl.store(l_base + 0, 0)
    tl.store(l_base + 1, -1)
    tl.store(l_base + 2, -2)
    tl.store(l_base + 3, -3)
    tl.store(li_base + 0, 0)
    tl.store(ls_base + 0, 0)
    tl.store(ll_base + 0, 1)
    for b_init in tl.static_range(1, MAX_LEAVES_BUF):
        tl.store(ll_base + b_init, 0)

    if spine_len > 0:
        # Root-First Spine-Preserving Tree:
        #   leaf 0 = [0, 1, 3, ..., spine_len+1]
        #   leaf 1 = [0, 2, spine_len+2, ..., tree_nodes]
        c1_cand = tl.argmax(f_prob, axis=0).to(tl.int32)
        f_no1 = tl.where(f_idx == c1_cand, -1.0, f_prob)
        c2_cand = tl.argmax(f_no1, axis=0).to(tl.int32)

        # Node 1: c1 (parent=0, depth=1, leaf 0)
        tok1 = tl.load(candidate_ptr + (row * num_steps + 0) * top_k + c1_cand)
        tl.store(tokens_ptr + row * tokens_stride_0 + 0, tok1)
        tl.store(p_base + 1, 0)
        tl.store(d_base + 1, 1)
        tl.store(a_base + 1, 1 | (1 << 1))
        tl.store(l_base + 4 + 0, 1)
        tl.store(l_base + 4 + 1, 0)
        tl.store(l_base + 4 + 2, -1)
        tl.store(l_base + 4 + 3, -2)
        tl.store(li_base + 1, 0)
        tl.store(ls_base + 1, 1)
        l0_len = tl.full((), 2, tl.int32)

        # Node 2: c2 (parent=0, depth=1, leaf 1)
        tok2 = tl.load(candidate_ptr + (row * num_steps + 0) * top_k + c2_cand)
        tl.store(tokens_ptr + row * tokens_stride_0 + 1, tok2)
        tl.store(p_base + 2, 0)
        tl.store(d_base + 2, 1)
        tl.store(a_base + 2, 1 | (1 << 2))
        tl.store(l_base + 8 + 0, 2)
        tl.store(l_base + 8 + 1, 0)
        tl.store(l_base + 8 + 2, -1)
        tl.store(l_base + 8 + 3, -2)
        tl.store(li_base + 2, 1)
        tl.store(ls_base + MAX_Q + 0, 0)
        tl.store(ls_base + MAX_Q + 1, 2)
        l1_len = tl.full((), 2, tl.int32)

        # Primary spine depths 2..spine_len -> nodes 3..(spine_len+1)
        prev_c = c1_cand
        prev_node = tl.full((), 1, tl.int32)
        for d in range(1, spine_len):
            n_idx = d + 2
            if (n_idx <= tree_nodes) & (d < num_steps):
                sc_b = ((row * num_steps + d) * top_k + prev_c) * top_k
                sc_v = tl.load(scores_ptr + sc_b + k_offs, mask=k_mask, other=float("-inf")).to(tl.float32)
                nxt_c = tl.argmax(sc_v, axis=0).to(tl.int32)
                tok_n = tl.load(candidate_ptr + (row * num_steps + d) * top_k + nxt_c)
                tl.store(tokens_ptr + row * tokens_stride_0 + (n_idx - 1), tok_n)
                tl.store(p_base + n_idx, prev_node)
                tl.store(d_base + n_idx, d + 1)
                p_anc = tl.load(a_base + prev_node)
                tl.store(a_base + n_idx, p_anc | (1 << n_idx))
                p_l1 = tl.load(l_base + prev_node * 4 + 1)
                p_l2 = tl.load(l_base + prev_node * 4 + 2)
                tl.store(l_base + n_idx * 4 + 0, n_idx)
                tl.store(l_base + n_idx * 4 + 1, prev_node)
                tl.store(l_base + n_idx * 4 + 2, p_l1)
                tl.store(l_base + n_idx * 4 + 3, p_l2)
                tl.store(li_base + n_idx, 0)
                tl.store(ls_base + (d + 1), n_idx)
                l0_len = tl.full((), d + 2, tl.int32)
                prev_c = nxt_c
                prev_node = tl.full((), n_idx, tl.int32)

        # Secondary branch continuation -> remaining nodes (spine_len+2)..tree_nodes
        prev_c2 = c2_cand
        prev_n2 = tl.full((), 2, tl.int32)
        for d2 in range(1, tree_nodes - spine_len):
            n_idx = spine_len + 1 + d2
            if n_idx <= tree_nodes:
                if d2 < num_steps:
                    sc_b = ((row * num_steps + d2) * top_k + prev_c2) * top_k
                    sc_v = tl.load(scores_ptr + sc_b + k_offs, mask=k_mask, other=float("-inf")).to(tl.float32)
                    nxt_c = tl.argmax(sc_v, axis=0).to(tl.int32)
                    tok_n = tl.load(candidate_ptr + (row * num_steps + d2) * top_k + nxt_c)
                    tl.store(tokens_ptr + row * tokens_stride_0 + (n_idx - 1), tok_n)
                    tl.store(p_base + n_idx, prev_n2)
                    tl.store(d_base + n_idx, d2 + 1)
                    p_anc = tl.load(a_base + prev_n2)
                    tl.store(a_base + n_idx, p_anc | (1 << n_idx))
                    p_l1 = tl.load(l_base + prev_n2 * 4 + 1)
                    p_l2 = tl.load(l_base + prev_n2 * 4 + 2)
                    tl.store(l_base + n_idx * 4 + 0, n_idx)
                    tl.store(l_base + n_idx * 4 + 1, prev_n2)
                    tl.store(l_base + n_idx * 4 + 2, p_l1)
                    tl.store(l_base + n_idx * 4 + 3, p_l2)
                    tl.store(li_base + n_idx, 1)
                    tl.store(ls_base + MAX_Q + (d2 + 1), n_idx)
                    if WRITE_CONF:
                        if (n_idx - 1) >= num_steps:
                            tl.store(conf_ptr + row * conf_stride_0 + (n_idx - 1), 1.0)
                    l1_len = tl.full((), d2 + 2, tl.int32)
                    prev_c2 = nxt_c
                    prev_n2 = tl.full((), n_idx, tl.int32)
                else:
                    tl.store(tokens_ptr + row * tokens_stride_0 + (n_idx - 1), 0)
                    tl.store(p_base + n_idx, -1)
                    tl.store(d_base + n_idx, 0)
                    tl.store(a_base + n_idx, 0)
                    tl.store(l_base + n_idx * 4 + 0, n_idx)
                    tl.store(l_base + n_idx * 4 + 1, -1)
                    tl.store(l_base + n_idx * 4 + 2, -2)
                    tl.store(l_base + n_idx * 4 + 3, -3)
                    tl.store(li_base + n_idx, 0)
                    if WRITE_CONF:
                        tl.store(conf_ptr + row * conf_stride_0 + (n_idx - 1), 0.0)

        tl.store(ll_base + 0, l0_len)
        tl.store(ll_base + 1, l1_len)
        tl.store(req_num_leaves_ptr + req_state, 2)
        for u_idx in range(tree_nodes + 1, MAX_Q):
            tl.store(p_base + u_idx, -1)
            tl.store(d_base + u_idx, 0)
            tl.store(a_base + u_idx, 0)
            tl.store(l_base + u_idx * 4 + 0, u_idx)
            tl.store(l_base + u_idx * 4 + 1, -1)
            tl.store(l_base + u_idx * 4 + 2, -2)
            tl.store(l_base + u_idx * 4 + 3, -3)
            tl.store(li_base + u_idx, 0)
        for tail_idx in range(tree_nodes, max_steps):
            tl.store(tokens_ptr + row * tokens_stride_0 + tail_idx, 0)
            if WRITE_CONF:
                tl.store(conf_ptr + row * conf_stride_0 + tail_idx, 0.0)
        return

    f_depth = tl.zeros([32], dtype=tl.int32)
    f_parent = tl.zeros([32], dtype=tl.int32)
    f_cand = f_idx.to(tl.int32)

    # Track up to MAX_LEAVES<=4 active root-to-leaf paths in registers
    num_leaves = tl.full((), 1, tl.int32)
    tip0 = tl.full((), 0, tl.int32)
    tip1 = tl.full((), -1, tl.int32)
    tip2 = tl.full((), -1, tl.int32)
    tip3 = tl.full((), -1, tl.int32)
    q16 = tl.arange(0, 16)

    prev_best_p = tl.full((), 1.0, tl.float32)
    tree_done = tl.zeros((), tl.int32)
    for node_idx in range(1, tree_nodes + 1):
        is_ext = (
            (f_parent == tip0)
            | ((num_leaves > 1) & (f_parent == tip1))
            | ((num_leaves > 2) & (f_parent == tip2))
            | ((num_leaves > 3) & (f_parent == tip3))
        )
        pick_prob = tl.where((num_leaves < MAX_LEAVES) | is_ext, f_prob, -1.0)
        best_p = tl.max(pick_prob, axis=0)
        if (tree_done != 0) | (best_p < 0.0):
            # All MAX_LEAVES tips reached num_steps: mark remaining slots unreachable & zero conf.
            tree_done = tl.full((), 1, tl.int32)
            tl.store(tokens_ptr + row * tokens_stride_0 + (node_idx - 1), 0)
            tl.store(p_base + node_idx, -1)
            tl.store(d_base + node_idx, 0)
            tl.store(a_base + node_idx, 0)
            tl.store(l_base + node_idx * 4 + 0, node_idx)
            tl.store(l_base + node_idx * 4 + 1, -1)
            tl.store(l_base + node_idx * 4 + 2, -2)
            tl.store(l_base + node_idx * 4 + 3, -3)
            tl.store(li_base + node_idx, 0)
            if WRITE_CONF:
                tl.store(conf_ptr + row * conf_stride_0 + (node_idx - 1), 0.0)
        else:
            best_slot = tl.argmax(pick_prob, axis=0)
            sel = f_idx == best_slot
            b_depth = tl.sum(tl.where(sel, f_depth, 0), axis=0)
            b_parent = tl.sum(tl.where(sel, f_parent, 0), axis=0)
            b_cand = tl.sum(tl.where(sel, f_cand, 0), axis=0)
            f_prob = tl.where(sel, -1.0, f_prob)

            # Store drafted token for this tree node
            cand_flat = (row * num_steps + b_depth) * top_k + b_cand
            tok_id = tl.load(candidate_ptr + cand_flat)
            tl.store(tokens_ptr + row * tokens_stride_0 + (node_idx - 1), tok_id)

            # Store tree metadata for node_idx
            tl.store(p_base + node_idx, b_parent)
            tl.store(d_base + node_idx, b_depth + 1)
            parent_anc = tl.load(a_base + b_parent)
            tl.store(a_base + node_idx, parent_anc | (1 << node_idx))
            p_lag1 = tl.load(l_base + b_parent * 4 + 1)
            p_lag2 = tl.load(l_base + b_parent * 4 + 2)
            tl.store(l_base + node_idx * 4 + 0, node_idx)
            tl.store(l_base + node_idx * 4 + 1, b_parent)
            tl.store(l_base + node_idx * 4 + 2, p_lag1)
            tl.store(l_base + node_idx * 4 + 3, p_lag2)

            # Assign leaf_id and maintain exact root-to-leaf path table leaf_slot[b, 0..depth]
            ext_leaf = tl.where(
                b_parent == tip0,
                0,
                tl.where(
                    (num_leaves > 1) & (b_parent == tip1),
                    1,
                    tl.where(
                        (num_leaves > 2) & (b_parent == tip2),
                        2,
                        tl.where((num_leaves > 3) & (b_parent == tip3), 3, -1),
                    ),
                ),
            )
            if ext_leaf >= 0:
                my_leaf = ext_leaf
            else:
                my_leaf = num_leaves
                num_leaves = num_leaves + 1
                parent_leaf = tl.load(li_base + b_parent)
                cp_mask = (q16 <= b_depth) & (q16 < MAX_Q)
                prefix_slots = tl.load(ls_base + parent_leaf * MAX_Q + q16, mask=cp_mask, other=0)
                tl.store(ls_base + my_leaf * MAX_Q + q16, prefix_slots, mask=cp_mask)
            tl.store(li_base + node_idx, my_leaf)
            tl.store(ls_base + my_leaf * MAX_Q + (b_depth + 1), node_idx)
            tl.store(ll_base + my_leaf, b_depth + 2)
            tip0 = tl.where(my_leaf == 0, node_idx, tip0)
            tip1 = tl.where(my_leaf == 1, node_idx, tip1)
            tip2 = tl.where(my_leaf == 2, node_idx, tip2)
            tip3 = tl.where(my_leaf == 3, node_idx, tip3)

            # Once MAX_LEAVES is reached, non-tip frontier entries can never be popped;
            # clear them so live tip children are never evicted from the 32-slot frontier.
            if num_leaves >= MAX_LEAVES:
                is_ext_post = (
                    (f_parent == tip0)
                    | ((num_leaves > 1) & (f_parent == tip1))
                    | ((num_leaves > 2) & (f_parent == tip2))
                    | ((num_leaves > 3) & (f_parent == tip3))
                )
                f_prob = tl.where(is_ext_post, f_prob, -1.0)

            # Write exact marginal survival ratio so AV cumprod == P(path[node_idx])
            if WRITE_CONF:
                ratio = tl.minimum(tl.maximum(best_p / tl.maximum(prev_best_p, 1e-6), 1e-4), 1.0)
                tl.store(conf_ptr + row * conf_stride_0 + (node_idx - 1), ratio)
            prev_best_p = tl.maximum(best_p, 1e-6)

            # Expand top-3 children of node_idx into frontier if b_depth + 1 < num_steps
            next_depth = b_depth + 1
            if next_depth < num_steps:
                sc_n_base = ((row * num_steps + next_depth) * top_k + b_cand) * top_k
                sc_n = tl.load(scores_ptr + sc_n_base + k_offs, mask=k_mask, other=float("-inf")).to(tl.float32) * inv_tau
                mn = tl.max(sc_n, axis=0)
                en = tl.where(k_mask, tl.exp(sc_n - mn), 0.0)
                pn = best_p * (en / tl.maximum(tl.sum(en, axis=0), 1e-12))
                for _ in tl.static_range(3):
                    cp = tl.max(pn, axis=0)
                    cc = tl.argmax(pn, axis=0).to(tl.int32)
                    pn = tl.where(k_offs == cc, -1.0, pn)
                    min_fp = tl.min(f_prob, axis=0)
                    min_slot = tl.argmin(f_prob, axis=0)
                    if cp > min_fp:
                        rep = f_idx == min_slot
                        f_prob = tl.where(rep, cp, f_prob)
                        f_depth = tl.where(rep, next_depth, f_depth)
                        f_parent = tl.where(rep, node_idx, f_parent)
                        f_cand = tl.where(rep, cc, f_cand)

    tl.store(req_num_leaves_ptr + req_state, num_leaves)
    # Mark unused tree slots beyond tree_nodes unreachable
    for u_idx in range(tree_nodes + 1, MAX_Q):
        tl.store(p_base + u_idx, -1)
        tl.store(d_base + u_idx, 0)
        tl.store(a_base + u_idx, 0)
        tl.store(l_base + u_idx * 4 + 0, u_idx)
        tl.store(l_base + u_idx * 4 + 1, -1)
        tl.store(l_base + u_idx * 4 + 2, -2)
        tl.store(l_base + u_idx * 4 + 3, -3)
        tl.store(li_base + u_idx, 0)
    # Clear tail slots beyond tree_nodes so AV caps tree at Q <= tree_nodes + 1
    for tail_idx in range(tree_nodes, max_steps):
        tl.store(tokens_ptr + row * tokens_stride_0 + tail_idx, 0)
        if WRITE_CONF:
            tl.store(conf_ptr + row * conf_stride_0 + tail_idx, 0.0)


class CandidateSampler:
    """The shared DFlash2/LiLiCorr candidate walk and realized proposal cache."""

    def __init__(
        self, max_num_reqs: int, num_steps: int, top_k: int, device: torch.device
    ):
        self.num_steps = num_steps
        self.top_k = top_k
        self.scores = torch.empty(
            max_num_reqs, num_steps, top_k, dtype=torch.float32, device=device
        )
        self.cached_candidate_ids = torch.zeros(
            self.scores.shape, dtype=torch.int64, device=device
        )

    def sample(
        self,
        candidate_ids: torch.Tensor,
        scores: torch.Tensor,
        num_reqs: int,
        sample_pos: torch.Tensor,
        idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        draft_tokens: torch.Tensor,
        draft_logits: DraftLogitsCache | None,
        use_fp64: bool,
        active_steps: int | None = None,
    ) -> None:
        k_active = active_steps if active_steps is not None else self.num_steps
        candidate_ids = candidate_ids.contiguous()
        sample_pos = sample_pos.contiguous()
        idx_mapping = idx_mapping.contiguous()
        block_k = triton.next_power_of_2(self.top_k)
        _selector_walk_kernel[(num_reqs,)](
            scores.contiguous(),
            candidate_ids.contiguous(),
            sample_pos,
            idx_mapping,
            temperature,
            seeds,
            draft_tokens,
            draft_tokens.stride(0),
            self.scores,
            num_steps=k_active,
            top_k=self.top_k,
            BLOCK_K=block_k,
            SAMPLE_PROBABILISTIC=draft_logits is not None,
            USE_FP64=use_fp64,
            num_warps=1,
        )

        if draft_logits is not None:
            self._cache_draft_logits(
                candidate_ids,
                num_reqs * k_active,
                idx_mapping,
                draft_logits,
                active_steps=k_active,
            )

    def _cache_draft_logits(
        self,
        candidate_ids: torch.Tensor,
        num_sample: int,
        idx_mapping: torch.Tensor,
        draft_logits: DraftLogitsCache,
        active_steps: int | None = None,
    ) -> None:
        k_active = active_steps if active_steps is not None else self.num_steps
        block_k = triton.next_power_of_2(self.top_k)
        _cache_draft_logits_kernel[(num_sample,)](
            draft_logits.values,
            self.cached_candidate_ids,
            candidate_ids,
            self.scores,
            idx_mapping,
            draft_logits.row_mapping,
            draft_logits.values.stride(0),
            draft_logits.values.stride(1),
            num_steps=k_active,
            max_steps=self.num_steps,
            top_k=self.top_k,
            BLOCK_K=block_k,
            num_warps=1,
        )


class DFlash2Speculator(DFlashSpeculator):
    def load_draft_model(self, target_model, target_attn_layer_names):
        model = super().load_draft_model(target_model, target_attn_layer_names)
        if callable(getattr(model, "attach_target", None)):  # E22: Inkling 2 embedding norm
            model.attach_target(target_model)
        import os as _e22_os  # E22 patch 54
        if _e22_os.environ.get("E22_DFLASH_HOT"):  # E22 patch 57: before the head may become FP8 only
            from vllm.model_executor.models.qwen3_dflash2 import e22_dflash_hot
            from vllm.logger import init_logger
            init_logger(__name__).warning("E22_DFLASH_HOT: %d-token candidate head", e22_dflash_hot(
                model, _e22_os.environ["E22_DFLASH_HOT"], int(_e22_os.environ.get("E22_DFLASH_HOT_K", "32768"))))
        if _e22_os.environ.get("E22_DFLASH_FP8", "0") == "1":
            from vllm.model_executor.models.qwen3_dflash2 import e22_dflash_fp8
            from vllm.logger import init_logger
            init_logger(__name__).warning("E22_DFLASH_FP8: %d drafter linears on FP8 (freed %.2f GB bf16)",
                                          *e22_dflash_fp8(model))
        elif _e22_os.environ.get("E22_DENSE_FP8") == "2":  # the shared head is FP8 only
            from vllm.model_executor.models.qwen3_dflash2 import e22_dflash_heads
            e22_dflash_heads(model)
        if __import__("os").environ.get("E22_DFLASH_FUSED", "0") == "1":  # E22 patch 55
            from vllm.model_executor.models.qwen3_dflash2 import e22_dflash_fuse
            from vllm.logger import init_logger
            init_logger(__name__).warning("E22_DFLASH_FUSED: %d norms, %d attentions, %d MLPs fused",
                                          *e22_dflash_fuse(model))
        if (_e22_os.environ.get("E22_DFLASH_CTX", "0") == "1"  # E22 patch 58
                and _e22_os.environ.get("E22_DFLASH_FP8", "0") == "1"):
            from vllm.model_executor.models.qwen3_dflash2 import e22_dflash_ctx
            from vllm.logger import init_logger
            init_logger(__name__).warning("E22_DFLASH_CTX: fused K/V %s, norm %s", *e22_dflash_ctx(model))
        if (_e22_os.environ.get("E22_DFLASH_HEAD4", "0") == "1"  # E22 patch 59: over the FP8 head
                and getattr(model, "_e22_hot", None) is None and not self.context_kv_only):
            import vllm.model_executor.models.qwen3_dflash2 as _qd2
            from vllm.logger import init_logger
            grp = int(_e22_os.environ.get("E22_DFLASH_HEAD4_G", "128"))
            proc = model.candidate_logits_processor
            head = model.lm_head
            weight = head.weight
            if (weight.dtype == torch.bfloat16 and weight.is_cuda and weight.ndim == 2
                    and weight.stride(1) == 1 and getattr(head, "tp_size", 1) == 1
                    and getattr(head, "bias", None) is None
                    and hasattr(_qd2, "_e22_quantize_w4t") and hasattr(_qd2, "_e22_gemv_w4t_kernel")):
                n, k = weight.shape
                packed, scales = _qd2._e22_quantize_w4t(weight.data, grp)
                bk = 128 if grp <= 128 and k % 128 == 0 else grp
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                base_head = proc._apply_head
                w4t_kernel = _qd2._e22_gemv_w4t_kernel

                def _e22_apply_head4_64(lm_head, hidden_states, embedding_bias):
                    x = hidden_states
                    m = x.shape[0] if x.dim() == 2 else 0
                    if (embedding_bias is None and lm_head is head and x.dim() == 2
                            and x.dtype == torch.bfloat16 and x.stride(-1) == 1
                            and x.device == packed.device and 0 < m <= 64 and x.shape[1] == k):
                        y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
                        mp = 16 if m <= 16 else (32 if m <= 32 else 64)
                        w4t_kernel[(packed.shape[0],)](
                            x, packed, scales, y, m, n, k, x.stride(0), y.stride(0),
                            G=grp, BN=packed.shape[2], BK=bk, MP=mp,
                            num_warps=2 if m <= 16 else 4, num_stages=3,
                        )
                        return y
                    return base_head(lm_head, hidden_states, embedding_bias)

                proc._apply_head = _e22_apply_head4_64
                gb = (packed.numel() + 2 * scales.numel()) / 1e9
                init_logger(__name__).warning("E22_DFLASH_HEAD4: 4-bit candidate head (M<=64), %.3f GB", gb)
            else:
                init_logger(__name__).warning("E22_DFLASH_HEAD4: 4-bit candidate head, %.3f GB",
                                              _qd2.e22_dflash_head4(model, grp))
        if _e22_os.environ.get("E22_DFLASH_CTX_CACHE", "0") == "1":  # E22 patch 60
            model.model._e22_ctx_cache = True
        if _e22_os.environ.get("E22_DFLASH_CONV_NORM", "0") == "1":  # E22 patch 62
            from vllm.model_executor.models.qwen3_dflash2 import e22_dflash_conv_norm
            from vllm.logger import init_logger
            init_logger(__name__).warning("E22_DFLASH_CONV_NORM: %d layers fused", e22_dflash_conv_norm(model))
        ctx_graft_path = _e22_os.environ.get("E22_DFLASH_CTX_GRAFT", "").strip()
        if ctx_graft_path and _e22_os.path.isfile(ctx_graft_path):
            from vllm.v1.worker.gpu.spec_decode.dflash2.ctx_graft import attach_ctx_graft
            from vllm.logger import init_logger
            scale = float(_e22_os.environ.get("E22_DFLASH_CTX_GRAFT_SCALE", "1.0"))
            graft = attach_ctx_graft(model, ctx_graft_path, scale=scale)
            init_logger(__name__).warning(
                "E22_DFLASH_CTX_GRAFT: loaded %s (params=%.2fM, in_mult=%d, d_bot=%d, dtype=%s, kernel=%s, tanh(alpha)=%.4f, scale=%.2f)",
                ctx_graft_path,
                sum(p.numel() for p in graft.parameters()) / 1e6,
                7 if graft.use_all_4_layers else 4,
                graft.d_bot,
                graft.compute_dtype,
                graft._resolve_kernel_mode(),
                float(torch.tanh(graft.alpha).item()),
                scale,
            )
        if _e22_os.environ.get("E22_DFLASH_TREE", "0") == "1":
            from vllm.v1.worker.gpu.spec_decode.dflash2.tree_state import (
                get_tree_state,
                tree_max_bs,
                tree_max_leaves,
                tree_max_q,
                tree_max_q_bs2,
                tree_strict_only,
                tree_tau,
            )
            from vllm.logger import init_logger

            get_tree_state(self.device).register_target_model(target_model)
            init_logger(__name__).warning(
                "E22_DFLASH_TREE: enabled Q<=%d (bs2<=%d) Best-First Tree Verification (tau=%.2f, max_bs=%d, max_leaves=%d, strict_only=%s)",
                tree_max_q(),
                tree_max_q_bs2(),
                tree_tau(),
                tree_max_bs(),
                tree_max_leaves(),
                tree_strict_only() and (not self._always_strict),
            )
        return model

    _speculator_name = "DFlash2"
    _candidate_top_k_key = "selector_top_k"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        draft_config = self.draft_model_config.hf_config.dflash_config
        self.top_k = int(draft_config[self._candidate_top_k_key])
        self.candidate_sampler = CandidateSampler(
            self.max_num_reqs, self.num_speculative_steps, self.top_k, device
        )

    def draft_logits_spec(self, vllm_config: VllmConfig) -> tuple[torch.dtype, float]:
        # fp32 so the walk and the rejection that checks it read the same
        # distribution; -inf because the cache kernel writes only the K
        # candidates.
        return torch.float32, -float("inf")

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        q_per_req = num_tokens_padded // num_reqs
        k_active = q_per_req - (0 if self.sample_from_anchor else 1)
        if self._cur_draft_block_size != q_per_req:
            self._set_draft_block_size(q_per_req)
        model_output = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        candidate_ids, scores = self._prepare_candidates(
            model_output, num_reqs, k_active, q_per_req
        )
        self.candidate_sampler.sample(
            candidate_ids,
            scores,
            num_reqs,
            self.sample_pos,
            self.sample_idx_mapping,
            self.temperature,
            self.seeds,
            self.draft_tokens,
            self.draft_logits,
            self.use_fp64_gumbel,
            active_steps=k_active,
        )
        if k_active < self.num_speculative_steps:
            self.draft_tokens[:num_reqs, k_active:].zero_()
        if self.enable_adaptive_verification:
            num_sample = num_reqs * k_active
            self._maybe_predict_acceptance(
                self.candidate_sampler.scores.view(-1, self.top_k)[:num_sample],
                self.sample_idx_mapping[:num_sample],
                self._sample_col_by_k[k_active][:num_sample],
                num_steps=k_active,
            )
            if k_active < self.num_speculative_steps:
                self.draft_token_confidence_probs[:num_reqs, k_active:].zero_()
        if __import__("os").environ.get("E22_DFLASH_TREE", "0") == "1":
            from vllm.v1.worker.gpu.spec_decode.dflash2.tree_state import (
                MAX_TREE_LEAVES,
                MAX_TREE_Q,
                get_tree_state,
                tree_max_bs,
                tree_max_leaves,
                tree_max_q_for_bs,
                tree_p0_max,
                tree_spine_len,
                tree_strict_only,
                tree_tau,
            )
            from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
                _get_fly_ctrl_tensor,
            )

            ts = get_tree_state(self.device)
            write_conf = self.enable_adaptive_verification
            conf_buf = self.draft_token_confidence_probs if write_conf else self.draft_tokens
            p0_gate = tree_p0_max() if num_reqs <= tree_max_bs() else 0.0
            t_nodes = min(
                self.num_speculative_steps,
                tree_max_q_for_bs(num_reqs) - 1,
                MAX_TREE_Q - 1,
            )
            s_len = min(tree_spine_len(), min(k_active, max(t_nodes - 1, 0)))
            strict_only = tree_strict_only() and (not self._always_strict)
            _tree_build_kernel[(num_reqs,)](
                scores.contiguous(),
                candidate_ids.contiguous(),
                self.sample_idx_mapping,
                self.temperature,
                self.draft_tokens,
                self.draft_tokens.stride(0),
                conf_buf,
                conf_buf.stride(0),
                ts.req_active,
                ts.req_parent,
                ts.req_depth,
                ts.req_anc_mask,
                ts.req_lag,
                ts.req_leaf_id,
                ts.req_leaf_slot,
                ts.req_leaf_len,
                ts.req_num_leaves,
                _get_fly_ctrl_tensor(self.device),
                1.0 / tree_tau(),
                p0_gate,
                num_steps=k_active,
                max_steps=self.num_speculative_steps,
                tree_nodes=t_nodes,
                spine_len=s_len,
                top_k=self.top_k,
                BLOCK_K=triton.next_power_of_2(self.top_k),
                WRITE_CONF=write_conf,
                STRICT_ONLY=strict_only,
                MAX_REQS=ts.max_reqs,
                MAX_Q=MAX_TREE_Q,
                MAX_LEAVES_BUF=MAX_TREE_LEAVES,
                MAX_LEAVES=tree_max_leaves(),
                num_warps=1,
            )

    def _prepare_candidates(
        self,
        model_output: torch.Tensor,
        num_reqs: int,
        k_active: int | None = None,
        q_per_req: int | None = None,
    ):
        steps = k_active if k_active is not None else self.num_speculative_steps
        q_len = q_per_req if q_per_req is not None else self.num_query_per_req
        num_sample = num_reqs * steps
        hidden_states = model_output[self.sample_indices[:num_sample]].view(
            num_reqs, steps, -1
        )
        candidate_ids, unary_logits = self.model.compute_candidates(
            hidden_states.flatten(0, 1)
        )
        candidate_ids = candidate_ids.view(num_reqs, steps, self.top_k)
        scores = self._score_candidates(
            candidate_ids,
            unary_logits.view_as(candidate_ids),
            hidden_states,
            q_per_req=q_len,
        )
        return candidate_ids, scores

    def _score_candidates(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        q_per_req: int | None = None,
    ) -> torch.Tensor:
        num_reqs = candidate_ids.shape[0]
        q_len = q_per_req if q_per_req is not None else self.num_query_per_req
        anchor_token_ids = self.input_buffers.input_ids[
            : num_reqs * q_len : q_len
        ]
        return self.model.model.candidate_selector(
            candidate_ids, unary_logits, hidden_states, anchor_token_ids
        )
