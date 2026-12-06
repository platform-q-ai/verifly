# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Platform Q.ai
"""Device-side metadata and winning-branch cache compaction for DFlash-2 Q<=16 Tree Verification.

Keeps fixed-address CUDA buffers (100% CUDAGraph-safe) describing the active
best-first draft tree per request (Q <= 16, max 15 draft nodes + 1 root anchor):
  - `req_*` buffers: persistent per-request-slot state written by `_tree_build_kernel`
    in `dflash2/speculator.py` during `propose()`.
  - `batch_*` buffers: active step state populated right before target forward in
    `adaptive_verification.py`, read inside CUDAGraph by `sconv.py` and `attention_sm90.py`,
    and cleared right after rejection sampling so prefill steps always see linear mode.
  - `win_path` / `win_len` / `needs_compact`: written by tree rejection sampling in
    `rejection_sampler_utils.py`, consumed by `compact_winning_branch()` at the start of
    `DFlashSpeculator.propose()` to compact target KV caches, target ConvState caches,
    and target `aux_hidden_states` in-place along the winning root-to-leaf path.

Topological invariant: because `_tree_build_kernel` emits nodes in decreasing joint
probability order (`parent[j] < j`), every node satisfies `depth(j) <= j`, so along
any winning path `[0, n_1, ..., n_a]` we have `n_d >= d` for all `d = 1..a`. Ascending
in-place copy `slot[d] = slot[n_d]` therefore never overwrites an unread source slot.
"""
from __future__ import annotations

import os
from collections import OrderedDict
from typing import Any

import torch

from vllm.triton_utils import tl, triton

MAX_TREE_REQS = 512
MAX_TREE_Q = 16  # 1 root anchor + up to 15 draft nodes (fits 16-lane Triton vectors & int32 anc_mask)
MAX_TREE_LAG = 4  # Inkling-2 ShortConv window W = 4
MAX_TREE_LEAVES = 4  # Max root-to-leaf paths for 0-ULP leaf-remapped last-block attention
MAX_TREE_POS_DELTA = 128  # Max pure-decode tokens (up to 8 reqs x Q=16) for tree tau adjustment


def tree_enabled() -> bool:
    return os.environ.get("E22_DFLASH_TREE", "0") == "1"


def tree_tau() -> float:
    return float(os.environ.get("E22_DFLASH_TREE_TAU", "1.25"))


def tree_p0_max() -> float:
    return float(os.environ.get("E22_DFLASH_TREE_P0_MAX", "1.01"))


def tree_max_bs() -> int:
    return int(os.environ.get("E22_DFLASH_TREE_MAX_BS", "2"))


def tree_max_q() -> int:
    v = int(os.environ.get("E22_DFLASH_TREE_MAX_Q", "10"))
    return min(max(v, 2), MAX_TREE_Q)


def tree_max_q_bs2() -> int:
    v = int(os.environ.get("E22_DFLASH_TREE_MAX_Q_BS2", "10"))
    return min(max(v, 2), tree_max_q())


def tree_max_q_for_bs(num_reqs: int) -> int:
    return tree_max_q() if num_reqs <= 1 else tree_max_q_bs2()


def tree_max_batch_tokens() -> int:
    max_bs = tree_max_bs()
    q1 = tree_max_q()
    if max_bs <= 1:
        return q1
    return max(q1, max_bs * tree_max_q_bs2())


def tree_no_fly() -> bool:
    return os.environ.get("E22_DFLASH_TREE_NO_FLY", "1") == "1"


def tree_spine_len() -> int:
    return int(os.environ.get("E22_DFLASH_TREE_SPINE", "0"))


def tree_strict_only() -> bool:
    return os.environ.get("E22_DFLASH_TREE_STRICT_ONLY", "0") == "1"


def tree_max_leaves() -> int:
    v = int(os.environ.get("E22_DFLASH_TREE_MAX_LEAVES", "2"))
    return min(max(v, 1), MAX_TREE_LEAVES)


def is_strict_active(always_strict: bool = False) -> bool:
    """Zero-sync check of whether Strict Exact verification is currently active."""
    if always_strict:
        return True
    try:
        import pass3_fly_sidecar  # type: ignore[import-not-found]

        return bool(pass3_fly_sidecar.is_all_strict())
    except Exception:
        return False


@triton.jit
def _prepare_batch_tree_kernel(
    idx_mapping_ptr,
    num_admitted_ptr,
    query_start_loc_ptr,
    req_active_ptr,
    req_parent_ptr,
    req_depth_ptr,
    req_anc_mask_ptr,
    req_lag_ptr,
    req_leaf_id_ptr,
    req_leaf_slot_ptr,
    req_leaf_len_ptr,
    req_num_leaves_ptr,
    batch_active_ptr,
    batch_parent_ptr,
    batch_depth_ptr,
    batch_anc_mask_ptr,
    batch_lag_ptr,
    batch_leaf_id_ptr,
    batch_leaf_slot_ptr,
    batch_leaf_len_ptr,
    batch_num_leaves_ptr,
    batch_max_depth_ptr,
    batch_pos_delta_ptr,
    num_reqs,
    HAS_ADMITTED: tl.constexpr,
    HAS_QSL: tl.constexpr,
    MAX_REQS: tl.constexpr,
    MAX_Q: tl.constexpr,
    MAX_LAG: tl.constexpr,
    MAX_LEAVES: tl.constexpr,
    MAX_POS_DELTA: tl.constexpr,
):
    r = tl.program_id(0)
    if r >= num_reqs:
        tl.store(batch_active_ptr + r, 0)
        tl.store(batch_num_leaves_ptr + r, 0)
        tl.store(batch_max_depth_ptr + r, 0)
        return
    req_idx = tl.load(idx_mapping_ptr + r)
    admitted = tl.load(num_admitted_ptr + r) if HAS_ADMITTED else (MAX_Q - 1)
    active = 0
    if req_idx >= 0 and req_idx < MAX_REQS and admitted > 0 and admitted < MAX_Q:
        active = tl.load(req_active_ptr + req_idx)
    tl.store(batch_active_ptr + r, active)
    if active != 0:
        q_offs = tl.arange(0, 16)
        q_mask = q_offs < MAX_Q
        p = tl.load(req_parent_ptr + req_idx * MAX_Q + q_offs, mask=q_mask, other=-1)
        d = tl.load(req_depth_ptr + req_idx * MAX_Q + q_offs, mask=q_mask, other=0)
        a = tl.load(req_anc_mask_ptr + req_idx * MAX_Q + q_offs, mask=q_mask, other=0)
        li = tl.load(req_leaf_id_ptr + req_idx * MAX_Q + q_offs, mask=q_mask, other=0)
        tl.store(batch_parent_ptr + r * MAX_Q + q_offs, p, mask=q_mask)
        tl.store(batch_depth_ptr + r * MAX_Q + q_offs, d, mask=q_mask)
        tl.store(batch_anc_mask_ptr + r * MAX_Q + q_offs, a, mask=q_mask)
        tl.store(batch_leaf_id_ptr + r * MAX_Q + q_offs, li, mask=q_mask)
        lag_offs = tl.arange(0, 64)
        lag_mask = lag_offs < (MAX_Q * MAX_LAG)
        lg = tl.load(req_lag_ptr + req_idx * (MAX_Q * MAX_LAG) + lag_offs, mask=lag_mask, other=0)
        tl.store(batch_lag_ptr + r * (MAX_Q * MAX_LAG) + lag_offs, lg, mask=lag_mask)

        # Copy leaf_slot tables and trim leaf_len to admitted nodes (slot <= admitted)
        n_leaves = tl.load(req_num_leaves_ptr + req_idx)
        n_leaves = tl.minimum(tl.maximum(n_leaves, 1), MAX_LEAVES)
        tl.store(batch_num_leaves_ptr + r, n_leaves)
        max_d = tl.zeros((), tl.int32)
        for b in tl.static_range(MAX_LEAVES):
            raw_len = tl.load(req_leaf_len_ptr + req_idx * MAX_LEAVES + b)
            slots = tl.load(
                req_leaf_slot_ptr + (req_idx * MAX_LEAVES + b) * MAX_Q + q_offs,
                mask=q_mask,
                other=-1,
            )
            tl.store(
                batch_leaf_slot_ptr + (r * MAX_LEAVES + b) * MAX_Q + q_offs,
                slots,
                mask=q_mask,
            )
            # Because parent[j] < j, valid slots along a leaf form a contiguous prefix
            valid_prefix = q_mask & (q_offs < raw_len) & (slots >= 0) & (slots <= admitted)
            t_len = tl.where(b < n_leaves, tl.sum(valid_prefix.to(tl.int32), axis=0), 0)
            tl.store(batch_leaf_len_ptr + r * MAX_LEAVES + b, t_len)
            max_d = tl.maximum(max_d, tl.maximum(t_len - 1, 0))
        tl.store(batch_max_depth_ptr + r, max_d)

        if HAS_QSL:
            q_start = tl.load(query_start_loc_ptr + r)
            tok_pos = q_start + q_offs
            delta_mask = q_mask & (q_offs <= admitted) & (tok_pos >= 0) & (tok_pos < MAX_POS_DELTA)
            valid_node = (q_offs == 0) | (p >= 0)
            tl.store(batch_pos_delta_ptr + tok_pos, tl.where(valid_node, d - q_offs, 0), mask=delta_mask)
    else:
        tl.store(batch_num_leaves_ptr + r, 0)
        tl.store(batch_max_depth_ptr + r, 0)
        if HAS_QSL:
            q_start = tl.load(query_start_loc_ptr + r)
            q_end = tl.load(query_start_loc_ptr + r + 1)
            q_offs = tl.arange(0, 16)
            tok_pos = q_start + q_offs
            z_mask = (tok_pos < q_end) & (tok_pos >= 0) & (tok_pos < MAX_POS_DELTA)
            tl.store(batch_pos_delta_ptr + tok_pos, 0, mask=z_mask)


@triton.jit
def _clear_batch_tree_kernel(
    batch_active_ptr,
    batch_pos_delta_ptr,
    max_reqs: tl.constexpr,
    max_pos_delta: tl.constexpr,
):
    offs = tl.arange(0, max_reqs)
    tl.store(batch_active_ptr + offs, 0)
    p_offs = tl.arange(0, 128)
    tl.store(batch_pos_delta_ptr + p_offs, 0, mask=p_offs < max_pos_delta)


@triton.jit
def _compact_all_caches_kernel(
    cache_ptrs_ptr,      # [num_caches] int64 device pointers (uint32-aligned)
    stride_blk_ptr,      # [num_caches] int64 u32 stride of dim 0 (num_blocks)
    stride_h_ptr,        # [num_caches] int64 u32 stride of dim 1 (H)
    stride_n_ptr,        # [num_caches] int64 u32 stride of dim 2 (block_size N)
    num_heads_ptr,       # [num_caches] int32 H
    block_size_ptr,      # [num_caches] int32 N
    row_u32_ptr,         # [num_caches] int32 contiguous dim-3 u32 count
    slot_ptrs_ptr,       # [num_caches] int64 per-cache slot_mapping device pointers
    max_slots_ptr,       # [num_caches] int32 per-cache len(slot_mapping)
    query_start_loc_ptr, # [num_reqs + 1] int32
    win_path_ptr,        # [MAX_REQS, MAX_Q] int32
    win_len_ptr,         # [MAX_REQS] int32
    needs_compact_ptr,   # [MAX_REQS] int32
    MAX_Q: tl.constexpr,
    BLOCK_U32: tl.constexpr,
):
    c_idx = tl.program_id(0)
    r = tl.program_id(1)
    if tl.load(needs_compact_ptr + r) == 0:
        return
    wlen = tl.load(win_len_ptr + r)
    if wlen <= 1:
        return

    q_start = tl.load(query_start_loc_ptr + r)
    base_ptr = tl.load(cache_ptrs_ptr + c_idx).to(tl.pointer_type(tl.uint32))
    slot_mapping_ptr = tl.load(slot_ptrs_ptr + c_idx).to(tl.pointer_type(tl.int64))
    max_slots = tl.load(max_slots_ptr + c_idx)
    s_blk = tl.load(stride_blk_ptr + c_idx)
    s_h = tl.load(stride_h_ptr + c_idx)
    s_n = tl.load(stride_n_ptr + c_idx)
    n_heads = tl.load(num_heads_ptr + c_idx)
    blk_sz = tl.load(block_size_ptr + c_idx).to(tl.int64)
    row_u32 = tl.load(row_u32_ptr + c_idx)

    # Ascending d = 1..wlen-1: since win_path[d] >= d always (topological order),
    # copying src -> dst in ascending order never overwrites an unread source slot.
    cols = tl.arange(0, BLOCK_U32)
    m = cols < row_u32
    for d in range(1, MAX_Q):
        if d < wlen:
            src_tok = tl.load(win_path_ptr + r * MAX_Q + d)
            if src_tok != d and src_tok >= 0 and (q_start + src_tok) < max_slots and (q_start + d) < max_slots:
                src_slot = tl.load(slot_mapping_ptr + q_start + src_tok).to(tl.int64)
                dst_slot = tl.load(slot_mapping_ptr + q_start + d).to(tl.int64)
                if src_slot >= 0 and dst_slot >= 0 and src_slot != dst_slot:
                    src_base = (src_slot // blk_sz) * s_blk + (src_slot % blk_sz) * s_n
                    dst_base = (dst_slot // blk_sz) * s_blk + (dst_slot % blk_sz) * s_n
                    for h in range(n_heads):
                        h_off = h.to(tl.int64) * s_h
                        val = tl.load(base_ptr + src_base + h_off + cols, mask=m)
                        tl.store(base_ptr + dst_base + h_off + cols, val, mask=m)


@triton.jit
def _compact_aux_batch_kernel(
    aux_ptrs_ptr,        # [num_aux] int64 device pointers (bf16)
    aux_strides_ptr,     # [num_aux] int64 row stride in elements
    aux_max_tok_ptr,     # [num_aux] int32 max_tokens
    query_start_loc_ptr,
    win_path_ptr,
    win_len_ptr,
    needs_compact_ptr,
    D: tl.constexpr,
    MAX_Q: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    a_idx = tl.program_id(0)
    r = tl.program_id(1)
    if tl.load(needs_compact_ptr + r) == 0:
        return
    wlen = tl.load(win_len_ptr + r)
    if wlen <= 1:
        return
    q_start = tl.load(query_start_loc_ptr + r)
    aux_ptr = tl.load(aux_ptrs_ptr + a_idx).to(tl.pointer_type(tl.bfloat16))
    stride_t = tl.load(aux_strides_ptr + a_idx)
    max_tokens = tl.load(aux_max_tok_ptr + a_idx)
    cols = tl.arange(0, BLOCK_D)
    m = cols < D
    for d in range(1, MAX_Q):
        if d < wlen:
            src_tok = tl.load(win_path_ptr + r * MAX_Q + d)
            if src_tok != d and src_tok >= 0 and (q_start + src_tok) < max_tokens and (q_start + d) < max_tokens:
                val = tl.load(aux_ptr + (q_start + src_tok).to(tl.int64) * stride_t + cols, mask=m)
                tl.store(aux_ptr + (q_start + d).to(tl.int64) * stride_t + cols, val, mask=m)


class DFlashTreeState:
    """Fixed-address device buffers for Q<=16 Best-First Tree Verification."""

    def __init__(self, device: torch.device, max_reqs: int = MAX_TREE_REQS):
        self.device = device
        self.max_reqs = max_reqs
        i32 = dict(dtype=torch.int32, device=device)

        # Per-request persistent state (indexed by req_state_idx)
        self.req_active = torch.zeros(max_reqs, **i32)
        self.req_parent = torch.full((max_reqs, MAX_TREE_Q), -1, **i32)
        self.req_depth = torch.zeros((max_reqs, MAX_TREE_Q), **i32)
        self.req_anc_mask = torch.zeros((max_reqs, MAX_TREE_Q), **i32)
        self.req_lag = torch.zeros((max_reqs, MAX_TREE_Q, MAX_TREE_LAG), **i32)
        self.req_leaf_id = torch.zeros((max_reqs, MAX_TREE_Q), **i32)
        self.req_leaf_slot = torch.full((max_reqs, MAX_TREE_LEAVES, MAX_TREE_Q), -1, **i32)
        self.req_leaf_len = torch.zeros((max_reqs, MAX_TREE_LEAVES), **i32)
        self.req_num_leaves = torch.zeros(max_reqs, **i32)

        # Per-batch active state (indexed by batch req idx, read inside CUDAGraph)
        self.batch_active = torch.zeros(max_reqs, **i32)
        self.batch_parent = torch.full((max_reqs, MAX_TREE_Q), -1, **i32)
        self.batch_depth = torch.zeros((max_reqs, MAX_TREE_Q), **i32)
        self.batch_anc_mask = torch.zeros((max_reqs, MAX_TREE_Q), **i32)
        self.batch_lag = torch.zeros((max_reqs, MAX_TREE_Q, MAX_TREE_LAG), **i32)
        self.batch_leaf_id = torch.zeros((max_reqs, MAX_TREE_Q), **i32)
        self.batch_leaf_slot = torch.full((max_reqs, MAX_TREE_LEAVES, MAX_TREE_Q), -1, **i32)
        self.batch_leaf_len = torch.zeros((max_reqs, MAX_TREE_LEAVES), **i32)
        self.batch_num_leaves = torch.zeros(max_reqs, **i32)
        self.batch_max_depth = torch.zeros(max_reqs, **i32)
        self.batch_pos_delta = torch.zeros(MAX_TREE_POS_DELTA, **i32)

        # Post-rejection winning-branch state (indexed by batch req idx)
        self.win_path = torch.zeros((max_reqs, MAX_TREE_Q), **i32)
        self.win_len = torch.zeros(max_reqs, **i32)
        self.needs_compact = torch.zeros(max_reqs, **i32)

        # Registered target model & lazily cached 4D cache owner modules
        self._target_model: Any = None
        self._cache_owners: list[tuple[str, Any]] | None = None
        self._all_cache_meta_cache: OrderedDict[tuple[Any, ...], tuple[Any, ...]] = OrderedDict()
        self._aux_meta_cache: OrderedDict[tuple[Any, ...], tuple[Any, ...]] = OrderedDict()
        self._logged_compact_groups = False
        self._pending_compact_check = False

    def register_target_model(self, target_model: Any) -> None:
        self._target_model = target_model
        self._cache_owners = None
        self._all_cache_meta_cache.clear()
        self._aux_meta_cache.clear()
        self._logged_compact_groups = False

    def _collect_layer_caches(self) -> list[tuple[str, torch.Tensor]]:
        if self._cache_owners is None:
            owners: list[tuple[str, Any]] = []
            model = self._target_model
            if model is None:
                return []
            seen_mods: set[int] = set()

            def _add_owner(prefix: str, owner: Any) -> None:
                if not prefix or id(owner) in seen_mods:
                    return
                t = getattr(owner, "kv_cache", None)
                if isinstance(t, torch.Tensor) and t.ndim == 4 and t.numel() > 0:
                    seen_mods.add(id(owner))
                    owners.append((prefix, owner))

            for mod in model.modules():
                _add_owner(getattr(mod, "prefix", ""), mod)
                # Inkling2DecoderLayer.conv_states is a Python tuple (pass0, pass1, pass2),
                # so pass1/pass2 InklingConvState modules are NOT registered in _modules!
                for cs in getattr(mod, "conv_states", ()):
                    _add_owner(getattr(cs, "prefix", ""), cs)
                for pc in getattr(mod, "pass_caches", ()):
                    _add_owner(getattr(pc, "prefix", ""), pc)
            if owners:
                self._cache_owners = owners
                try:
                    from vllm.logger import init_logger
                    init_logger(__name__).warning(
                        "E22_DFLASH_TREE: bound %d target cache owners for winning-branch compaction",
                        len(owners),
                    )
                except Exception:
                    pass
            else:
                return []
        caches: list[tuple[str, torch.Tensor]] = []
        for prefix, owner in self._cache_owners:
            t = getattr(owner, "kv_cache", None)
            if isinstance(t, torch.Tensor) and t.ndim == 4 and t.numel() > 0:
                caches.append((prefix, t))
        return caches

    def clear_req(self, req_idx: int) -> None:
        if 0 <= req_idx < self.max_reqs:
            self.req_active[req_idx].zero_()

    def prepare_batch(
        self,
        idx_mapping: torch.Tensor,
        num_reqs: int,
        num_admitted_drafts: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
    ) -> None:
        """Copy persistent per-request tree metadata into batch-indexed CUDAGraph buffers."""
        self.needs_compact.zero_()
        if num_reqs <= 0:
            self.clear_batch()
            self._pending_compact_check = False
            return
        n_active = min(num_reqs, self.max_reqs)
        has_admitted = num_admitted_drafts is not None
        has_qsl = query_start_loc is not None
        adm = num_admitted_drafts if has_admitted else idx_mapping
        qsl = query_start_loc if has_qsl else idx_mapping
        _prepare_batch_tree_kernel[(self.max_reqs,)](
            idx_mapping,
            adm,
            qsl,
            self.req_active,
            self.req_parent,
            self.req_depth,
            self.req_anc_mask,
            self.req_lag,
            self.req_leaf_id,
            self.req_leaf_slot,
            self.req_leaf_len,
            self.req_num_leaves,
            self.batch_active,
            self.batch_parent,
            self.batch_depth,
            self.batch_anc_mask,
            self.batch_lag,
            self.batch_leaf_id,
            self.batch_leaf_slot,
            self.batch_leaf_len,
            self.batch_num_leaves,
            self.batch_max_depth,
            self.batch_pos_delta,
            n_active,
            HAS_ADMITTED=has_admitted,
            HAS_QSL=has_qsl,
            MAX_REQS=self.max_reqs,
            MAX_Q=MAX_TREE_Q,
            MAX_LAG=MAX_TREE_LAG,
            MAX_LEAVES=MAX_TREE_LEAVES,
            MAX_POS_DELTA=MAX_TREE_POS_DELTA,
            num_warps=1,
        )
        self._pending_compact_check = True

    def clear_batch(self) -> None:
        _clear_batch_tree_kernel[(1,)](
            self.batch_active,
            self.batch_pos_delta,
            max_reqs=self.max_reqs,
            max_pos_delta=MAX_TREE_POS_DELTA,
            num_warps=1,
        )

    def compact_winning_branch(
        self,
        num_reqs: int,
        query_start_loc: torch.Tensor,
        attn_metadata: dict[str, Any] | None,
        aux_hidden_states: list[torch.Tensor] | None,
    ) -> None:
        """Compact target KV caches, target ConvState caches, and aux_hidden_states
        along each request's winning tree path (no-op on GPU when primary branch won)."""
        if not self._pending_compact_check:
            return
        self._pending_compact_check = False
        if num_reqs <= 0:
            return
        n_active = min(num_reqs, self.max_reqs)
        if attn_metadata is None or not isinstance(attn_metadata, dict):
            self.needs_compact[:n_active].zero_()
            return
        caches = self._collect_layer_caches()
        if caches:
            items: list[tuple[torch.Tensor, torch.Tensor]] = []
            key_parts: list[Any] = []
            for prefix, c_tensor in caches:
                md = attn_metadata.get(prefix)
                if md is None:
                    continue
                sm = getattr(md, "slot_mapping", None)
                if sm is None or not isinstance(sm, torch.Tensor):
                    continue
                items.append((c_tensor, sm))
                key_parts.append((
                    c_tensor.data_ptr(),
                    c_tensor.shape,
                    c_tensor.stride(),
                    c_tensor.element_size(),
                    sm.data_ptr(),
                    sm.shape[0],
                ))

            if items:
                key = tuple(key_parts)
                meta = self._all_cache_meta_cache.get(key)
                if meta is not None:
                    self._all_cache_meta_cache.move_to_end(key)
                else:
                    c_list = [c for c, _ in items]
                    sm_list = [sm for _, sm in items]
                    esizes = [c.element_size() for c in c_list]
                    ptrs = torch.tensor([c.data_ptr() for c in c_list], dtype=torch.int64, device=self.device)
                    s_blk = torch.tensor([(c.stride(0) * es) // 4 for c, es in zip(c_list, esizes)], dtype=torch.int64, device=self.device)
                    s_h = torch.tensor([(c.stride(1) * es) // 4 for c, es in zip(c_list, esizes)], dtype=torch.int64, device=self.device)
                    s_n = torch.tensor([(c.stride(2) * es) // 4 for c, es in zip(c_list, esizes)], dtype=torch.int64, device=self.device)
                    n_h = torch.tensor([c.shape[1] for c in c_list], dtype=torch.int32, device=self.device)
                    blk_sz = torch.tensor([c.shape[2] for c in c_list], dtype=torch.int32, device=self.device)
                    row_u32 = torch.tensor([(c.shape[3] * es) // 4 for c, es in zip(c_list, esizes)], dtype=torch.int32, device=self.device)
                    slot_ptrs = torch.tensor([sm.data_ptr() for sm in sm_list], dtype=torch.int64, device=self.device)
                    max_slots = torch.tensor([sm.shape[0] for sm in sm_list], dtype=torch.int32, device=self.device)
                    max_u32 = max((c.shape[3] * es) // 4 for c, es in zip(c_list, esizes))
                    block_u32 = max(64, triton.next_power_of_2(max_u32))
                    meta = (len(c_list), ptrs, s_blk, s_h, s_n, n_h, blk_sz, row_u32, slot_ptrs, max_slots, block_u32)
                    self._all_cache_meta_cache[key] = meta
                    if len(self._all_cache_meta_cache) > 64:
                        self._all_cache_meta_cache.popitem(last=False)
                    if not self._logged_compact_groups:
                        self._logged_compact_groups = True
                        try:
                            from vllm.logger import init_logger
                            init_logger(__name__).warning(
                                "E22_DFLASH_TREE: fused compact kernel bound %d caches (1 launch, BLOCK_U32=%d)",
                                len(c_list),
                                block_u32,
                            )
                        except Exception:
                            pass

                n_caches, ptrs, s_blk, s_h, s_n, n_h, blk_sz, row_u32, slot_ptrs, max_slots, block_u32 = meta
                _compact_all_caches_kernel[(n_caches, n_active)](
                    ptrs,
                    s_blk,
                    s_h,
                    s_n,
                    n_h,
                    blk_sz,
                    row_u32,
                    slot_ptrs,
                    max_slots,
                    query_start_loc,
                    self.win_path,
                    self.win_len,
                    self.needs_compact,
                    MAX_Q=MAX_TREE_Q,
                    BLOCK_U32=block_u32,
                    num_warps=4,
                )

        if aux_hidden_states:
            valid_aux = [a for a in aux_hidden_states if a is not None and a.ndim == 2 and a.dtype == torch.bfloat16]
            if valid_aux:
                d = valid_aux[0].shape[1]
                akey = tuple((a.data_ptr(), a.stride(0), a.shape[0], a.shape[1]) for a in valid_aux)
                ameta = self._aux_meta_cache.get(akey)
                if ameta is not None:
                    self._aux_meta_cache.move_to_end(akey)
                else:
                    a_ptrs = torch.tensor([a.data_ptr() for a in valid_aux], dtype=torch.int64, device=self.device)
                    a_strides = torch.tensor([a.stride(0) for a in valid_aux], dtype=torch.int64, device=self.device)
                    a_max_tok = torch.tensor([a.shape[0] for a in valid_aux], dtype=torch.int32, device=self.device)
                    ameta = (len(valid_aux), a_ptrs, a_strides, a_max_tok, d, triton.next_power_of_2(d))
                    self._aux_meta_cache[akey] = ameta
                    if len(self._aux_meta_cache) > 64:
                        self._aux_meta_cache.popitem(last=False)
                n_aux, a_ptrs, a_strides, a_max_tok, ad, block_d = ameta
                _compact_aux_batch_kernel[(n_aux, n_active)](
                    a_ptrs,
                    a_strides,
                    a_max_tok,
                    query_start_loc,
                    self.win_path,
                    self.win_len,
                    self.needs_compact,
                    D=ad,
                    MAX_Q=MAX_TREE_Q,
                    BLOCK_D=block_d,
                    num_warps=4,
                )

        # Clear needs_compact completely so no subsequent prefill re-compacts
        self.needs_compact[:n_active].zero_()


_TREE_STATES: dict[int, DFlashTreeState] = {}


def get_tree_state(device: torch.device) -> DFlashTreeState:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    st = _TREE_STATES.get(idx)
    if st is None:
        st = DFlashTreeState(device)
        _TREE_STATES[idx] = st
    return st
