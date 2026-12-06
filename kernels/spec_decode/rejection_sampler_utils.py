# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

_FLY_CTRL_FALLBACK: dict[torch.device, torch.Tensor] = {}


def _get_fly_ctrl_tensor(device: torch.device) -> torch.Tensor:
    """Fetch the Pass-3 sidecar's fixed-address [32] int64 GPU FLy control tensor
    (2x 128B cache lines: [0..1] read-only window, [16..18] atomic stats; or zeros if
    sidecar is not active). 100% CUDA-graph capture safe."""
    try:
        import pass3_fly_sidecar  # type: ignore[import-not-found]

        return pass3_fly_sidecar.get_fly_ctrl_tensor(device)
    except Exception:
        t = _FLY_CTRL_FALLBACK.get(device)
        if t is None:
            t = torch.zeros(32, dtype=torch.int64, device=device)
            _FLY_CTRL_FALLBACK[device] = t
        return t

from vllm.triton_utils import tl, tldevice, triton
from vllm.v1.worker.gpu.sample.gumbel import (
    gumbel_block_argmax,
    spec_step_seed,
    tl_rand32,
)
from vllm.v1.worker.gpu.sample.watermark import philox_gumbel_block_argmax
from vllm.v1.worker.gpu.spec_decode.draft_logits import (
    DraftLogitsCache,
    draft_logits_row,
)
from vllm.v1.worker.gpu.spec_decode.fly import compute_fly_entropy


@triton.jit
def _compute_max_and_sumexp(logits):
    max = tl.max(logits, axis=0)
    sumexp = tl.where(
        max > float("-inf"),
        tl.sum(tl.exp(logits - max)),
        0.0,
    )
    return max, sumexp


@triton.jit
def _compute_global_logsumexp(
    local_max_ptr,
    local_max_stride,
    local_sumexp_ptr,
    local_sumexp_stride,
    logit_idx,
    vocab_num_blocks,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
):
    blocks = tl.arange(0, PADDED_VOCAB_NUM_BLOCKS)
    blocks_mask = blocks < vocab_num_blocks
    maxes = tl.load(
        local_max_ptr + logit_idx * local_max_stride + blocks,
        mask=blocks_mask,
        other=float("-inf"),
    )
    sumexps = tl.load(
        local_sumexp_ptr + logit_idx * local_sumexp_stride + blocks,
        mask=blocks_mask,
        other=0.0,
    )
    global_max = tl.max(maxes, axis=0)
    global_lse = global_max + tl.log(tl.sum(sumexps * tl.exp(maxes - global_max)))
    return global_lse


@triton.jit
def _compute_global_residual_mass(
    local_residual_mass_ptr,
    local_residual_mass_stride,
    prefix_joint_ratio,
    target_logits_ptr,
    target_logits_stride,
    target_local_max_ptr,
    target_local_max_stride,
    target_local_sumexp_ptr,
    target_local_sumexp_stride,
    draft_token,
    logit_idx,
    vocab_num_blocks,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
):
    if HAS_DRAFT_LOGITS:
        blocks = tl.arange(0, PADDED_VOCAB_NUM_BLOCKS)
        mask = blocks < vocab_num_blocks
        partials = tl.load(
            local_residual_mass_ptr + logit_idx * local_residual_mass_stride + blocks,
            mask=mask,
            other=0.0,
        )
        return tl.sum(partials, axis=0)
    else:
        # One-hot draft. M_s is a point mass at this draft token
        # so the residual mass reduces to the closed form:
        #   p * (1 - M_b(draft_token)).
        target_lse = _compute_global_logsumexp(
            target_local_max_ptr,
            target_local_max_stride,
            target_local_sumexp_ptr,
            target_local_sumexp_stride,
            logit_idx,
            vocab_num_blocks,
            PADDED_VOCAB_NUM_BLOCKS,
        )
        target_logit = tl.load(
            target_logits_ptr + logit_idx * target_logits_stride + draft_token,
        ).to(tl.float32)
        m_b = tl.exp(target_logit - target_lse)
        return prefix_joint_ratio * (1.0 - m_b)


@triton.jit
def _compute_global_target_argmax(
    target_local_max_ptr,
    target_local_max_stride,
    target_local_argmax_ptr,
    target_local_argmax_stride,
    logit_idx,
    vocab_num_blocks,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
):
    blocks = tl.arange(0, PADDED_VOCAB_NUM_BLOCKS)
    blocks_mask = blocks < vocab_num_blocks
    local_max = tl.load(
        target_local_max_ptr + logit_idx * target_local_max_stride + blocks,
        mask=blocks_mask,
        other=float("-inf"),
    )
    # See _insert_resampled_kernel: NaN breaks tl.argmax index bounds.
    local_max = tl.where(local_max != local_max, float("-inf"), local_max)
    max_block_idx = tl.argmax(local_max, axis=0)
    return tl.load(
        target_local_argmax_ptr + logit_idx * target_local_argmax_stride + max_block_idx
    ).to(tl.int64)


@triton.jit
def _compute_global_logprobs_and_logsumexp(
    token,
    mask,
    logit_idx,
    req_state_idx,
    draft_step,
    temp,
    # [num_logits, V]
    target_logits_ptr,
    target_logits_stride,
    # [num_logits, num_blocks]
    target_local_max_ptr,
    target_local_max_stride,
    target_local_sumexp_ptr,
    target_local_sumexp_stride,
    # [max_num_reqs, num_speculative_steps, V]
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    draft_logits_row_mapping_ptr,
    # [num_logits, num_blocks]
    draft_local_max_ptr,
    draft_local_max_stride,
    draft_local_sumexp_ptr,
    draft_local_sumexp_stride,
    vocab_num_blocks,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
):
    target_logit = tl.load(
        target_logits_ptr + logit_idx * target_logits_stride + token,
        mask=mask,
        other=float("-inf"),
    ).to(tl.float32)
    target_lse = _compute_global_logsumexp(
        target_local_max_ptr,
        target_local_max_stride,
        target_local_sumexp_ptr,
        target_local_sumexp_stride,
        logit_idx,
        vocab_num_blocks,
        PADDED_VOCAB_NUM_BLOCKS,
    )
    target_log_prob = target_logit - target_lse
    if HAS_DRAFT_LOGITS:
        # draft_logits is stored pre-temperature, so apply scale first.
        draft_logit = (
            tl.load(
                draft_logits_ptr
                + tl.maximum(
                    draft_logits_row(req_state_idx, draft_logits_row_mapping_ptr), 0
                )
                * draft_logits_stride_0
                + draft_step * draft_logits_stride_1
                + token,
                mask=mask,
                other=float("-inf"),
            ).to(tl.float32)
            / temp
        )
        draft_lse = _compute_global_logsumexp(
            draft_local_max_ptr,
            draft_local_max_stride,
            draft_local_sumexp_ptr,
            draft_local_sumexp_stride,
            logit_idx,
            vocab_num_blocks,
            PADDED_VOCAB_NUM_BLOCKS,
        )
        draft_log_prob = draft_logit - draft_lse
    else:
        # One-hot draft: q(token) = 1, log_q = 0.
        draft_log_prob = 0.0
        draft_lse = 0.0
    return target_log_prob, draft_log_prob, target_lse, draft_lse


@triton.jit
def _is_bonus_logit(expanded_local_pos_ptr, logit_idx, num_logits):
    next_local_pos = tl.load(
        expanded_local_pos_ptr + logit_idx + 1,
        mask=logit_idx + 1 < num_logits,
        other=0,
    )
    return next_local_pos == 0


# num_logits only bounds the bonus-logit lookahead; one kernel serves every value.
@triton.jit(do_not_specialize=["num_logits"])
def _compute_local_logits_stats_kernel(
    # [num_logits, num_blocks]
    target_local_argmax_ptr,
    target_local_argmax_stride,
    # [num_logits, num_blocks]
    target_local_max_ptr,
    target_local_max_stride,
    # [num_logits, num_blocks]
    target_local_sumexp_ptr,
    target_local_sumexp_stride,
    # [num_logits, num_blocks]
    draft_local_max_ptr,
    draft_local_max_stride,
    # [num_logits, num_blocks]
    draft_local_sumexp_ptr,
    draft_local_sumexp_stride,
    # [num_logits, V]
    target_logits_ptr,
    target_logits_stride,
    # [max_num_reqs, num_speculative_steps, V]
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    draft_logits_row_mapping_ptr,
    # [num_logits]
    expanded_idx_mapping_ptr,
    # [num_logits]
    expanded_local_pos_ptr,
    # [max_num_reqs]
    temp_ptr,
    # [num_logits, num_blocks * 3] (only used when COMPUTE_FLY_TOP3=True)
    fly_local_top3_ptr,
    fly_local_top3_stride,
    vocab_size,
    num_logits,
    BLOCK_SIZE: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    COMPUTE_FLY_TOP3: tl.constexpr = False,
):
    logit_idx = tl.program_id(0).to(tl.int64)
    is_bonus = _is_bonus_logit(expanded_local_pos_ptr, logit_idx, num_logits)
    draft_step_idx = tl.load(expanded_local_pos_ptr + logit_idx)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + logit_idx).to(tl.int64)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    if is_bonus and temp != 0.0:
        # Non-greedy bonus token is resampled directly in _resample_kernel.
        return

    block_idx = tl.program_id(1)
    block_offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block_offsets < vocab_size

    if temp == 0.0:
        # Greedy sampling: compute target max/argmax (including bonus row so
        # _resample_kernel can return immediately for all greedy requests).
        target_logits = tl.load(
            target_logits_ptr + logit_idx * target_logits_stride + block_offsets,
            mask=mask,
            other=float("-inf"),
        ).to(tl.float32)
        value, idx = tl.max(target_logits, axis=0, return_indices=True)
        token_id = block_idx * BLOCK_SIZE + idx
        tl.store(
            target_local_argmax_ptr
            + logit_idx * target_local_argmax_stride
            + block_idx,
            token_id,
        )
        tl.store(
            target_local_max_ptr + logit_idx * target_local_max_stride + block_idx,
            value,
        )
        if COMPUTE_FLY_TOP3 and not is_bonus:
            local_idx = tl.arange(0, BLOCK_SIZE)
            t2 = tl.where(local_idx == idx, float("-inf"), target_logits)
            m2, idx2 = tl.max(t2, axis=0, return_indices=True)
            t3 = tl.where(
                (local_idx == idx) | (local_idx == idx2), float("-inf"), target_logits
            )
            m3 = tl.max(t3, axis=0)
            base3 = (
                fly_local_top3_ptr
                + logit_idx * fly_local_top3_stride
                + block_idx * 3
            )
            tl.store(base3 + 0, value)
            tl.store(base3 + 1, m2)
            tl.store(base3 + 2, m3)
    else:
        # Get local target max and summed exponentials.
        target_logits = tl.load(
            target_logits_ptr + logit_idx * target_logits_stride + block_offsets,
            mask=mask,
            other=float("-inf"),
        ).to(tl.float32)
        target_max, target_sumexp = _compute_max_and_sumexp(target_logits)
        tl.store(
            target_local_max_ptr + logit_idx * target_local_max_stride + block_idx,
            target_max,
        )
        tl.store(
            target_local_sumexp_ptr
            + logit_idx * target_local_sumexp_stride
            + block_idx,
            target_sumexp,
        )
        if COMPUTE_FLY_TOP3:
            local_idx = tl.arange(0, BLOCK_SIZE)
            m1, idx1 = tl.max(target_logits, axis=0, return_indices=True)
            t2 = tl.where(local_idx == idx1, float("-inf"), target_logits)
            m2, idx2 = tl.max(t2, axis=0, return_indices=True)
            t3 = tl.where(
                (local_idx == idx1) | (local_idx == idx2), float("-inf"), target_logits
            )
            m3 = tl.max(t3, axis=0)
            base3 = (
                fly_local_top3_ptr
                + logit_idx * fly_local_top3_stride
                + block_idx * 3
            )
            tl.store(base3 + 0, m1)
            tl.store(base3 + 1, m2)
            tl.store(base3 + 2, m3)
        if HAS_DRAFT_LOGITS:
            # Get local draft max and summed exponentials. draft_logits is
            # stored pre-temperature, so apply scale first.
            draft_logits = (
                tl.load(
                    draft_logits_ptr
                    + tl.maximum(
                        draft_logits_row(req_state_idx, draft_logits_row_mapping_ptr), 0
                    )
                    * draft_logits_stride_0
                    + draft_step_idx * draft_logits_stride_1
                    + block_offsets,
                    mask=mask,
                    other=float("-inf"),
                ).to(tl.float32)
                / temp
            )
            draft_max, draft_sumexp = _compute_max_and_sumexp(draft_logits)
            tl.store(
                draft_local_max_ptr + logit_idx * draft_local_max_stride + block_idx,
                draft_max,
            )
            tl.store(
                draft_local_sumexp_ptr
                + logit_idx * draft_local_sumexp_stride
                + block_idx,
                draft_sumexp,
            )


@triton.jit
def _compute_fly_entropy_from_top3_kernel(
    fly_entropy_ptr,
    fly_local_top3_ptr,
    fly_local_top3_stride,
    expanded_local_pos_ptr,
    num_logits,
    num_vals,
    PADDED_NUM_VALS: tl.constexpr,
):
    """Reduce per-block top-3 logits into exact normalized top-3 FLy entropy."""
    logit_idx = tl.program_id(0).to(tl.int64)
    if _is_bonus_logit(expanded_local_pos_ptr, logit_idx, num_logits):
        tl.store(fly_entropy_ptr + logit_idx, 0.0)
        return
    offs = tl.arange(0, PADDED_NUM_VALS)
    vals = tl.load(
        fly_local_top3_ptr + logit_idx * fly_local_top3_stride + offs,
        mask=offs < num_vals,
        other=float("-inf"),
    )
    g1, i1 = tl.max(vals, axis=0, return_indices=True)
    vals2 = tl.where(offs == i1, float("-inf"), vals)
    g2, i2 = tl.max(vals2, axis=0, return_indices=True)
    vals3 = tl.where((offs == i1) | (offs == i2), float("-inf"), vals)
    g3 = tl.max(vals3, axis=0)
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
    # 1.0 / math.log(3.0) = 0.9102392266268373
    ent = -(h1 + h2 + h3) * 0.9102392266268373
    tl.store(fly_entropy_ptr + logit_idx, ent)


@triton.jit
def _compute_cumulative_log_p_kernel(
    # [num_logits]
    cumulative_log_p_ptr,
    # [num_logits, V]
    target_logits_ptr,
    target_logits_stride,
    # [num_logits, num_blocks]
    target_local_max_ptr,
    target_local_max_stride,
    # [num_logits, num_blocks]
    target_local_sumexp_ptr,
    target_local_sumexp_stride,
    # [num_logits]
    draft_sampled_ptr,
    # [max_num_reqs, num_speculative_steps, V]
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    draft_logits_row_mapping_ptr,
    # [num_logits, num_blocks]
    draft_local_max_ptr,
    draft_local_max_stride,
    # [num_logits, num_blocks]
    draft_local_sumexp_ptr,
    draft_local_sumexp_stride,
    # [num_reqs + 1]
    cu_num_logits_ptr,
    # [num_reqs]
    idx_mapping_ptr,
    # [max_num_reqs]
    temp_ptr,
    vocab_num_blocks,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
):
    req_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    num_draft_tokens = end_idx - start_idx - 1
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    if temp == 0.0:
        return

    log_p = tl.zeros((), tl.float32)
    for step in range(num_draft_tokens):
        logit_idx = start_idx + step
        draft_token = tl.load(draft_sampled_ptr + logit_idx + 1).to(tl.int64)
        # -1 placeholder tokens can never be accepted. Skip their reductions
        # and carry the last valid cumulative value.
        if draft_token >= 0:
            target_logprob, draft_logprob, _, _ = (
                _compute_global_logprobs_and_logsumexp(
                    draft_token,
                    True,  # mask
                    logit_idx,
                    req_state_idx,
                    step,
                    temp,
                    target_logits_ptr,
                    target_logits_stride,
                    target_local_max_ptr,
                    target_local_max_stride,
                    target_local_sumexp_ptr,
                    target_local_sumexp_stride,
                    draft_logits_ptr,
                    draft_logits_stride_0,
                    draft_logits_stride_1,
                    draft_logits_row_mapping_ptr,
                    draft_local_max_ptr,
                    draft_local_max_stride,
                    draft_local_sumexp_ptr,
                    draft_local_sumexp_stride,
                    vocab_num_blocks,
                    PADDED_VOCAB_NUM_BLOCKS,
                    HAS_DRAFT_LOGITS,
                )
            )
            log_p = tl.minimum(log_p + (target_logprob - draft_logprob), 0.0)
        tl.store(cumulative_log_p_ptr + logit_idx, log_p)


@triton.jit(do_not_specialize=["num_logits"])
def _compute_local_residual_mass_kernel(
    # [num_logits, num_blocks]
    local_residual_mass_ptr,
    local_residual_mass_stride,
    # [num_logits]
    cumulative_log_p_ptr,
    # [num_logits, V]
    target_logits_ptr,
    target_logits_stride,
    # [num_logits, num_blocks]
    target_local_max_ptr,
    target_local_max_stride,
    # [num_logits, num_blocks]
    target_local_sumexp_ptr,
    target_local_sumexp_stride,
    # [max_num_reqs, num_speculative_steps, V]
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    draft_logits_row_mapping_ptr,
    # [num_logits, num_blocks]
    draft_local_max_ptr,
    draft_local_max_stride,
    # [num_logits, num_blocks]
    draft_local_sumexp_ptr,
    draft_local_sumexp_stride,
    # [num_logits]
    draft_sampled_ptr,
    # [num_logits]
    expanded_idx_mapping_ptr,
    # [num_logits]
    expanded_local_pos_ptr,
    # [max_num_reqs]
    temp_ptr,
    vocab_size,
    num_logits,
    vocab_num_blocks,
    BLOCK_SIZE: tl.constexpr,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
):
    logit_idx = tl.program_id(0).to(tl.int64)
    # Adaptive verification can end before num_speculative_steps.
    draft_step_idx = tl.load(expanded_local_pos_ptr + logit_idx)
    if draft_step_idx == 0 or _is_bonus_logit(
        expanded_local_pos_ptr, logit_idx, num_logits
    ):
        # The acceptance threshold, h, looks one position ahead and sums
        # over: max(p_i * M_b(x|x_{<i}) - M_s(x|x_{<i}), 0). Tokens at the
        # first and last (bonus) positions aren't needed for this computation.
        return

    if tl.load(draft_sampled_ptr + logit_idx + 1) < 0:
        # -1 placeholder token. The rejection kernel treats the preceding token
        # as the end of the block, so this position's residual mass is unused.
        return

    req_state_idx = tl.load(expanded_idx_mapping_ptr + logit_idx).to(tl.int64)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    if temp == 0.0:
        return

    block_idx = tl.program_id(1)
    block_offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block_offsets < vocab_size
    target_log_probs, draft_log_probs, _, _ = _compute_global_logprobs_and_logsumexp(
        block_offsets,
        mask,
        logit_idx,
        req_state_idx,
        draft_step_idx,
        temp,
        target_logits_ptr,
        target_logits_stride,
        target_local_max_ptr,
        target_local_max_stride,
        target_local_sumexp_ptr,
        target_local_sumexp_stride,
        draft_logits_ptr,
        draft_logits_stride_0,
        draft_logits_stride_1,
        draft_logits_row_mapping_ptr,
        draft_local_max_ptr,
        draft_local_max_stride,
        draft_local_sumexp_ptr,
        draft_local_sumexp_stride,
        vocab_num_blocks,
        PADDED_VOCAB_NUM_BLOCKS,
        True,  # HAS_DRAFT_LOGITS
    )

    # Compute the residual mass: max(p_i * M_b(x|x_{<i}) - M_s(x|x_{<i}), 0)
    p = tl.exp(tl.load(cumulative_log_p_ptr + logit_idx - 1).to(tl.float32))
    m_b = tl.exp(target_log_probs)
    m_s = tl.exp(draft_log_probs)
    partial = tl.sum(tl.maximum(p * m_b - m_s, 0.0), axis=0)
    tl.store(
        local_residual_mass_ptr + logit_idx * local_residual_mass_stride + block_idx,
        partial,
    )


@triton.jit
def _rejection_kernel(
    # [num_reqs, num_speculative_steps + 1]
    sampled_ptr,
    sampled_stride,
    # [num_reqs]
    rejected_steps_ptr,
    # [num_reqs]
    target_rejected_logsumexp_ptr,
    # [num_reqs]
    draft_rejected_logsumexp_ptr,
    # [num_logits, V]
    target_logits_ptr,
    target_logits_stride,
    # [num_logits, num_blocks]
    target_local_argmax_ptr,
    target_local_argmax_stride,
    # [num_logits, num_blocks]
    target_local_max_ptr,
    target_local_max_stride,
    # [num_logits, num_blocks]
    target_local_sumexp_ptr,
    target_local_sumexp_stride,
    # [num_logits]
    draft_sampled_ptr,
    # [max_num_reqs, num_speculative_steps, V]
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    draft_logits_row_mapping_ptr,
    # [num_logits, num_blocks]
    draft_local_max_ptr,
    draft_local_max_stride,
    # [num_logits, num_blocks]
    draft_local_sumexp_ptr,
    draft_local_sumexp_stride,
    # [num_reqs + 1]
    cu_num_logits_ptr,
    # [num_reqs]
    idx_mapping_ptr,
    # [max_num_reqs]
    temp_ptr,
    # [max_num_reqs]
    seed_ptr,
    # [num_logits]
    pos_ptr,
    # [num_speculative_steps]
    synthetic_conditional_rates_ptr,
    # [num_logits]
    cumulative_log_p_ptr,
    # [num_logits, num_blocks]
    local_residual_mass_ptr,
    local_residual_mass_stride,
    # [num_logits]
    fly_entropy_ptr,
    fly_entropy_threshold,
    # [5] int64: [strict_start, strict_until, strict_suppressed, fly_deferred, auto_brake]
    fly_ctrl_ptr,
    vocab_num_blocks,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    SYNTHETIC_MODE: tl.constexpr,
    USE_BLOCK_VERIFICATION: tl.constexpr,
    FLY_WINDOW_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    num_draft_tokens = end_idx - start_idx - 1
    seed = tl.load(seed_ptr + req_state_idx)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    is_greedy = temp == 0.0

    accepted_length = tl.zeros((), tl.int64)
    # Freeze the accepted prefix and recovery stats until the window is confirmed.
    pending_rejection = tl.full((), -1, tl.int64)
    rejected_argmax = tl.full((), 0, tl.int64)
    target_lse = 0.0
    draft_lse = 0.0
    verifying = True
    for i in range(num_draft_tokens):
        logit_idx = start_idx + i
        draft_sampled = tl.load(draft_sampled_ptr + logit_idx + 1).to(tl.int64)
        # -1 is used for placeholder draft token ids that should be rejected.
        is_valid_draft = draft_sampled >= 0
        # Avoid possible OOB ptr access.
        draft_sampled = tl.maximum(0, draft_sampled)
        if not is_greedy and FLY_WINDOW_SIZE == 0:
            # A -1 placeholder ends verification. Greedy is excluded because it
            # stores the target argmax upon first rejection, so it rejects the
            # placeholder via `accepted` instead.
            verifying &= is_valid_draft
        if verifying:
            target_argmax = tl.full((), 0, tl.int64)
            can_defer = False
            accepted = False
            pos = tl.load(pos_ptr + logit_idx)
            step_seed = spec_step_seed(seed, i) if USE_BLOCK_VERIFICATION else seed
            u = tl_rand32(step_seed, pos, includes_zero=False)
            if is_greedy:
                # Greedy sampling. Accept IFF draft matches target argmax.
                # NOTE: Target argmax is stored directly so that resampling
                # can be skipped upon rejection.
                target_argmax = _compute_global_target_argmax(
                    target_local_max_ptr,
                    target_local_max_stride,
                    target_local_argmax_ptr,
                    target_local_argmax_stride,
                    logit_idx,
                    vocab_num_blocks,
                    PADDED_VOCAB_NUM_BLOCKS,
                )
                if SYNTHETIC_MODE:
                    rate = tl.load(synthetic_conditional_rates_ptr + i)
                    accepted = u < rate
                else:
                    accepted = target_argmax == draft_sampled
                accepted &= is_valid_draft
                if FLY_WINDOW_SIZE > 0:
                    target_logit = tl.load(
                        target_logits_ptr
                        + logit_idx * target_logits_stride
                        + draft_sampled,
                        mask=is_valid_draft,
                        other=float("-inf"),
                    ).to(tl.float32)
                    can_defer = is_valid_draft and target_logit > float("-inf")
            elif USE_BLOCK_VERIFICATION:
                # Block verification (Sun et al., 2024): https://arxiv.org/abs/2403.10444
                prefix_joint_ratio = tl.exp(
                    tl.load(cumulative_log_p_ptr + logit_idx).to(tl.float32)
                )
                next_draft_token = tl.load(
                    draft_sampled_ptr + logit_idx + 2,
                    mask=i < num_draft_tokens - 1,
                    other=-1,
                ).to(tl.int64)
                if next_draft_token >= 0:
                    residual_mass = _compute_global_residual_mass(
                        local_residual_mass_ptr,
                        local_residual_mass_stride,
                        prefix_joint_ratio,
                        target_logits_ptr,
                        target_logits_stride,
                        target_local_max_ptr,
                        target_local_max_stride,
                        target_local_sumexp_ptr,
                        target_local_sumexp_stride,
                        next_draft_token,
                        logit_idx + 1,
                        vocab_num_blocks,
                        PADDED_VOCAB_NUM_BLOCKS,
                        HAS_DRAFT_LOGITS,
                    )
                    denom = residual_mass + 1.0 - prefix_joint_ratio
                    h = tl.where(denom > 0.0, residual_mass / denom, 1.0)
                else:
                    h = prefix_joint_ratio
                accepted_length = tl.where(u <= h, i + 1, accepted_length)
                tl.store(sampled_ptr + req_idx * sampled_stride + i, draft_sampled)
            else:
                # Speculative decoding (Leviathan et al., 2023): https://arxiv.org/abs/2211.17192
                target_logprob, draft_logprob, step_target_lse, step_draft_lse = (
                    _compute_global_logprobs_and_logsumexp(
                        draft_sampled,
                        is_valid_draft,
                        logit_idx,
                        req_state_idx,
                        i,
                        temp,
                        target_logits_ptr,
                        target_logits_stride,
                        target_local_max_ptr,
                        target_local_max_stride,
                        target_local_sumexp_ptr,
                        target_local_sumexp_stride,
                        draft_logits_ptr,
                        draft_logits_stride_0,
                        draft_logits_stride_1,
                        draft_logits_row_mapping_ptr,
                        draft_local_max_ptr,
                        draft_local_max_stride,
                        draft_local_sumexp_ptr,
                        draft_local_sumexp_stride,
                        vocab_num_blocks,
                        PADDED_VOCAB_NUM_BLOCKS,
                        HAS_DRAFT_LOGITS,
                    )
                )
                if FLY_WINDOW_SIZE == 0 or pending_rejection < 0:
                    target_lse = step_target_lse
                    draft_lse = step_draft_lse
                if SYNTHETIC_MODE:
                    rate = tl.load(synthetic_conditional_rates_ptr + i)
                    accepted = u < rate
                else:
                    # Probability ratio test: p(x) > u * q(x)
                    # Equivalent log form: log_p(x) > log(u) + log_q(x)
                    accepted = target_logprob > tl.log(u) + draft_logprob
                if FLY_WINDOW_SIZE > 0:
                    accepted &= is_valid_draft
                    can_defer = (
                        is_valid_draft
                        and target_logprob > float("-inf")
                        and draft_logprob > float("-inf")
                    )

            if not USE_BLOCK_VERIFICATION or is_greedy:
                if FLY_WINDOW_SIZE > 0:
                    if pending_rejection >= 0:
                        # Only native acceptance can confirm a pending window.
                        verifying = accepted
                        if accepted and i - pending_rejection == FLY_WINDOW_SIZE:
                            accepted_length = i + 1
                            pending_rejection = tl.full((), -1, tl.int64)
                    elif accepted:
                        accepted_length = i + 1
                    else:
                        rejected_argmax = target_argmax
                        entropy = tl.load(fly_entropy_ptr + logit_idx)
                        strict_start = tl.load(fly_ctrl_ptr + 0)
                        strict_until = tl.load(fly_ctrl_ptr + 1)
                        in_strict = (pos >= strict_start) & (pos < strict_until)
                        # Synthetic acceptance never defers, so the pinned
                        # acceptance length is unchanged by the FLy overlay.
                        want_defer = (
                            (not SYNTHETIC_MODE)
                            and can_defer
                            and i + FLY_WINDOW_SIZE < num_draft_tokens
                            and entropy >= fly_entropy_threshold
                        )
                        verifying = want_defer and (not in_strict)
                        if want_defer:
                            if verifying:
                                pending_rejection = i
                                tl.atomic_add(fly_ctrl_ptr + 17, 1)
                            else:
                                tl.atomic_add(fly_ctrl_ptr + 16, 1)
                    tl.store(sampled_ptr + req_idx * sampled_stride + i, draft_sampled)
                else:
                    verifying = accepted
                    accepted_length += accepted
                    tl.store(
                        sampled_ptr + req_idx * sampled_stride + i,
                        target_argmax if is_greedy and not accepted else draft_sampled,
                    )
    if FLY_WINDOW_SIZE > 0 and is_greedy and accepted_length < num_draft_tokens:
        tl.store(
            sampled_ptr + req_idx * sampled_stride + accepted_length,
            rejected_argmax,
        )
    if is_greedy and accepted_length == num_draft_tokens:
        bonus_argmax = _compute_global_target_argmax(
            target_local_max_ptr,
            target_local_max_stride,
            target_local_argmax_ptr,
            target_local_argmax_stride,
            start_idx + num_draft_tokens,
            vocab_num_blocks,
            PADDED_VOCAB_NUM_BLOCKS,
        )
        tl.store(
            sampled_ptr + req_idx * sampled_stride + num_draft_tokens,
            bonus_argmax,
        )

    tl.store(rejected_steps_ptr + req_idx, accepted_length)
    if USE_BLOCK_VERIFICATION and not is_greedy and accepted_length < num_draft_tokens:
        # Compute the target and draft log exponential sums for the
        # rejected token.
        rejected_idx = start_idx + accepted_length
        target_lse = _compute_global_logsumexp(
            target_local_max_ptr,
            target_local_max_stride,
            target_local_sumexp_ptr,
            target_local_sumexp_stride,
            rejected_idx,
            vocab_num_blocks,
            PADDED_VOCAB_NUM_BLOCKS,
        )
        if HAS_DRAFT_LOGITS:
            draft_lse = _compute_global_logsumexp(
                draft_local_max_ptr,
                draft_local_max_stride,
                draft_local_sumexp_ptr,
                draft_local_sumexp_stride,
                rejected_idx,
                vocab_num_blocks,
                PADDED_VOCAB_NUM_BLOCKS,
            )
    tl.store(target_rejected_logsumexp_ptr + req_idx, target_lse)
    tl.store(draft_rejected_logsumexp_ptr + req_idx, draft_lse)


@triton.jit
def _tree_rejection_kernel(
    sampled_ptr,
    sampled_stride,
    rejected_steps_ptr,
    target_logits_ptr,
    target_logits_stride,
    target_local_argmax_ptr,
    target_local_argmax_stride,
    target_local_max_ptr,
    target_local_max_stride,
    draft_sampled_ptr,
    cu_num_logits_ptr,
    idx_mapping_ptr,
    temp_ptr,
    pos_ptr,
    fly_entropy_ptr,
    fly_entropy_threshold,
    fly_ctrl_ptr,
    batch_active_ptr,
    batch_parent_ptr,
    win_path_ptr,
    win_len_ptr,
    needs_compact_ptr,
    vocab_num_blocks,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
    FLY_WINDOW_SIZE: tl.constexpr,
    TREE_NO_FLY: tl.constexpr = True,
    MAX_Q: tl.constexpr = 10,
):
    """Exact Q<=10 Tree Verification rejection sampler (greedy Strict KL=0.00 + Dynamic FLy).

    Runs only for requests with batch_active[req_idx] != 0 and temp == 0.0; other
    requests leave _rejection_kernel's output untouched and set needs_compact = 0.
    """
    req_idx = tl.program_id(0)
    active = tl.load(batch_active_ptr + req_idx)
    if active == 0:
        tl.store(needs_compact_ptr + req_idx, 0)
        tl.store(win_len_ptr + req_idx, 0)
        return
    req_state_idx = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    if temp > 0.0:
        tl.store(needs_compact_ptr + req_idx, 0)
        tl.store(win_len_ptr + req_idx, 0)
        return

    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1).to(tl.int64)
    num_draft_tokens = end_idx - start_idx - 1
    if num_draft_tokens <= 0 or num_draft_tokens >= MAX_Q:
        tl.store(needs_compact_ptr + req_idx, 0)
        tl.store(win_len_ptr + req_idx, 0)
        return

    p_base = batch_parent_ptr + req_idx * MAX_Q
    w_base = win_path_ptr + req_idx * MAX_Q
    tl.store(w_base + 0, 0)

    cur = tl.zeros((), tl.int32)
    depth = tl.zeros((), tl.int32)
    pending_depth = tl.full((), -1, tl.int32)
    pending_rejected_argmax = tl.zeros((), tl.int64)
    keep_going = True

    for _step in range(MAX_Q):
        if keep_going:
            logit_idx = start_idx + cur.to(tl.int64)
            target_argmax = _compute_global_target_argmax(
                target_local_max_ptr,
                target_local_max_stride,
                target_local_argmax_ptr,
                target_local_argmax_stride,
                logit_idx,
                vocab_num_blocks,
                PADDED_VOCAB_NUM_BLOCKS,
            )
            matched_c = tl.full((), -1, tl.int32)
            first_child = tl.full((), -1, tl.int32)
            for c in range(1, MAX_Q):
                if c <= num_draft_tokens:
                    if tl.load(p_base + c) == cur:
                        tok_c = tl.load(draft_sampled_ptr + start_idx + c).to(tl.int64)
                        if tok_c >= 0:
                            if first_child < 0:
                                first_child = c
                            if tok_c == target_argmax and matched_c < 0:
                                if (pending_depth < 0) or (c == first_child):
                                    matched_c = c

            if matched_c >= 0:
                tl.store(sampled_ptr + req_idx * sampled_stride + depth, target_argmax)
                if pending_depth >= 0 and (depth - pending_depth == FLY_WINDOW_SIZE):
                    pending_depth = tl.full((), -1, tl.int32)
                depth = depth + 1
                tl.store(w_base + depth, matched_c)
                cur = matched_c
            else:
                if (FLY_WINDOW_SIZE > 0) and (not TREE_NO_FLY):
                    if pending_depth >= 0:
                        depth = pending_depth
                        tl.store(
                            sampled_ptr + req_idx * sampled_stride + depth,
                            pending_rejected_argmax,
                        )
                        keep_going = False
                    else:
                        pos_cur = tl.load(pos_ptr + logit_idx)
                        entropy = tl.load(fly_entropy_ptr + logit_idx)
                        strict_start = tl.load(fly_ctrl_ptr + 0)
                        strict_until = tl.load(fly_ctrl_ptr + 1)
                        in_strict = (pos_cur >= strict_start) & (pos_cur < strict_until)
                        fc_has_child = tl.zeros((), tl.int32)
                        if first_child >= 0:
                            for gc in range(1, MAX_Q):
                                if gc <= num_draft_tokens:
                                    if tl.load(p_base + gc) == first_child:
                                        if tl.load(draft_sampled_ptr + start_idx + gc) >= 0:
                                            fc_has_child = 1
                        want_defer = (
                            (first_child >= 0)
                            and (fc_has_child != 0)
                            and (entropy >= fly_entropy_threshold)
                        )
                        if want_defer and (not in_strict):
                            tok_fc = tl.load(
                                draft_sampled_ptr + start_idx + first_child.to(tl.int64)
                            ).to(tl.int64)
                            target_logit_fc = tl.load(
                                target_logits_ptr
                                + logit_idx * target_logits_stride
                                + tok_fc
                            ).to(tl.float32)
                            if target_logit_fc > float("-inf"):
                                pending_depth = depth
                                pending_rejected_argmax = target_argmax
                                tl.store(
                                    sampled_ptr + req_idx * sampled_stride + depth,
                                    tok_fc,
                                )
                                depth = depth + 1
                                tl.store(w_base + depth, first_child)
                                cur = first_child
                                tl.atomic_add(fly_ctrl_ptr + 17, 1)
                            else:
                                tl.store(
                                    sampled_ptr + req_idx * sampled_stride + depth,
                                    target_argmax,
                                )
                                keep_going = False
                        else:
                            if want_defer:
                                tl.atomic_add(fly_ctrl_ptr + 16, 1)
                            tl.store(
                                sampled_ptr + req_idx * sampled_stride + depth,
                                target_argmax,
                            )
                            keep_going = False
                else:
                    tl.store(
                        sampled_ptr + req_idx * sampled_stride + depth,
                        target_argmax,
                    )
                    keep_going = False

    tl.store(rejected_steps_ptr + req_idx, depth)
    tl.store(win_len_ptr + req_idx, depth + 1)
    needs_cmp = tl.zeros((), tl.int32)
    for d in range(1, MAX_Q):
        if d <= depth:
            if tl.load(w_base + d) != d:
                needs_cmp = 1
    tl.store(needs_compact_ptr + req_idx, needs_cmp)


@triton.jit
def _compact_tree_logits_kernel(
    logits_ptr,
    logits_stride,
    cu_num_logits_ptr,
    win_path_ptr,
    win_len_ptr,
    needs_compact_ptr,
    vocab_size,
    MAX_Q: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Compact target_logits rows along winning tree path so downstream logprobs match."""
    req_idx = tl.program_id(0)
    if tl.load(needs_compact_ptr + req_idx) == 0:
        return
    wlen = tl.load(win_len_ptr + req_idx)
    if wlen <= 1:
        return
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    v_offs = tl.program_id(1) * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = v_offs < vocab_size
    for d in range(1, MAX_Q):
        if d < wlen:
            src_tok = tl.load(win_path_ptr + req_idx * MAX_Q + d).to(tl.int64)
            if src_tok != d and src_tok >= 0:
                val = tl.load(
                    logits_ptr + (start_idx + src_tok) * logits_stride + v_offs,
                    mask=mask,
                )
                tl.store(
                    logits_ptr + (start_idx + d) * logits_stride + v_offs,
                    val,
                    mask=mask,
                )


@triton.jit
def _seeded_resample_argmax(
    residual_logits,
    block,
    mask,
    resample_token_idx,
    expanded_idx_mapping_ptr,
    temp_ptr,
    seed_ptr,
    pos_ptr,
    vocab_size,
    USE_FP64: tl.constexpr,
):
    return gumbel_block_argmax(
        residual_logits,
        block,
        mask,
        resample_token_idx,
        expanded_idx_mapping_ptr,
        temp_ptr,
        seed_ptr,
        pos_ptr,
        None,  # logits_cache_ptr
        0,  # logits_cache_stride_0
        0,  # logits_cache_stride_1
        None,  # logits_cache_col_ptr
        None,  # logits_cache_source_ptr
        0,  # logits_cache_source_stride
        None,  # logits_cache_row_mapping_ptr
        vocab_size,
        IS_DRAFTING=False,
        APPLY_TEMPERATURE=False,
        USE_FP64=USE_FP64,
    )


@triton.jit(do_not_specialize=["watermark_key_0", "watermark_key_1"])
def _resample_kernel(
    # [num_reqs, num_blocks]
    resampled_local_argmax_ptr,
    resampled_local_argmax_stride,
    # [num_reqs, num_blocks]
    resampled_local_max_ptr,
    resampled_local_max_stride,
    # [num_logits, V]
    target_logits_ptr,
    target_logits_stride,
    # [num_reqs]
    target_rejected_logsumexp_ptr,
    # [max_num_reqs, num_speculative_steps, V]
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    draft_logits_row_mapping_ptr,
    # [num_reqs]
    draft_rejected_logsumexp_ptr,
    # [num_reqs]
    rejected_step_ptr,
    # [num_reqs + 1]
    cu_num_logits_ptr,
    # [num_logits]
    expanded_idx_mapping_ptr,
    # [num_logits]
    draft_sampled_ptr,
    # [max_num_reqs]
    temp_ptr,
    # [max_num_reqs]
    seed_ptr,
    # [num_logits]
    pos_ptr,
    # [num_logits]
    cumulative_log_p_ptr,
    # [num_logits, CONTEXT_WIDTH]
    contexts_ptr,
    contexts_stride,
    # [max_num_reqs], uint8 view of a bool tensor
    watermarking_ptr,
    watermarking_skip_mask_ptr,
    watermark_key_0,
    watermark_key_1,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    USE_FP64: tl.constexpr,
    USE_BLOCK_VERIFICATION: tl.constexpr,
    CONTEXT_WIDTH: tl.constexpr,
    WATERMARK: tl.constexpr,
    DEDUPLICATE_CONTEXTS: tl.constexpr,
    SKIP_MASKED_BLOCKS: tl.constexpr,
):
    req_idx = tl.program_id(0)
    resample_idx = tl.load(rejected_step_ptr + req_idx)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    resample_token_idx = start_idx + resample_idx
    req_state_idx = tl.load(expanded_idx_mapping_ptr + resample_token_idx).to(tl.int64)

    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    is_bonus = resample_token_idx == end_idx - 1
    if temp == 0.0:
        # Greedy (rejected or bonus): target argmax is already in sampled.
        return

    rejected_draft_token = tl.load(
        draft_sampled_ptr + resample_token_idx + 1,
        mask=not is_bonus,
        other=0,
    )
    is_valid_rejected_draft = rejected_draft_token >= 0

    block_idx = tl.program_id(1)
    block = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < vocab_size
    target_logits = tl.load(
        target_logits_ptr + resample_token_idx * target_logits_stride + block,
        mask=mask,
        other=float("-inf"),
    ).to(tl.float32)

    if SKIP_MASKED_BLOCKS and tl.max(target_logits, axis=0) == float("-inf"):
        # No target token survives in this block (e.g. top-k/top-p masked it),
        # so neither does the residual: skip the draft load and the Gumbel draw.
        tl.store(
            resampled_local_argmax_ptr
            + req_idx * resampled_local_argmax_stride
            + block_idx,
            block_idx * BLOCK_SIZE,
        )
        tl.store(
            resampled_local_max_ptr + req_idx * resampled_local_max_stride + block_idx,
            float("-inf"),
        )
        return

    # Compute the residual logits to resample the rejected token from.
    is_watermarked = False
    if WATERMARK:
        is_watermarked = (
            tl.load(
                watermarking_ptr + req_state_idx,
                mask=req_state_idx >= 0,
                other=0,
            )
            != 0
        )

    skip_watermarking = False
    if DEDUPLICATE_CONTEXTS:
        skip_watermarking = (
            (tl.load(watermarking_skip_mask_ptr + resample_token_idx) != 0)
            & is_watermarked
            & (temp != 0.0)
        )

    if is_bonus or not is_valid_rejected_draft:
        # Bonus token (no rejections) or -1 placeholder token. In either case,
        # directly use the target logits.
        residual_logits = target_logits
    elif HAS_DRAFT_LOGITS:
        # draft_logits is stored pre-temperature, so apply scale first.
        draft_logits = (
            tl.load(
                draft_logits_ptr
                + tl.maximum(
                    draft_logits_row(req_state_idx, draft_logits_row_mapping_ptr), 0
                )
                * draft_logits_stride_0
                + resample_idx * draft_logits_stride_1
                + block,
                mask=mask,
                other=float("-inf"),
            ).to(tl.float32)
            / temp
        )
        target_lse = tl.load(target_rejected_logsumexp_ptr + req_idx)
        draft_lse = tl.load(draft_rejected_logsumexp_ptr + req_idx)
        target_log_probs = target_logits - target_lse
        if USE_BLOCK_VERIFICATION:
            # Block residual is:
            #   max(p_tau * M_b(x) - M_s(x), 0) / Z.
            # Scale the target logprobs by log(p_tau). p_0 = 1, so skip
            # shifting when nothing was accepted (tau == 0).
            log_p_tau = 0.0
            if resample_idx > 0:
                log_p_tau = tl.load(cumulative_log_p_ptr + resample_token_idx - 1).to(
                    tl.float32
                )
            target_log_probs += log_p_tau
        draft_log_probs = draft_logits - draft_lse
        # Compute the residual:
        #   r(x) = max(p(x) - q(x), 0)
        # Gumbel sampling needs logits, so we compute it in log space:
        #   log(r(x)) = log(max(exp(log_p(x)) - exp(log_q(x)), 0))
        # The more numerically stable form is:
        #   log(max(exp(a) - exp(b), 0)) = a + log(max(1 - exp(b - a), 0))
        ratio = tl.exp(draft_log_probs - target_log_probs)
        residual_logits = tl.where(
            ratio < 1.0,
            target_log_probs + tldevice.log1p(-ratio),
            float("-inf"),
        ).to(tl.float32)
    else:
        # One-hot draft. The residual is just the target distribution with
        # the rejected draft token probability zeroed out.
        # NOTE: During block verification, the residual becomes:
        #   0                   if x == rejected_draft_token
        #   p_tau * M_b(x) / Z  otherwise
        # Therefore p_tau is a constant that cancels under normalization,
        # and does not need to be applied.
        residual_logits = tl.where(
            block != rejected_draft_token,
            target_logits,
            float("-inf"),
        ).to(tl.float32)

    # Resample the rejected/bonus token.
    if WATERMARK:
        # Padded and greedy rows retain the stock draw.
        if is_watermarked & (temp != 0.0) & ~skip_watermarking:
            watermark_value, idx = philox_gumbel_block_argmax(
                residual_logits,
                mask,
                block_idx,
                contexts_ptr + resample_token_idx * contexts_stride,
                watermark_key_0.to(tl.uint32),
                watermark_key_1.to(tl.uint32),
                CONTEXT_WIDTH,
                BLOCK_SIZE,
            )
            # Detector compatibility fixes the keyed draw at fp32.
            value = watermark_value.to(tl.float64) if USE_FP64 else watermark_value
        else:
            value, idx = _seeded_resample_argmax(
                residual_logits,
                block,
                mask,
                resample_token_idx,
                expanded_idx_mapping_ptr,
                temp_ptr,
                seed_ptr,
                pos_ptr,
                vocab_size,
                USE_FP64=USE_FP64,
            )
    else:
        value, idx = _seeded_resample_argmax(
            residual_logits,
            block,
            mask,
            resample_token_idx,
            expanded_idx_mapping_ptr,
            temp_ptr,
            seed_ptr,
            pos_ptr,
            vocab_size,
            USE_FP64=USE_FP64,
        )
    token_id = block_idx * BLOCK_SIZE + idx
    tl.store(
        resampled_local_argmax_ptr
        + req_idx * resampled_local_argmax_stride
        + block_idx,
        token_id,
    )
    tl.store(
        resampled_local_max_ptr + req_idx * resampled_local_max_stride + block_idx,
        value,
    )


@triton.jit
def _insert_resampled_kernel(
    # [num_reqs, num_speculative_steps + 1]
    sampled_ptr,
    sampled_stride,
    # [num_reqs]
    num_sampled_ptr,
    # [num_reqs, num_blocks]
    resampled_local_argmax_ptr,
    resampled_local_argmax_stride,
    # [num_reqs, num_blocks]
    resampled_local_max_ptr,
    resampled_local_max_stride,
    resample_num_blocks,
    # [num_reqs + 1]
    cu_num_logits_ptr,
    # [num_reqs]
    expanded_idx_mapping_ptr,
    # [max_num_reqs]
    temp_ptr,
    PADDED_RESAMPLE_NUM_BLOCKS: tl.constexpr,
):
    req_idx = tl.program_id(0)
    num_sampled = tl.load(num_sampled_ptr + req_idx)
    start_idx = tl.load(cu_num_logits_ptr + req_idx)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    resample_token_idx = start_idx + num_sampled
    req_state_idx = tl.load(expanded_idx_mapping_ptr + resample_token_idx)

    # Increment the number of sampled tokens.
    tl.store(num_sampled_ptr + req_idx, num_sampled + 1)

    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    if temp == 0.0:
        # Greedy (rejected or bonus): target argmax is already in sampled.
        return

    # Insert the resampled token.
    block = tl.arange(0, PADDED_RESAMPLE_NUM_BLOCKS)
    mask = block < resample_num_blocks
    resampled_local_max = tl.load(
        resampled_local_max_ptr + req_idx * resampled_local_max_stride + block,
        mask=mask,
        other=float("-inf"),
    )
    # NaN max values (from NaN target logits) make tl.argmax return an
    # out-of-range block index (into the padded region), causing an OOB read
    # of resampled_local_argmax. Map NaN to -inf so argmax stays in range.
    resampled_local_max = tl.where(
        resampled_local_max != resampled_local_max,
        float("-inf"),
        resampled_local_max,
    )
    resampled_max_block_idx = tl.argmax(resampled_local_max, axis=0)
    resampled = tl.load(
        resampled_local_argmax_ptr
        + req_idx * resampled_local_argmax_stride
        + resampled_max_block_idx,
    )
    tl.store(
        sampled_ptr + req_idx * sampled_stride + num_sampled,
        resampled,
    )


def rejection_sample(
    # [num_logits, V]
    target_logits: torch.Tensor,
    draft_logits_cache: DraftLogitsCache | None,
    # [num_logits]
    draft_sampled: torch.Tensor,
    # [num_reqs + 1]
    cu_num_logits: torch.Tensor,
    # [num_logits]
    pos: torch.Tensor,
    # [num_reqs]
    idx_mapping: torch.Tensor,
    # [num_logits]
    expanded_idx_mapping: torch.Tensor,
    # [num_logits]
    expanded_local_pos: torch.Tensor,
    # [max_num_reqs]
    temperature: torch.Tensor,
    # [max_num_reqs]
    seed: torch.Tensor,
    num_speculative_steps: int,
    # [num_speculative_steps]
    synthetic_conditional_rates: torch.Tensor | None = None,
    use_fp64: bool = False,
    use_block_verification: bool = False,
    contexts: torch.Tensor | None = None,
    watermarking: torch.Tensor | None = None,
    watermarking_skip_mask: torch.Tensor | None = None,
    watermark_key: int | None = None,
    fly_window_size: int = 0,
    fly_entropy_threshold: float = 0.3,
    fly_entropy_top_k: int = 3,
    skip_masked_vocab_blocks: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert target_logits.ndim == 2 and target_logits.stride(-1) == 1
    draft_logits = None
    draft_logits_row_mapping = None
    if draft_logits_cache is not None:
        draft_logits = draft_logits_cache.values
        draft_logits_row_mapping = draft_logits_cache.row_mapping
    assert draft_logits is None or (
        draft_logits.ndim == 3 and draft_logits.stride(-1) == 1
    )
    num_reqs = cu_num_logits.shape[0] - 1
    num_logits, vocab_size = target_logits.shape

    watermark = contexts is not None
    assert watermark == (watermarking is not None) == (watermark_key is not None), (
        "contexts, watermarking and watermark_key must be set together."
    )
    assert watermarking_skip_mask is None or watermark, (
        "watermarking_skip_mask requires watermarking."
    )
    contexts_stride = 0
    context_width = 1
    watermarking_bytes: torch.Tensor | None = None
    watermarking_skip_mask_bytes: torch.Tensor | None = None
    watermark_key_0 = 0
    watermark_key_1 = 0
    if contexts is not None:
        assert watermarking is not None and watermark_key is not None
        assert contexts.ndim == 2 and contexts.shape[0] == num_logits
        # Context words are hashed as uint32, so int32 (the request-state token
        # dtype) and int64 both land on the same PRF stream, -1 included.
        assert contexts.dtype in (torch.int32, torch.int64)
        if contexts.stride(-1) != 1:
            contexts = contexts.contiguous()
        assert watermarking.ndim == 1 and watermarking.dtype == torch.bool
        contexts_stride = contexts.stride(0)
        context_width = contexts.shape[-1]
        watermarking_bytes = watermarking.view(torch.uint8)
        if watermarking_skip_mask is not None:
            assert watermarking_skip_mask.shape == (num_logits,)
            assert watermarking_skip_mask.dtype == torch.bool
            if not watermarking_skip_mask.is_contiguous():
                watermarking_skip_mask = watermarking_skip_mask.contiguous()
            watermarking_skip_mask_bytes = watermarking_skip_mask.view(torch.uint8)
        watermark_key_0 = watermark_key & 0xFFFFFFFF
        watermark_key_1 = watermark_key >> 32
    draft_logits_stride_0 = 0
    draft_logits_stride_1 = 0
    if has_draft_logits := draft_logits is not None:
        draft_logits_stride_0 = draft_logits.stride(0)
        draft_logits_stride_1 = draft_logits.stride(1)
        # In some cases (e.g. MiMo v2.5 Pro + DFlash) the target model's
        # vocab size is larger than the draft's due to padding.
        vocab_size = min(vocab_size, draft_logits.size(-1))

    # Compute the per-vocab-block logits stats, such as target argmax
    # (for greedy requests), target max + softmax exponential (for non-greedy),
    # and fused top-3 FLy entropy (avoiding a separate full-vocab fp32 copy + topk).
    VOCAB_BLOCK_SIZE = 8192
    vocab_num_blocks = triton.cdiv(vocab_size, VOCAB_BLOCK_SIZE)
    padded_vocab_num_blocks = triton.next_power_of_2(vocab_num_blocks)
    use_fused_fly_top3 = (
        fly_window_size > 0 and fly_entropy_top_k == 3 and vocab_size >= 3
    )
    fly_entropy = None
    fly_local_top3 = None
    if fly_window_size > 0:
        assert not use_block_verification
        if use_fused_fly_top3:
            fly_local_top3 = target_logits.new_empty(
                num_logits, vocab_num_blocks * 3, dtype=torch.float32
            )
            fly_entropy = target_logits.new_empty(num_logits, dtype=torch.float32)
        else:
            fly_entropy = compute_fly_entropy(
                target_logits[:, :vocab_size], fly_entropy_top_k, from_logits=True
            )

    target_local_argmax = target_logits.new_empty(
        num_logits, vocab_num_blocks, dtype=torch.int64
    )
    target_local_max = target_logits.new_empty(
        num_logits, vocab_num_blocks, dtype=torch.float32
    )
    target_local_sumexp = target_logits.new_empty(
        num_logits, vocab_num_blocks, dtype=torch.float32
    )
    draft_local_max = target_logits.new_empty(
        num_logits, vocab_num_blocks, dtype=torch.float32
    )
    draft_local_sumexp = target_logits.new_empty(
        num_logits, vocab_num_blocks, dtype=torch.float32
    )
    _compute_local_logits_stats_kernel[(num_logits, vocab_num_blocks)](
        target_local_argmax,
        target_local_argmax.stride(0),
        target_local_max,
        target_local_max.stride(0),
        target_local_sumexp,
        target_local_sumexp.stride(0),
        draft_local_max,
        draft_local_max.stride(0),
        draft_local_sumexp,
        draft_local_sumexp.stride(0),
        target_logits,
        target_logits.stride(0),
        draft_logits,
        draft_logits_stride_0,
        draft_logits_stride_1,
        draft_logits_row_mapping,
        expanded_idx_mapping,
        expanded_local_pos,
        temperature,
        fly_local_top3 if use_fused_fly_top3 else target_local_max,
        fly_local_top3.stride(0) if use_fused_fly_top3 else 0,
        vocab_size,
        num_logits,
        BLOCK_SIZE=VOCAB_BLOCK_SIZE,
        HAS_DRAFT_LOGITS=has_draft_logits,
        COMPUTE_FLY_TOP3=use_fused_fly_top3,
    )
    if use_fused_fly_top3:
        num_top3_vals = vocab_num_blocks * 3
        _compute_fly_entropy_from_top3_kernel[(num_logits,)](
            fly_entropy,
            fly_local_top3,
            fly_local_top3.stride(0),
            expanded_local_pos,
            num_logits,
            num_top3_vals,
            PADDED_NUM_VALS=triton.next_power_of_2(num_top3_vals),
            num_warps=1,
        )

    # Precompute the running joint ratio and residual mass for block
    # verification.
    if use_block_verification:
        assert synthetic_conditional_rates is None, (
            "Block verification is incompatible with synthetic acceptance rates."
        )

        # Compute the log of the running joint ratio, p_i.
        # cumulative_log_p[start + i] = log(p_{i+1}), the cumulative ratio after
        # the (i+1)-th draft token.
        cumulative_log_p = target_logits.new_empty(num_logits, dtype=torch.float32)
        _compute_cumulative_log_p_kernel[(num_reqs,)](
            cumulative_log_p,
            target_logits,
            target_logits.stride(0),
            target_local_max,
            target_local_max.stride(0),
            target_local_sumexp,
            target_local_sumexp.stride(0),
            draft_sampled,
            draft_logits,
            draft_logits_stride_0,
            draft_logits_stride_1,
            draft_logits_row_mapping,
            draft_local_max,
            draft_local_max.stride(0),
            draft_local_sumexp,
            draft_local_sumexp.stride(0),
            cu_num_logits,
            idx_mapping,
            temperature,
            vocab_num_blocks,
            PADDED_VOCAB_NUM_BLOCKS=padded_vocab_num_blocks,
            HAS_DRAFT_LOGITS=has_draft_logits,
            num_warps=1,
        )

        # Compute the per-vocab-block partials of the residual mass, later reduced
        # to the total by _compute_global_residual_mass. Only launched for full
        # draft logits distributions. One-hot drafts used a closed-form residual
        # mass instead.
        if has_draft_logits:
            local_residual_mass = target_logits.new_empty(
                num_logits, vocab_num_blocks, dtype=torch.float32
            )
            _compute_local_residual_mass_kernel[(num_logits, vocab_num_blocks)](
                local_residual_mass,
                local_residual_mass.stride(0),
                cumulative_log_p,
                target_logits,
                target_logits.stride(0),
                target_local_max,
                target_local_max.stride(0),
                target_local_sumexp,
                target_local_sumexp.stride(0),
                draft_logits,
                draft_logits_stride_0,
                draft_logits_stride_1,
                draft_logits_row_mapping,
                draft_local_max,
                draft_local_max.stride(0),
                draft_local_sumexp,
                draft_local_sumexp.stride(0),
                draft_sampled,
                expanded_idx_mapping,
                expanded_local_pos,
                temperature,
                vocab_size,
                num_logits,
                vocab_num_blocks,
                BLOCK_SIZE=VOCAB_BLOCK_SIZE,
                PADDED_VOCAB_NUM_BLOCKS=padded_vocab_num_blocks,
            )
        else:
            local_residual_mass = None
    else:
        cumulative_log_p = None
        local_residual_mass = None

    # Sample up until the first rejected/bonus token, and store
    # the step.
    sampled = draft_sampled.new_empty(
        num_reqs, num_speculative_steps + 1, dtype=torch.int64
    )
    num_sampled = sampled.new_empty(num_reqs, dtype=torch.int32)
    target_rejected_logsumexp = target_logits.new_empty(num_reqs, dtype=torch.float32)
    draft_rejected_logsumexp = target_logits.new_empty(num_reqs, dtype=torch.float32)
    _rejection_kernel[(num_reqs,)](
        sampled,
        sampled.stride(0),
        num_sampled,
        target_rejected_logsumexp,
        draft_rejected_logsumexp,
        target_logits,
        target_logits.stride(0),
        target_local_argmax,
        target_local_argmax.stride(0),
        target_local_max,
        target_local_max.stride(0),
        target_local_sumexp,
        target_local_sumexp.stride(0),
        draft_sampled,
        draft_logits,
        draft_logits_stride_0,
        draft_logits_stride_1,
        draft_logits_row_mapping,
        draft_local_max,
        draft_local_max.stride(0),
        draft_local_sumexp,
        draft_local_sumexp.stride(0),
        cu_num_logits,
        idx_mapping,
        temperature,
        seed,
        pos,
        synthetic_conditional_rates,
        cumulative_log_p,
        local_residual_mass,
        local_residual_mass.stride(0) if local_residual_mass is not None else 0,
        fly_entropy,
        fly_entropy_threshold,
        _get_fly_ctrl_tensor(target_logits.device),
        vocab_num_blocks,
        PADDED_VOCAB_NUM_BLOCKS=padded_vocab_num_blocks,
        HAS_DRAFT_LOGITS=has_draft_logits,
        SYNTHETIC_MODE=synthetic_conditional_rates is not None,
        USE_BLOCK_VERIFICATION=use_block_verification,
        FLY_WINDOW_SIZE=fly_window_size,
        num_warps=1,
    )

    if __import__("os").environ.get("E22_DFLASH_TREE", "0") == "1":
        from vllm.v1.worker.gpu.spec_decode.dflash2.tree_state import (
            MAX_TREE_Q,
            get_tree_state,
            tree_no_fly,
        )

        _ts = get_tree_state(target_logits.device)
        _tree_rejection_kernel[(num_reqs,)](
            sampled,
            sampled.stride(0),
            num_sampled,
            target_logits,
            target_logits.stride(0),
            target_local_argmax,
            target_local_argmax.stride(0),
            target_local_max,
            target_local_max.stride(0),
            draft_sampled,
            cu_num_logits,
            idx_mapping,
            temperature,
            pos,
            fly_entropy,
            fly_entropy_threshold,
            _get_fly_ctrl_tensor(target_logits.device),
            _ts.batch_active,
            _ts.batch_parent,
            _ts.win_path,
            _ts.win_len,
            _ts.needs_compact,
            vocab_num_blocks,
            PADDED_VOCAB_NUM_BLOCKS=padded_vocab_num_blocks,
            FLY_WINDOW_SIZE=fly_window_size,
            TREE_NO_FLY=tree_no_fly(),
            MAX_Q=MAX_TREE_Q,
            num_warps=1,
        )
        _compact_tree_logits_kernel[(num_reqs, triton.cdiv(vocab_size, 1024))](
            target_logits,
            target_logits.stride(0),
            cu_num_logits,
            _ts.win_path,
            _ts.win_len,
            _ts.needs_compact,
            vocab_size,
            MAX_Q=MAX_TREE_Q,
            BLOCK_V=1024,
            num_warps=4,
        )
        _ts.clear_batch()

    # Resample the rejected/bonus tokens.
    RESAMPLE_BLOCK_SIZE = 1024
    resample_num_blocks = triton.cdiv(vocab_size, RESAMPLE_BLOCK_SIZE)
    padded_resample_num_blocks = triton.next_power_of_2(resample_num_blocks)
    resampled_local_argmax = target_logits.new_empty(
        num_reqs, resample_num_blocks, dtype=torch.int64
    )
    resampled_local_max = target_logits.new_empty(
        num_reqs,
        resample_num_blocks,
        dtype=torch.float64 if use_fp64 else torch.float32,
    )
    _resample_kernel[(num_reqs, resample_num_blocks)](
        resampled_local_argmax,
        resampled_local_argmax.stride(0),
        resampled_local_max,
        resampled_local_max.stride(0),
        target_logits,
        target_logits.stride(0),
        target_rejected_logsumexp,
        draft_logits,
        draft_logits_stride_0,
        draft_logits_stride_1,
        draft_logits_row_mapping,
        draft_rejected_logsumexp,
        num_sampled,
        cu_num_logits,
        expanded_idx_mapping,
        draft_sampled,
        temperature,
        seed,
        pos,
        cumulative_log_p,
        contexts,
        contexts_stride,
        watermarking_bytes,
        watermarking_skip_mask_bytes,
        watermark_key_0,
        watermark_key_1,
        vocab_size,
        BLOCK_SIZE=RESAMPLE_BLOCK_SIZE,
        HAS_DRAFT_LOGITS=has_draft_logits,
        USE_FP64=use_fp64,
        USE_BLOCK_VERIFICATION=use_block_verification,
        CONTEXT_WIDTH=context_width,
        WATERMARK=watermark,
        DEDUPLICATE_CONTEXTS=watermarking_skip_mask is not None,
        SKIP_MASKED_BLOCKS=skip_masked_vocab_blocks,
    )

    # Insert the resampled tokens into the output sampled.
    _insert_resampled_kernel[(num_reqs,)](
        sampled,
        sampled.stride(0),
        num_sampled,
        resampled_local_argmax,
        resampled_local_argmax.stride(0),
        resampled_local_max,
        resampled_local_max.stride(0),
        resample_num_blocks,
        cu_num_logits,
        expanded_idx_mapping,
        temperature,
        PADDED_RESAMPLE_NUM_BLOCKS=padded_resample_num_blocks,
        # The kernel reads and updates num_sampled in place. Multiple warps can
        # observe the increment before loading the original resampling index.
        num_warps=1,
    )
    return sampled, num_sampled
