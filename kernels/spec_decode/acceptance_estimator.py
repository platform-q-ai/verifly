# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

import torch

from vllm.triton_utils import tl, triton

# The feature is a log-odds, log(q / (1 - q)), which a row carrying all of its
# mass on one token sends to infinity. Clamp it symmetrically.
_MAX_LOG_ODDS = 40.0

# Cold-start coefficients: slightly optimistic intercept so all draft positions
# are observed immediately from step 1 rather than starved by early trimming,
# then calibrated per-mode (FLy vs Strict) within the first few warmup refits.
_INIT_SLOPE = 0.55
_INIT_BIAS = 0.25


@triton.jit(do_not_specialize=["num_reqs"])
def _accumulate_kernel(
    info_ptr,
    info_mode_stride,
    grad_ptr,
    grad_mode_stride,
    idx_mapping_ptr,
    num_sampled_ptr,
    num_rejected_ptr,
    features_ptr,
    features_stride,
    pred_ptr,
    pred_stride,
    counts_ptr,
    counts_mode_stride,
    req_pred_mode_ptr,
    fly_ctrl_ptr,
    tree_batch_active_ptr,
    num_reqs,
    ALWAYS_STRICT: tl.constexpr,
    HAS_TREE: tl.constexpr,
    MAX_POS: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    step = tl.program_id(0).to(tl.int64)
    if ALWAYS_STRICT:
        verif_mode = tl.full([], 1, tl.int32)
    else:
        s_start = tl.load(fly_ctrl_ptr + 0)
        s_until = tl.load(fly_ctrl_ptr + 1)
        verif_mode = tl.where((s_start == 0) & (s_until >= MAX_POS), 1, 0).to(tl.int32)
    verif_mode_i64 = verif_mode.to(tl.int64)

    req_block = tl.arange(0, BLOCK_R)
    req_mask = req_block < num_reqs
    req_state_block = tl.load(idx_mapping_ptr + req_block, mask=req_mask, other=0).to(
        tl.int64
    )

    num_sampled = tl.load(num_sampled_ptr + req_block, mask=req_mask, other=0).to(
        tl.int64
    )
    # Subtract bonus token.
    num_accepted = tl.maximum(num_sampled - 1, 0)
    num_rejected = tl.load(num_rejected_ptr + req_block, mask=req_mask, other=0).to(
        tl.int64
    )
    num_admitted = num_accepted + num_rejected

    feature = tl.load(
        features_ptr + req_state_block * features_stride + step,
        mask=req_mask,
        other=0.0,
    ).to(tl.float32)
    pred = tl.load(
        pred_ptr + req_state_block * pred_stride + step,
        mask=req_mask,
        other=0.0,
    ).to(tl.float32)
    pred_mode = tl.load(
        req_pred_mode_ptr + req_state_block, mask=req_mask, other=-1
    ).to(tl.int32)

    # The accepted tokens and the first rejected draft token (if one exists) are
    # "observed" and given labels. Only grade observations whose prediction mode
    # matches the verification mode, and skip tree-verified requests so branching
    # tree depths never corrupt linear-chain survival coefficients.
    observed = req_mask & (step <= num_accepted) & (step < num_admitted) & (pred_mode == verif_mode)
    if HAS_TREE:
        t_act = tl.load(tree_batch_active_ptr + req_block, mask=req_mask, other=0)
        observed = observed & (t_act == 0)

    # Normalize by active batch size so high-concurrency (e.g. 8-stream) rounds
    # do not overwhelm damping relative to single-stream calibration.
    req_w = 1.0 / tl.maximum(num_reqs, 1).to(tl.float32)
    label = tl.where(step < num_accepted, 1.0, 0.0)
    w = tl.where(observed, pred * (1.0 - pred) * req_w, 0.0)
    resid = tl.where(observed, (label - pred) * req_w, 0.0)

    # This block's contribution to the normal equations for design row
    # x = [feature, eₖ]: the XᵀWX entries aₖ, bₖ, cₖ and the Xᵀr entries g₀ₖ, g₁ₖ.
    # aₖ and g₀ₖ are partials of scalars shared by every position, which
    # _refit_kernel sums.
    a_k = tl.sum(w * feature * feature, axis=0)
    b_k = tl.sum(w * feature, axis=0)
    c_k = tl.sum(w, axis=0)
    g0_k = tl.sum(resid * feature, axis=0)
    g1_k = tl.sum(resid, axis=0)
    count = tl.sum(tl.where(observed, req_w, 0.0), axis=0)

    i_base = info_ptr + verif_mode_i64 * info_mode_stride + step * 3
    g_base = grad_ptr + verif_mode_i64 * grad_mode_stride + step * 2
    c_base = counts_ptr + verif_mode_i64 * counts_mode_stride + step
    tl.store(i_base + 0, tl.load(i_base + 0) + a_k)
    tl.store(i_base + 1, tl.load(i_base + 1) + b_k)
    tl.store(i_base + 2, tl.load(i_base + 2) + c_k)
    tl.store(g_base + 0, tl.load(g_base + 0) + g0_k)
    tl.store(g_base + 1, tl.load(g_base + 1) + g1_k)
    tl.store(c_base, tl.load(c_base) + count)


@triton.jit
def _refit_kernel(
    slope_ptr,
    intercepts_ptr,
    intercepts_mode_stride,
    info_ptr,
    info_mode_stride,
    info_row_stride,
    grad_ptr,
    grad_mode_stride,
    grad_row_stride,
    counts_ptr,
    counts_mode_stride,
    NUM_SPECULATIVE_STEPS: tl.constexpr,
    L2: tl.constexpr,
    DAMPING: tl.constexpr,
    INIT_BIAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    mode = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, BLOCK)
    mask = k < NUM_SPECULATIVE_STEPS

    c_ptr_m = counts_ptr + mode * counts_mode_stride
    n = tl.load(c_ptr_m + k, mask=mask, other=0.0)
    total_n = tl.sum(n, axis=0)
    if total_n <= 0.0:
        return

    i_ptr_m = info_ptr + mode * info_mode_stride
    g_ptr_m = grad_ptr + mode * grad_mode_stride

    # Load the stats accumulated over this round to solve (XᵀWX + λI) Δθ = Xᵀr.
    a_k = tl.load(i_ptr_m + k * info_row_stride + 0, mask=mask, other=0.0)
    b_k = tl.load(i_ptr_m + k * info_row_stride + 1, mask=mask, other=0.0)
    c_k = tl.load(i_ptr_m + k * info_row_stride + 2, mask=mask, other=0.0) + L2
    a = tl.sum(a_k, axis=0) + L2
    g0_k = tl.load(g_ptr_m + k * grad_row_stride + 0, mask=mask, other=0.0)
    g1_k = tl.load(g_ptr_m + k * grad_row_stride + 1, mask=mask, other=0.0)
    g0 = tl.sum(g0_k, axis=0)

    # Load the current mode-local slope and per-position intercepts.
    w = tl.load(slope_ptr + mode)
    b_ptr_m = intercepts_ptr + mode * intercepts_mode_stride
    bias = tl.load(b_ptr_m + k, mask=mask, other=0.0)

    # Solve for the shared slope delta, Δω, in the arrowhead system:
    shrink = b_k * b_k / c_k
    coupling = b_k * g1_k / c_k
    step_w = (g0 - tl.sum(coupling, axis=0)) / (a - tl.sum(shrink, axis=0))

    # The slope learns from every position, so it is damped by the round's
    # total sample count.
    step_w *= total_n / (total_n + DAMPING)
    step_w = tl.where(
        (tl.abs(step_w) < float("inf")) & (w + step_w >= 0.0), step_w, 0.0
    )
    new_w = w + step_w

    # Solve for the per-position intercept deltas, Δβₖ, in the same system.
    step_bias = (g1_k - b_k * step_w) / c_k
    step_bias *= n / (n + DAMPING)
    step_bias = tl.where(tl.abs(step_bias) < float("inf"), step_bias, 0.0)
    new_bias = bias + step_bias
    # Gently relax completely unobserved (starved) tail positions back toward
    # the prior so short-K batches cannot permanently lock out deep positions.
    new_bias = tl.where(n > 0.0, new_bias, 0.98 * bias + 0.02 * INIT_BIAS)

    tl.store(slope_ptr + mode, new_w)
    tl.store(b_ptr_m + k, new_bias, mask=mask)

    # Start the round clean by clearing this mode's per-round statistics.
    tl.store(i_ptr_m + k * info_row_stride + 0, 0.0, mask=mask)
    tl.store(i_ptr_m + k * info_row_stride + 1, 0.0, mask=mask)
    tl.store(i_ptr_m + k * info_row_stride + 2, 0.0, mask=mask)
    tl.store(g_ptr_m + k * grad_row_stride + 0, 0.0, mask=mask)
    tl.store(g_ptr_m + k * grad_row_stride + 1, 0.0, mask=mask)
    tl.store(c_ptr_m + k, 0.0, mask=mask)


@triton.jit
def _max_and_excl_sumexp(logits):
    """Block max, and its sumexp with one copy of that max left out.

    The excluding sum is what keeps the feature accurate. Forming the full sum
    and subtracting the max's own e^(m-m) = 1 term afterwards is catastrophic
    cancellation: the complement mass is the whole quantity of interest, and it
    is gone as soon as it falls below an fp32 ulp of 1.0 (~6e-8), which a
    confident drafter reaches routinely.
    """
    block_max = tl.max(logits, axis=0)
    # Excluding by value zeroes every entry tied for the max, so add back all
    # but one: the others are distinct tokens and belong to the complement.
    is_max = logits == block_max
    excl_sumexp = tl.sum(tl.where(is_max, 0.0, tl.exp(logits - block_max)), axis=0)
    excl_sumexp += tl.sum(is_max.to(tl.float32), axis=0) - 1.0
    # An all--inf block (vocab padding) ties with itself throughout, leaving a
    # spurious BLOCK_SIZE - 1 above; it holds no tokens, so it contributes none.
    return block_max, tl.where(block_max > float("-inf"), excl_sumexp, 0.0)


@triton.jit(do_not_specialize=["num_tokens"])
def _local_max_sumexp_kernel(
    local_max_ptr,
    local_max_stride,
    local_excl_sumexp_ptr,
    local_excl_sumexp_stride,
    logits_ptr,
    logits_stride,
    idx_mapping_ptr,
    idx_mapping_stride,
    temperature_ptr,
    num_tokens,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    if token_idx >= num_tokens:
        return

    block_idx = tl.program_id(1)
    req_state_idx = tl.load(idx_mapping_ptr + token_idx * idx_mapping_stride).to(
        tl.int64
    )
    if req_state_idx < 0:
        # Cudagraph-padded requests carry -1. Write an empty partial so the
        # buffer holds nothing uninitialized; _predict_kernel skips these rows.
        tl.store(
            local_max_ptr + token_idx * local_max_stride + block_idx, float("-inf")
        )
        tl.store(
            local_excl_sumexp_ptr + token_idx * local_excl_sumexp_stride + block_idx,
            0.0,
        )
        return

    # Draft logits are pre-temperature, and acceptance is decided on the scaled
    # distribution the drafter actually sampled from, so scale first. A request
    # with temp == 0 drafts greedily, so leave its logits alone rather than dividing
    # by zero, matching what the sampler does.
    temp = tl.load(temperature_ptr + req_state_idx).to(tl.float32)
    temp = tl.where(temp > 0.0, temp, 1.0)

    offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < vocab_size
    logits = (
        tl.load(
            logits_ptr + token_idx * logits_stride + offsets,
            mask=mask,
            other=float("-inf"),
        ).to(tl.float32)
        / temp
    )
    block_max, block_excl_sumexp = _max_and_excl_sumexp(logits)
    tl.store(local_max_ptr + token_idx * local_max_stride + block_idx, block_max)
    tl.store(
        local_excl_sumexp_ptr + token_idx * local_excl_sumexp_stride + block_idx,
        block_excl_sumexp,
    )


@triton.jit(do_not_specialize=["num_tokens"])
def _predict_small_vocab_kernel(
    features_ptr,
    features_stride,
    pred_ptr,
    pred_stride,
    conf_ptr,
    conf_stride,
    slope_ptr,
    intercepts_ptr,
    intercepts_mode_stride,
    req_pred_mode_ptr,
    fly_ctrl_ptr,
    logits_ptr,
    logits_stride,
    idx_mapping_ptr,
    idx_mapping_stride,
    temperature_ptr,
    step_ptr,
    num_tokens,
    vocab_size,
    per_token_step: tl.constexpr,
    NUM_SPECULATIVE_STEPS: tl.constexpr,
    MAX_LOG_ODDS: tl.constexpr,
    ALWAYS_STRICT: tl.constexpr,
    MAX_POS: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Single-kernel fast path for small-vocab candidate logits (e.g. DFlash-2 top_k=16)."""
    token_idx = tl.program_id(0).to(tl.int64)
    if token_idx >= num_tokens:
        return

    req_state_idx = tl.load(idx_mapping_ptr + token_idx * idx_mapping_stride).to(
        tl.int64
    )
    if req_state_idx < 0:
        return

    if per_token_step:
        step = tl.load(step_ptr + token_idx).to(tl.int64)
        batch_idx = token_idx // NUM_SPECULATIVE_STEPS
    else:
        step = tl.load(step_ptr).to(tl.int64)
        batch_idx = token_idx

    temp = tl.load(temperature_ptr + req_state_idx).to(tl.float32)
    temp = tl.where(temp > 0.0, temp, 1.0)

    offsets = tl.arange(0, BLOCK_V)
    mask = offsets < vocab_size
    logits = (
        tl.load(
            logits_ptr + token_idx * logits_stride + offsets,
            mask=mask,
            other=float("-inf"),
        ).to(tl.float32)
        / temp
    )
    _, excl_sumexp = _max_and_excl_sumexp(logits)
    feature = -tl.log(excl_sumexp)
    feature = tl.minimum(tl.maximum(feature, -MAX_LOG_ODDS), MAX_LOG_ODDS)
    tl.store(features_ptr + req_state_idx * features_stride + step, feature)

    if ALWAYS_STRICT:
        mode = tl.full([], 1, tl.int32)
    else:
        s_start = tl.load(fly_ctrl_ptr + 0)
        s_until = tl.load(fly_ctrl_ptr + 1)
        mode = tl.where((s_start == 0) & (s_until >= MAX_POS), 1, 0).to(tl.int32)
    mode_i64 = mode.to(tl.int64)

    weight = tl.load(slope_ptr + mode_i64)
    bias = tl.load(intercepts_ptr + mode_i64 * intercepts_mode_stride + step)
    prob = tl.sigmoid(weight * feature + bias)
    tl.store(pred_ptr + req_state_idx * pred_stride + step, prob)
    tl.store(conf_ptr + batch_idx * conf_stride + step, prob)
    if step == 0:
        tl.store(req_pred_mode_ptr + req_state_idx, mode.to(tl.int32))


@triton.jit(do_not_specialize=["num_tokens"])
def _predict_kernel(
    features_ptr,
    features_stride,
    pred_ptr,
    pred_stride,
    conf_ptr,
    conf_stride,
    slope_ptr,
    intercepts_ptr,
    intercepts_mode_stride,
    req_pred_mode_ptr,
    fly_ctrl_ptr,
    local_max_ptr,
    local_max_stride,
    local_excl_sumexp_ptr,
    local_excl_sumexp_stride,
    idx_mapping_ptr,
    idx_mapping_stride,
    step_ptr,
    num_tokens,
    vocab_num_blocks,
    per_token_step: tl.constexpr,
    NUM_SPECULATIVE_STEPS: tl.constexpr,
    MAX_LOG_ODDS: tl.constexpr,
    ALWAYS_STRICT: tl.constexpr,
    MAX_POS: tl.constexpr,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    if token_idx >= num_tokens:
        return

    req_state_idx = tl.load(idx_mapping_ptr + token_idx * idx_mapping_stride).to(
        tl.int64
    )
    if req_state_idx < 0:
        # Cudagraph-padded requests carry -1. Skip them so that they don't
        # scatter garbage over a live request's features.
        return

    if per_token_step:
        step = tl.load(step_ptr + token_idx).to(tl.int64)
        batch_idx = token_idx // NUM_SPECULATIVE_STEPS
    else:
        step = tl.load(step_ptr).to(tl.int64)
        batch_idx = token_idx

    blocks = tl.arange(0, PADDED_VOCAB_NUM_BLOCKS)
    blocks_mask = blocks < vocab_num_blocks
    maxes = tl.load(
        local_max_ptr + token_idx * local_max_stride + blocks,
        mask=blocks_mask,
        other=float("-inf"),
    )
    excl_sumexps = tl.load(
        local_excl_sumexp_ptr + token_idx * local_excl_sumexp_stride + blocks,
        mask=blocks_mask,
        other=0.0,
    )

    global_max, best_block = tl.max(maxes, axis=0, return_indices=True)
    scale = tl.where(blocks_mask, tl.exp(maxes - global_max), 0.0)
    complement_sumexp = tl.sum(
        excl_sumexps * scale + tl.where(blocks == best_block, 0.0, scale), axis=0
    )

    feature = -tl.log(complement_sumexp)
    feature = tl.minimum(tl.maximum(feature, -MAX_LOG_ODDS), MAX_LOG_ODDS)
    tl.store(features_ptr + req_state_idx * features_stride + step, feature)

    if ALWAYS_STRICT:
        mode = tl.full([], 1, tl.int32)
    else:
        s_start = tl.load(fly_ctrl_ptr + 0)
        s_until = tl.load(fly_ctrl_ptr + 1)
        mode = tl.where((s_start == 0) & (s_until >= MAX_POS), 1, 0).to(tl.int32)
    mode_i64 = mode.to(tl.int64)

    weight = tl.load(slope_ptr + mode_i64)
    bias = tl.load(intercepts_ptr + mode_i64 * intercepts_mode_stride + step)
    prob = tl.sigmoid(weight * feature + bias)
    tl.store(pred_ptr + req_state_idx * pred_stride + step, prob)
    tl.store(conf_ptr + batch_idx * conf_stride + step, prob)
    if step == 0:
        tl.store(req_pred_mode_ptr + req_state_idx, mode.to(tl.int32))


class OnlineAcceptanceEstimator:
    """Predicts per-position acceptance, and calibrates itself while serving.

    Maintains separate FLy (mode 0) and Strict (mode 1) logistic models selected
    on GPU via the fixed-address `_FLY_CTRL` tensor (100% CUDAGraph-safe), skips
    tree-verified requests so branching tree depths never corrupt linear-chain
    parameters, and normalizes observations by batch size to prevent high-batch
    rounds from overwhelming single-stream calibration.
    """

    # Refit every this many steps after initial per-mode warmup.
    REFIT_INTERVAL = 100
    WARMUP_REFIT_INTERVAL = 32
    WARMUP_REFITS = 4
    DAMPING_OBSERVATIONS = 50.0
    L2 = 1e-3

    def __init__(
        self,
        max_num_reqs: int,
        num_speculative_steps: int,
        device: torch.device,
        always_strict: bool = False,
    ):
        self.num_speculative_steps = num_speculative_steps
        self.device = device
        self.always_strict = bool(always_strict)
        self._tree_enabled = os.environ.get("E22_DFLASH_TREE", "0") == "1"
        self._max_pos = 344064
        try:
            import pass3_fly_sidecar  # type: ignore[import-not-found]

            self._max_pos = int(getattr(pass3_fly_sidecar, "_MAX_POS", 344064))
        except Exception:
            pass
        try:
            from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
                _get_fly_ctrl_tensor,
            )

            self._fly_ctrl = _get_fly_ctrl_tensor(device)
        except Exception:
            self._fly_ctrl = torch.zeros(32, dtype=torch.int64, device=device)

        self._steps_since_refit = [0, 0]
        self._refits = [0, 0]
        self._accumulate_block_r = max(256, triton.next_power_of_2(max_num_reqs))

        # Separate learned coefficients per mode: [0]=FLy, [1]=Strict.
        self.slope = torch.full((2,), _INIT_SLOPE, dtype=torch.float32, device=device)
        self.intercepts = torch.full(
            (2, num_speculative_steps), _INIT_BIAS, dtype=torch.float32, device=device
        )
        self.req_pred_mode = torch.full(
            (max_num_reqs,), -1, dtype=torch.int32, device=device
        )
        self.features = torch.zeros(
            max_num_reqs, num_speculative_steps, dtype=torch.float32, device=device
        )
        self.predictions = torch.zeros(
            max_num_reqs, num_speculative_steps, dtype=torch.float32, device=device
        )

        self.info = torch.zeros(
            2, num_speculative_steps, 3, dtype=torch.float32, device=device
        )
        self.grad = torch.zeros(
            2, num_speculative_steps, 2, dtype=torch.float32, device=device
        )
        self.counts = torch.zeros(
            2, num_speculative_steps, dtype=torch.float32, device=device
        )

    def step(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
    ) -> None:
        num_reqs = idx_mapping.shape[0]
        if self._tree_enabled:
            from vllm.v1.worker.gpu.spec_decode.dflash2.tree_state import get_tree_state

            tree_ba = get_tree_state(self.device).batch_active
        else:
            tree_ba = self.req_pred_mode  # unused placeholder when HAS_TREE=False

        _accumulate_kernel[(self.num_speculative_steps,)](
            self.info,
            self.info.stride(0),
            self.grad,
            self.grad.stride(0),
            idx_mapping,
            num_sampled,
            num_rejected,
            self.features,
            self.features.stride(0),
            self.predictions,
            self.predictions.stride(0),
            self.counts,
            self.counts.stride(0),
            self.req_pred_mode,
            self._fly_ctrl,
            tree_ba,
            num_reqs,
            ALWAYS_STRICT=self.always_strict,
            HAS_TREE=self._tree_enabled,
            MAX_POS=self._max_pos,
            BLOCK_R=self._accumulate_block_r,
            num_warps=1 if self._accumulate_block_r <= 256 else 4,
        )

        mode_idx = 1 if self.always_strict else 0
        if not self.always_strict:
            try:
                import pass3_fly_sidecar  # type: ignore[import-not-found]

                if pass3_fly_sidecar.is_all_strict():
                    mode_idx = 1
            except Exception:
                pass

        self._steps_since_refit[mode_idx] += 1
        interval = (
            self.WARMUP_REFIT_INTERVAL
            if self._refits[mode_idx] < self.WARMUP_REFITS
            else self.REFIT_INTERVAL
        )
        if self._steps_since_refit[mode_idx] < interval:
            return
        self._steps_since_refit[mode_idx] = 0

        self._refit()
        self._refits[mode_idx] += 1

    def warmup(self) -> None:
        """Drop warmup statistics and compile the refit kernel. A refit on
        zeroed statistics leaves the coefficients unchanged."""
        self.info.zero_()
        self.grad.zero_()
        self.counts.zero_()
        self._steps_since_refit = [0, 0]
        self._refit()

    def _refit(self) -> None:
        _refit_kernel[(2,)](
            self.slope,
            self.intercepts,
            self.intercepts.stride(0),
            self.info,
            self.info.stride(0),
            self.info.stride(1),
            self.grad,
            self.grad.stride(0),
            self.grad.stride(1),
            self.counts,
            self.counts.stride(0),
            NUM_SPECULATIVE_STEPS=self.num_speculative_steps,
            L2=self.L2,
            DAMPING=self.DAMPING_OBSERVATIONS,
            INIT_BIAS=_INIT_BIAS,
            BLOCK=triton.next_power_of_2(self.num_speculative_steps),
        )

    def predict(
        self,
        logits: torch.Tensor,
        idx_mapping: torch.Tensor,
        draft_step: torch.Tensor,
        confidence_probs: torch.Tensor,
        temperature: torch.Tensor,
        num_steps: int | None = None,
    ) -> None:
        num_tokens, vocab_size = logits.shape
        active_steps = (
            num_steps if num_steps is not None else self.num_speculative_steps
        )
        if vocab_size <= 128:
            _predict_small_vocab_kernel[(num_tokens,)](
                self.features,
                self.features.stride(0),
                self.predictions,
                self.predictions.stride(0),
                confidence_probs,
                confidence_probs.stride(0),
                self.slope,
                self.intercepts,
                self.intercepts.stride(0),
                self.req_pred_mode,
                self._fly_ctrl,
                logits,
                logits.stride(0),
                idx_mapping,
                idx_mapping.stride(0),
                temperature,
                draft_step,
                num_tokens,
                vocab_size,
                per_token_step=draft_step.dim() > 0,
                NUM_SPECULATIVE_STEPS=active_steps,
                MAX_LOG_ODDS=_MAX_LOG_ODDS,
                ALWAYS_STRICT=self.always_strict,
                MAX_POS=self._max_pos,
                BLOCK_V=max(16, triton.next_power_of_2(vocab_size)),
                num_warps=1,
            )
            return
        VOCAB_BLOCK_SIZE = 4096
        num_blocks = triton.cdiv(vocab_size, VOCAB_BLOCK_SIZE)
        local_max = torch.empty(
            num_tokens, num_blocks, dtype=torch.float32, device=self.device
        )
        local_excl_sumexp = torch.empty_like(local_max)
        _local_max_sumexp_kernel[(num_tokens, num_blocks)](
            local_max,
            local_max.stride(0),
            local_excl_sumexp,
            local_excl_sumexp.stride(0),
            logits,
            logits.stride(0),
            idx_mapping,
            idx_mapping.stride(0),
            temperature,
            num_tokens,
            vocab_size,
            BLOCK_SIZE=VOCAB_BLOCK_SIZE,
        )
        _predict_kernel[(num_tokens,)](
            self.features,
            self.features.stride(0),
            self.predictions,
            self.predictions.stride(0),
            confidence_probs,
            confidence_probs.stride(0),
            self.slope,
            self.intercepts,
            self.intercepts.stride(0),
            self.req_pred_mode,
            self._fly_ctrl,
            local_max,
            local_max.stride(0),
            local_excl_sumexp,
            local_excl_sumexp.stride(0),
            idx_mapping,
            idx_mapping.stride(0),
            draft_step,
            num_tokens,
            num_blocks,
            per_token_step=draft_step.dim() > 0,
            NUM_SPECULATIVE_STEPS=active_steps,
            MAX_LOG_ODDS=_MAX_LOG_ODDS,
            ALWAYS_STRICT=self.always_strict,
            MAX_POS=self._max_pos,
            PADDED_VOCAB_NUM_BLOCKS=triton.next_power_of_2(num_blocks),
        )
