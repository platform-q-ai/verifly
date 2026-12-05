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
            from vllm.model_executor.models.qwen3_dflash2 import e22_dflash_head4
            from vllm.logger import init_logger
            init_logger(__name__).warning("E22_DFLASH_HEAD4: 4-bit candidate head, %.3f GB", e22_dflash_head4(
                model, int(_e22_os.environ.get("E22_DFLASH_HEAD4_G", "128"))))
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
        if k_active != self.num_speculative_steps or self._dflash_convs is not None:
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
