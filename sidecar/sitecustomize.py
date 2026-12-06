# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Platform Q.ai
"""Auto-install Risk-Aware Pass-3 + Dynamic FLy sidecar & CertW4FP8Head inside vLLM."""
try:
    import os as _e22_sc_os

    if _e22_sc_os.environ.get("E22_AV_GPU_FRESH", "0") == "1":
        import torch as _e22_sc_torch
        from vllm.v1.worker.gpu import input_batch as _e22_ib

        if not getattr(_e22_ib.combine_sampled_and_draft_tokens, "_e22_zero_init", False):
            _orig_combine = _e22_ib.combine_sampled_and_draft_tokens
            _orig_expand = _e22_ib.expand_idx_mapping
            _arange_cache: dict[int, _e22_sc_torch.Tensor] = {}

            def _get_ar16(device):
                dev_i = device.index if device.index is not None else 0
                ar = _arange_cache.get(dev_i)
                if ar is None:
                    ar = _e22_sc_torch.arange(16, device=device, dtype=_e22_sc_torch.int32)
                    _arange_cache[dev_i] = ar
                return ar

            def _e22_combine_sampled_and_draft_tokens(*args, **kwargs):
                # Under Zero-Sync GPU Fresh-AV (bs=1, <= 16 logits), cu_num_logits[-1] may be
                # smaller than total_num_logits; zero-fill tail indices so hidden_states[logits_indices]
                # never reads uninitialized int64 memory.
                res = _orig_combine(*args, **kwargs)
                n = res.numel()
                if 0 < n <= 16:
                    cu_num_logits = args[7] if len(args) > 7 else kwargs["cu_num_logits"]
                    res.masked_fill_(_get_ar16(res.device)[:n] >= cu_num_logits[-1], 0)
                return res

            def _e22_expand_idx_mapping(*args, **kwargs):
                e_idx, e_pos = _orig_expand(*args, **kwargs)
                n = e_idx.numel()
                if 0 < n <= 16:
                    cu_num_logits = args[2] if len(args) > 2 else kwargs["cu_num_logits"]
                    tail = _get_ar16(e_idx.device)[:n] >= cu_num_logits[-1]
                    e_idx.masked_fill_(tail, 0)
                    e_pos.masked_fill_(tail, 0)
                return e_idx, e_pos

            _e22_combine_sampled_and_draft_tokens._e22_zero_init = True
            _e22_ib.combine_sampled_and_draft_tokens = _e22_combine_sampled_and_draft_tokens
            _e22_ib.expand_idx_mapping = _e22_expand_idx_mapping
except Exception as exc:
    print(f"[verifly-fresh-av] sitecustomize skipped: {exc}", flush=True)

try:
    import pass3_fly_sidecar

    pass3_fly_sidecar.install_pass3_hook()
except Exception as exc:
    print(f"[pass3-fly-sidecar] sitecustomize skipped: {exc}", flush=True)

try:
    import cert_lm_head

    cert_lm_head.install_cert_head_hooks()
except Exception as exc:
    print(f"[cert-w4-head] sitecustomize skipped: {exc}", flush=True)
