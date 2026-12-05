# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Platform Q.ai
"""Auto-install Risk-Aware Pass-3 + Dynamic FLy sidecar & CertW4FP8Head inside vLLM."""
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
