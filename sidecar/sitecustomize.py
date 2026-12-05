# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Platform Q.ai
"""Auto-install Risk-Aware Pass-3 + Dynamic FLy sidecar inside vLLM."""
try:
    import pass3_fly_sidecar

    pass3_fly_sidecar.install_pass3_hook()
except Exception as exc:
    print(f"[pass3-fly-sidecar] sitecustomize skipped: {exc}", flush=True)
