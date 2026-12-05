# VeriFly

**Blackwell `sm_120` PDL/MXFP8/NVFP4 kernels + Risk-Aware Dynamic `FLy` speculative decoding for Inkling 2 Mini on a single RTX 5090.**

VeriFly combines two complementary layers on top of vLLM:

1. **Verified Blackwell `sm_120` Kernel Stack (`KL = 0.00e+00`)** — Cross-kernel Programmatic Dependent Launch (PDL) scheduling, native `sm_120` `tl.dot_scaled("e4m3")` MXFP8 prefill, coalesced FP8 prefill GEMMs, wave-aligned relative attention, and NVFP4 MoE tile tuning (all cross-kernel PDL chains & speculative-verification invariants machine-checked with Platform Q.ai's formal Lean 4 verifier).
2. **Pass-3 Risk-Aware Dynamic `FLy`** — Pairs entropy-gated deferred speculative verification (`rejection_sample_method="fly"`) with a frozen 2.4 MB BF16 Pass-3 risk sidecar (`B3 + Final`) and a 1-cycle CUDA-graph-safe GPU strict window `[strict_start, strict_until)`. Generation sprints at **`~833–845 tok/s`** while clean, and when Pass-3 detects a semantic error spike at a paragraph/code-fence boundary, the controller silently rewinds to just before the spike (instant KV prefix-cache hit), switches FLy **OFF** for strict exact recovery, and automatically flips FLy **BACK ON** once clean generation resumes — mid-stream with zero restart.

---

## RTX 5090 Benchmarks (`32 GB`, `575 W`, 344k Context)

Measured against the stock `inkling-2-mini-5090:r2` container (`inkling2-mini-pass3-exp` flags preserved: `--max-model-len 344064 --kv-cache-dtype fp8 --gpu-memory-utilization 0.96 --language-model-only`):

| Workload | Stock Baseline | **VeriFly Exact** (`KL = 0.00`) | **VeriFly Dynamic FLy** (`W=1, t=0.30`) | Gain vs Stock |
|---|---:|---:|---:|---:|
| **16-Problem Python Exec Suite** *(median / mean)* | — | `16/16 (100%)` @ `692.6` / `690.5 tok/s` | **`833.5–845.2`** / **`816.7–829.2 tok/s`** | **`+22.0%`** over Exact |
| **Thinking-Mode Coding (`effort=0.99`, 1-stream)** | — | — | **`671.9 tok/s`** *(Rust `686.4`)* | — |
| **Mixed Novel Decode (1-stream, 768 tok)** | `466.2 tok/s` | `472.8 tok/s` | **`638.8 tok/s`** *(Py `651`, JSON `728`)* | **`+37.0%`** |
| **Sustained 2k From-Scratch Rust (1-stream)** | — | `422.9 tok/s` | **`533.0 tok/s`** *(peak `540.3`)* | **`+26.0%`** over Exact |
| **Code-Edit Refactor (1-stream)** | — | `582.4 tok/s` | **`672.5 tok/s`** | **`+15.5%`** over Exact |
| **4-Stream Decode (`agg` / `per-stream`)** | `875.9` (`233.2/s`) | `936.7–990.8` (`252–272/s`) | **`1,152.7 agg` (`332.3/s`)** | **`+31.6%` agg / `+42.5%` /s** |
| **Uncached Prefill (1-stream / 4-stream ~18.7k)** | `13,897` / `14,086` | **`19,747` / `20,237 tok/s`** | **`19,747` / `20,237 tok/s`** | **`+42.1%` / `+43.7%`** |
| **Teacher-Forced Target Parity (845 pos)** | Reference | **`top-1 1.0000`, `KL = 0.00e+00`** | **`top-1 1.0000`, `KL = 0.00e+00`** | Exact target logits |

---

## Repository Layout

```text
verifly/
├── kernels/
│   ├── inkling2/                  # Blackwell sm_120 Triton kernels (Apache-2.0)
│   │   ├── loop.py                # .atEntry PDL gain-forget controller
│   │   ├── moe.py                 # .afterWait route & .atEntry combine triggers
│   │   ├── moe_sm120.py           # Hybrid native MXFP8 prefill + decode-gated PDL + Hazard 27-B1 fix
│   │   ├── gemv.py                # Bit-exact coalesced FP8 prefill GEMM
│   │   └── attention_sm90.py      # Wave-aligned prefill relative attention (BM=32, BN=64, w=4, s=3)
│   └── spec_decode/
│       └── rejection_sampler_utils.py  # 1-cycle CUDA-graph-safe [strict_start, strict_until) FLy gate
├── sidecar/
│   ├── pass3_fly_sidecar.py       # BF16 Pass-3 risk scorer + :8101 HTTP FLy control plane
│   └── sitecustomize.py           # Auto-installs Pass-3 sidecar inside container
├── client/
│   └── fly_rewind_client.py       # Streaming spike -> silent rewind -> strict recovery -> FLy resume
├── scripts/
│   ├── serve_verifly.sh           # Launch VeriFly live (Dynamic FLy + Pass-3 sidecar)
│   └── serve_verifly_exact.sh     # Launch VeriFly Exact (strictly lossless KL=0.00 standard mode)
└── benchmarks/
    ├── eval_coding_16.py          # 16-problem executable Python unit-test & TPS benchmark
    └── verify_dynamic_fly.py      # Live zero-restart strict<->FLy toggle + rewind verification
```

---

## Quickstart

### 1. Start VeriFly
```bash
export MODEL_DIR="$HOME/models/Inkling-2-Mini"
export DRAFT_DIR="$HOME/models/Inkling-2-Mini-DFlash2"
# Optional: Pass-3 universal risk head checkpoint (omit to run FLy without sidecar)
export SIDECAR_CKPT="/tmp/pass3_sidecar/pass3_universal_v2.pt"

./scripts/serve_verifly.sh
```

For strictly bit-exact `KL = 0.00` verification without FLy:
```bash
./scripts/serve_verifly_exact.sh
```

### 2. Dynamic Mid-Stream FLy Control API (`:8101`)
All endpoints update fixed-address GPU control tensors directly inside active CUDA graphs (zero restart, zero recapture):

- `GET  /health` — sidecar and GPU control tensor status
- `GET  /fly_status` — returns `strict_start_pos`, `strict_until_pos`, `strict_suppressed_steps`, `fly_deferred_steps`, `auto_brake_events`
- `POST /fly_strict {"start_pos": 1200, "until_pos": 1360}` — forces strict exact verification for `pos ∈ [1200, 1360)`, then **automatically resumes FLy** at `pos >= 1360`
- `POST /fly_strict {"strict": true | false}` — flips strict mode globally on/off immediately
- `POST /risks {"positions": [int, ...]}` — queries Pass-3 risk scores at specific token positions
- `POST /reset {"reset_fly": true}` — clears risk buffer and FLy control state

### 3. Run Verification & Coding Benchmark
```bash
python3 benchmarks/verify_dynamic_fly.py
python3 benchmarks/eval_coding_16.py http://127.0.0.1:8100 "VeriFly"
```

---

## License

Licensed under the [Apache License 2.0](LICENSE). Kernel modifications under `kernels/` derive from vLLM's Apache-2.0 Inkling 2 and speculative decoding modules and retain all upstream copyright and SPDX notices.
