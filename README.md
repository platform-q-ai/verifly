# VeriFly

**Blackwell `sm_120` PDL/MXFP8/NVFP4 kernels + Risk-Aware Dynamic `FLy` speculative decoding for Inkling 2 Mini on a single RTX 5090.**

VeriFly combines two complementary layers on top of vLLM:

1. **Verified Blackwell `sm_120` Kernel Stack (`KL = 0.00e+00`)** — Cross-kernel Programmatic Dependent Launch (PDL) scheduling, **Zero-VRAM (`0.40 MB`) Two-Tier Certified Exact `W4 → FP8` Target `lm_head`** (`CertW4FP8Head`), native `sm_120` `tl.dot_scaled("e4m3")` MXFP8 prefill, coalesced FP8 prefill + DFlash-2 GEMV tuning, wave-aligned relative attention, NVFP4 MoE projection/quantization tuning, greedy bonus-argmax fusion, and a 3-kernel fused Triton Pass-3 scorer (all cross-kernel PDL chains, speculative-verification invariants, and certified-head bounds machine-checked in Lean 4).
2. **Pass-3 Risk-Aware Dynamic `FLy`** — Pairs entropy-gated deferred speculative verification (`rejection_sample_method="fly"`) with a frozen 2.4 MB BF16 Pass-3 risk sidecar (`B3 + Final`, 3-kernel fused Triton at `6.97 µs` / `M=8` and `7.78 µs` / `M=32` with fused NaN-safe scatter) and a 1-cycle CUDA-graph-safe GPU strict window `[strict_start, strict_until)`. Generation sprints at **`~842–852 tok/s`** while clean, and when Pass-3 detects a semantic error spike at a paragraph/code-fence boundary, the controller silently rewinds to just before the spike (instant KV prefix-cache hit), switches FLy **OFF** for strict exact recovery, and automatically flips FLy **BACK ON** once clean generation resumes — mid-stream with zero restart.

---

## RTX 5090 Benchmarks (`32 GB`, `575 W`, 344k Context)

Measured against the stock `inkling-2-mini-5090:r2` container (`inkling2-mini-pass3-exp` flags preserved: `--max-model-len 344064 --kv-cache-dtype fp8 --gpu-memory-utilization 0.96 --language-model-only`):

| Workload | Stock Baseline | **VeriFly Exact** (`KL = 0.00`) | **VeriFly Dynamic FLy** (`W=1, t=0.30`) | Gain vs Stock |
|---|---:|---:|---:|---:|
| **16-Problem Python Exec Suite** *(median / mean)* | — | `16/16 (100%)` @ **`695.9` / `702.7 tok/s`** | **`842.7`** / **`851.7 tok/s`** | **`+21.2%`** over Exact |
| **Thinking-Mode Coding (`effort=0.99`, 1-stream)** | — | — | **`671.9 tok/s`** *(Rust `686.4`)* | — |
| **Mixed Novel Decode (1-stream, 768 tok)** | `466.2 tok/s` | `472.8 tok/s` | **`638.8 tok/s`** *(Py `651`, JSON `728`)* | **`+37.0%`** |
| **Sustained 2k From-Scratch Rust (1-stream)** | — | `422.9 tok/s` | **`533.0 tok/s`** *(peak `540.3`)* | **`+26.0%`** over Exact |
| **Code-Edit Refactor (1-stream)** | — | `582.4 tok/s` | **`672.5 tok/s`** | **`+15.5%`** over Exact |
| **4-Stream Decode (`agg` / `per-stream`)** | `875.9` (`233.2/s`) | `936.7–990.8` (`252–272/s`) | **`1,154–1,185 agg` (`332+/s`)** | **`+35.3%` agg / `+42.5%` /s** |
| **Uncached Prefill (1-stream / 4-stream ~18.7k)** | `13,897` / `14,086` | **`19,747` / `20,237 tok/s`** | **`19,747` / `20,237 tok/s`** | **`+42.1%` / `+43.7%`** |
| **Strict Decode & Teacher-Forced Parity (859 / 845 pos)** | Reference | **`5/5 exact, top-1 1.0000`, `KL = 0.00e+00`** | **`top-1 1.0000`, `KL = 0.00e+00`** | Bit-exact target logits |

---

## Repository Layout

```text
verifly/
├── kernels/
│   ├── inkling2/                  # Blackwell sm_120 Triton kernels (Apache-2.0)
│   │   ├── loop.py                # .atEntry PDL gain-forget controller
│   │   ├── moe.py                 # .afterWait route, BN=16 router tiles, & .atEntry combine triggers
│   │   ├── moe_sm120.py           # Hybrid native MXFP8 prefill + 4-stream down-proj tiling + Hazard 27-B1 fix
│   │   ├── activation.py          # Bit-exact NVFP4 num_warps=2 quantize for decode batches (<=512 rows)
│   │   ├── gemv.py                # Coalesced FP8 prefill GEMM + DFlash-2 & lm_head GEMV tile tuning
│   │   └── attention_sm90.py      # Wave-aligned prefill relative attention (BM=32, BN=64, w=4, s=3)
│   └── spec_decode/
│       └── rejection_sampler_utils.py  # Cache-line-isolated [strict_start, strict_until) FLy gate + greedy bonus-argmax fusion
├── sidecar/
│   ├── cert_lm_head.py            # Zero-VRAM (0.40 MB) Two-Tier Certified Exact W4->FP8 target lm_head
│   ├── pass3_fly_sidecar.py       # 3-kernel fused Triton Pass-3 scorer + NaN-safe scatter + :8101 HTTP control plane
│   └── sitecustomize.py           # Auto-installs Pass-3 sidecar & CertW4FP8Head hooks inside container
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
