# VeriFly (V12)

**Blackwell `sm_120a` CUDA/Triton PDL + MXFP8/NVFP4 kernels and Risk-Aware Dynamic `FLy` speculative decoding for Inkling 2 Mini on a single RTX 5090.**

VeriFly combines two complementary layers on top of vLLM:

1. **Verified Blackwell `sm_120a` Kernel Stack (`KL = 0.00e+00`)** — Custom zero-SMEM, zero-`__syncthreads()` `sm_120a` CUDA C++ NVFP4 expert GEMM (`moe_sm120_cuda.py`, `1,406–1,472 GB/s` cold L2 with `cudaLaunchKernelEx` hardware PDL), bit-exact `E22_MXFP8_EXACT_TILES=1` MXFP8 decode tiles (`1,451–1,513 GB/s`), **Zero-VRAM (`0.40 MB`) Two-Tier Certified Exact `W4 → FP8` Target `lm_head`** (`CertW4FP8Head`, with zero-sync `all_strict` `M ≤ 32` single-graph fast path and 64-entry graph cache), bit-exact FP8 dense GEMV & `qkvr` `BK=128` tuning, wave-aligned relative attention, greedy bonus-argmax fusion, and a 3-kernel fused Triton Pass-3 scorer. All cross-kernel PDL chains, scale-tile bijections, circular `mbarrier` pipelines, speculative-verification invariants, and certified-head bounds are machine-checked in Lean 4 (`[propext, Quot.sound]`). End-to-end live profiling confirms **`99.1–99.4%` GPU busy** and only **`30–31 µs/step` eager overhead** across 1-stream and 4-stream decode.
2. **Pass-3 Risk-Aware Dynamic `FLy`** — Pairs entropy-gated deferred speculative verification (`rejection_sample_method="fly"`) with a frozen 2.4 MB BF16 Pass-3 risk sidecar (`B3 + Final`, 3-kernel fused Triton at `6.97 µs` / `M=8` and `7.78 µs` / `M=32` with fused NaN-safe scatter) and a 1-cycle CUDA-graph-safe GPU strict window `[strict_start, strict_until)`. Generation sprints at **`~845–852 tok/s`** (1-stream) and **`up to 1,208.8 agg tok/s`** (4-stream) while clean; when Pass-3 detects a semantic error spike at a paragraph/code-fence boundary, the controller silently rewinds to just before the spike (instant KV prefix-cache hit), switches FLy **OFF** for strict exact recovery, and automatically flips FLy **BACK ON** once clean generation resumes — mid-stream with zero restart.

---

## RTX 5090 Benchmarks (`32 GB`, `575 W`, 344k Context)

Measured against the stock `inkling-2-mini-5090:r2` container (`--max-model-len 344064 --kv-cache-dtype fp8 --gpu-memory-utilization 0.96 --language-model-only`):

| Workload | Stock Baseline | **VeriFly V12 Exact** (`KL = 0.00`) | **VeriFly V12 Dynamic FLy** (`W=1, t=0.30`) | Notes |
|---|---:|---:|---:|---|
| **16-Problem Python Exec Suite** *(median / mean)* | — | `16/16 (100%)` @ **`705.9` / `704.7 tok/s`** | **`844.7`** / **`846.1 tok/s`** | Strict >700 tok/s (`+20%` with FLy) |
| **Long 2k-tok Coding (`1-stream`, `v9_step_bench`)** | — | **`510.0–512.3 tok/s`** (`6.77–6.90 ms/st`) | **`543.9–600.1 tok/s`** (`7.01–7.42 ms/st`) | First 600 tok/s 2k coding peak |
| **Long Context (`44.5k` ctx, 1-stream)** | — | **`7.51 ms/st`** (`-300 µs/st` vs V11) | **`8.47–8.74 ms/st`** (`-250 µs/st` vs V11) | `~17,050–17,100 tok/s` prefill |
| **4-Stream Lockstep Coding (Rust/Py/TS/Go)** | `875.9 agg` | **`949.3 agg`** (`10.52 ms/st`, `-270 to -720 µs`) | **`1,155–1,208.8 agg`** (`11.99–12.62 ms/st`) | **`+38.0%`** agg peak vs Stock |
| **Thinking-Mode Coding (`effort=0.99`, 1-stream)** | — | — | **`671.9 tok/s`** *(Rust `686.4`)* | Zero false alarms on healthy traces |
| **Uncached Prefill (1-stream / 4-stream ~18.7k)** | `13,897` / `14,086` | **`19,747` / `20,237 tok/s`** | **`19,747` / `20,237 tok/s`** | **`+42.1%` / `+43.7%`** |
| **Strict Decode & Teacher-Forced Parity (859 / 845 pos)** | Reference | **`5/5 exact, top-1 1.0000`, `KL = 0.00e+00`** | **`top-1 1.0000`, `KL = 0.00e+00`** | Bit-exact target logits |

### Live Profiler Utilization (V12, RTX 5090 575 W)

| Regime | Wall / Step | GPU Busy | Idle Bubbles | Eager GPU (outside `CUDAGraph`) |
|---|---:|---:|---:|---:|
| **1-Stream Strict** | `6.92 ms` | **`99.1%`** | `59.2 µs` | **`30.8 µs`** |
| **1-Stream FLy (`W=1`)** | `6.72 ms` | **`99.2%`** | `54.0 µs` | **`30.8 µs`** |
| **4-Stream Strict** | `9.60 ms` | **`99.4%`** | `56.4 µs` | **`31.0 µs`** |
| **4-Stream FLy (`W=1`)** | `9.72 ms` | **`99.4%`** | `56.4 µs` | **`30.4 µs`** |

---

## Repository Layout

```text
verifly/
├── kernels/
│   ├── inkling2/                  # Blackwell sm_120a CUDA + Triton kernels (Apache-2.0)
│   │   ├── loop.py                # .atEntry PDL gain-forget controller
│   │   ├── moe.py                 # .afterWait route, BN=16 router tiles, & .atEntry combine triggers
│   │   ├── moe_sm120.py           # Bit-exact MXFP8 decode tiles (E22_MXFP8_EXACT_TILES) + CUDA/Triton NVFP4 dispatch
│   │   ├── moe_sm120_cuda.py      # Zero-SMEM sm_120a CUDA C++ NVFP4 expert GEMM with cudaLaunchKernelEx PDL
│   │   ├── activation.py          # Bit-exact NVFP4 num_warps=2 quantize for decode batches (<=512 rows)
│   │   ├── gemv.py                # Coalesced FP8 prefill GEMM + bit-exact qkvr BK=128 & DFlash-2 GEMV tuning
│   │   └── attention_sm90.py      # Wave-aligned prefill relative attention (BM=32, BN=64, w=4, s=3)
│   └── spec_decode/
│       └── rejection_sampler_utils.py  # Cache-line-isolated [strict_start, strict_until) FLy gate + greedy bonus-argmax fusion
├── sidecar/
│   ├── cert_lm_head.py            # Zero-VRAM (0.40 MB) Certified Exact W4->FP8 lm_head + all_strict M<=32 fast path
│   ├── pass3_fly_sidecar.py       # 3-kernel fused Triton Pass-3 scorer + is_all_strict() + :8101 HTTP control plane
│   └── sitecustomize.py           # Auto-installs Pass-3 sidecar & CertW4FP8Head hooks inside container
├── client/
│   └── fly_rewind_client.py       # Streaming spike -> silent rewind -> strict recovery -> FLy resume
├── scripts/
│   ├── serve_verifly.sh           # Launch VeriFly V12 live (Dynamic FLy + Pass-3 sidecar)
│   └── serve_verifly_exact.sh     # Launch VeriFly V12 Exact (strictly lossless KL=0.00 standard mode)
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
