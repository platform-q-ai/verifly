# VeriFly (V19)

**Blackwell `sm_120a` SASS-guided CUDA/Triton PDL + NVFP4/MXFP8 kernels, 0-ULP Leaf-Remapped Tree Attention, Zero-Sync GPU Fresh-AV, and Risk-Aware Dynamic `FLy` speculative decoding for Inkling 2 Mini on a single RTX 5090.**

VeriFly combines three tightly integrated layers on top of vLLM:

1. **SM120 SASS-Guided Blackwell Kernel Stack (`KL = 0.00e+00`)** — Custom zero-SMEM, zero-`__syncthreads()` `sm_120a` CUDA C++ NVFP4 expert GEMM (`moe_sm120_cuda.py` v4: `N_ATOMS=1, WPC=8`, 80 regs/thread, 0 spills, `2×` ping-pong `K256` buffering, hoisted `need_hi` branch, swapped `(N_CTAS, max_ctas)` grid, hardware PDL, and Blackwell 256-bit `ld.global.L1::evict_first.L2::evict_first.v8.b32` + `L1::evict_last.L2::evict_last.v8.b32` loads), sustaining **`1,700–1,757 GB/s`** cold-L2 (**95–98% of RTX 5090's 1,792 GB/s theoretical GDDR7 peak**) across both `TILE=8` (`1s`) and `TILE=16` (`4s/8s`) with **`0 / 2.72M` ULP diffs** vs Triton `_expert_gemm`. Paired with bit-exact `E22_MXFP8_EXACT_TILES=1` MXFP8 decode tiles (`1,451–1,513 GB/s`), **Zero-VRAM (`0.40 MB`) Two-Tier Certified Exact `W4 → FP8` Target `lm_head`** (`CertW4FP8Head`, 256-entry LRU, zero-sync `all_strict` `M ≤ 32` fast path), FP8 dense GEMV (`1,434–1,519 GB/s` on `qkvr`/`df_gu`), and wave-aligned relative attention.
2. **Mode-Aware 8-Stream Speculation, 0-ULP Strict Tree & Zero-Sync GPU Fresh-AV** — Dynamically switches draft length across `1..8` concurrent streams (`K = 9,9,7,7,5,5,5,5` with global `M ≤ 32` target water-filling and `M ≤ 64` DFlash-2 draft fast paths) with isolated FLy vs Strict acceptance estimators. In **Strict mode**, automatically enables **0-ULP Leaf-Remapped Last-Block Tree Attention** (`attention_sm90.py` + `sconv.py` + `tree_state.py`, `bs ≤ 2`, compile-time `USE_TREE=False` zero overhead on `4s/8s`) and **Zero-Sync GPU Fresh-AV** (`E22_AV_GPU_FRESH=1`), pruning dead MoE tiles dynamically on GPU with zero host sync.
3. **Two-Layer Pass-3 Risk-Aware Dynamic `FLy` Safety** — Pairs entropy-gated deferred speculative verification (`rejection_sample_method="fly"`, `W=1`, `H_3 >= 0.30`) with (a) a **fused zero-launch in-graph Pass-3 GPU auto-brake** (`pass3_fly_sidecar.py`, `auto_brake_in_graph: true`) and (b) a **client-side silent `-3` paragraph rewind → Strict recovery → FLy resume** controller (`fly_rewind_client.py`) using instant KV prefix-cache hits and mid-stream zero-restart GPU strict windows `[strict_start, strict_until)`.

---

## RTX 5090 Benchmarks (`32 GB`, `575 W`, 344k Context, `MAX_NUM_SEQS=8`)

All Strict runs verified **0-ULP bit-exact (`KL = 0.00e+00`, `5/5` prompts / `859/859` tokens exact; `0 / 2.72M` ULP diffs vs Triton; bit-identical 1,024-token thinking trace SHA-256)** on a single RTX 5090 (`--max-model-len 344064 --max-num-seqs 8 --kv-cache-dtype fp8 --gpu-memory-utilization 0.96 --language-model-only`):

| Workload | V12 Baseline (`bfbf013`) | **V19 Exact (`KL = 0.00`)** | **V19 Dynamic FLy (Default)** | Notes |
|---|---:|---:|---:|---|
| **16-Problem Python Exec (`1s`, `eval_coding_16`)** | `705.9` / `844.7` med | **`16/16 (100%)` @ `758.9 med / 739.2 mean`** | **`15/16` @ `884.2 med / 904.8 mean`** *(up to `901.7 med`)* | **`+53.0` Strict med / `+58.7` FLy mean vs V12** |
| **Coding `1s` (`512 tok`, `ignore_eos=True`)** | — | **`447.8 tok/s`** (`8.00 ms/st`) | **`602.3 tok/s`** (`8.10 ms/st`) | `-160 µs/st` Strict vs V18 |
| **Prose `1s` (`512 tok`, `ignore_eos=True`)** | — | **`364.3 tok/s`** (`7.81 ms/st`) | **`407.9–452.0 tok/s`** (`7.71–7.85 ms/st`) | 0-ULP Strict Tree + Fresh-AV |
| **Coding `4s` (`4 × 512 tok`, `ignore_eos=True`)** | `949.3` / `1,155–1,208` | **`903.2 agg`** (`10.99 ms/st`) | **`1,125–1,160 agg`** (`12.23–12.31 ms/st`) | `-350 to -430 µs/st` vs V18 |
| **Coding `8s` (`8 × 512 tok`, `ignore_eos=True`)** | — | **`1,264–1,368 agg`** (`15.19 ms/st`) | **`1,500–1,580+ agg`** (`15.15 ms/st`) | `-680 µs/st` (`-4.3%`) FLy vs V18 |
| **Prose `8s` (`8 × 512 tok`, `prose_eval`)** | — | — | **`1,463+ agg`** (`14.48 ms/st`) | `M ≤ 32` water-filling |
| **Uncached Prefill (`1s` / `4s` ~18.7k)** | `19,747` / `20,237` | **`19,747` / `20,237 tok/s`** | **`19,747` / `20,237 tok/s`** | `+42–44%` vs Stock |
| **NVFP4 MoE Cold-L2 Bandwidth (RTX 5090)** | `1,406–1,472 GB/s` | **`1,700–1,757 GB/s`** | **`1,700–1,757 GB/s`** | **95–98% of 1,792 GB/s GDDR7 peak** |
| **Strict Decode Parity (`ref_v4_1.json`)** | `5/5, 859/859` | **`5/5 exact, 859/859, KL = 0.00e+00`** | **`ALL VERIFLY CHECKS PASSED!`** | Zero false rewinds (`max_risk=0.00915`) |

---

## Repository Layout

```text
verifly/
├── kernels/
│   ├── inkling2/                       # Blackwell sm_120a CUDA + Triton kernels (Apache-2.0)
│   │   ├── loop.py                     # .atEntry PDL gain-forget controller
│   │   ├── moe.py                      # .afterWait route, ActiveTokens GPU dead-token masking, & .atEntry combine triggers
│   │   ├── moe_sm120.py                # Bit-exact MXFP8 decode tiles + CUDA/Triton NVFP4 dispatch (scope=all default)
│   │   ├── moe_sm120_cuda.py           # V19 zero-SMEM sm_120a CUDA NVFP4 GEMM v4 (2x ping-pong, 80 regs, LDG.256 L2::evict_first)
│   │   ├── activation.py               # Bit-exact NVFP4 num_warps=2 Four-over-Six quantize
│   │   ├── gemv.py                     # Target M<=32 / Draft M<=64 FP8 dense GEMV + qkvr BK=128 + split-K
│   │   ├── sconv.py                    # Causal & 0-ULP tree parent-chain short convolution
│   │   └── attention_sm90.py           # Wave-aligned prefill + 0-ULP leaf-remapped last-block tree decode attention
│   └── spec_decode/
│       ├── acceptance_estimator.py     # Mode-isolated FLy vs Strict acceptance-rate estimators
│       ├── adaptive_verification.py    # Zero-Sync GPU Fresh-AV (E22_AV_GPU_FRESH=1) + M<=32 water-filling
│       ├── rejection_sampler_utils.py  # Cache-line-isolated [strict_start, strict_until) FLy gate + bonus-argmax fusion
│       ├── speculator.py               # Mode-aware Auto-K (1..8s) & Strict-only Auto-Tree dispatch
│       ├── dflash/speculator.py        # PAD_SLOT_ID in-kernel draft context padding for replayed Fresh-AV graphs
│       └── dflash2/
│           ├── speculator.py           # DFlash-2 auto-K, tree drafting, & M<=64 fast path
│           ├── tree_state.py           # Best-first Q<=10 Strict tree state & parent masks
│           └── ctx_graft.py            # Opt-in fused Triton ContextTrajectoryGraft (8.2us CG)
├── sidecar/
│   ├── cert_lm_head.py                 # Zero-VRAM (0.40 MB) Certified Exact W4->FP8 lm_head + opt-in draft-gap gate
│   ├── pass3_fly_sidecar.py            # Fused Triton Pass-3 scorer + in-graph GPU auto-brake + :8101 HTTP control plane
│   └── sitecustomize.py                # Auto-installs Pass-3 sidecar, Fresh-AV tail masking & CertW4FP8Head hooks
├── client/
│   └── fly_rewind_client.py            # Streaming spike -> silent -3 paragraph rewind -> strict recovery -> FLy resume
├── scripts/
│   ├── serve_verifly.sh                # Launch VeriFly V19 live (Dynamic FLy + Pass-3 auto-brake + Strict Tree + LDG.256)
│   └── serve_verifly_exact.sh          # Launch VeriFly V19 Exact (strictly lossless KL=0.00 standard mode)
└── benchmarks/
    ├── eval_coding_16.py               # 16-problem executable Python unit-test & TPS benchmark
    └── verify_dynamic_fly.py           # Live zero-restart strict<->FLy toggle + auto-brake + rewind verification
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
- `GET  /fly_status` — returns `strict_start_pos`, `strict_until_pos`, `strict_suppressed_steps`, `fly_deferred_steps`, `auto_brake_events`, `auto_brake_in_graph`
- `POST /fly_strict {"start_pos": 1200, "until_pos": 1360}` — forces strict exact verification for `pos ∈ [1200, 1360)`, then **automatically resumes FLy** at `pos >= 1360`
- `POST /fly_strict {"strict": true | false}` — flips strict mode globally on/off immediately (atomically switching Auto-K and Strict Auto-Tree)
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
