#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# VeriFly live server: Blackwell sm_120 PDL/MXFP8/NVFP4 kernels + Risk-Aware Dynamic FLy.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONTAINER_NAME="${CONTAINER_NAME:-verifly}"
IMAGE="${IMAGE:-inkling-2-mini-5090:r2}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/Inkling-2-Mini}"
DRAFT_DIR="${DRAFT_DIR:-$HOME/models/Inkling-2-Mini-DFlash2}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-inkling-2-mini}"
PORT="${PORT:-8100}"
SIDECAR_PORT="${SIDECAR_PORT:-8101}"
SIDECAR_CKPT="${SIDECAR_CKPT:-/tmp/pass3_sidecar/pass3_universal_v2.pt}"
CACHE_VOLUME="${CACHE_VOLUME:-inkling2-mini-cache}"

VLLM_PKG="${VLLM_PKG:-/usr/local/lib/python3.14/dist-packages/vllm}"
OPS_DIR="$VLLM_PKG/models/inkling2/nvidia/ops"
SPEC_DIR="$VLLM_PKG/v1/worker/gpu/spec_decode"

FLY_WINDOW_SIZE="${FLY_WINDOW_SIZE:-1}"
FLY_ENTROPY_THRESHOLD="${FLY_ENTROPY_THRESHOLD:-0.30}"
FLY_ENTROPY_TOP_K="${FLY_ENTROPY_TOP_K:-3}"
FLY_DRAFT_GAP="${FLY_DRAFT_GAP:-0.0}"
FLY_DRAFT_GAP_TAIL="${FLY_DRAFT_GAP_TAIL:-0.0}"
FLY_DRAFT_GAP_TAIL_START="${FLY_DRAFT_GAP_TAIL_START:-5}"
FLY_STRICT_TOKEN_MASK="${FLY_STRICT_TOKEN_MASK:-1}"
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-9}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-344064}"
AV_THRESHOLDS="${AV_THRESHOLDS:-0.08,0.12,0.18,0.22,0.20,0.20,0.08,0.08}"
AV_THRESHOLDS_STRICT="${AV_THRESHOLDS_STRICT:-0.06,0.12,0.22,0.28,0.28,0.28,0.08,0.08}"
DFLASH_AUTO_K="${DFLASH_AUTO_K:-9,9,7,7,5,5,5,5}"
AV_MAX_CAPS="${AV_MAX_CAPS:-$DFLASH_AUTO_K}"
DFLASH_AUTO_K_STRICT="${DFLASH_AUTO_K_STRICT:-9,9,7,7,5,5,5,5}"
AV_MAX_CAPS_STRICT="${AV_MAX_CAPS_STRICT:-$DFLASH_AUTO_K_STRICT}"
AV_MAX_TOTAL_TOKENS="${AV_MAX_TOTAL_TOKENS:-32}"
AV_MAX_TOTAL_TOKENS_STRICT="${AV_MAX_TOTAL_TOKENS_STRICT:-32}"
DFLASH_CTX_GRAFT="${DFLASH_CTX_GRAFT:-}"
DFLASH_CTX_GRAFT_SCALE="${DFLASH_CTX_GRAFT_SCALE:-1.0}"
DFLASH_CTX_GRAFT_DTYPE="${DFLASH_CTX_GRAFT_DTYPE:-bf16}"
DFLASH_CTX_GRAFT_KERNEL="${DFLASH_CTX_GRAFT_KERNEL:-fused}"
DFLASH_TREE="${DFLASH_TREE:-1}"
DFLASH_TREE_TAU="${DFLASH_TREE_TAU:-1.25}"
DFLASH_TREE_P0_MAX="${DFLASH_TREE_P0_MAX:-1.01}"
DFLASH_TREE_MAX_BS="${DFLASH_TREE_MAX_BS:-2}"
DFLASH_TREE_MAX_Q="${DFLASH_TREE_MAX_Q:-10}"
DFLASH_TREE_MAX_Q_BS2="${DFLASH_TREE_MAX_Q_BS2:-10}"
DFLASH_TREE_MAX_LEAVES="${DFLASH_TREE_MAX_LEAVES:-2}"
DFLASH_TREE_NO_FLY="${DFLASH_TREE_NO_FLY:-1}"
DFLASH_TREE_SPINE="${DFLASH_TREE_SPINE:-0}"
DFLASH_TREE_STRICT_ONLY="${DFLASH_TREE_STRICT_ONLY:-1}"
AV_GPU_FRESH="${AV_GPU_FRESH:-1}"
ENABLE_THINK_NUDGE="${ENABLE_THINK_NUDGE:-0}"

EXTRA_VLLM_ARGS=()
if [ "$ENABLE_THINK_NUDGE" = "1" ]; then
  EXTRA_VLLM_ARGS+=(--logits-processors think_nudge.adapters.vllm_processor:ThinkNudge)
fi

docker stop "$CONTAINER_NAME" inkling2-mini-pdl-live >/dev/null 2>&1 || true
docker rm -f "$CONTAINER_NAME" inkling2-mini-pdl-live >/dev/null 2>&1 || true

SIDECAR_ARGS=()
if [ -f "$SIDECAR_CKPT" ]; then
  SIDECAR_ARGS=(
    -v "$SIDECAR_CKPT:/pass3_sidecar/pass3_universal_v2.pt:ro"
    -e PASS3_SIDECAR_CKPT=/pass3_sidecar/pass3_universal_v2.pt
    -e PASS3_SIDECAR_PORT="$SIDECAR_PORT"
    -e PASS3_AUTO_BRAKE_THRESH="${PASS3_AUTO_BRAKE_THRESH:-2.0}"
    -e PASS3_AUTO_BRAKE_TOKENS="${PASS3_AUTO_BRAKE_TOKENS:-64}"
  )
fi

GRAFT_ARGS=()
if [ -n "$DFLASH_CTX_GRAFT" ] && [ -f "$DFLASH_CTX_GRAFT" ]; then
  GRAFT_ARGS=(
    -v "$DFLASH_CTX_GRAFT:/dflash_ctx_graft/ctx_graft.pt:ro"
    -e E22_DFLASH_CTX_GRAFT=/dflash_ctx_graft/ctx_graft.pt
    -e "E22_DFLASH_CTX_GRAFT_SCALE=${DFLASH_CTX_GRAFT_SCALE}"
    -e "E22_DFLASH_CTX_GRAFT_DTYPE=${DFLASH_CTX_GRAFT_DTYPE}"
    -e "E22_DFLASH_CTX_GRAFT_KERNEL=${DFLASH_CTX_GRAFT_KERNEL}"
  )
fi

SPEC_CFG="{\"method\": \"dflash\", \"model\": \"/draft\", \"num_speculative_tokens\": ${NUM_SPEC_TOKENS}, \"draft_sample_method\": \"probabilistic\", \"rejection_sample_method\": \"fly\", \"fly_window_size\": ${FLY_WINDOW_SIZE}, \"fly_entropy_threshold\": ${FLY_ENTROPY_THRESHOLD}, \"fly_entropy_top_k\": ${FLY_ENTROPY_TOP_K}, \"enable_adaptive_verification\": true, \"kv_cache_dtype\": \"auto\"}"

docker run -d --name "$CONTAINER_NAME" --gpus all --ipc=host --restart no \
  -p "${PORT}:8000" -p "${SIDECAR_PORT}:${SIDECAR_PORT}" \
  -v "$MODEL_DIR:/model:ro" \
  -v "$DRAFT_DIR:/draft:ro" \
  -v "${CACHE_VOLUME}:/root/.cache" \
  -v "$ROOT_DIR/kernels/inkling2/loop.py:$OPS_DIR/loop.py:ro" \
  -v "$ROOT_DIR/kernels/inkling2/loop_sm120_cuda.py:$OPS_DIR/loop_sm120_cuda.py:ro" \
  -v "$ROOT_DIR/kernels/inkling2/moe.py:$OPS_DIR/moe.py:ro" \
  -v "$ROOT_DIR/kernels/inkling2/route_sm120_cuda.py:$OPS_DIR/route_sm120_cuda.py:ro" \
  -v "$ROOT_DIR/kernels/inkling2/moe_sm120.py:$OPS_DIR/moe_sm120.py:ro" \
  -v "$ROOT_DIR/kernels/inkling2/moe_sm120_cuda.py:$OPS_DIR/moe_sm120_cuda.py:ro" \
  -v "$ROOT_DIR/kernels/inkling2/activation.py:$OPS_DIR/activation.py:ro" \
  -v "$ROOT_DIR/kernels/inkling2/gemv.py:$OPS_DIR/gemv.py:ro" \
  -v "$ROOT_DIR/kernels/inkling2/sconv.py:$OPS_DIR/sconv.py:ro" \
  -v "$ROOT_DIR/kernels/inkling2/attention_sm90.py:$OPS_DIR/attention_sm90.py:ro" \
  -v "$ROOT_DIR/kernels/spec_decode/rejection_sampler_utils.py:$SPEC_DIR/rejection_sampler_utils.py:ro" \
  -v "$ROOT_DIR/kernels/spec_decode/adaptive_verification.py:$SPEC_DIR/adaptive_verification.py:ro" \
  -v "$ROOT_DIR/kernels/spec_decode/speculator.py:$SPEC_DIR/speculator.py:ro" \
  -v "$ROOT_DIR/kernels/spec_decode/acceptance_estimator.py:$SPEC_DIR/acceptance_estimator.py:ro" \
  -v "$ROOT_DIR/kernels/spec_decode/dflash/speculator.py:$SPEC_DIR/dflash/speculator.py:ro" \
  -v "$ROOT_DIR/kernels/spec_decode/dflash2/speculator.py:$SPEC_DIR/dflash2/speculator.py:ro" \
  -v "$ROOT_DIR/kernels/spec_decode/dflash2/ctx_graft.py:$SPEC_DIR/dflash2/ctx_graft.py:ro" \
  -v "$ROOT_DIR/kernels/spec_decode/dflash2/tree_state.py:$SPEC_DIR/dflash2/tree_state.py:ro" \
  -v "$ROOT_DIR/sidecar:/verifly_sidecar:ro" \
  -e PYTHONPATH=/verifly_sidecar:/opt/think-nudge \
  "${SIDECAR_ARGS[@]}" \
  "${GRAFT_ARGS[@]}" \
  -e HF_HUB_OFFLINE=1 \
  -e THINK_NUDGE_START=245760 -e THINK_NUDGE_CAP=245760 \
  -e E22_MOE_TRIGGER=1 -e E22_MXFP8_PRELOAD=1 -e "E22_MXFP8_EXACT_TILES=${E22_MXFP8_EXACT_TILES:-1}" -e E22_SPLITK_MAX_T=32 \
  -e "E22_GEMV_MAX_M=${E22_GEMV_MAX_M:-32}" -e "E22_DRAFT_GEMV_MAX_M=${E22_DRAFT_GEMV_MAX_M:-64}" \
  -e E22_COMBINE_CONV=1 -e E22_FP8_SPLITK=1 \
  -e E22_ROUTE_TILES=1 -e E22_FP8_DFLASH_OPT=1 -e E22_MOE_PROJ_TILES=1 \
  -e E22_SITU_NW2=1 -e E22_SCONV_TILE_MID=4,128 \
  -e "E22_MOE_CUDA_SM120=${E22_MOE_CUDA_SM120:-1}" -e "E22_MOE_CUDA_PDL=${E22_MOE_CUDA_PDL:-auto}" \
  -e "E22_MOE_CUDA_SCOPE=${E22_MOE_CUDA_SCOPE:-all}" \
  -e "E22_MOE_CUDA_LDG256=${E22_MOE_CUDA_LDG256:-1}" \
  -e "E22_ROUTE_CUDA_M32=${E22_ROUTE_CUDA_M32:-0}" -e "E22_ROUTE_CUDA_ERR_FMA=${E22_ROUTE_CUDA_ERR_FMA:-1}" \
  -e "E22_FUSED_LOOP_CUDA=${E22_FUSED_LOOP_CUDA:-0}" \
  -e "E22_CERT_W4_HEAD=${E22_CERT_W4_HEAD:-1}" -e E22_CERT_W4_MODE=global_cs \
  -e "E22_FLY_DRAFT_GAP=${FLY_DRAFT_GAP}" -e "E22_FLY_DRAFT_GAP_TAIL=${FLY_DRAFT_GAP_TAIL}" \
  -e "E22_FLY_DRAFT_GAP_TAIL_START=${FLY_DRAFT_GAP_TAIL_START}" -e "E22_FLY_STRICT_TOKEN_MASK=${FLY_STRICT_TOKEN_MASK}" \
  -e "E22_AV_THRESHOLDS=${AV_THRESHOLDS}" -e "E22_AV_THRESHOLDS_STRICT=${AV_THRESHOLDS_STRICT}" -e E22_AV_MIN=1 \
  -e "E22_AV_MAX_CAPS=${AV_MAX_CAPS}" -e "E22_DFLASH_AUTO_K=${DFLASH_AUTO_K}" \
  -e "E22_AV_MAX_CAPS_STRICT=${AV_MAX_CAPS_STRICT}" -e "E22_DFLASH_AUTO_K_STRICT=${DFLASH_AUTO_K_STRICT}" \
  -e "E22_AV_MAX_TOTAL_TOKENS=${AV_MAX_TOTAL_TOKENS}" -e "E22_AV_MAX_TOTAL_TOKENS_STRICT=${AV_MAX_TOTAL_TOKENS_STRICT}" \
  -e "E22_DFLASH_TREE=${DFLASH_TREE}" -e "E22_DFLASH_TREE_TAU=${DFLASH_TREE_TAU}" \
  -e "E22_DFLASH_TREE_P0_MAX=${DFLASH_TREE_P0_MAX}" -e "E22_DFLASH_TREE_MAX_BS=${DFLASH_TREE_MAX_BS}" \
  -e "E22_DFLASH_TREE_MAX_Q=${DFLASH_TREE_MAX_Q}" -e "E22_DFLASH_TREE_MAX_Q_BS2=${DFLASH_TREE_MAX_Q_BS2}" \
  -e "E22_DFLASH_TREE_MAX_LEAVES=${DFLASH_TREE_MAX_LEAVES}" \
  -e "E22_DFLASH_TREE_NO_FLY=${DFLASH_TREE_NO_FLY}" -e "E22_DFLASH_TREE_SPINE=${DFLASH_TREE_SPINE}" \
  -e "E22_DFLASH_TREE_STRICT_ONLY=${DFLASH_TREE_STRICT_ONLY}" \
  -e "E22_AV_GPU_FRESH=${AV_GPU_FRESH}" \
  "$IMAGE" \
  --model /model --served-model-name "$SERVED_MODEL_NAME" --host 0.0.0.0 --port 8000 \
  --max-model-len "${MAX_MODEL_LEN}" --max-num-seqs "${MAX_NUM_SEQS}" --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.96 --kv-cache-dtype fp8 --language-model-only --enable-prefix-caching \
  --reasoning-parser inkling --enable-auto-tool-choice --tool-call-parser inkling \
  --default-chat-template-kwargs '{"reasoning_effort":0.99}' \
  --speculative-config "$SPEC_CFG" \
  --compilation-config '{"custom_ops": ["all", "-silu_and_mul"], "prefill_cudagraph_capture_token_sizes": [1, 2, 4, 8, 10, 12, 14, 16, 20, 24, 28, 32], "decode_cudagraph_capture_request_sizes": [1, 2, 4, 8], "max_decode_cudagraph_capture_tokens": 32}' \
  --kernel-config '{"ir_op_priority": {"rms_norm": ["native"], "fused_add_rms_norm": ["native"], "rotary_embedding": ["native"], "rotary_embedding_query_only": ["native"]}}' \
  "${EXTRA_VLLM_ARGS[@]}" >/dev/null

for _ in $(seq 120); do
  if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null; then
    echo "=== VeriFly (${CONTAINER_NAME}) READY on :${PORT} (model=${SERVED_MODEL_NAME}) ==="
    break
  fi
  [ "$(docker inspect -f "{{.State.Running}}" "$CONTAINER_NAME")" = true ] || {
    docker logs "$CONTAINER_NAME" 2>&1 | tail -35
    exit 1
  }
  sleep 2
done
curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null || { echo "TIMEOUT"; exit 1; }

if [ -f "$SIDECAR_CKPT" ]; then
  curl -sf -X POST "http://127.0.0.1:${SIDECAR_PORT}/reset" \
    -H "Content-Type: application/json" -d '{"reset_fly": true}' >/dev/null || true
  curl -sf "http://127.0.0.1:${SIDECAR_PORT}/fly_status" && echo ""
fi
