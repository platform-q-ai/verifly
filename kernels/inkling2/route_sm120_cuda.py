# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the VeriFly project
"""Non-cooperative Blackwell sm_120a CUDA C++ fused MoE routing for M <= 32.

Replaces Triton's cooperative `_fused_route_kernel` (T <= 16, which uses
`launch_cooperative_grid=True` and stalls hardware PDL across layers) AND the
3-kernel unfused fallback (`k_group_partials` + `_route_tokens_kernel` +
`_scatter_kernel`, 17 <= T <= 32) with non-cooperative hardware-PDL CUDA
kernels:

- ZERO `launch_cooperative_grid`, ZERO global spin-locks, ZERO global atomics
  or counter resets.
- Blackwell `sm_120a` 256-bit `ld.global.L1::evict_first.L2::evict_first.v8.b32`
  4-deep pipelined router K-group GEMM (4 `mma.sync.m16n8k16` steps per LDG.256)
  with pre-wait `prefetch.global.L2` of `GateWeight`.
- Compact 256-thread (8-warp) single-CTA top-8 + `uint32_t` SMEM bitmask tile
  planner (handles 0, 1, or 2 tiles per expert for `T <= 32, TILE = 16`,
  `is_padding`, and `ActiveTokens` GPU Fresh-AV masking).
- Single-pass `LDG.256` Four-over-Six NVFP4 activation quantization (144 active
  threads = 1 thread per 16-element block) with exact `R8c4` block-scale write.
- 100% 0-ULP bit-exact against Triton across all `1 <= T <= 32`.
"""

import functools
import os
import torch

_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

static constexpr float kFp32Max = 3.4028234663852886e38f;
static constexpr int kH = 2304;
static constexpr int kE = 128;
static constexpr int kTopK = 8;
static constexpr int kBlocksPerRow = kH / 16; // 144

struct u32x8 { uint32_t r0, r1, r2, r3, r4, r5, r6, r7; };

__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__device__ __forceinline__ u32x8 ld_w_v8_l2ef(const void* ptr) {
    u32x8 v;
    asm volatile(
        "ld.global.L1::evict_first.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
        : "=r"(v.r0), "=r"(v.r1), "=r"(v.r2), "=r"(v.r3),
          "=r"(v.r4), "=r"(v.r5), "=r"(v.r6), "=r"(v.r7)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ u32x8 ld_a_v8_l2el(const void* ptr) {
    u32x8 v;
    asm volatile(
        "ld.global.L1::evict_last.L2::evict_last.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
        : "=r"(v.r0), "=r"(v.r1), "=r"(v.r2), "=r"(v.r3),
          "=r"(v.r4), "=r"(v.r5), "=r"(v.r6), "=r"(v.r7)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ void prefetch_l2(const void* ptr) {
    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(ptr));
}

__device__ __forceinline__ void transpose_4x4(
    uint32_t vx, uint32_t vy, uint32_t vz, uint32_t vw, int c,
    uint32_t& x0, uint32_t& x1, uint32_t& x2, uint32_t& x3
) {
    const int p1 = c & 1;
    const int p2 = (c >> 1) & 1;
    uint32_t s0 = __shfl_xor_sync(0xFFFFFFFF, p1 ? vx : vy, 1);
    uint32_t s1 = __shfl_xor_sync(0xFFFFFFFF, p1 ? vz : vw, 1);
    uint32_t a0 = p1 ? s0 : vx;
    uint32_t a1 = p1 ? vy : s0;
    uint32_t a2 = p1 ? s1 : vz;
    uint32_t a3 = p1 ? vw : s1;
    uint32_t t0 = __shfl_xor_sync(0xFFFFFFFF, p2 ? a0 : a2, 2);
    uint32_t t1 = __shfl_xor_sync(0xFFFFFFFF, p2 ? a1 : a3, 2);
    x0 = p2 ? t0 : a0;
    x1 = p2 ? t1 : a1;
    x2 = p2 ? a2 : t0;
    x3 = p2 ? a3 : t1;
}

__device__ __forceinline__ void mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1)
    );
}

// Compute 4 sequential k=16 BF16 MMAs (64 BF16 = 1 u32x8 per row per lane).
__device__ __forceinline__ void step_k64_v8(
    const u32x8& w,
    const uint32_t* X_r0_v8,
    const uint32_t* X_r1_v8,
    bool r0_ok,
    bool r1_ok,
    int step,
    int c,
    float& acc0, float& acc1, float& acc2, float& acc3
) {
    const int x_off = step * 32; // 32 uint32 = 64 bf16
    u32x8 x0 = r0_ok ? ld_a_v8_l2el(X_r0_v8 + x_off) : u32x8{0,0,0,0,0,0,0,0};
    u32x8 x1 = r1_ok ? ld_a_v8_l2el(X_r1_v8 + x_off) : u32x8{0,0,0,0,0,0,0,0};

    uint32_t a0_0, a0_1, a0_2, a0_3, a2_0, a2_1, a2_2, a2_3;
    uint32_t a1_0, a1_1, a1_2, a1_3, a3_0, a3_1, a3_2, a3_3;
    uint32_t b0_0, b0_1, b0_2, b0_3, b1_0, b1_1, b1_2, b1_3;

    transpose_4x4(x0.r0, x0.r1, x0.r2, x0.r3, c, a0_0, a0_1, a0_2, a0_3);
    transpose_4x4(x0.r4, x0.r5, x0.r6, x0.r7, c, a2_0, a2_1, a2_2, a2_3);
    transpose_4x4(x1.r0, x1.r1, x1.r2, x1.r3, c, a1_0, a1_1, a1_2, a1_3);
    transpose_4x4(x1.r4, x1.r5, x1.r6, x1.r7, c, a3_0, a3_1, a3_2, a3_3);
    transpose_4x4(w.r0,  w.r1,  w.r2,  w.r3,  c, b0_0, b0_1, b0_2, b0_3);
    transpose_4x4(w.r4,  w.r5,  w.r6,  w.r7,  c, b1_0, b1_1, b1_2, b1_3);

    mma_bf16_m16n8k16(acc0, acc1, acc2, acc3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
    mma_bf16_m16n8k16(acc0, acc1, acc2, acc3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
    mma_bf16_m16n8k16(acc0, acc1, acc2, acc3, a0_2, a1_2, a2_2, a3_2, b0_2, b1_2);
    mma_bf16_m16n8k16(acc0, acc1, acc2, acc3, a0_3, a1_3, a2_3, a3_3, b0_3, b1_3);
}

// 4-deep pipelined K-group GEMM for one warp (BN=8, 16 rows).
// g in {0, 1}: k_steps = 16 (1024 bf16); g == 2: k_steps = 4 (256 bf16).
template <bool USE_PDL, bool TRIGGER_AFTER_WAIT>
__device__ __forceinline__ void run_kgroup_warp_v8(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ GateWeight,
    float* __restrict__ Partials,
    int n_tile, int g, int m_base, int T, int lane_id, bool do_trigger
) {
    const int k_lo = g * 1024;
    const int k_steps = (g < 2) ? 16 : 4; // 16*64=1024 or 4*64=256
    const int q = lane_id >> 2;           // 0..7
    const int c = lane_id & 3;            // 0..3
    const int col = n_tile * 8 + q;

    const uint32_t* W_u32 = reinterpret_cast<const uint32_t*>(GateWeight);
    const uint32_t* W_row = W_u32 + (int64_t)col * (kH / 2) + (k_lo / 2) + c * 8;

    // Pre-wait: prime 4 full K=64 cache lines into registers (100% of g=2!)
    // and L2-prefetch remaining lines for g=0,1.
    u32x8 w0 = ld_w_v8_l2ef(W_row + 0 * 32);
    u32x8 w1 = ld_w_v8_l2ef(W_row + 1 * 32);
    u32x8 w2 = ld_w_v8_l2ef(W_row + 2 * 32);
    u32x8 w3 = ld_w_v8_l2ef(W_row + 3 * 32);
    if (g < 2) {
        // Each lane c in 0..3 prefetches 3 lines (4*3 = 12 remaining lines = steps 4..15)
        prefetch_l2(W_row + (4 + c) * 32);
        prefetch_l2(W_row + (8 + c) * 32);
        prefetch_l2(W_row + (12 + c) * 32);
    }

    if constexpr (USE_PDL) {
        pdl_wait();
        if constexpr (TRIGGER_AFTER_WAIT) {
            if (do_trigger) pdl_trigger();
        }
    }

    const int r0 = m_base + q;
    const int r1 = m_base + q + 8;
    const bool r0_ok = (r0 < T);
    const bool r1_ok = (r1 < T);

    const uint32_t* X_u32 = reinterpret_cast<const uint32_t*>(X);
    const uint32_t* X_r0 = X_u32 + (int64_t)r0 * (kH / 2) + (k_lo / 2) + c * 8;
    const uint32_t* X_r1 = X_u32 + (int64_t)r1 * (kH / 2) + (k_lo / 2) + c * 8;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if (g == 2) {
        step_k64_v8(w0, X_r0, X_r1, r0_ok, r1_ok, 0, c, acc0, acc1, acc2, acc3);
        step_k64_v8(w1, X_r0, X_r1, r0_ok, r1_ok, 1, c, acc0, acc1, acc2, acc3);
        step_k64_v8(w2, X_r0, X_r1, r0_ok, r1_ok, 2, c, acc0, acc1, acc2, acc3);
        step_k64_v8(w3, X_r0, X_r1, r0_ok, r1_ok, 3, c, acc0, acc1, acc2, acc3);
    } else {
        // 4-deep rotating register pipeline across 16 steps (steps 0..15)
        #pragma unroll
        for (int blk = 0; blk < 3; ++blk) {
            int s0 = blk * 4;
            step_k64_v8(w0, X_r0, X_r1, r0_ok, r1_ok, s0 + 0, c, acc0, acc1, acc2, acc3);
            w0 = ld_w_v8_l2ef(W_row + (s0 + 4) * 32);
            step_k64_v8(w1, X_r0, X_r1, r0_ok, r1_ok, s0 + 1, c, acc0, acc1, acc2, acc3);
            w1 = ld_w_v8_l2ef(W_row + (s0 + 5) * 32);
            step_k64_v8(w2, X_r0, X_r1, r0_ok, r1_ok, s0 + 2, c, acc0, acc1, acc2, acc3);
            w2 = ld_w_v8_l2ef(W_row + (s0 + 6) * 32);
            step_k64_v8(w3, X_r0, X_r1, r0_ok, r1_ok, s0 + 3, c, acc0, acc1, acc2, acc3);
            w3 = ld_w_v8_l2ef(W_row + (s0 + 7) * 32);
        }
        step_k64_v8(w0, X_r0, X_r1, r0_ok, r1_ok, 12, c, acc0, acc1, acc2, acc3);
        step_k64_v8(w1, X_r0, X_r1, r0_ok, r1_ok, 13, c, acc0, acc1, acc2, acc3);
        step_k64_v8(w2, X_r0, X_r1, r0_ok, r1_ok, 14, c, acc0, acc1, acc2, acc3);
        step_k64_v8(w3, X_r0, X_r1, r0_ok, r1_ok, 15, c, acc0, acc1, acc2, acc3);
    }

    const int out_col = n_tile * 8 + 2 * c;
    float* P_base = Partials + (int64_t)(g * T) * kE;
    if (r0_ok) {
        *reinterpret_cast<float2*>(P_base + (int64_t)r0 * kE + out_col) = make_float2(acc0, acc1);
    }
    if (r1_ok) {
        *reinterpret_cast<float2*>(P_base + (int64_t)r1 * kE + out_col) = make_float2(acc2, acc3);
    }
}

__device__ __forceinline__ void cvt_e4m3_pair(
    float s6_in, float s4_in,
    uint8_t& b6_out, uint8_t& b4_out,
    float& s6_rt, float& s4_rt
) {
    uint16_t packed16;
    uint32_t h2;
    asm volatile(
        "cvt.rn.satfinite.e4m3x2.f32 %0, %3, %2;\n"
        "cvt.rn.f16x2.e4m3x2 %1, %0;\n"
        : "=h"(packed16), "=r"(h2)
        : "f"(s6_in), "f"(s4_in)
    );
    b6_out = static_cast<uint8_t>(packed16 & 0xFFu);
    b4_out = static_cast<uint8_t>((packed16 >> 8) & 0xFFu);
    uint16_t h6 = static_cast<uint16_t>(h2 & 0xFFFFu);
    uint16_t h4 = static_cast<uint16_t>((h2 >> 16) & 0xFFFFu);
    asm volatile("cvt.f32.f16 %0, %1;\n" : "=f"(s6_rt) : "h"(h6));
    asm volatile("cvt.f32.f16 %0, %1;\n" : "=f"(s4_rt) : "h"(h4));
}

__device__ __forceinline__ uint32_t e2m1_pair_rt(float a, float b, float& lo, float& hi) {
    uint32_t byte_val;
    asm volatile(
        "{ .reg .b8 q; .reg .b32 h; .reg .b16 l, u; "
        "cvt.rn.satfinite.e2m1x2.f32 q, %4, %3; cvt.u32.u8 %0, q; "
        "cvt.rn.f16x2.e2m1x2 h, q; mov.b32 {l, u}, h; "
        "cvt.f32.f16 %1, l; cvt.f32.f16 %2, u; }\n"
        : "=r"(byte_val), "=f"(lo), "=f"(hi)
        : "f"(a), "f"(b)
    );
    return byte_val;
}

template <bool ERR_FMA>
__device__ __forceinline__ void quantize_block16_nvfp4(
    const float (&x)[16],
    float block_max,
    float encoder_scale,
    float decoder_scale,
    float outer_scale,
    uint64_t& packed_out,
    uint8_t& scale_out
) {
    float s6_raw = fminf(__fmul_rn(block_max, __fmul_rn(encoder_scale, 1.0f / 6.0f)), 448.0f);
    float s4_raw = fminf(__fmul_rn(block_max, __fmul_rn(encoder_scale, 0.25f)), 448.0f);
    uint8_t b6, b4;
    float s6, s4;
    cvt_e4m3_pair(s6_raw, s4_raw, b6, b4, s6, s4);

    float inv6 = fminf(__fdiv_rn(1.0f, __fmul_rn(s6, decoder_scale)), kFp32Max);
    float inv4 = fminf(__fdiv_rn(1.0f, __fmul_rn(s4, decoder_scale)), kFp32Max);

    uint64_t p6 = 0ull, p4 = 0ull;
    float e6_pair[8], e4_pair[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float x0 = x[2 * k];
        float x1 = x[2 * k + 1];

        float r6_0, r6_1;
        uint32_t q6 = e2m1_pair_rt(__fmul_rn(x0, inv6), __fmul_rn(x1, inv6), r6_0, r6_1);
        p6 |= (static_cast<uint64_t>(q6) << (8 * k));
        float d6_0, d6_1;
        if constexpr (ERR_FMA) {
            d6_0 = fabsf(fmaf(__fmul_rn(r6_0, s6), outer_scale, -x0));
            d6_1 = fabsf(fmaf(__fmul_rn(r6_1, s6), outer_scale, -x1));
        } else {
            d6_0 = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r6_0, s6), outer_scale), x0));
            d6_1 = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r6_1, s6), outer_scale), x1));
        }
        e6_pair[k] = __fadd_rn(d6_0, d6_1);

        float r4_0, r4_1;
        uint32_t q4 = e2m1_pair_rt(__fmul_rn(x0, inv4), __fmul_rn(x1, inv4), r4_0, r4_1);
        p4 |= (static_cast<uint64_t>(q4) << (8 * k));
        float d4_0, d4_1;
        if constexpr (ERR_FMA) {
            d4_0 = fabsf(fmaf(__fmul_rn(r4_0, s4), outer_scale, -x0));
            d4_1 = fabsf(fmaf(__fmul_rn(r4_1, s4), outer_scale, -x1));
        } else {
            d4_0 = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r4_0, s4), outer_scale), x0));
            d4_1 = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r4_1, s4), outer_scale), x1));
        }
        e4_pair[k] = __fadd_rn(d4_0, d4_1);
    }

    float e6_q0 = __fadd_rn(e6_pair[0], e6_pair[1]);
    float e6_q1 = __fadd_rn(e6_pair[2], e6_pair[3]);
    float e6_q2 = __fadd_rn(e6_pair[4], e6_pair[5]);
    float e6_q3 = __fadd_rn(e6_pair[6], e6_pair[7]);
    float err6 = __fadd_rn(__fadd_rn(e6_q0, e6_q1), __fadd_rn(e6_q2, e6_q3));

    float e4_q0 = __fadd_rn(e4_pair[0], e4_pair[1]);
    float e4_q1 = __fadd_rn(e4_pair[2], e4_pair[3]);
    float e4_q2 = __fadd_rn(e4_pair[4], e4_pair[5]);
    float e4_q3 = __fadd_rn(e4_pair[6], e4_pair[7]);
    float err4 = __fadd_rn(__fadd_rn(e4_q0, e4_q1), __fadd_rn(e4_q2, e4_q3));

    bool choose4 = err4 < err6;
    packed_out = choose4 ? p4 : p6;
    scale_out = choose4 ? b4 : b6;
}

__device__ __forceinline__ int r8c4_offset(int row, int col, int cols) {
    return (((row >> 3) * (cols >> 2) + (col >> 2)) << 5) + ((row & 7) << 2) + (col & 3);
}

// ============================================================================
// 2-KERNEL PATH:
//   K1: (48 + T) CTAs, 160 threads — 48 router CTAs (4-deep LDG.256) + T quant CTAs (LDG.256)
//   K2: 1 CTA, 256 threads (8 warps) — top-8 + bitmask plan + scatter
// ============================================================================
template <bool USE_PDL, bool HI_ROWS, bool ERR_FMA>
__global__ void __launch_bounds__(160, 4)
route_kgroup_and_quant_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ GateWeight,
    float* __restrict__ Partials,
    uint64_t* __restrict__ QTmp,
    uint8_t* __restrict__ QSTmp,
    float* __restrict__ AmaxTmp,
    int T
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    if (bid < 48) {
        constexpr int ACTIVE_WARPS = HI_ROWS ? 2 : 1;
        if (warp_id >= ACTIVE_WARPS) return;
        const int n_tile = bid & 15;
        const int g = bid >> 4;
        run_kgroup_warp_v8<USE_PDL, true>(
            X, GateWeight, Partials, n_tile, g, warp_id * 16, T, lane_id, (warp_id == 0)
        );
    } else {
        const int token = bid - 48;
        if constexpr (USE_PDL) {
            pdl_wait();
        }
        __shared__ float smem_max[5];
        float x[16];
        float bmax = 0.0f;
        if (tid < kBlocksPerRow) {
            const uint32_t* x_ptr = reinterpret_cast<const uint32_t*>(
                X + (int64_t)token * kH + tid * 16
            );
            u32x8 v = ld_a_v8_l2el(x_ptr);
            uint32_t words[8] = {v.r0, v.r1, v.r2, v.r3, v.r4, v.r5, v.r6, v.r7};
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float f0 = __uint_as_float(words[i] << 16);
                float f1 = __uint_as_float(words[i] & 0xFFFF0000u);
                x[2 * i]     = f0;
                x[2 * i + 1] = f1;
                bmax = fmaxf(bmax, fabsf(f0));
                bmax = fmaxf(bmax, fabsf(f1));
            }
        }
        float wmax = bmax;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFF, wmax, off));
        }
        if (lane_id == 0) smem_max[warp_id] = wmax;
        __syncthreads();

        float amax = fmaxf(fmaxf(smem_max[0], smem_max[1]),
                           fmaxf(smem_max[2], fmaxf(smem_max[3], smem_max[4])));
        if (tid == 0) AmaxTmp[token] = amax;
        if (tid < kBlocksPerRow) {
            float enc_s = fminf(__fdiv_rn(1536.0f, amax), kFp32Max);
            float dec_s = __fdiv_rn(1.0f, enc_s);
            float out_s = __fmul_rn(amax, 1.0f / 1536.0f);
            uint64_t qpack;
            uint8_t qscale;
            quantize_block16_nvfp4<ERR_FMA>(x, bmax, enc_s, dec_s, out_s, qpack, qscale);
            QTmp[(int64_t)token * kBlocksPerRow + tid]  = qpack;
            QSTmp[(int64_t)token * kBlocksPerRow + tid] = qscale;
        }
    }
}

__device__ __forceinline__ float ld_cg_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float4 ld_cg_f4(const float* ptr) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ int32_t ld_cg_i32(const int32_t* ptr) {
    int32_t v;
    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

// Helper: warp selects top-8 experts & routing weights for token `t`.
// Uses 3x coalesced LDG.128 (ld.global.cg.v4.f32) for Partials, <=52 regs (0 spills at 1024t),
// 2-SHFL float+int tiebreak, and 8-lane parallel log-sigmoid + softmax.
__device__ __forceinline__ void select_token_warp(
    const float* __restrict__ Partials,
    const float* s_bias,
    const bool* __restrict__ Padding,
    int t, int T, int lo, int hi, int active_t, float route_scale, int lane_id,
    int32_t* local_out, float* weight_out, uint32_t* s_mask
) {
    bool is_pad = (t >= active_t);
    if (Padding != nullptr) is_pad = is_pad || Padding[t];

    const int e_base = lane_id << 2; // 4 contiguous experts per lane: e_base..e_base+3
    const float* P0_row = Partials + (int64_t)(0 * T + t) * kE;
    const float* P1_row = Partials + (int64_t)(1 * T + t) * kE;
    const float* P2_row = Partials + (int64_t)(2 * T + t) * kE;

    // Issue all 3 L2-coherent 128-bit loads back-to-back before any transcendentals!
    const float4 p0 = ld_cg_f4(P0_row + e_base);
    const float4 p1 = ld_cg_f4(P1_row + e_base);
    const float4 p2 = ld_cg_f4(P2_row + e_base);
    const float4 bv = *reinterpret_cast<const float4*>(s_bias + e_base);

    float s0 = __fadd_rn(__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-__fadd_rn(__fadd_rn(p0.x, p1.x), p2.x)))), bv.x);
    float s1 = __fadd_rn(__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-__fadd_rn(__fadd_rn(p0.y, p1.y), p2.y)))), bv.y);
    float s2 = __fadd_rn(__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-__fadd_rn(__fadd_rn(p0.z, p1.z), p2.z)))), bv.z);
    float s3 = __fadd_rn(__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-__fadd_rn(__fadd_rn(p0.w, p1.w), p2.w)))), bv.w);

    const float neg_inf = -__int_as_float(0x7F800000);
    int my_id = 0;

    #pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        float best_s = s0;
        int best_e = e_base;
        if (s1 > best_s) { best_s = s1; best_e = e_base + 1; }
        if (s2 > best_s) { best_s = s2; best_e = e_base + 2; }
        if (s3 > best_s) { best_s = s3; best_e = e_base + 3; }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float os = __shfl_xor_sync(0xFFFFFFFF, best_s, off);
            int oe = __shfl_xor_sync(0xFFFFFFFF, best_e, off);
            if (os > best_s || (os == best_s && oe < best_e)) {
                best_s = os;
                best_e = oe;
            }
        }
        if (lane_id == k) my_id = best_e;
        if ((best_e >> 2) == lane_id) {
            int j = best_e & 3;
            if (j == 0) s0 = neg_inf;
            else if (j == 1) s1 = neg_inf;
            else if (j == 2) s2 = neg_inf;
            else s3 = neg_inf;
        }
    }

    // 8-lane parallel log-sigmoid + softmax (bit-exact Triton tree sum order)
    float lp = neg_inf;
    if (lane_id < kTopK) {
        float x = __fadd_rn(__fadd_rn(ld_cg_f32(P0_row + my_id), ld_cg_f32(P1_row + my_id)), ld_cg_f32(P2_row + my_id));
        float m = (x < 0.0f) ? x : 0.0f;
        lp = __fsub_rn(m, log1pf(expf(-fabsf(x))));
    }
    float max_lp = lp;
    max_lp = fmaxf(max_lp, __shfl_xor_sync(0xFFFFFFFF, max_lp, 4));
    max_lp = fmaxf(max_lp, __shfl_xor_sync(0xFFFFFFFF, max_lp, 2));
    max_lp = fmaxf(max_lp, __shfl_xor_sync(0xFFFFFFFF, max_lp, 1));

    float sh = (lane_id < kTopK) ? expf(__fsub_rn(lp, max_lp)) : 0.0f;
    // Exact Triton tl.sum(8) order: ((0+2)+(1+3)) + ((4+6)+(5+7))
    float r1 = __fadd_rn(sh, __shfl_xor_sync(0xFFFFFFFF, sh, 2));
    float r2 = __fadd_rn(r1, __shfl_xor_sync(0xFFFFFFFF, r1, 1));
    float sum8 = __fadd_rn(r2, __shfl_xor_sync(0xFFFFFFFF, r2, 4));

    if (lane_id < kTopK) {
        float lse = __fadd_rn(max_lp, logf(sum8));
        weight_out[lane_id] = __fmul_rn(expf(__fsub_rn(lp, lse)), route_scale);
        int le = (!is_pad && my_id >= lo && my_id < hi) ? (my_id - lo) : -1;
        local_out[lane_id] = le;
        if (le >= 0) atomicOr(&s_mask[le], 1u << t);
    }
}

template <int TILE>
__device__ __forceinline__ void plan_tiles_128(
    const uint32_t* s_mask,
    int32_t* s_tile_start,
    int32_t* s_row_start,
    int32_t* s_warp_tiles,
    int32_t* s_warp_rows,
    int32_t* __restrict__ Tiles,
    int num_local, int max_ctas, int tid, int warp_id, int lane_id
) {
    if (tid < kE) {
        int cnt = (tid < num_local) ? __popc(s_mask[tid]) : 0;
        int nt = (cnt + TILE - 1) / TILE;
        int t_scan = nt, r_scan = cnt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int tv = __shfl_up_sync(0xFFFFFFFF, t_scan, off);
            int rv = __shfl_up_sync(0xFFFFFFFF, r_scan, off);
            if (lane_id >= off) { t_scan += tv; r_scan += rv; }
        }
        if (lane_id == 31) {
            s_warp_tiles[warp_id] = t_scan;
            s_warp_rows[warp_id]  = r_scan;
        }
        s_tile_start[tid] = t_scan - nt;
        s_row_start[tid]  = r_scan - cnt;
    }
    __syncthreads();

    if (tid < kE) {
        int t_off = 0, r_off = 0;
        for (int w = 0; w < warp_id; ++w) {
            t_off += s_warp_tiles[w];
            r_off += s_warp_rows[w];
        }
        int ts = s_tile_start[tid] + t_off;
        int rs = s_row_start[tid] + r_off;
        s_tile_start[tid] = ts;
        s_row_start[tid]  = rs;
        if (tid < num_local) {
            int cnt = __popc(s_mask[tid]);
            int nt = (cnt + TILE - 1) / TILE;
            int end_row = ts * TILE + cnt;
            for (int m = 0; m < nt; ++m) {
                int tile_idx = ts + m;
                Tiles[tile_idx] = tid;
                int lim = (tile_idx + 1) * TILE;
                Tiles[max_ctas + tile_idx] = (lim < end_row) ? lim : end_row;
            }
        }
        if (tid == 0) {
            int tot_t = s_warp_tiles[0] + s_warp_tiles[1] + s_warp_tiles[2] + s_warp_tiles[3];
            int tot_r = s_warp_rows[0]  + s_warp_rows[1]  + s_warp_rows[2]  + s_warp_rows[3];
            Tiles[2 * max_ctas + 0] = tot_t;
            Tiles[2 * max_ctas + 1] = tot_t * TILE;
            Tiles[2 * max_ctas + 2] = tot_r;
        }
    }
}

template <bool USE_PDL, int TILE>
__global__ void __launch_bounds__(1024, 1)
route_plan_and_scatter_1cta_kernel(
    const float* __restrict__ Partials,
    const float* __restrict__ Bias,
    const int32_t* __restrict__ ExpertBounds,
    const bool* __restrict__ Padding,
    const int32_t* __restrict__ ActiveTokens,
    const uint64_t* __restrict__ QTmp,
    const uint8_t* __restrict__ QSTmp,
    const float* __restrict__ AmaxTmp,
    const float* __restrict__ WAmax,
    const float* __restrict__ WDenominator,
    int32_t* __restrict__ Src2Dst,
    float* __restrict__ Gammas,
    int32_t* __restrict__ Rows,
    int32_t* __restrict__ Tiles,
    uint64_t* __restrict__ QValues,
    uint8_t* __restrict__ QScales,
    float* __restrict__ QRowScales,
    int T,
    float route_scale,
    int num_local,
    int max_ctas
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    __shared__ __align__(16) float s_bias[kE];
    __shared__ float s_wamax[kE];
    __shared__ __align__(16) uint32_t s_mask[kE];
    __shared__ int32_t s_tile_start[kE];
    __shared__ int32_t s_row_start[kE];
    __shared__ int32_t s_warp_tiles[4];
    __shared__ int32_t s_warp_rows[4];
    __shared__ int32_t s_local[32][kTopK];
    __shared__ float s_weights[32][kTopK];
    __shared__ int32_t s_lo, s_hi, s_active_t;
    __shared__ float s_rcp_denom;

    if (tid < kE) {
        s_bias[tid] = __ldg(Bias + tid);
        s_mask[tid] = 0u;
        if (tid < num_local) s_wamax[tid] = __ldg(WAmax + tid);
    }
    if (tid == 0) {
        s_lo = __ldg(ExpertBounds);
        s_hi = __ldg(ExpertBounds + 1);
        s_active_t = (ActiveTokens != nullptr) ? ActiveTokens[0] : 65536;
        s_rcp_denom = __frcp_rn(__fmul_rn(1536.0f, __ldg(WDenominator)));
    }
    __syncthreads();

    if constexpr (USE_PDL) {
        pdl_wait();
        if (tid == 0) pdl_trigger();
    }

    const int lo = s_lo, hi = s_hi, active_t = s_active_t;
    if (warp_id < T) {
        select_token_warp(
            Partials, s_bias, Padding, warp_id, T, lo, hi, active_t, route_scale, lane_id,
            s_local[warp_id], s_weights[warp_id], s_mask
        );
    }
    __syncthreads();

    plan_tiles_128<TILE>(
        s_mask, s_tile_start, s_row_start, s_warp_tiles, s_warp_rows,
        Tiles, num_local, max_ctas, tid, warp_id, lane_id
    );
    __syncthreads();

    const float rcp_denom = s_rcp_denom;
    if (warp_id < T) {
        const int t = warp_id;
        const uint32_t below_mask = (1u << t) - 1u;
        const float amax = AmaxTmp[t];
        int dst[kTopK];
        #pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            int le = s_local[t][k];
            if (le >= 0) {
                int rank = __popc(s_mask[le] & below_mask);
                int d = s_tile_start[le] * TILE + rank;
                dst[k] = d;
                if (lane_id == k) {
                    Src2Dst[t * kTopK + k] = d;
                    Gammas[d] = s_weights[t][k];
                    Rows[s_row_start[le] + rank] = d;
                    QRowScales[d] = __fmul_rn(__fmul_rn(amax, s_wamax[le]), rcp_denom);
                }
            } else {
                dst[k] = -1;
                if (lane_id == k) Src2Dst[t * kTopK + k] = -1;
            }
        }
        const uint64_t* qt_row = QTmp + (int64_t)t * kBlocksPerRow;
        const uint8_t* qst_row = QSTmp + (int64_t)t * kBlocksPerRow;
        uint64_t qv[5];
        uint8_t  qs[5];
        #pragma unroll
        for (int s = 0; s < 5; ++s) {
            int b = s * 32 + lane_id;
            if (b < kBlocksPerRow) { qv[s] = qt_row[b]; qs[s] = qst_row[b]; }
        }
        #pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            int d = dst[k];
            if (d >= 0) {
                uint64_t* dst_v = QValues + (int64_t)d * kBlocksPerRow;
                #pragma unroll
                for (int s = 0; s < 5; ++s) {
                    int b = s * 32 + lane_id;
                    if (b < kBlocksPerRow) {
                        dst_v[b] = qv[s];
                        QScales[r8c4_offset(d, b, kBlocksPerRow)] = qs[s];
                    }
                }
            }
        }
    }
}

// ============================================================================
// 3-KERNEL PATH:
//   K1: 48 CTAs (32 or 64 threads) — 4-deep LDG.256 router K-group GEMM
//   K2: 1 CTA (256 threads = 8 warps) — top-8 + bitmask tile plan
//   K3: T CTAs (160 threads) — LDG.256 quantize (BEFORE pdl_wait!) + scatter
// ============================================================================
template <bool USE_PDL, bool HI_ROWS>
__global__ void __launch_bounds__(HI_ROWS ? 64 : 32, 8)
route_kgroup_only_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ GateWeight,
    float* __restrict__ Partials,
    int T
) {
    const int bid = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int n_tile = bid & 15;
    const int g = bid >> 4;
    run_kgroup_warp_v8<USE_PDL, true>(
        X, GateWeight, Partials, n_tile, g, warp_id * 16, T, lane_id, (warp_id == 0)
    );
}

template <bool USE_PDL, int TILE>
__global__ void __launch_bounds__(1024, 1)
route_plan_only_1cta_kernel(
    const float* __restrict__ Partials,
    const float* __restrict__ Bias,
    const int32_t* __restrict__ ExpertBounds,
    const bool* __restrict__ Padding,
    const int32_t* __restrict__ ActiveTokens,
    int32_t* __restrict__ Src2Dst,
    int32_t* __restrict__ LocalIds,
    float* __restrict__ Gammas,
    int32_t* __restrict__ Rows,
    int32_t* __restrict__ Tiles,
    int T,
    float route_scale,
    int num_local,
    int max_ctas
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    // Trigger K3 (quantize X) immediately! Because K1 triggered K2 AFTER K1's pdl_wait,
    // X is already 100% ready, so K3 quantizes X concurrently with K1+K2 and waits at K3's pdl_wait!
    if constexpr (USE_PDL) {
        if (tid == 0) pdl_trigger();
    }

    __shared__ __align__(16) float s_bias[kE];
    __shared__ __align__(16) uint32_t s_mask[kE];
    __shared__ int32_t s_tile_start[kE];
    __shared__ int32_t s_row_start[kE];
    __shared__ int32_t s_warp_tiles[4];
    __shared__ int32_t s_warp_rows[4];
    __shared__ int32_t s_local[32][kTopK];
    __shared__ float s_weights[32][kTopK];
    __shared__ int32_t s_lo, s_hi, s_active_t;

    // Vectorized 128-bit preload of Bias & zeroing of s_mask BEFORE pdl_wait!
    if (tid < 32) {
        *reinterpret_cast<float4*>(s_bias + (tid << 2)) =
            __ldg(reinterpret_cast<const float4*>(Bias) + tid);
        *reinterpret_cast<uint4*>(s_mask + (tid << 2)) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid == 0) {
        s_lo = __ldg(ExpertBounds);
        s_hi = __ldg(ExpertBounds + 1);
    }
    __syncthreads();

    if constexpr (USE_PDL) {
        pdl_wait();
    }

    const int lo = s_lo, hi = s_hi;
    if (warp_id < T) {
        int active_t = (ActiveTokens != nullptr)
            ? __shfl_sync(0xFFFFFFFF, (lane_id == 0) ? ld_cg_i32(ActiveTokens) : 0, 0)
            : 65536;
        select_token_warp(
            Partials, s_bias, Padding, warp_id, T, lo, hi, active_t, route_scale, lane_id,
            s_local[warp_id], s_weights[warp_id], s_mask
        );
    }
    __syncthreads();

    plan_tiles_128<TILE>(
        s_mask, s_tile_start, s_row_start, s_warp_tiles, s_warp_rows,
        Tiles, num_local, max_ctas, tid, warp_id, lane_id
    );
    __syncthreads();

    // Up to 256 threads write T * 8 <= 256 slots in ONE coalesced step!
    if (tid < T * kTopK) {
        int t = tid >> 3;
        int k = tid & 7;
        int le = s_local[t][k];
        LocalIds[tid] = le;
        if (le >= 0) {
            int rank = __popc(s_mask[le] & ((1u << t) - 1u));
            int d = s_tile_start[le] * TILE + rank;
            Src2Dst[tid] = d;
            Gammas[d] = s_weights[t][k];
            Rows[s_row_start[le] + rank] = d;
        } else {
            Src2Dst[tid] = -1;
        }
    }
}

template <bool USE_PDL, bool ERR_FMA>
__global__ void __launch_bounds__(160, 4)
route_quant_scatter_tcta_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ Src2Dst,
    const int32_t* __restrict__ LocalIds,
    const float* __restrict__ WAmax,
    const float* __restrict__ WDenominator,
    uint64_t* __restrict__ QValues,
    uint8_t* __restrict__ QScales,
    float* __restrict__ QRowScales
) {
    const int token = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    __shared__ float smem_max[5];
    float x[16];
    float bmax = 0.0f;
    if (tid < kBlocksPerRow) {
        const uint32_t* x_ptr = reinterpret_cast<const uint32_t*>(
            X + (int64_t)token * kH + tid * 16
        );
        u32x8 v = ld_a_v8_l2el(x_ptr);
        uint32_t words[8] = {v.r0, v.r1, v.r2, v.r3, v.r4, v.r5, v.r6, v.r7};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float f0 = __uint_as_float(words[i] << 16);
            float f1 = __uint_as_float(words[i] & 0xFFFF0000u);
            x[2 * i]     = f0;
            x[2 * i + 1] = f1;
            bmax = fmaxf(bmax, fabsf(f0));
            bmax = fmaxf(bmax, fabsf(f1));
        }
    }
    float wmax = bmax;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFF, wmax, off));
    }
    if (lane_id == 0) smem_max[warp_id] = wmax;
    __syncthreads();

    float amax = fmaxf(fmaxf(smem_max[0], smem_max[1]),
                       fmaxf(smem_max[2], fmaxf(smem_max[3], smem_max[4])));
    uint64_t qpack = 0ull;
    uint8_t qscale = 0;
    if (tid < kBlocksPerRow) {
        float enc_s = fminf(__fdiv_rn(1536.0f, amax), kFp32Max);
        float dec_s = __fdiv_rn(1.0f, enc_s);
        float out_s = __fmul_rn(amax, 1.0f / 1536.0f);
        quantize_block16_nvfp4<ERR_FMA>(x, bmax, enc_s, dec_s, out_s, qpack, qscale);
    }

    if constexpr (USE_PDL) {
        pdl_wait();
        if (tid == 0) pdl_trigger();
    }

    __shared__ int32_t s_dst[kTopK];
    if (tid < kTopK) {
        int d = ld_cg_i32(Src2Dst + token * kTopK + tid);
        s_dst[tid] = d;
        if (d >= 0) {
            int le = ld_cg_i32(LocalIds + token * kTopK + tid);
            float rcp_denom = __frcp_rn(__fmul_rn(1536.0f, __ldg(WDenominator)));
            QRowScales[d] = __fmul_rn(__fmul_rn(amax, __ldg(WAmax + le)), rcp_denom);
        }
    }
    __syncthreads();
    if (tid < kBlocksPerRow) {
        #pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            int d = s_dst[k];
            if (d >= 0) {
                QValues[(int64_t)d * kBlocksPerRow + tid] = qpack;
                QScales[r8c4_offset(d, tid, kBlocksPerRow)] = qscale;
            }
        }
    }
}

template <typename KernelT, typename... Args>
static inline void launch_pdl(
    KernelT kernel, dim3 grid, dim3 block, cudaStream_t stream, bool use_pdl, Args... args
) {
    if (use_pdl) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = 0;
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        cudaLaunchKernelEx(&cfg, kernel, args...);
    } else {
        kernel<<<grid, block, 0, stream>>>(args...);
    }
}

void route_nvfp4_sm120_2k(
    torch::Tensor x, torch::Tensor gate_weight, torch::Tensor bias, torch::Tensor expert_bounds,
    c10::optional<torch::Tensor> is_padding, c10::optional<torch::Tensor> active_tokens,
    torch::Tensor partials, torch::Tensor qtmp, torch::Tensor qstmp, torch::Tensor amax_tmp,
    torch::Tensor w_amax, torch::Tensor w_denom,
    torch::Tensor src2dst, torch::Tensor gammas, torch::Tensor rows, torch::Tensor tiles,
    torch::Tensor qvalues, torch::Tensor qscales, torch::Tensor qrow_scales,
    double route_scale, int64_t num_local, int64_t tile_sz, int64_t max_ctas, bool use_pdl, bool err_fma
) {
    const int T = static_cast<int>(x.size(0));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const bool* pad_ptr = is_padding.has_value() ? is_padding->data_ptr<bool>() : nullptr;
    const int32_t* act_ptr = active_tokens.has_value() ? active_tokens->data_ptr<int32_t>() : nullptr;

    auto launch_k1 = [&]<bool PDL, bool HI, bool EF>() {
        launch_pdl(
            route_kgroup_and_quant_kernel<PDL, HI, EF>,
            dim3(48 + T, 1, 1), dim3(160, 1, 1), stream, PDL,
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(gate_weight.data_ptr()),
            partials.data_ptr<float>(),
            reinterpret_cast<uint64_t*>(qtmp.data_ptr()),
            qstmp.data_ptr<uint8_t>(),
            amax_tmp.data_ptr<float>(), T
        );
    };
    const int plan_threads = (T <= 4) ? 128 : (T <= 8) ? 256 : (T <= 16) ? 512 : 1024;
    auto launch_k2 = [&]<bool PDL, int TL>() {
        launch_pdl(
            route_plan_and_scatter_1cta_kernel<PDL, TL>,
            dim3(1, 1, 1), dim3(plan_threads, 1, 1), stream, PDL,
            partials.data_ptr<float>(), bias.data_ptr<float>(), expert_bounds.data_ptr<int32_t>(),
            pad_ptr, act_ptr,
            reinterpret_cast<const uint64_t*>(qtmp.data_ptr()),
            qstmp.data_ptr<uint8_t>(), amax_tmp.data_ptr<float>(),
            w_amax.data_ptr<float>(), w_denom.data_ptr<float>(),
            src2dst.data_ptr<int32_t>(), gammas.data_ptr<float>(),
            rows.data_ptr<int32_t>(), tiles.data_ptr<int32_t>(),
            reinterpret_cast<uint64_t*>(qvalues.data_ptr()),
            reinterpret_cast<uint8_t*>(qscales.data_ptr()),
            qrow_scales.data_ptr<float>(),
            T, static_cast<float>(route_scale), static_cast<int>(num_local), static_cast<int>(max_ctas)
        );
    };
    auto run_2k = [&]<bool PDL, bool EF>() {
        if (T > 16) launch_k1.template operator()<PDL, true, EF>();
        else        launch_k1.template operator()<PDL, false, EF>();
        if (tile_sz == 8) launch_k2.template operator()<PDL, 8>();
        else              launch_k2.template operator()<PDL, 16>();
    };
    if (use_pdl) {
        if (err_fma) run_2k.template operator()<true, true>();
        else         run_2k.template operator()<true, false>();
    } else {
        if (err_fma) run_2k.template operator()<false, true>();
        else         run_2k.template operator()<false, false>();
    }
}

void route_nvfp4_sm120_3k(
    torch::Tensor x, torch::Tensor gate_weight, torch::Tensor bias, torch::Tensor expert_bounds,
    c10::optional<torch::Tensor> is_padding, c10::optional<torch::Tensor> active_tokens,
    torch::Tensor partials, torch::Tensor local_ids,
    torch::Tensor w_amax, torch::Tensor w_denom,
    torch::Tensor src2dst, torch::Tensor gammas, torch::Tensor rows, torch::Tensor tiles,
    torch::Tensor qvalues, torch::Tensor qscales, torch::Tensor qrow_scales,
    double route_scale, int64_t num_local, int64_t tile_sz, int64_t max_ctas, bool use_pdl, bool err_fma
) {
    const int T = static_cast<int>(x.size(0));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const bool* pad_ptr = is_padding.has_value() ? is_padding->data_ptr<bool>() : nullptr;
    const int32_t* act_ptr = active_tokens.has_value() ? active_tokens->data_ptr<int32_t>() : nullptr;

    auto run_all = [&]<bool PDL, bool EF>() {
        if (T > 16) {
            launch_pdl(route_kgroup_only_kernel<PDL, true>, dim3(48, 1, 1), dim3(64, 1, 1), stream, PDL,
                       reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                       reinterpret_cast<const __nv_bfloat16*>(gate_weight.data_ptr()),
                       partials.data_ptr<float>(), T);
        } else {
            launch_pdl(route_kgroup_only_kernel<PDL, false>, dim3(48, 1, 1), dim3(32, 1, 1), stream, PDL,
                       reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                       reinterpret_cast<const __nv_bfloat16*>(gate_weight.data_ptr()),
                       partials.data_ptr<float>(), T);
        }
        const int plan_threads = (T <= 4) ? 128 : (T <= 8) ? 256 : (T <= 16) ? 512 : 1024;
        if (tile_sz == 8) {
            launch_pdl(route_plan_only_1cta_kernel<PDL, 8>, dim3(1, 1, 1), dim3(plan_threads, 1, 1), stream, PDL,
                       partials.data_ptr<float>(), bias.data_ptr<float>(), expert_bounds.data_ptr<int32_t>(),
                       pad_ptr, act_ptr, src2dst.data_ptr<int32_t>(), local_ids.data_ptr<int32_t>(),
                       gammas.data_ptr<float>(), rows.data_ptr<int32_t>(), tiles.data_ptr<int32_t>(),
                       T, static_cast<float>(route_scale), static_cast<int>(num_local), static_cast<int>(max_ctas));
        } else {
            launch_pdl(route_plan_only_1cta_kernel<PDL, 16>, dim3(1, 1, 1), dim3(plan_threads, 1, 1), stream, PDL,
                       partials.data_ptr<float>(), bias.data_ptr<float>(), expert_bounds.data_ptr<int32_t>(),
                       pad_ptr, act_ptr, src2dst.data_ptr<int32_t>(), local_ids.data_ptr<int32_t>(),
                       gammas.data_ptr<float>(), rows.data_ptr<int32_t>(), tiles.data_ptr<int32_t>(),
                       T, static_cast<float>(route_scale), static_cast<int>(num_local), static_cast<int>(max_ctas));
        }
        launch_pdl(route_quant_scatter_tcta_kernel<PDL, EF>, dim3(T, 1, 1), dim3(160, 1, 1), stream, PDL,
                   reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                   src2dst.data_ptr<int32_t>(), local_ids.data_ptr<int32_t>(),
                   w_amax.data_ptr<float>(), w_denom.data_ptr<float>(),
                   reinterpret_cast<uint64_t*>(qvalues.data_ptr()),
                   reinterpret_cast<uint8_t*>(qscales.data_ptr()),
                   qrow_scales.data_ptr<float>());
    };
    if (use_pdl) {
        if (err_fma) run_all.template operator()<true, true>();
        else         run_all.template operator()<true, false>();
    } else {
        if (err_fma) run_all.template operator()<false, true>();
        else         run_all.template operator()<false, false>();
    }
}
"""

_CPP_SRC = r"""
#include <torch/extension.h>
void route_nvfp4_sm120_2k(
    torch::Tensor x, torch::Tensor gate_weight, torch::Tensor bias, torch::Tensor expert_bounds,
    c10::optional<torch::Tensor> is_padding, c10::optional<torch::Tensor> active_tokens,
    torch::Tensor partials, torch::Tensor qtmp, torch::Tensor qstmp, torch::Tensor amax_tmp,
    torch::Tensor w_amax, torch::Tensor w_denom,
    torch::Tensor src2dst, torch::Tensor gammas, torch::Tensor rows, torch::Tensor tiles,
    torch::Tensor qvalues, torch::Tensor qscales, torch::Tensor qrow_scales,
    double route_scale, int64_t num_local, int64_t tile_sz, int64_t max_ctas, bool use_pdl, bool err_fma
);
void route_nvfp4_sm120_3k(
    torch::Tensor x, torch::Tensor gate_weight, torch::Tensor bias, torch::Tensor expert_bounds,
    c10::optional<torch::Tensor> is_padding, c10::optional<torch::Tensor> active_tokens,
    torch::Tensor partials, torch::Tensor local_ids,
    torch::Tensor w_amax, torch::Tensor w_denom,
    torch::Tensor src2dst, torch::Tensor gammas, torch::Tensor rows, torch::Tensor tiles,
    torch::Tensor qvalues, torch::Tensor qscales, torch::Tensor qrow_scales,
    double route_scale, int64_t num_local, int64_t tile_sz, int64_t max_ctas, bool use_pdl, bool err_fma
);
"""

_E22_ROUTE_CUDA_ERR_FMA = os.environ.get("E22_ROUTE_CUDA_ERR_FMA", "1") == "1"


@functools.cache
def _load_ext():
    if not torch.cuda.is_available():
        return None
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) != (12, 0):
        return None
    from torch.utils.cpp_extension import load_inline

    prev_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
    try:
        return load_inline(
            name="verifly_route_sm120_v9",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["route_nvfp4_sm120_2k", "route_nvfp4_sm120_3k"],
            extra_cuda_cflags=[
                "-O3",
                "-gencode=arch=compute_120a,code=sm_120a",
                "-diag-suppress",
                "177",
            ],
            verbose=False,
        )
    finally:
        if prev_arch is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = prev_arch


@torch.library.custom_op(
    "verifly_sm120::route_nvfp4_2k",
    mutates_args=(
        "partials", "qtmp", "qstmp", "amax_tmp",
        "src2dst", "gammas", "rows", "tiles",
        "qvalues", "qscales", "qrow_scales",
    ),
)
def _route_nvfp4_2k_op(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    bias: torch.Tensor,
    expert_bounds: torch.Tensor,
    is_padding: torch.Tensor | None,
    active_tokens: torch.Tensor | None,
    partials: torch.Tensor,
    qtmp: torch.Tensor,
    qstmp: torch.Tensor,
    amax_tmp: torch.Tensor,
    w_amax: torch.Tensor,
    w_denom: torch.Tensor,
    src2dst: torch.Tensor,
    gammas: torch.Tensor,
    rows: torch.Tensor,
    tiles: torch.Tensor,
    qvalues: torch.Tensor,
    qscales: torch.Tensor,
    qrow_scales: torch.Tensor,
    route_scale: float,
    num_local: int,
    tile_sz: int,
    max_ctas: int,
    use_pdl: bool,
    err_fma: bool,
) -> None:
    ext = _load_ext()
    assert ext is not None, "verifly_route_sm120_v7 unavailable on this GPU"
    ext.route_nvfp4_sm120_2k(
        x, gate_weight, bias, expert_bounds, is_padding, active_tokens,
        partials, qtmp, qstmp, amax_tmp, w_amax, w_denom,
        src2dst, gammas, rows, tiles, qvalues, qscales, qrow_scales,
        route_scale, num_local, tile_sz, max_ctas, use_pdl, err_fma,
    )


@_route_nvfp4_2k_op.register_fake
def _route_nvfp4_2k_fake(
    x, gate_weight, bias, expert_bounds, is_padding, active_tokens,
    partials, qtmp, qstmp, amax_tmp, w_amax, w_denom,
    src2dst, gammas, rows, tiles, qvalues, qscales, qrow_scales,
    route_scale, num_local, tile_sz, max_ctas, use_pdl, err_fma,
) -> None:
    return None


@torch.library.custom_op(
    "verifly_sm120::route_nvfp4_3k",
    mutates_args=(
        "partials", "local_ids",
        "src2dst", "gammas", "rows", "tiles",
        "qvalues", "qscales", "qrow_scales",
    ),
)
def _route_nvfp4_3k_op(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    bias: torch.Tensor,
    expert_bounds: torch.Tensor,
    is_padding: torch.Tensor | None,
    active_tokens: torch.Tensor | None,
    partials: torch.Tensor,
    local_ids: torch.Tensor,
    w_amax: torch.Tensor,
    w_denom: torch.Tensor,
    src2dst: torch.Tensor,
    gammas: torch.Tensor,
    rows: torch.Tensor,
    tiles: torch.Tensor,
    qvalues: torch.Tensor,
    qscales: torch.Tensor,
    qrow_scales: torch.Tensor,
    route_scale: float,
    num_local: int,
    tile_sz: int,
    max_ctas: int,
    use_pdl: bool,
    err_fma: bool,
) -> None:
    ext = _load_ext()
    assert ext is not None, "verifly_route_sm120_v7 unavailable on this GPU"
    ext.route_nvfp4_sm120_3k(
        x, gate_weight, bias, expert_bounds, is_padding, active_tokens,
        partials, local_ids, w_amax, w_denom,
        src2dst, gammas, rows, tiles, qvalues, qscales, qrow_scales,
        route_scale, num_local, tile_sz, max_ctas, use_pdl, err_fma,
    )


@_route_nvfp4_3k_op.register_fake
def _route_nvfp4_3k_fake(
    x, gate_weight, bias, expert_bounds, is_padding, active_tokens,
    partials, local_ids, w_amax, w_denom,
    src2dst, gammas, rows, tiles, qvalues, qscales, qrow_scales,
    route_scale, num_local, tile_sz, max_ctas, use_pdl, err_fma,
) -> None:
    return None


def route_cuda_nvfp4(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    bias: torch.Tensor,
    expert_bounds: torch.Tensor,
    is_padding: torch.Tensor | None,
    active_tokens: torch.Tensor | None,
    w_amax: torch.Tensor,
    w_denom: torch.Tensor,
    src2dst: torch.Tensor,
    gammas: torch.Tensor,
    routed: torch.Tensor,
    tiles: torch.Tensor,
    qvalues: torch.Tensor,
    qscales: torch.Tensor,
    qrow_scales: torch.Tensor,
    route_scale: float,
    num_local: int,
    tile_sz: int,
    max_ctas: int,
    mode: str = "3k",
    use_pdl: bool = True,
    err_fma: bool | None = None,
) -> bool:
    """Run non-cooperative sm_120a CUDA MoE routing for 1 <= T <= 32, H=2304, E=128, topk=8."""
    tokens, hidden = x.shape
    if (
        tokens <= 0
        or tokens > 32
        or hidden != 2304
        or gate_weight.shape != (128, 2304)
        or x.dtype != torch.bfloat16
        or gate_weight.dtype != torch.bfloat16
        or tile_sz not in (8, 16)
        or num_local > 128
    ):
        return False
    if _load_ext() is None:
        return False

    device = x.device
    use_ef = _E22_ROUTE_CUDA_ERR_FMA if err_fma is None else err_fma
    partials = torch.empty((3, tokens, 128), dtype=torch.float32, device=device)
    if mode == "3k":
        local_ids = torch.empty(tokens * 8, dtype=torch.int32, device=device)
        _route_nvfp4_3k_op(
            x, gate_weight, bias, expert_bounds, is_padding, active_tokens,
            partials, local_ids, w_amax, w_denom,
            src2dst, gammas, routed, tiles, qvalues, qscales, qrow_scales,
            float(route_scale), int(num_local), int(tile_sz), int(max_ctas),
            bool(use_pdl), bool(use_ef),
        )
    else:
        qtmp = torch.empty((tokens, 144), dtype=torch.int64, device=device)
        qstmp = torch.empty((tokens, 144), dtype=torch.uint8, device=device)
        amax_tmp = torch.empty(tokens, dtype=torch.float32, device=device)
        _route_nvfp4_2k_op(
            x, gate_weight, bias, expert_bounds, is_padding, active_tokens,
            partials, qtmp, qstmp, amax_tmp, w_amax, w_denom,
            src2dst, gammas, routed, tiles, qvalues, qscales, qrow_scales,
            float(route_scale), int(num_local), int(tile_sz), int(max_ctas),
            bool(use_pdl), bool(use_ef),
        )
    return True
