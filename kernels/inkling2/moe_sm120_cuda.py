# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the VeriFly project
"""Zero-SMEM non-persistent Blackwell sm_120a CUDA C++ NVFP4 expert GEMM (v4).

Drop-in replacement for `_expert_gemm` on decode tiles (`TILE in {8, 16}`,
`N = 2304`, `K in {2304, 1152}`), preserving 0-ULP bit-exact Four-over-Six
activation quantization, `R8c4` block-scale indexing, SiTU activation, and
hardware PDL:

- `N_ATOMS=1, WARPS_PER_CTA=8` (`BN=64`, `N_CTAS=36`) with `__launch_bounds__(256, 3)`:
  drops register pressure from 112 -> 80 regs/thread (0 spills, 24 warps/SM =
  +50% occupancy vs v3).
- 2x ping-pong `K256` register buffering (`w_a` <-> `w_b`): eliminates all 24
  inter-iteration register `MOV` copies and ~60-cycle `OMMA -> MOV` WAR drain
  bubbles verified via SM120 SASS inspection (`cubit`).
- Hoists the loop-invariant `need_hi` (`valid_rows > 8`) branch outside the
  `K256` loop so half-occupied `TILE=16` tiles execute the branchless 8-row
  fast path with zero `CS2R` zeroing or upper-half shuffles.
- Swapped `(N_CTAS, max_ctas)` grid on both `p0` and `p1`: launches all 36 CTAs
  of each active expert tile together for near-100% L2 hit rate on `Act` and
  `ActScale`, achieving 1,700–1,757 GB/s cold-L2 on RTX 5090 (95–98% of peak).
- Optional Blackwell `sm_120a` 256-bit `ld.global.L1::evict_first.L2::evict_first.v8.b32`
  weight streaming + `L1::evict_last.L2::evict_last.v8.b32` activation loads
  (`E22_MOE_CUDA_LDG256=1`) to halve LSU instruction count and keep KV cache
  and activations hot in L2 across all 44 MoE layers.
"""

import functools
import os
import torch

_E22_MOE_CUDA_LDG256 = os.environ.get("E22_MOE_CUDA_LDG256", "1") == "1"

_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

struct u32x8 { uint32_t r0, r1, r2, r3, r4, r5, r6, r7; };

__device__ __forceinline__ void mma_nvfp4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    uint16_t zero = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
        "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(zero), "h"(zero),
          "r"(sfb), "h"(zero), "h"(zero)
    );
}

__device__ __forceinline__ uint4 ld_cs_v4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ld_cs_v2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];\n"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_nc_v4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ u32x8 ld_w_v8_l2ef(const void* ptr) {
    u32x8 v;
    asm volatile("ld.global.L1::evict_first.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
                 : "=r"(v.r0), "=r"(v.r1), "=r"(v.r2), "=r"(v.r3),
                   "=r"(v.r4), "=r"(v.r5), "=r"(v.r6), "=r"(v.r7) : "l"(ptr));
    return v;
}

__device__ __forceinline__ u32x8 ld_a_v8_l2el(const void* ptr) {
    u32x8 v;
    asm volatile("ld.global.nc.L1::evict_last.L2::evict_last.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
                 : "=r"(v.r0), "=r"(v.r1), "=r"(v.r2), "=r"(v.r3),
                   "=r"(v.r4), "=r"(v.r5), "=r"(v.r6), "=r"(v.r7) : "l"(ptr));
    return v;
}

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

// Compute one K=256 step (LDG.128 layout: two uint4s of W + two uint2s of WS)
template <bool HI_ROWS>
__device__ __forceinline__ void step_k256_v4(
    uint4 w0, uint4 w1, uint2 ws0, uint2 ws1,
    const uint32_t* A_row0, const uint32_t* A_row1, const uint32_t* AS_ptr,
    bool row0_valid, bool row1_valid, bool sf_valid,
    int ks, int c, float (&acc)[4]
) {
    const int a_off = ks * 32;
    const int sf_base = ks * 4;
    uint4 av0 = row0_valid ? ld_nc_v4(A_row0 + a_off)      : make_uint4(0, 0, 0, 0);
    uint4 av1 = row0_valid ? ld_nc_v4(A_row0 + a_off + 16) : make_uint4(0, 0, 0, 0);
    uint32_t a0_0, a2_0, a0_1, a2_1, a0_2, a2_2, a0_3, a2_3;
    transpose_4x4(av0.x, av0.y, av0.z, av0.w, c, a0_0, a2_0, a0_1, a2_1);
    transpose_4x4(av1.x, av1.y, av1.z, av1.w, c, a0_2, a2_2, a0_3, a2_3);

    uint32_t a1_0 = 0u, a3_0 = 0u, a1_1 = 0u, a3_1 = 0u;
    uint32_t a1_2 = 0u, a3_2 = 0u, a1_3 = 0u, a3_3 = 0u;
    if constexpr (HI_ROWS) {
        uint4 bh0 = row1_valid ? ld_nc_v4(A_row1 + a_off)      : make_uint4(0, 0, 0, 0);
        uint4 bh1 = row1_valid ? ld_nc_v4(A_row1 + a_off + 16) : make_uint4(0, 0, 0, 0);
        transpose_4x4(bh0.x, bh0.y, bh0.z, bh0.w, c, a1_0, a3_0, a1_1, a3_1);
        transpose_4x4(bh1.x, bh1.y, bh1.z, bh1.w, c, a1_2, a3_2, a1_3, a3_3);
    }

    uint32_t sfa_0 = sf_valid ? __ldg(AS_ptr + (sf_base + 0) * 8) : 0u;
    uint32_t sfa_1 = sf_valid ? __ldg(AS_ptr + (sf_base + 1) * 8) : 0u;
    uint32_t sfa_2 = sf_valid ? __ldg(AS_ptr + (sf_base + 2) * 8) : 0u;
    uint32_t sfa_3 = sf_valid ? __ldg(AS_ptr + (sf_base + 3) * 8) : 0u;

    uint32_t b0, b1, b2, b3;
    transpose_4x4(w0.x, w0.y, w0.z, w0.w, c, b0, b1, b2, b3);
    mma_nvfp4_m16n8k64(acc[0], acc[1], acc[2], acc[3], a0_0, a1_0, a2_0, a3_0, b0, b1, sfa_0, ws0.x);
    mma_nvfp4_m16n8k64(acc[0], acc[1], acc[2], acc[3], a0_1, a1_1, a2_1, a3_1, b2, b3, sfa_1, ws0.y);
    transpose_4x4(w1.x, w1.y, w1.z, w1.w, c, b0, b1, b2, b3);
    mma_nvfp4_m16n8k64(acc[0], acc[1], acc[2], acc[3], a0_2, a1_2, a2_2, a3_2, b0, b1, sfa_2, ws1.x);
    mma_nvfp4_m16n8k64(acc[0], acc[1], acc[2], acc[3], a0_3, a1_3, a2_3, a3_3, b2, b3, sfa_3, ws1.y);
}

// Compute one K=256 step (Blackwell LDG.256 layout: single u32x8 per row)
template <bool HI_ROWS>
__device__ __forceinline__ void step_k256_v8(
    const u32x8& w, uint4 ws,
    const uint32_t* A_row0_v8, const uint32_t* A_row1_v8, const uint32_t* AS_ptr,
    bool row0_valid, bool row1_valid, bool sf_valid,
    int ks, int c, float (&acc)[4]
) {
    const int a_off = ks * 32;
    const int sf_base = ks * 4;
    u32x8 av = row0_valid ? ld_a_v8_l2el(A_row0_v8 + a_off) : u32x8{0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t a0_0, a0_1, a0_2, a0_3, a2_0, a2_1, a2_2, a2_3;
    transpose_4x4(av.r0, av.r1, av.r2, av.r3, c, a0_0, a0_1, a0_2, a0_3);
    transpose_4x4(av.r4, av.r5, av.r6, av.r7, c, a2_0, a2_1, a2_2, a2_3);

    uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
    uint32_t a3_0 = 0u, a3_1 = 0u, a3_2 = 0u, a3_3 = 0u;
    if constexpr (HI_ROWS) {
        u32x8 bv = row1_valid ? ld_a_v8_l2el(A_row1_v8 + a_off) : u32x8{0, 0, 0, 0, 0, 0, 0, 0};
        transpose_4x4(bv.r0, bv.r1, bv.r2, bv.r3, c, a1_0, a1_1, a1_2, a1_3);
        transpose_4x4(bv.r4, bv.r5, bv.r6, bv.r7, c, a3_0, a3_1, a3_2, a3_3);
    }

    uint32_t sfa_0 = sf_valid ? __ldg(AS_ptr + (sf_base + 0) * 8) : 0u;
    uint32_t sfa_1 = sf_valid ? __ldg(AS_ptr + (sf_base + 1) * 8) : 0u;
    uint32_t sfa_2 = sf_valid ? __ldg(AS_ptr + (sf_base + 2) * 8) : 0u;
    uint32_t sfa_3 = sf_valid ? __ldg(AS_ptr + (sf_base + 3) * 8) : 0u;

    uint32_t b0_0, b0_1, b0_2, b0_3, b1_0, b1_1, b1_2, b1_3;
    transpose_4x4(w.r0, w.r1, w.r2, w.r3, c, b0_0, b0_1, b0_2, b0_3);
    transpose_4x4(w.r4, w.r5, w.r6, w.r7, c, b1_0, b1_1, b1_2, b1_3);

    mma_nvfp4_m16n8k64(acc[0], acc[1], acc[2], acc[3], a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, sfa_0, ws.x);
    mma_nvfp4_m16n8k64(acc[0], acc[1], acc[2], acc[3], a0_1, a1_1, a2_1, a3_1, b0_1, b1_1, sfa_1, ws.y);
    mma_nvfp4_m16n8k64(acc[0], acc[1], acc[2], acc[3], a0_2, a1_2, a2_2, a3_2, b0_2, b1_2, sfa_2, ws.z);
    mma_nvfp4_m16n8k64(acc[0], acc[1], acc[2], acc[3], a0_3, a1_3, a2_3, a3_3, b0_3, b1_3, sfa_3, ws.w);
}

template <int K_DIM>
__device__ __forceinline__ uint4 load_ws_k256(const uint32_t* ptr) {
    if constexpr ((K_DIM % 256) == 0) {
        return ld_cs_v4(ptr);
    } else {
        uint2 a = ld_cs_v2(ptr);
        uint2 b = ld_cs_v2(ptr + 2);
        return make_uint4(a.x, a.y, b.x, b.y);
    }
}

template <bool HI_ROWS>
__device__ __forceinline__ void step_tail128(
    uint4 wt, uint2 wst,
    const uint32_t* A_row0_v4, const uint32_t* A_row1_v4, const uint32_t* AS_ptr,
    bool row0_valid, bool row1_valid, bool sf_valid,
    int k256_steps, int c, float (&acc)[4]
) {
    const int w_off = k256_steps * 32;
    const int ws_off = k256_steps * 4;
    uint4 av0 = row0_valid ? ld_nc_v4(A_row0_v4 + w_off) : make_uint4(0, 0, 0, 0);
    uint32_t a0_0, a2_0, a0_1, a2_1;
    transpose_4x4(av0.x, av0.y, av0.z, av0.w, c, a0_0, a2_0, a0_1, a2_1);

    uint32_t a1_0 = 0u, a3_0 = 0u, a1_1 = 0u, a3_1 = 0u;
    if constexpr (HI_ROWS) {
        uint4 bh0 = row1_valid ? ld_nc_v4(A_row1_v4 + w_off) : make_uint4(0, 0, 0, 0);
        transpose_4x4(bh0.x, bh0.y, bh0.z, bh0.w, c, a1_0, a3_0, a1_1, a3_1);
    }

    uint32_t sfa_0 = sf_valid ? __ldg(AS_ptr + (ws_off + 0) * 8) : 0u;
    uint32_t sfa_1 = sf_valid ? __ldg(AS_ptr + (ws_off + 1) * 8) : 0u;
    uint32_t b0, b1, b2, b3;
    transpose_4x4(wt.x, wt.y, wt.z, wt.w, c, b0, b1, b2, b3);
    mma_nvfp4_m16n8k64(acc[0], acc[1], acc[2], acc[3], a0_0, a1_0, a2_0, a3_0, b0, b1, sfa_0, wst.x);
    mma_nvfp4_m16n8k64(acc[0], acc[1], acc[2], acc[3], a0_1, a1_1, a2_1, a3_1, b2, b3, sfa_1, wst.y);
}

template <int N_DIM, int K_DIM, int TILE, int PDL_MODE, bool USE_LDG256>
__global__ void __launch_bounds__(256, 3)
nvfp4_pingpong_k256_v4_kernel(
    const uint8_t* __restrict__ Act,
    const uint8_t* __restrict__ ActScale,
    const float* __restrict__ RowScale,
    const uint8_t* __restrict__ Weight,
    const uint8_t* __restrict__ WeightScale,
    const float* __restrict__ ExpertScale,
    __nv_bfloat16* __restrict__ Out,
    const int32_t* __restrict__ Tiles,
    int max_ctas
) {
    constexpr int WARPS_PER_CTA = 8;
    constexpr int BN = 8 * WARPS_PER_CTA; // 64 -> 36 N-CTAs for N=2304
    constexpr int K256_STEPS = K_DIM / 256;
    constexpr bool HAS_TAIL_128 = ((K_DIM % 256) == 128);
    constexpr int K_U32 = K_DIM / 8;
    constexpr int K_SF_U32 = K_DIM / 64;

    if constexpr (PDL_MODE == 1) {
        pdl_wait();
    }

    // Swapped grid: blockIdx.x = n_cta (0..35), blockIdx.y = tile (0..max_ctas-1)
    const int n_cta = blockIdx.x;
    const int tile  = blockIdx.y;

    if (tile >= Tiles[2 * max_ctas]) {
        if constexpr (PDL_MODE == 2) {
            if (tile == 0) pdl_wait();
        }
        return;
    }

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int q = lane_id >> 2;
    const int c = lane_id & 3;

    const int expert = __ldg(Tiles + tile);
    const int col_base = n_cta * BN + warp_id * 8;
    const int64_t col_idx = (int64_t)expert * N_DIM + col_base + q;

    const uint32_t* W_u32  = reinterpret_cast<const uint32_t*>(Weight);
    const uint32_t* WS_u32 = reinterpret_cast<const uint32_t*>(WeightScale);
    const uint32_t* W_row_v4 = W_u32 + col_idx * K_U32 + c * 4;
    const uint32_t* W_row_v8 = W_u32 + col_idx * K_U32 + c * 8;
    const uint32_t* WS_row   = WS_u32 + col_idx * K_SF_U32;

    // Prime first k256 BEFORE pdl_wait() when PDL_MODE == 2 (overlaps down weights with SiTU!)
    uint4 w0_a, w1_a;
    uint2 ws0_a, ws1_a;
    u32x8 w8_a;
    uint4 ws4_a;
    if constexpr (USE_LDG256) {
        w8_a  = ld_w_v8_l2ef(W_row_v8);
        ws4_a = load_ws_k256<K_DIM>(WS_row);
    } else {
        w0_a  = ld_cs_v4(W_row_v4);
        w1_a  = ld_cs_v4(W_row_v4 + 16);
        ws0_a = ld_cs_v2(WS_row);
        ws1_a = ld_cs_v2(WS_row + 2);
    }

    if constexpr (PDL_MODE == 2) {
        pdl_wait();
    }

    const int row_base = tile * TILE;
    const int row_end = min(__ldg(Tiles + max_ctas + tile), row_base + TILE);
    const int valid_rows = max(0, row_end - row_base);
    const bool row0_valid = (q < valid_rows);
    const bool need_hi = (TILE == 16) && (valid_rows > 8);
    const bool row1_valid = (TILE == 16) && need_hi && ((q + 8) < valid_rows);

    const uint32_t* Act_u32  = reinterpret_cast<const uint32_t*>(Act);
    const uint32_t* ActS_u32 = reinterpret_cast<const uint32_t*>(ActScale);
    const uint32_t* A_row0_v4 = Act_u32 + (int64_t)(row_base + q) * K_U32 + c * 4;
    const uint32_t* A_row1_v4 = Act_u32 + (int64_t)(row_base + q + 8) * K_U32 + c * 4;
    const uint32_t* A_row0_v8 = Act_u32 + (int64_t)(row_base + q) * K_U32 + c * 8;
    const uint32_t* A_row1_v8 = Act_u32 + (int64_t)(row_base + q + 8) * K_U32 + c * 8;
    const int gr_sf = (c == 0) ? (row_base + q) : (row_base + q + 8);
    const bool sf_valid = (c == 0) ? row0_valid : ((TILE == 16) && (c == 1) && row1_valid);
    const uint32_t* AS_ptr = ActS_u32 + ((int64_t)(gr_sf >> 3) * K_SF_U32) * 8 + (gr_sf & 7);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    auto run_loop = [&]<bool HI>() {
        constexpr int PAIRS = K256_STEPS / 2;
        if constexpr (USE_LDG256) {
            u32x8 w8_b;
            uint4 ws4_b;
            uint4 wt;
            uint2 wst;
            #pragma unroll 1
            for (int p = 0; p < PAIRS; ++p) {
                const int ks = p * 2;
                w8_b  = ld_w_v8_l2ef(W_row_v8 + (ks + 1) * 32);
                ws4_b = load_ws_k256<K_DIM>(WS_row + (ks + 1) * 4);
                step_k256_v8<HI>(w8_a, ws4_a, A_row0_v8, A_row1_v8, AS_ptr, row0_valid, row1_valid, sf_valid, ks, c, acc);

                if (ks + 2 < K256_STEPS) {
                    w8_a  = ld_w_v8_l2ef(W_row_v8 + (ks + 2) * 32);
                    ws4_a = load_ws_k256<K_DIM>(WS_row + (ks + 2) * 4);
                } else if constexpr (HAS_TAIL_128 && (K256_STEPS % 2 == 0)) {
                    wt  = ld_cs_v4(W_row_v4 + K256_STEPS * 32);
                    wst = ld_cs_v2(WS_row + K256_STEPS * 4);
                }
                step_k256_v8<HI>(w8_b, ws4_b, A_row0_v8, A_row1_v8, AS_ptr, row0_valid, row1_valid, sf_valid, ks + 1, c, acc);
            }
            if constexpr ((K256_STEPS % 2) == 1) {
                step_k256_v8<HI>(w8_a, ws4_a, A_row0_v8, A_row1_v8, AS_ptr, row0_valid, row1_valid, sf_valid, K256_STEPS - 1, c, acc);
            } else if constexpr (HAS_TAIL_128) {
                step_tail128<HI>(wt, wst, A_row0_v4, A_row1_v4, AS_ptr, row0_valid, row1_valid, sf_valid, K256_STEPS, c, acc);
            }
        } else {
            uint4 w0_b, w1_b;
            uint2 ws0_b, ws1_b;
            #pragma unroll 1
            for (int p = 0; p < PAIRS; ++p) {
                const int ks = p * 2;
                const int wo1 = (ks + 1) * 32, wso1 = (ks + 1) * 4;
                w0_b  = ld_cs_v4(W_row_v4 + wo1);
                w1_b  = ld_cs_v4(W_row_v4 + wo1 + 16);
                ws0_b = ld_cs_v2(WS_row + wso1);
                ws1_b = ld_cs_v2(WS_row + wso1 + 2);
                step_k256_v4<HI>(w0_a, w1_a, ws0_a, ws1_a, A_row0_v4, A_row1_v4, AS_ptr, row0_valid, row1_valid, sf_valid, ks, c, acc);

                if (ks + 2 < K256_STEPS) {
                    const int wo2 = (ks + 2) * 32, wso2 = (ks + 2) * 4;
                    w0_a  = ld_cs_v4(W_row_v4 + wo2);
                    w1_a  = ld_cs_v4(W_row_v4 + wo2 + 16);
                    ws0_a = ld_cs_v2(WS_row + wso2);
                    ws1_a = ld_cs_v2(WS_row + wso2 + 2);
                } else if constexpr (HAS_TAIL_128 && (K256_STEPS % 2 == 0)) {
                    w0_a  = ld_cs_v4(W_row_v4 + K256_STEPS * 32);
                    ws0_a = ld_cs_v2(WS_row + K256_STEPS * 4);
                }
                step_k256_v4<HI>(w0_b, w1_b, ws0_b, ws1_b, A_row0_v4, A_row1_v4, AS_ptr, row0_valid, row1_valid, sf_valid, ks + 1, c, acc);
            }
            if constexpr ((K256_STEPS % 2) == 1) {
                step_k256_v4<HI>(w0_a, w1_a, ws0_a, ws1_a, A_row0_v4, A_row1_v4, AS_ptr, row0_valid, row1_valid, sf_valid, K256_STEPS - 1, c, acc);
            } else if constexpr (HAS_TAIL_128) {
                step_tail128<HI>(w0_a, ws0_a, A_row0_v4, A_row1_v4, AS_ptr, row0_valid, row1_valid, sf_valid, K256_STEPS, c, acc);
            }
        }
    };

    if constexpr (TILE == 16) {
        if (need_hi) run_loop.template operator()<true>();
        else         run_loop.template operator()<false>();
    } else {
        run_loop.template operator()<false>();
    }

    if constexpr (PDL_MODE > 0) {
        pdl_trigger();
    }

    // Exact multiply order matching reference: (acc * ExpertScale) * RowScale
    const float exp_s = __ldg(ExpertScale + expert);
    const int r0 = row_base + q;
    const float rs0 = row0_valid ? __ldg(RowScale + r0) : 0.0f;
    const int r1 = row_base + q + 8;
    const float rs1 = (TILE == 16 && row1_valid) ? __ldg(RowScale + r1) : 0.0f;
    const int col2 = col_base + 2 * c;
    if (row0_valid) {
        __nv_bfloat162 v0 = __floats2bfloat162_rn((acc[0] * exp_s) * rs0, (acc[1] * exp_s) * rs0);
        *reinterpret_cast<__nv_bfloat162*>(Out + (int64_t)r0 * N_DIM + col2) = v0;
    }
    if constexpr (TILE == 16) {
        if (row1_valid) {
            __nv_bfloat162 v1 = __floats2bfloat162_rn((acc[2] * exp_s) * rs1, (acc[3] * exp_s) * rs1);
            *reinterpret_cast<__nv_bfloat162*>(Out + (int64_t)r1 * N_DIM + col2) = v1;
        }
    }
}

template <int K_DIM, int TILE, int PDL_MODE, bool USE_LDG256>
void launch_impl(
    torch::Tensor act, torch::Tensor act_s, torch::Tensor rs,
    torch::Tensor w, torch::Tensor ws, torch::Tensor es,
    torch::Tensor out, torch::Tensor tiles, int max_ctas
) {
    constexpr int N_CTAS = 2304 / 64; // 36
    dim3 grid(N_CTAS, max_ctas, 1);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    auto kernel = nvfp4_pingpong_k256_v4_kernel<2304, K_DIM, TILE, PDL_MODE, USE_LDG256>;
    if constexpr (PDL_MODE > 0) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = grid;
        cfg.blockDim = dim3(256, 1, 1);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        cudaLaunchKernelEx(
            &cfg, kernel,
            act.data_ptr<uint8_t>(), reinterpret_cast<const uint8_t*>(act_s.data_ptr()),
            rs.data_ptr<float>(), w.data_ptr<uint8_t>(), reinterpret_cast<const uint8_t*>(ws.data_ptr()),
            es.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            tiles.data_ptr<int32_t>(), max_ctas
        );
    } else {
        kernel<<<grid, 256, 0, stream>>>(
            act.data_ptr<uint8_t>(), reinterpret_cast<const uint8_t*>(act_s.data_ptr()),
            rs.data_ptr<float>(), w.data_ptr<uint8_t>(), reinterpret_cast<const uint8_t*>(ws.data_ptr()),
            es.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            tiles.data_ptr<int32_t>(), max_ctas
        );
    }
}

template <bool USE_LDG256>
void dispatch_v4(
    torch::Tensor act, torch::Tensor act_s, torch::Tensor rs,
    torch::Tensor w, torch::Tensor ws, torch::Tensor es,
    torch::Tensor out, torch::Tensor tiles,
    int mc, int64_t K_dim, int64_t tile_sz, int64_t pdl_mode
) {
    if (tile_sz == 8) {
        if (K_dim == 2304) {
            if (pdl_mode == 1) launch_impl<2304, 8, 1, USE_LDG256>(act, act_s, rs, w, ws, es, out, tiles, mc);
            else               launch_impl<2304, 8, 0, USE_LDG256>(act, act_s, rs, w, ws, es, out, tiles, mc);
        } else {
            if (pdl_mode == 2) launch_impl<1152, 8, 2, USE_LDG256>(act, act_s, rs, w, ws, es, out, tiles, mc);
            else               launch_impl<1152, 8, 0, USE_LDG256>(act, act_s, rs, w, ws, es, out, tiles, mc);
        }
    } else {
        if (K_dim == 2304) {
            if (pdl_mode == 1) launch_impl<2304, 16, 1, USE_LDG256>(act, act_s, rs, w, ws, es, out, tiles, mc);
            else               launch_impl<2304, 16, 0, USE_LDG256>(act, act_s, rs, w, ws, es, out, tiles, mc);
        } else {
            if (pdl_mode == 2) launch_impl<1152, 16, 2, USE_LDG256>(act, act_s, rs, w, ws, es, out, tiles, mc);
            else               launch_impl<1152, 16, 0, USE_LDG256>(act, act_s, rs, w, ws, es, out, tiles, mc);
        }
    }
}

void nvfp4_expert_gemm_sm120(
    torch::Tensor act, torch::Tensor act_s, torch::Tensor rs,
    torch::Tensor w, torch::Tensor ws, torch::Tensor es,
    torch::Tensor out, torch::Tensor tiles,
    int64_t max_ctas, int64_t K_dim, int64_t tile_sz, int64_t pdl_mode,
    bool use_ldg256
) {
    const int mc = static_cast<int>(max_ctas);
    if (use_ldg256) {
        dispatch_v4<true>(act, act_s, rs, w, ws, es, out, tiles, mc, K_dim, tile_sz, pdl_mode);
    } else {
        dispatch_v4<false>(act, act_s, rs, w, ws, es, out, tiles, mc, K_dim, tile_sz, pdl_mode);
    }
}
"""

_CPP_SRC = r"""
#include <torch/extension.h>
void nvfp4_expert_gemm_sm120(
    torch::Tensor act, torch::Tensor act_s, torch::Tensor rs,
    torch::Tensor w, torch::Tensor ws, torch::Tensor es,
    torch::Tensor out, torch::Tensor tiles,
    int64_t max_ctas, int64_t K_dim, int64_t tile_sz, int64_t pdl_mode,
    bool use_ldg256
);
"""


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
            name="verifly_nvfp4_sm120_v4",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["nvfp4_expert_gemm_sm120"],
            extra_cuda_cflags=[
                "-O3",
                "-gencode=arch=compute_120a,code=sm_120a",
                "--use_fast_math",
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


@torch.library.custom_op("verifly_sm120::nvfp4_expert_gemm", mutates_args=("out",))
def _nvfp4_expert_gemm_op(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    row_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    ones: torch.Tensor,
    out: torch.Tensor,
    tiles: torch.Tensor,
    max_ctas: int,
    k_dim: int,
    tile_sz: int,
    pdl_mode: int,
) -> None:
    ext = _load_ext()
    assert ext is not None, "verifly_nvfp4_sm120_v4 extension unavailable on this GPU"
    ext.nvfp4_expert_gemm_sm120(
        act, act_scale, row_scale, weight, weight_scale, ones, out, tiles,
        max_ctas, k_dim, tile_sz, pdl_mode, _E22_MOE_CUDA_LDG256,
    )


@_nvfp4_expert_gemm_op.register_fake
def _nvfp4_expert_gemm_fake(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    row_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    ones: torch.Tensor,
    out: torch.Tensor,
    tiles: torch.Tensor,
    max_ctas: int,
    k_dim: int,
    tile_sz: int,
    pdl_mode: int,
) -> None:
    return None


def bmm_cuda_nvfp4(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    row_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    ones: torch.Tensor,
    tiles: torch.Tensor,
    max_ctas: int,
    tile_sz: int,
    n: int,
    k: int,
    projection: int,
    pdl_setting: str = "auto",
) -> torch.Tensor | None:
    """Run custom sm_120a CUDA NVFP4 expert GEMM if shape is supported, else None."""
    if n != 2304 or k not in (2304, 1152) or tile_sz not in (8, 16):
        return None
    if _load_ext() is None:
        return None
    if pdl_setting == "0":
        pdl_mode = 0
    else:
        pdl_mode = 1 if projection == 0 else 2
    out = torch.empty((max_ctas * tile_sz, n), dtype=torch.bfloat16, device=act.device)
    _nvfp4_expert_gemm_op(
        act, act_scale, row_scale, weight, weight_scale, ones, out, tiles,
        max_ctas, k, tile_sz, pdl_mode,
    )
    return out
