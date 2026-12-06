# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the VeriFly project
"""Zero-SMEM non-persistent Blackwell sm_120a CUDA C++ NVFP4 expert GEMM.

Drop-in replacement for `_expert_gemm` on decode tiles (`TILE in {8, 16}`,
`N = 2304`, `K in {2304, 1152}`), preserving exact Four-over-Six activation
quantization, `R8c4` block-scale indexing, SiTU activation, and hardware PDL:

- Streams NVFP4 weights via 128-bit `ld.global.cs.v4.u32` (128 contiguous
  bytes/row per `k256` step, cache-streaming so `Act` + `ActScale` stay hot in L1).
- Transposes 4x4 weight fragments directly in warp registers via 4
  `__shfl_xor_sync` instructions into native Blackwell `sm_120a` QMMA
  (`mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`).
- Reads `R8c4` activation block scales directly as aligned `uint32_t` words
  (`((gr >> 3) * (K / 64) + kg) * 8 + (gr & 7)`).
- Non-persistent `(max_ctas, N_CTAS)` (p0) and swapped `(N_CTAS, max_ctas)` (p1)
  grids: zero shared memory, zero `__syncthreads()`, zero modulo tail imbalance
  across dynamic active-expert counts, and instant SM release for PDL overlap
  (`cudaLaunchAttributeProgrammaticStreamSerialization` + `griddepcontrol`).
"""

import functools
import os
import torch

_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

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

__device__ __forceinline__ void transpose_4x4_k128(
    uint4 v, int c,
    uint32_t& x0, uint32_t& x1,
    uint32_t& x2, uint32_t& x3
) {
    const int p1 = c & 1;
    const int p2 = (c >> 1) & 1;
    uint32_t s0 = __shfl_xor_sync(0xFFFFFFFF, p1 ? v.x : v.y, 1);
    uint32_t s1 = __shfl_xor_sync(0xFFFFFFFF, p1 ? v.z : v.w, 1);
    uint32_t a0 = p1 ? s0 : v.x;
    uint32_t a1 = p1 ? v.y : s0;
    uint32_t a2 = p1 ? s1 : v.z;
    uint32_t a3 = p1 ? v.w : s1;
    uint32_t t0 = __shfl_xor_sync(0xFFFFFFFF, p2 ? a0 : a2, 2);
    uint32_t t1 = __shfl_xor_sync(0xFFFFFFFF, p2 ? a1 : a3, 2);
    x0 = p2 ? t0 : a0;
    x1 = p2 ? t1 : a1;
    x2 = p2 ? a2 : t0;
    x3 = p2 ? a3 : t1;
}

template <int N_DIM, int K_DIM, int TILE, int N_ATOMS, int WARPS_PER_CTA, int PDL_MODE, bool SWAP_GRID>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32)
nvfp4_nonpers_k256_kernel(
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
    constexpr int WARP_N = N_ATOMS * 8;
    constexpr int BN = WARP_N * WARPS_PER_CTA;
    constexpr int K256_STEPS = K_DIM / 256;
    constexpr bool HAS_TAIL_128 = ((K_DIM % 256) == 128);
    constexpr int K_U32 = K_DIM / 8;
    constexpr int K_SF_U32 = K_DIM / 64;

    if constexpr (PDL_MODE == 1) {
        pdl_wait();
    }

    const int tile  = SWAP_GRID ? blockIdx.y : blockIdx.x;
    const int n_cta = SWAP_GRID ? blockIdx.x : blockIdx.y;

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
    const int col_base = n_cta * BN + warp_id * WARP_N;

    const uint32_t* W_u32  = reinterpret_cast<const uint32_t*>(Weight);
    const uint32_t* WS_u32 = reinterpret_cast<const uint32_t*>(WeightScale);
    const uint32_t* W_rows[N_ATOMS];
    const uint32_t* WS_rows[N_ATOMS];
    #pragma unroll
    for (int na = 0; na < N_ATOMS; ++na) {
        int64_t col_idx = (int64_t)expert * N_DIM + col_base + na * 8 + q;
        W_rows[na]  = W_u32  + col_idx * K_U32 + c * 4;
        WS_rows[na] = WS_u32 + col_idx * K_SF_U32;
    }

    // Prime first k256 (when PDL_MODE == 2, runs BEFORE pdl_wait(), overlapping down weights with SiTU)
    uint4 w0_cur[N_ATOMS], w1_cur[N_ATOMS];
    uint2 ws0_cur[N_ATOMS], ws1_cur[N_ATOMS];
    #pragma unroll
    for (int na = 0; na < N_ATOMS; ++na) {
        w0_cur[na]  = ld_cs_v4(W_rows[na]);
        w1_cur[na]  = ld_cs_v4(W_rows[na] + 16);
        ws0_cur[na] = ld_cs_v2(WS_rows[na]);
        ws1_cur[na] = ld_cs_v2(WS_rows[na] + 2);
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
    const uint32_t* A_row0 = Act_u32 + (int64_t)(row_base + q) * K_U32 + c * 4;
    const uint32_t* A_row1 = Act_u32 + (int64_t)(row_base + q + 8) * K_U32 + c * 4;
    const int gr_sf = (c == 0) ? (row_base + q) : (row_base + q + 8);
    const bool sf_valid = (c == 0) ? row0_valid : ((TILE == 16) && (c == 1) && row1_valid);
    const uint32_t* AS_ptr = ActS_u32 + ((int64_t)(gr_sf >> 3) * K_SF_U32) * 8 + (gr_sf & 7);

    float acc[N_ATOMS][4];
    #pragma unroll
    for (int na = 0; na < N_ATOMS; ++na) {
        acc[na][0] = 0.0f; acc[na][1] = 0.0f; acc[na][2] = 0.0f; acc[na][3] = 0.0f;
    }

    constexpr bool PREFETCH_TAIL = HAS_TAIL_128 && (TILE == 16);

    #pragma unroll 1
    for (int ks = 0; ks < K256_STEPS; ++ks) {
        uint4 w0_nxt[N_ATOMS], w1_nxt[N_ATOMS];
        uint2 ws0_nxt[N_ATOMS], ws1_nxt[N_ATOMS];
        if (ks + 1 < K256_STEPS) {
            const int w_off_n = (ks + 1) * 32;
            const int ws_off_n = (ks + 1) * 4;
            #pragma unroll
            for (int na = 0; na < N_ATOMS; ++na) {
                w0_nxt[na]  = ld_cs_v4(W_rows[na] + w_off_n);
                w1_nxt[na]  = ld_cs_v4(W_rows[na] + w_off_n + 16);
                ws0_nxt[na] = ld_cs_v2(WS_rows[na] + ws_off_n);
                ws1_nxt[na] = ld_cs_v2(WS_rows[na] + ws_off_n + 2);
            }
        } else if constexpr (PREFETCH_TAIL) {
            constexpr int w_off_t = K256_STEPS * 32;
            constexpr int ws_off_t = K256_STEPS * 4;
            #pragma unroll
            for (int na = 0; na < N_ATOMS; ++na) {
                w0_nxt[na]  = ld_cs_v4(W_rows[na] + w_off_t);
                ws0_nxt[na] = ld_cs_v2(WS_rows[na] + ws_off_t);
            }
        }

        const int a_off = ks * 32;
        const int sf_base = ks * 4;
        uint4 av0 = row0_valid ? ld_nc_v4(A_row0 + a_off)      : make_uint4(0, 0, 0, 0);
        uint4 av1 = row0_valid ? ld_nc_v4(A_row0 + a_off + 16) : make_uint4(0, 0, 0, 0);
        uint32_t a0_0, a2_0, a0_1, a2_1, a0_2, a2_2, a0_3, a2_3;
        transpose_4x4_k128(av0, c, a0_0, a2_0, a0_1, a2_1);
        transpose_4x4_k128(av1, c, a0_2, a2_2, a0_3, a2_3);

        uint32_t a1_0 = 0u, a3_0 = 0u, a1_1 = 0u, a3_1 = 0u;
        uint32_t a1_2 = 0u, a3_2 = 0u, a1_3 = 0u, a3_3 = 0u;
        if constexpr (TILE == 16) {
            if (need_hi) {
                uint4 bh0 = row1_valid ? ld_nc_v4(A_row1 + a_off)      : make_uint4(0, 0, 0, 0);
                uint4 bh1 = row1_valid ? ld_nc_v4(A_row1 + a_off + 16) : make_uint4(0, 0, 0, 0);
                transpose_4x4_k128(bh0, c, a1_0, a3_0, a1_1, a3_1);
                transpose_4x4_k128(bh1, c, a1_2, a3_2, a1_3, a3_3);
            }
        }

        uint32_t sfa_0 = sf_valid ? __ldg(AS_ptr + (sf_base + 0) * 8) : 0u;
        uint32_t sfa_1 = sf_valid ? __ldg(AS_ptr + (sf_base + 1) * 8) : 0u;
        uint32_t sfa_2 = sf_valid ? __ldg(AS_ptr + (sf_base + 2) * 8) : 0u;
        uint32_t sfa_3 = sf_valid ? __ldg(AS_ptr + (sf_base + 3) * 8) : 0u;

        #pragma unroll
        for (int na = 0; na < N_ATOMS; ++na) {
            uint32_t b0, b1, b2, b3;
            transpose_4x4_k128(w0_cur[na], c, b0, b1, b2, b3);
            mma_nvfp4_m16n8k64(acc[na][0], acc[na][1], acc[na][2], acc[na][3], a0_0, a1_0, a2_0, a3_0, b0, b1, sfa_0, ws0_cur[na].x);
            mma_nvfp4_m16n8k64(acc[na][0], acc[na][1], acc[na][2], acc[na][3], a0_1, a1_1, a2_1, a3_1, b2, b3, sfa_1, ws0_cur[na].y);
            transpose_4x4_k128(w1_cur[na], c, b0, b1, b2, b3);
            mma_nvfp4_m16n8k64(acc[na][0], acc[na][1], acc[na][2], acc[na][3], a0_2, a1_2, a2_2, a3_2, b0, b1, sfa_2, ws1_cur[na].x);
            mma_nvfp4_m16n8k64(acc[na][0], acc[na][1], acc[na][2], acc[na][3], a0_3, a1_3, a2_3, a3_3, b2, b3, sfa_3, ws1_cur[na].y);
        }

        if (ks + 1 < K256_STEPS) {
            #pragma unroll
            for (int na = 0; na < N_ATOMS; ++na) {
                w0_cur[na]  = w0_nxt[na];
                w1_cur[na]  = w1_nxt[na];
                ws0_cur[na] = ws0_nxt[na];
                ws1_cur[na] = ws1_nxt[na];
            }
        } else if constexpr (PREFETCH_TAIL) {
            #pragma unroll
            for (int na = 0; na < N_ATOMS; ++na) {
                w0_cur[na]  = w0_nxt[na];
                ws0_cur[na] = ws0_nxt[na];
            }
        }
    }

    if constexpr (HAS_TAIL_128) {
        constexpr int w_off = K256_STEPS * 32;
        constexpr int ws_off = K256_STEPS * 4;
        uint4 wt[N_ATOMS];
        uint2 wst[N_ATOMS];
        if constexpr (PREFETCH_TAIL) {
            #pragma unroll
            for (int na = 0; na < N_ATOMS; ++na) {
                wt[na]  = w0_cur[na];
                wst[na] = ws0_cur[na];
            }
        } else {
            #pragma unroll
            for (int na = 0; na < N_ATOMS; ++na) {
                wt[na]  = ld_cs_v4(W_rows[na] + w_off);
                wst[na] = ld_cs_v2(WS_rows[na] + ws_off);
            }
        }
        uint4 av0 = row0_valid ? ld_nc_v4(A_row0 + w_off) : make_uint4(0, 0, 0, 0);
        uint32_t a0_0, a2_0, a0_1, a2_1;
        transpose_4x4_k128(av0, c, a0_0, a2_0, a0_1, a2_1);
        uint32_t a1_0 = 0u, a3_0 = 0u, a1_1 = 0u, a3_1 = 0u;
        if constexpr (TILE == 16) {
            if (need_hi) {
                uint4 bh0 = row1_valid ? ld_nc_v4(A_row1 + w_off) : make_uint4(0, 0, 0, 0);
                transpose_4x4_k128(bh0, c, a1_0, a3_0, a1_1, a3_1);
            }
        }
        uint32_t sfa_0 = sf_valid ? __ldg(AS_ptr + (ws_off + 0) * 8) : 0u;
        uint32_t sfa_1 = sf_valid ? __ldg(AS_ptr + (ws_off + 1) * 8) : 0u;
        #pragma unroll
        for (int na = 0; na < N_ATOMS; ++na) {
            uint32_t b0, b1, b2, b3;
            transpose_4x4_k128(wt[na], c, b0, b1, b2, b3);
            mma_nvfp4_m16n8k64(acc[na][0], acc[na][1], acc[na][2], acc[na][3], a0_0, a1_0, a2_0, a3_0, b0, b1, sfa_0, wst[na].x);
            mma_nvfp4_m16n8k64(acc[na][0], acc[na][1], acc[na][2], acc[na][3], a0_1, a1_1, a2_1, a3_1, b2, b3, sfa_1, wst[na].y);
        }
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
    #pragma unroll
    for (int na = 0; na < N_ATOMS; ++na) {
        const int col2 = col_base + na * 8 + 2 * c;
        if (row0_valid) {
            __nv_bfloat162 v0 = __floats2bfloat162_rn((acc[na][0] * exp_s) * rs0, (acc[na][1] * exp_s) * rs0);
            *reinterpret_cast<__nv_bfloat162*>(Out + (int64_t)r0 * N_DIM + col2) = v0;
        }
        if constexpr (TILE == 16) {
            if (row1_valid) {
                __nv_bfloat162 v1 = __floats2bfloat162_rn((acc[na][2] * exp_s) * rs1, (acc[na][3] * exp_s) * rs1);
                *reinterpret_cast<__nv_bfloat162*>(Out + (int64_t)r1 * N_DIM + col2) = v1;
            }
        }
    }
}

template <int K_DIM, int TILE, int NA, int WPC, int PDL_MODE, bool SWAP>
void launch_impl(
    torch::Tensor act, torch::Tensor act_s, torch::Tensor rs,
    torch::Tensor w, torch::Tensor ws, torch::Tensor es,
    torch::Tensor out, torch::Tensor tiles, int max_ctas
) {
    constexpr int BN = NA * 8 * WPC;
    constexpr int N_CTAS = 2304 / BN;
    dim3 grid = SWAP ? dim3(N_CTAS, max_ctas, 1) : dim3(max_ctas, N_CTAS, 1);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    auto kernel = nvfp4_nonpers_k256_kernel<2304, K_DIM, TILE, NA, WPC, PDL_MODE, SWAP>;
    if constexpr (PDL_MODE > 0) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = grid;
        cfg.blockDim = dim3(WPC * 32, 1, 1);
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
        kernel<<<grid, WPC * 32, 0, stream>>>(
            act.data_ptr<uint8_t>(), reinterpret_cast<const uint8_t*>(act_s.data_ptr()),
            rs.data_ptr<float>(), w.data_ptr<uint8_t>(), reinterpret_cast<const uint8_t*>(ws.data_ptr()),
            es.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            tiles.data_ptr<int32_t>(), max_ctas
        );
    }
}

void nvfp4_expert_gemm_sm120(
    torch::Tensor act, torch::Tensor act_s, torch::Tensor rs,
    torch::Tensor w, torch::Tensor ws, torch::Tensor es,
    torch::Tensor out, torch::Tensor tiles,
    int64_t max_ctas, int64_t K_dim, int64_t tile_sz, int64_t pdl_mode
) {
    // Non-persistent zero-SMEM k256 configs pinned across M in {4, 8, 16, 20, 32, 64}:
    //   TILE=8:  BN=32 (N16 x 2 warps), sw=0 (p0) / sw=1 (p1), PDL
    //   TILE=16: BN=64 (N16 x 4 warps), sw=0 (p0) / sw=1 (p1), PDL
    const int mc = static_cast<int>(max_ctas);
    if (tile_sz == 8) {
        if (K_dim == 2304) {
            if (pdl_mode == 1) launch_impl<2304, 8, 2, 2, 1, false>(act, act_s, rs, w, ws, es, out, tiles, mc);
            else               launch_impl<2304, 8, 2, 2, 0, false>(act, act_s, rs, w, ws, es, out, tiles, mc);
        } else {
            if (pdl_mode == 2) launch_impl<1152, 8, 2, 2, 2, true>(act, act_s, rs, w, ws, es, out, tiles, mc);
            else               launch_impl<1152, 8, 2, 2, 0, true>(act, act_s, rs, w, ws, es, out, tiles, mc);
        }
    } else {
        if (K_dim == 2304) {
            if (pdl_mode == 1) launch_impl<2304, 16, 2, 4, 1, false>(act, act_s, rs, w, ws, es, out, tiles, mc);
            else               launch_impl<2304, 16, 2, 4, 0, false>(act, act_s, rs, w, ws, es, out, tiles, mc);
        } else {
            if (pdl_mode == 2) launch_impl<1152, 16, 2, 4, 2, true>(act, act_s, rs, w, ws, es, out, tiles, mc);
            else               launch_impl<1152, 16, 2, 4, 0, true>(act, act_s, rs, w, ws, es, out, tiles, mc);
        }
    }
}
"""

_CPP_SRC = r"""
#include <torch/extension.h>
void nvfp4_expert_gemm_sm120(
    torch::Tensor act, torch::Tensor act_s, torch::Tensor rs,
    torch::Tensor w, torch::Tensor ws, torch::Tensor es,
    torch::Tensor out, torch::Tensor tiles,
    int64_t max_ctas, int64_t K_dim, int64_t tile_sz, int64_t pdl_mode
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
            name="verifly_nvfp4_sm120_v3",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["nvfp4_expert_gemm_sm120"],
            extra_cuda_cflags=[
                "-O3",
                "-gencode=arch=compute_120a,code=sm_120a",
                "--use_fast_math",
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
    assert ext is not None, "verifly_nvfp4_sm120_v2 extension unavailable on this GPU"
    ext.nvfp4_expert_gemm_sm120(
        act, act_scale, row_scale, weight, weight_scale, ones, out, tiles,
        max_ctas, k_dim, tile_sz, pdl_mode,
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
