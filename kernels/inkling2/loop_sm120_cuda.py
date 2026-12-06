# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the VeriFly project
"""Zero-SMEM Blackwell sm_120a CUDA C++ loop message-controller kernels.

Drop-in 0-ULP bit-exact replacements for `kernels/inkling2/loop.py` on
Inkling-2-Mini (`D = 2304`, `K = 64`, `N = 4608`, `T <= 32`):

1. `pair_rms_norm_sm120`: vectorized `float4` loads, exact Triton `BLOCK=4096,
   num_warps=8` butterfly reduction tree, `rsqrt.approx.f32`, pre-wait `MSG_READY`
   load + `rstd`, and hardware PDL.
2. `e22_gain_forget_sm120`: zero-SMEM register-only BF16 `mma.sync.m16n8k16`
   for `K = 64` (`4` unrolled MMA steps), full `W` preloaded into registers
   before `griddepcontrol.wait` with `L1::evict_first.L2::evict_first`, exact
   libdevice `tanhf`, and hardware PDL.
3. `blend_rms_norm_sm120`: vectorized `float4` loads of `dest`, `message`,
   `norm_w` before `griddepcontrol.wait` (`PRE_TANH=True`), unfused FP32 blend,
   exact Triton `BLOCK=4096, num_warps=8` reduction tree, and hardware PDL.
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

static constexpr int kD = 2304;
static constexpr int kN = 4608; // 2 * D
static constexpr int kK = 64;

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

__device__ __forceinline__ float rsqrt_approx(float x) {
    float y;
    asm volatile("rsqrt.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint4 ld_w_v4_cs(const void* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ uint4 ld_nc_v4(const void* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ float4 ld_f4(const float* ptr) {
    float4 v;
    asm volatile(
        "ld.global.v4.f32 {%0, %1, %2, %3}, [%4];\n"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr)
    );
    return v;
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

// Exact Triton BLOCK=4096, num_warps=8 sum-of-squares reduction for D=2304.
// Verified from `_pair_rms_norm_kernel` (enable_fp_fusion=True -> fmaf(a.x, a.x, a.z*a.z))
// and `_blend_rms_norm_kernel` (enable_fp_fusion=False -> unfused mul + add).
template <bool FUSE_SQ>
__device__ __forceinline__ float triton_reduce_sq_4096_w8(
    float4 v0, float4 v1, float4 v2, float4 v3, float* smem, int warp_id, int lane_id
) {
    auto pair_sq = [](float4 v, float& lo, float& hi) {
        if constexpr (FUSE_SQ) {
            lo = fmaf(v.x, v.x, __fmul_rn(v.z, v.z));
            hi = fmaf(v.y, v.y, __fmul_rn(v.w, v.w));
        } else {
            lo = __fadd_rn(__fmul_rn(v.x, v.x), __fmul_rn(v.z, v.z));
            hi = __fadd_rn(__fmul_rn(v.y, v.y), __fmul_rn(v.w, v.w));
        }
    };
    float a0_lo, a0_hi, a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi;
    pair_sq(v0, a0_lo, a0_hi);
    pair_sq(v1, a1_lo, a1_hi);
    pair_sq(v2, a2_lo, a2_hi);
    pair_sq(v3, a3_lo, a3_hi);
    float b0_lo = __fadd_rn(a0_lo, a1_lo);
    float b0_hi = __fadd_rn(a0_hi, a1_hi);
    float b1_lo = __fadd_rn(a2_lo, a3_lo);
    float b1_hi = __fadd_rn(a2_hi, a3_hi);
    float c_lo  = __fadd_rn(b0_lo, b1_lo);
    float c_hi  = __fadd_rn(b0_hi, b1_hi);
    float v = __fadd_rn(c_lo, c_hi);

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFF, v, off));
    }
    if (lane_id == 0) smem[warp_id] = v;
    __syncthreads();

    float w = smem[lane_id & 7];
    w = __fadd_rn(w, __shfl_xor_sync(0xFFFFFFFF, w, 4));
    w = __fadd_rn(w, __shfl_xor_sync(0xFFFFFFFF, w, 2));
    w = __fadd_rn(w, __shfl_xor_sync(0xFFFFFFFF, w, 1));
    return w;
}

__device__ __forceinline__ void store_bf16x4(__nv_bfloat16* dst, float4 v) {
    __nv_bfloat162 p0 = __floats2bfloat162_rn(v.x, v.y);
    __nv_bfloat162 p1 = __floats2bfloat162_rn(v.z, v.w);
    uint2 u;
    u.x = *reinterpret_cast<uint32_t*>(&p0);
    u.y = *reinterpret_cast<uint32_t*>(&p1);
    *reinterpret_cast<uint2*>(dst) = u;
}

// ============================================================================
// 1. pair_rms_norm_sm120_kernel
// ============================================================================
template <bool USE_PDL, bool MSG_READY>
__global__ void __launch_bounds__(256, 4)
pair_rms_norm_sm120_kernel(
    const float* __restrict__ Dest,
    const float* __restrict__ Message,
    __nv_bfloat16* __restrict__ Out,
    int64_t stride_dest_s,
    int T,
    float eps
) {
    const int64_t s = blockIdx.x;
    const int64_t t = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int c0 = tid << 3;          // 0..2040 (8 contiguous floats: c0, c0+4)
    const int c2 = 2048 + c0;         // 2048..2296 (valid for tid < 32, i.e. warp 0!)
    const bool has_hi = (tid < 32);

    __shared__ float smem_d[8];
    __shared__ float smem_m[8];

    const float* msg_row = Message + (s * T + t) * kD;
    const float* dst_row = Dest + s * stride_dest_s + t * kD;

    float4 m0, m1, m2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), m3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float msg_rstd = 0.0f;
    if constexpr (MSG_READY) {
        m0 = ld_f4(msg_row + c0);
        m1 = ld_f4(msg_row + c0 + 4);
        if (has_hi) {
            m2 = ld_f4(msg_row + c2);
            m3 = ld_f4(msg_row + c2 + 4);
        }
        float m_ssq = triton_reduce_sq_4096_w8<true>(m0, m1, m2, m3, smem_m, warp_id, lane_id);
        msg_rstd = rsqrt_approx(__fadd_rn(__fdiv_rn(m_ssq, 2304.0f), eps));
    }

    if constexpr (USE_PDL) {
        pdl_wait();
        if (threadIdx.x == 0) pdl_trigger();
    }

    float4 d0 = ld_f4(dst_row + c0);
    float4 d1 = ld_f4(dst_row + c0 + 4);
    float4 d2 = has_hi ? ld_f4(dst_row + c2)     : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 d3 = has_hi ? ld_f4(dst_row + c2 + 4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if constexpr (!MSG_READY) {
        m0 = ld_f4(msg_row + c0);
        m1 = ld_f4(msg_row + c0 + 4);
        if (has_hi) {
            m2 = ld_f4(msg_row + c2);
            m3 = ld_f4(msg_row + c2 + 4);
        }
    }

    float d_ssq = triton_reduce_sq_4096_w8<true>(d0, d1, d2, d3, smem_d, warp_id, lane_id);
    float dst_rstd = rsqrt_approx(__fadd_rn(__fdiv_rn(d_ssq, 2304.0f), eps));

    if constexpr (!MSG_READY) {
        float m_ssq = triton_reduce_sq_4096_w8<true>(m0, m1, m2, m3, smem_m, warp_id, lane_id);
        msg_rstd = rsqrt_approx(__fadd_rn(__fdiv_rn(m_ssq, 2304.0f), eps));
    }

    __nv_bfloat16* out_row = Out + (s * T + t) * kN;
    auto scale4 = [](float4 v, float sc) {
        return make_float4(__fmul_rn(v.x, sc), __fmul_rn(v.y, sc),
                           __fmul_rn(v.z, sc), __fmul_rn(v.w, sc));
    };
    store_bf16x4(out_row + c0,     scale4(d0, dst_rstd));
    store_bf16x4(out_row + c0 + 4, scale4(d1, dst_rstd));
    if (has_hi) {
        store_bf16x4(out_row + c2,     scale4(d2, dst_rstd));
        store_bf16x4(out_row + c2 + 4, scale4(d3, dst_rstd));
    }

    store_bf16x4(out_row + kD + c0,     scale4(m0, msg_rstd));
    store_bf16x4(out_row + kD + c0 + 4, scale4(m1, msg_rstd));
    if (has_hi) {
        store_bf16x4(out_row + kD + c2,     scale4(m2, msg_rstd));
        store_bf16x4(out_row + kD + c2 + 4, scale4(m3, msg_rstd));
    }
}

// ============================================================================
// 2. e22_gain_forget_sm120_kernel
// Zero-SMEM register-only BF16 MMA for N=4608, K=64, T<=32.
// BN=64 (4 warps, 72 CTAs/stream) or BN=128 (8 warps, 36 CTAs/stream = 1 wave at S=3!)
// ============================================================================
template <bool USE_PDL, bool HI_ROWS, int WARPS>
__global__ void __launch_bounds__(WARPS * 32, 4)
e22_gain_forget_sm120_kernel(
    const __nv_bfloat16* __restrict__ H,
    const __nv_bfloat16* __restrict__ W,
    float* __restrict__ Out,
    int T,
    int64_t sh_s,
    int64_t sh_t,
    int64_t sw_s,
    int64_t sw_n
) {
    const int64_t s = blockIdx.x;
    const int n_cta = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int q = lane_id >> 2; // 0..7
    const int c = lane_id & 3;  // 0..3

    // Warp owns 16 output columns: n0 = n_base + q, n1 = n_base + 8 + q
    constexpr int BN = WARPS * 16;
    const int n_base = n_cta * BN + warp_id * 16;
    const uint32_t* W_u32 = reinterpret_cast<const uint32_t*>(W);
    const int64_t w_base0 = (s * sw_s + (int64_t)(n_base + q) * sw_n) >> 1;
    const int64_t w_base1 = (s * sw_s + (int64_t)(n_base + 8 + q) * sw_n) >> 1;

    // Pre-wait: load ALL K=64 weights (32 uint32 = 2x uint4 per row) into registers!
    uint4 w0_lo = ld_w_v4_cs(W_u32 + w_base0 + c * 4);
    uint4 w0_hi = ld_w_v4_cs(W_u32 + w_base0 + 16 + c * 4);
    uint4 w1_lo = ld_w_v4_cs(W_u32 + w_base1 + c * 4);
    uint4 w1_hi = ld_w_v4_cs(W_u32 + w_base1 + 16 + c * 4);

    if constexpr (USE_PDL) {
        pdl_wait();
        if (threadIdx.x == 0) pdl_trigger();
    }

    // Transpose W fragments once (shared across lo and hi row tiles!)
    uint32_t b0_0, b1_0, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3;
    uint32_t c0_0, c1_0, c0_1, c1_1, c0_2, c1_2, c0_3, c1_3;
    transpose_4x4(w0_lo.x, w0_lo.y, w0_lo.z, w0_lo.w, c, b0_0, b1_0, b0_1, b1_1);
    transpose_4x4(w0_hi.x, w0_hi.y, w0_hi.z, w0_hi.w, c, b0_2, b1_2, b0_3, b1_3);
    transpose_4x4(w1_lo.x, w1_lo.y, w1_lo.z, w1_lo.w, c, c0_0, c1_0, c0_1, c1_1);
    transpose_4x4(w1_hi.x, w1_hi.y, w1_hi.z, w1_hi.w, c, c0_2, c1_2, c0_3, c1_3);

    const uint32_t* H_u32 = reinterpret_cast<const uint32_t*>(H);

    auto run_m16 = [&](int m_off) {
        const int r0 = m_off + q;
        const int r1 = m_off + q + 8;
        const bool r0_ok = (r0 < T);
        const bool r1_ok = (r1 < T);
        const int64_t h_r0 = (s * sh_s + (int64_t)r0 * sh_t) >> 1;
        const int64_t h_r1 = (s * sh_s + (int64_t)r1 * sh_t) >> 1;

        uint4 a0_lo = r0_ok ? ld_nc_v4(H_u32 + h_r0 + c * 4)      : make_uint4(0, 0, 0, 0);
        uint4 a0_hi = r0_ok ? ld_nc_v4(H_u32 + h_r0 + 16 + c * 4) : make_uint4(0, 0, 0, 0);
        uint4 a1_lo = r1_ok ? ld_nc_v4(H_u32 + h_r1 + c * 4)      : make_uint4(0, 0, 0, 0);
        uint4 a1_hi = r1_ok ? ld_nc_v4(H_u32 + h_r1 + 16 + c * 4) : make_uint4(0, 0, 0, 0);

        uint32_t x0_0, x2_0, x0_1, x2_1, x0_2, x2_2, x0_3, x2_3;
        uint32_t x1_0, x3_0, x1_1, x3_1, x1_2, x3_2, x1_3, x3_3;
        transpose_4x4(a0_lo.x, a0_lo.y, a0_lo.z, a0_lo.w, c, x0_0, x2_0, x0_1, x2_1);
        transpose_4x4(a0_hi.x, a0_hi.y, a0_hi.z, a0_hi.w, c, x0_2, x2_2, x0_3, x2_3);
        transpose_4x4(a1_lo.x, a1_lo.y, a1_lo.z, a1_lo.w, c, x1_0, x3_0, x1_1, x3_1);
        transpose_4x4(a1_hi.x, a1_hi.y, a1_hi.z, a1_hi.w, c, x1_2, x3_2, x1_3, x3_3);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;

        mma_bf16_m16n8k16(d0, d1, d2, d3, x0_0, x1_0, x2_0, x3_0, b0_0, b1_0);
        mma_bf16_m16n8k16(d0, d1, d2, d3, x0_1, x1_1, x2_1, x3_1, b0_1, b1_1);
        mma_bf16_m16n8k16(d0, d1, d2, d3, x0_2, x1_2, x2_2, x3_2, b0_2, b1_2);
        mma_bf16_m16n8k16(d0, d1, d2, d3, x0_3, x1_3, x2_3, x3_3, b0_3, b1_3);

        mma_bf16_m16n8k16(e0, e1, e2, e3, x0_0, x1_0, x2_0, x3_0, c0_0, c1_0);
        mma_bf16_m16n8k16(e0, e1, e2, e3, x0_1, x1_1, x2_1, x3_1, c0_1, c1_1);
        mma_bf16_m16n8k16(e0, e1, e2, e3, x0_2, x1_2, x2_2, x3_2, c0_2, c1_2);
        mma_bf16_m16n8k16(e0, e1, e2, e3, x0_3, x1_3, x2_3, x3_3, c0_3, c1_3);

        const int col0 = n_base + 2 * c;
        const int col1 = n_base + 8 + 2 * c;
        if (r0_ok) {
            float* o0 = Out + (s * T + r0) * kN;
            *reinterpret_cast<float2*>(o0 + col0) = make_float2(tanhf(d0), tanhf(d1));
            *reinterpret_cast<float2*>(o0 + col1) = make_float2(tanhf(e0), tanhf(e1));
        }
        if (r1_ok) {
            float* o1 = Out + (s * T + r1) * kN;
            *reinterpret_cast<float2*>(o1 + col0) = make_float2(tanhf(d2), tanhf(d3));
            *reinterpret_cast<float2*>(o1 + col1) = make_float2(tanhf(e2), tanhf(e3));
        }
    };

    run_m16(0);
    if constexpr (HI_ROWS) {
        run_m16(16);
    }
}

// ============================================================================
// 3. blend_rms_norm_sm120_kernel
// ============================================================================
template <bool USE_PDL, bool PRE_TANH>
__global__ void __launch_bounds__(256, 2)
blend_rms_norm_sm120_kernel(
    const float* __restrict__ Dest,
    const float* __restrict__ Message,
    const float* __restrict__ GainForget,
    const __nv_bfloat16* __restrict__ NormW,
    __nv_bfloat16* __restrict__ Out,
    int64_t stride_dest_s,
    int64_t stride_w_s,
    int T,
    float norm_eps
) {
    const int64_t s = blockIdx.x;
    const int64_t t = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int c0 = tid << 3;
    const int c2 = 2048 + c0;
    const bool has_hi = (tid < 32);

    __shared__ float smem[8];

    const int64_t row = s * T + t;
    const float* dst_row = Dest + s * stride_dest_s + t * kD;
    const float* msg_row = Message + row * kD;
    const float* gf_row  = GainForget + row * kN;
    const __nv_bfloat16* nw_row = NormW + s * stride_w_s;

    auto blend4 = [](float4 d, float4 m, float4 g, float4 f) {
        return make_float4(
            __fadd_rn(__fmul_rn(__fsub_rn(1.0f, f.x), d.x), __fmul_rn(g.x, m.x)),
            __fadd_rn(__fmul_rn(__fsub_rn(1.0f, f.y), d.y), __fmul_rn(g.y, m.y)),
            __fadd_rn(__fmul_rn(__fsub_rn(1.0f, f.z), d.z), __fmul_rn(g.z, m.z)),
            __fadd_rn(__fmul_rn(__fsub_rn(1.0f, f.w), d.w), __fmul_rn(g.w, m.w))
        );
    };

    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 x0, x1, x2 = z4, x3 = z4;
    uint2 uw0, uw1, uw2 = make_uint2(0, 0), uw3 = make_uint2(0, 0);

    if constexpr (PRE_TANH) {
        float4 d0 = ld_f4(dst_row + c0), d1 = ld_f4(dst_row + c0 + 4);
        float4 m0 = ld_f4(msg_row + c0), m1 = ld_f4(msg_row + c0 + 4);
        uw0 = *reinterpret_cast<const uint2*>(nw_row + c0);
        uw1 = *reinterpret_cast<const uint2*>(nw_row + c0 + 4);
        float4 d2 = z4, d3 = z4, m2 = z4, m3 = z4;
        if (has_hi) {
            d2 = ld_f4(dst_row + c2); d3 = ld_f4(dst_row + c2 + 4);
            m2 = ld_f4(msg_row + c2); m3 = ld_f4(msg_row + c2 + 4);
            uw2 = *reinterpret_cast<const uint2*>(nw_row + c2);
            uw3 = *reinterpret_cast<const uint2*>(nw_row + c2 + 4);
        }
        if constexpr (USE_PDL) pdl_wait();
        x0 = blend4(d0, m0, ld_f4(gf_row + c0),     ld_f4(gf_row + kD + c0));
        x1 = blend4(d1, m1, ld_f4(gf_row + c0 + 4), ld_f4(gf_row + kD + c0 + 4));
        if (has_hi) {
            x2 = blend4(d2, m2, ld_f4(gf_row + c2),     ld_f4(gf_row + kD + c2));
            x3 = blend4(d3, m3, ld_f4(gf_row + c2 + 4), ld_f4(gf_row + kD + c2 + 4));
        }
    } else {
        if constexpr (USE_PDL) pdl_wait();
        auto tanh4 = [](float4 v) { return make_float4(tanhf(v.x), tanhf(v.y), tanhf(v.z), tanhf(v.w)); };
        x0 = blend4(ld_f4(dst_row + c0),     ld_f4(msg_row + c0),
                    tanh4(ld_f4(gf_row + c0)),     tanh4(ld_f4(gf_row + kD + c0)));
        x1 = blend4(ld_f4(dst_row + c0 + 4), ld_f4(msg_row + c0 + 4),
                    tanh4(ld_f4(gf_row + c0 + 4)), tanh4(ld_f4(gf_row + kD + c0 + 4)));
        uw0 = *reinterpret_cast<const uint2*>(nw_row + c0);
        uw1 = *reinterpret_cast<const uint2*>(nw_row + c0 + 4);
        if (has_hi) {
            x2 = blend4(ld_f4(dst_row + c2),     ld_f4(msg_row + c2),
                        tanh4(ld_f4(gf_row + c2)),     tanh4(ld_f4(gf_row + kD + c2)));
            x3 = blend4(ld_f4(dst_row + c2 + 4), ld_f4(msg_row + c2 + 4),
                        tanh4(ld_f4(gf_row + c2 + 4)), tanh4(ld_f4(gf_row + kD + c2 + 4)));
            uw2 = *reinterpret_cast<const uint2*>(nw_row + c2);
            uw3 = *reinterpret_cast<const uint2*>(nw_row + c2 + 4);
        }
    }

    float ssq = triton_reduce_sq_4096_w8<false>(x0, x1, x2, x3, smem, warp_id, lane_id);
    float rstd = rsqrt_approx(__fadd_rn(__fdiv_rn(ssq, 2304.0f), norm_eps));

    auto norm4_u = [rstd](float4 x, uint2 u) {
        return make_float4(
            __fmul_rn(__fmul_rn(x.x, rstd), __uint_as_float(u.x << 16)),
            __fmul_rn(__fmul_rn(x.y, rstd), __uint_as_float(u.x & 0xFFFF0000u)),
            __fmul_rn(__fmul_rn(x.z, rstd), __uint_as_float(u.y << 16)),
            __fmul_rn(__fmul_rn(x.w, rstd), __uint_as_float(u.y & 0xFFFF0000u))
        );
    };
    __nv_bfloat16* out_row = Out + row * kD;
    store_bf16x4(out_row + c0,     norm4_u(x0, uw0));
    store_bf16x4(out_row + c0 + 4, norm4_u(x1, uw1));
    if (has_hi) {
        store_bf16x4(out_row + c2,     norm4_u(x2, uw2));
        store_bf16x4(out_row + c2 + 4, norm4_u(x3, uw3));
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

void pair_rms_norm_sm120(
    torch::Tensor dest, torch::Tensor message, torch::Tensor out,
    double eps, bool msg_ready, bool use_pdl
) {
    const int S = static_cast<int>(message.size(0));
    const int T = static_cast<int>(message.size(1));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    dim3 grid(S, T, 1);
    dim3 block(256, 1, 1);
    auto disp = [&]<bool PDL, bool MR>() {
        launch_pdl(pair_rms_norm_sm120_kernel<PDL, MR>, grid, block, stream, PDL,
                   dest.data_ptr<float>(), message.data_ptr<float>(),
                   reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                   dest.stride(0), T, static_cast<float>(eps));
    };
    if (use_pdl) {
        if (msg_ready) disp.template operator()<true, true>();
        else           disp.template operator()<true, false>();
    } else {
        if (msg_ready) disp.template operator()<false, true>();
        else           disp.template operator()<false, false>();
    }
}

void e22_gain_forget_sm120(
    torch::Tensor hidden, torch::Tensor weight, torch::Tensor out, bool use_pdl
) {
    const int S = static_cast<int>(hidden.size(0));
    const int T = static_cast<int>(hidden.size(1));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    auto disp = [&]<bool PDL, bool HI, int W>() {
        dim3 grid(S, 4608 / (W * 16), 1);
        dim3 block(W * 32, 1, 1);
        launch_pdl(e22_gain_forget_sm120_kernel<PDL, HI, W>, grid, block, stream, PDL,
                   reinterpret_cast<const __nv_bfloat16*>(hidden.data_ptr()),
                   reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
                   out.data_ptr<float>(), T,
                   hidden.stride(0), hidden.stride(1), weight.stride(0), weight.stride(1));
    };
    if (use_pdl) {
        if (T > 16) disp.template operator()<true, true, 4>();
        else        disp.template operator()<true, false, 4>();
    } else {
        if (T > 16) disp.template operator()<false, true, 4>();
        else        disp.template operator()<false, false, 4>();
    }
}

void blend_rms_norm_sm120(
    torch::Tensor dest, torch::Tensor message, torch::Tensor gain_forget,
    torch::Tensor norm_w, torch::Tensor out,
    double norm_eps, bool pre_tanh, bool use_pdl
) {
    const int S = static_cast<int>(message.size(0));
    const int T = static_cast<int>(message.size(1));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    dim3 grid(S, T, 1);
    dim3 block(256, 1, 1);
    auto disp = [&]<bool PDL, bool PT>() {
        launch_pdl(blend_rms_norm_sm120_kernel<PDL, PT>, grid, block, stream, PDL,
                   dest.data_ptr<float>(), message.data_ptr<float>(),
                   gain_forget.data_ptr<float>(),
                   reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()),
                   reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                   dest.stride(0), norm_w.stride(0), T, static_cast<float>(norm_eps));
    };
    if (use_pdl) {
        if (pre_tanh) disp.template operator()<true, true>();
        else          disp.template operator()<true, false>();
    } else {
        if (pre_tanh) disp.template operator()<false, true>();
        else          disp.template operator()<false, false>();
    }
}
"""

_CPP_SRC = r"""
#include <torch/extension.h>
void pair_rms_norm_sm120(
    torch::Tensor dest, torch::Tensor message, torch::Tensor out,
    double eps, bool msg_ready, bool use_pdl
);
void e22_gain_forget_sm120(
    torch::Tensor hidden, torch::Tensor weight, torch::Tensor out, bool use_pdl
);
void blend_rms_norm_sm120(
    torch::Tensor dest, torch::Tensor message, torch::Tensor gain_forget,
    torch::Tensor norm_w, torch::Tensor out,
    double norm_eps, bool pre_tanh, bool use_pdl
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
            name="verifly_loop_sm120_v5",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=[
                "pair_rms_norm_sm120",
                "e22_gain_forget_sm120",
                "blend_rms_norm_sm120",
            ],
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


@torch.library.custom_op("verifly_sm120::pair_rms_norm", mutates_args=("out",))
def _pair_rms_norm_op(
    dest: torch.Tensor,
    message: torch.Tensor,
    out: torch.Tensor,
    eps: float,
    msg_ready: bool,
    use_pdl: bool,
) -> None:
    ext = _load_ext()
    assert ext is not None, "verifly_loop_sm120_v1 unavailable on this GPU"
    ext.pair_rms_norm_sm120(dest, message, out, eps, msg_ready, use_pdl)


@_pair_rms_norm_op.register_fake
def _pair_rms_norm_fake(dest, message, out, eps, msg_ready, use_pdl) -> None:
    return None


@torch.library.custom_op("verifly_sm120::e22_gain_forget", mutates_args=("out",))
def _e22_gain_forget_op(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    use_pdl: bool,
) -> None:
    ext = _load_ext()
    assert ext is not None, "verifly_loop_sm120_v1 unavailable on this GPU"
    ext.e22_gain_forget_sm120(hidden, weight, out, use_pdl)


@_e22_gain_forget_op.register_fake
def _e22_gain_forget_fake(hidden, weight, out, use_pdl) -> None:
    return None


@torch.library.custom_op("verifly_sm120::blend_rms_norm", mutates_args=("out",))
def _blend_rms_norm_op(
    dest: torch.Tensor,
    message: torch.Tensor,
    gain_forget: torch.Tensor,
    norm_weight: torch.Tensor,
    out: torch.Tensor,
    norm_eps: float,
    pre_tanh: bool,
    use_pdl: bool,
) -> None:
    ext = _load_ext()
    assert ext is not None, "verifly_loop_sm120_v1 unavailable on this GPU"
    ext.blend_rms_norm_sm120(
        dest, message, gain_forget, norm_weight, out, norm_eps, pre_tanh, use_pdl
    )


@_blend_rms_norm_op.register_fake
def _blend_rms_norm_fake(
    dest, message, gain_forget, norm_weight, out, norm_eps, pre_tanh, use_pdl
) -> None:
    return None


def pair_rms_norm_cuda(
    dest: torch.Tensor,
    message: torch.Tensor,
    msg_ready: bool = False,
    use_pdl: bool = True,
) -> torch.Tensor | None:
    num_streams, num_tokens, d = message.shape
    if (
        num_tokens <= 0
        or d != 2304
        or dest.dtype != torch.float32
        or message.dtype != torch.float32
        or not message.is_contiguous()
        or dest.stride(1) != d
        or dest.stride(2) != 1
        or dest.data_ptr() % 16 != 0
        or message.data_ptr() % 16 != 0
    ):
        return None
    if _load_ext() is None:
        return None
    out = message.new_empty((num_streams, num_tokens, 2 * d), dtype=torch.bfloat16)
    _pair_rms_norm_op(dest, message, out, 1e-6, bool(msg_ready), bool(use_pdl))
    return out


def e22_gain_forget_cuda(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    use_pdl: bool = True,
) -> torch.Tensor | None:
    s, t, k = hidden.shape
    n = weight.shape[1]
    if (
        t <= 0
        or t > 32
        or (s == 1 and t == 1)
        or k != 64
        or n != 4608
        or hidden.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or weight.shape != (s, n, k)
        or hidden.stride(2) != 1
        or weight.stride(2) != 1
        or hidden.stride(0) % 8 != 0
        or hidden.stride(1) % 8 != 0
        or weight.stride(0) % 8 != 0
        or weight.stride(1) % 8 != 0
        or hidden.data_ptr() % 16 != 0
        or weight.data_ptr() % 16 != 0
    ):
        return None
    if _load_ext() is None:
        return None
    out = torch.empty((s, t, n), device=hidden.device, dtype=torch.float32)
    _e22_gain_forget_op(hidden, weight, out, bool(use_pdl))
    return out


def blend_rms_norm_cuda(
    dest: torch.Tensor,
    message: torch.Tensor,
    gain_forget: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    pre_tanh: bool = False,
    use_pdl: bool = True,
) -> torch.Tensor | None:
    num_streams, num_tokens, d = message.shape
    if (
        num_tokens <= 0
        or d != 2304
        or dest.dtype != torch.float32
        or message.dtype != torch.float32
        or gain_forget.dtype != torch.float32
        or norm_weight.dtype != torch.bfloat16
        or not message.is_contiguous()
        or not gain_forget.is_contiguous()
        or dest.stride(1) != d
        or dest.stride(2) != 1
        or norm_weight.stride(1) != 1
        or dest.data_ptr() % 16 != 0
        or message.data_ptr() % 16 != 0
        or gain_forget.data_ptr() % 16 != 0
        or norm_weight.data_ptr() % 8 != 0
    ):
        return None
    if _load_ext() is None:
        return None
    out = message.new_empty((num_streams, num_tokens, d), dtype=torch.bfloat16)
    _blend_rms_norm_op(
        dest, message, gain_forget, norm_weight, out,
        float(norm_eps), bool(pre_tanh), bool(use_pdl),
    )
    return out
