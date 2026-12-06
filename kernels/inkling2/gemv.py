# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Low-M BF16 tensor-core projections for SM120/SM121."""

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
import numpy as _e22_np
from triton.language.extra import libdevice as _e22_libdevice

MAX_M = int(__import__("os").environ.get("E22_GEMV_MAX_M", "16"))
assert MAX_M in (16, 32, 64), f"E22_GEMV_MAX_M must be 16, 32, or 64, got {MAX_M}"
DRAFT_MAX_M = int(__import__("os").environ.get("E22_DRAFT_GEMV_MAX_M", str(MAX_M)))
assert DRAFT_MAX_M in (16, 32, 64), f"E22_DRAFT_GEMV_MAX_M must be 16, 32, or 64, got {DRAFT_MAX_M}"


def _e22_mp(m: int) -> int:
    return 16 if m <= 16 else (32 if m <= 32 else 64)
_BN, _BK = 32, 256
from vllm.models.inkling2.nvidia.ops.e22b_flags import PDL as _E22B_PDL
from vllm.models.inkling2.nvidia.ops.e22b_flags import PDL_CHAIN as _E22B_PDL_CHAIN_PY
from vllm.models.inkling2.nvidia.ops.e22b_flags import PDL_CHAIN_CX as _E22B_PDL_CHAIN
# Prefetch only matrices that fit L2 with room to spare (not the 0.9 GB head).
_PF_MAX_BYTES = 48 << 20
# E22_FP8_PDL_LINES=N (patch 44): prefetch only the first N 128-byte lines per weight row (0: patch 17's rows).
_E22_PDL_LINES = int(__import__("os").environ.get("E22_FP8_PDL_LINES", "0"))
assert _E22_PDL_LINES in (0, 1, 2, 4, 8), f"E22_FP8_PDL_LINES must be 0, 1, 2, 4 or 8, got {_E22_PDL_LINES}"
_E22_FP8_PDL = __import__("os").environ.get("E22_FP8_PDL", "0")
assert _E22_FP8_PDL in ("0", "1"), f"E22_FP8_PDL must be 0 or 1, got {_E22_FP8_PDL!r}"
_E22_FP8_PDL = _E22_FP8_PDL == "1" and _E22B_PDL
_E22_FP8_LATE = __import__("os").environ.get("E22_FP8_LATE_TRIGGER", "0")
assert _E22_FP8_LATE in ("0", "1"), f"E22_FP8_LATE_TRIGGER must be 0 or 1, got {_E22_FP8_LATE!r}"
_E22_FP8_LATE = tl.constexpr(_E22_FP8_LATE == "1" and _E22B_PDL)


@triton.jit
def _gemv_kernel(
    X,
    W,
    B,
    Y,
    M,
    N,
    K,
    SX,
    SW,
    SY,
    HAS_BIAS: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MP: tl.constexpr,
    PF: tl.constexpr = 0,
    USE_PDL: tl.constexpr = False,
):
    pid = tl.program_id(0)
    cols = pid * BN + tl.arange(0, BN)
    if PF > 0:
        # E22 track B: pull this program's weight tile into L2 (one 128-byte line per element) while the
        # predecessor still runs; weights are static, so this is safe before the wait.
        lines = tl.arange(0, PF) * 64
        tl.inline_asm_elementwise(
            "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p prefetch.global.L2 [$1]; mov.b32 $0, 0; }",
            "=r,l,r",
            [
                W + cols[:, None].to(tl.int64) * SW + lines[None, :],
                ((cols[:, None] < N) & (lines[None, :] < K)).to(tl.int32),
            ],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    rows = tl.arange(0, MP)
    acc = tl.zeros((MP, BN), tl.float32)
    for k0 in range(0, K, BK):
        if _E22_FP8_LATE and not USE_PDL and k0 + 2 * BK >= K:
            tl.extra.cuda.gdc_launch_dependents()  # E22: let the PDL successor launch for the last steps
        ks = k0 + tl.arange(0, BK)
        w = tl.load(
            W + cols[None, :].to(tl.int64) * SW + ks[:, None],
            (cols[None, :] < N) & (ks[:, None] < K),
            other=0,
        )
        x = tl.load(
            X + rows[:, None] * SX + ks[None, :],
            (rows[:, None] < M) & (ks[None, :] < K),
            other=0,
        )
        acc += tl.dot(x, w)
    if HAS_BIAS:
        acc += tl.load(B + cols, cols < N, other=0).to(tl.float32)[None, :]
    tl.store(
        Y + rows[:, None] * SY + cols[None, :],
        acc.to(Y.dtype.element_ty),
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@triton.jit
def _e22_gemv_fp8_kernel(
    X,
    W,
    S,
    B,
    Y,
    M,
    N,
    K,
    SX,
    SW,
    SY,
    HAS_BIAS: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MP: tl.constexpr,
    PF: tl.constexpr = 0,
    USE_PDL: tl.constexpr = False,
    SOFTCAP: tl.constexpr = 0.0,
    SC_INV: tl.constexpr = 0.0,
):
    pid = tl.program_id(0)
    cols = pid * BN + tl.arange(0, BN)
    if PF > 0:
        # E22_FP8_PDL: this program's FP8 weight tile -> L2 (one 128-byte line = 128 codes) while the
        # predecessor still runs; the codes are static, so this is safe before the wait.
        lines = tl.arange(0, PF) * 128
        tl.inline_asm_elementwise(
            "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p prefetch.global.L2 [$1]; mov.b32 $0, 0; }",
            "=r,l,r",
            [
                W + cols[:, None].to(tl.int64) * SW + lines[None, :],
                ((cols[:, None] < N) & (lines[None, :] < K)).to(tl.int32),
            ],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        if not _E22_FP8_LATE:
            tl.extra.cuda.gdc_launch_dependents()
    rows = tl.arange(0, MP)
    acc = tl.zeros((MP, BN), tl.float32)
    for k0 in range(0, K, BK):
        if _E22_FP8_LATE and k0 + 2 * BK >= K:  # after the wait when PDL-launched
            tl.extra.cuda.gdc_launch_dependents()  # E22: let the PDL successor launch for the last steps
        ks = k0 + tl.arange(0, BK)
        w = tl.load(
            W + cols[None, :].to(tl.int64) * SW + ks[:, None],
            (cols[None, :] < N) & (ks[:, None] < K),
            other=0,
        )
        x = tl.load(
            X + rows[:, None] * SX + ks[None, :],
            (rows[:, None] < M) & (ks[None, :] < K),
            other=0,
        )
        acc += tl.dot(x, w.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16))
    acc *= tl.load(S + cols, cols < N, other=0)[None, :]
    if HAS_BIAS:
        acc += tl.load(B + cols, cols < N, other=0).to(tl.float32)[None, :]
    if SOFTCAP > 0.0:  # E22_HEAD_SOFTCAP: PyTorch's (x / cap) -> tanh -> * cap on the stored dtype
        sc = acc.to(Y.dtype.element_ty).to(tl.float32) * SC_INV
        sc = _e22_libdevice.tanh(sc.to(Y.dtype.element_ty).to(tl.float32))
        acc = sc.to(Y.dtype.element_ty).to(tl.float32) * SOFTCAP
    tl.store(
        Y + rows[:, None] * SY + cols[None, :],
        acc.to(Y.dtype.element_ty),
        (rows[:, None] < M) & (cols[None, :] < N),
    )


_E22_FP8 = __import__("os").environ.get("E22_DENSE_FP8", "0")
assert _E22_FP8 in ("0", "1", "2"), f"E22_DENSE_FP8 must be 0, 1 or 2, got {_E22_FP8!r}"
_E22_FP8_FULL = _E22_FP8 == "2"  # 2: FP8 weights only (patch_fp8full.py)
_E22_FP8 = _E22_FP8 in ("1", "2")
_E22_FP8_SPLITK = __import__("os").environ.get("E22_FP8_SPLITK", "0")
assert _E22_FP8_SPLITK in ("0", "1"), f"E22_FP8_SPLITK must be 0 or 1, got {_E22_FP8_SPLITK!r}"
_E22_FP8_SPLITK = _E22_FP8_SPLITK == "1"
_SM120_NUM_SMS = 170
_E22_FP8_WEIGHTS: dict = {}
_E22_FP8_MISSES = [0]
_E22_FP8_SKIPPED = [0]


@triton.jit
def _e22_gemv_fp8_splitk_kernel(
    X,
    W,
    Partial,
    M,
    N,
    K,
    SX,
    SW,
    SP_K,
    SP_M,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MP: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """Wave-aligned deterministic FP32 Split-K Stage 1 for small-N starved FP8 GEMVs."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    cols = pid_n * BN + tl.arange(0, BN)
    num_k_tiles = tl.cdiv(K, BK)
    base_tiles = num_k_tiles // SPLIT_K
    rem_tiles = num_k_tiles % SPLIT_K
    k_tile_start = pid_k * base_tiles + tl.minimum(pid_k, rem_tiles)
    k_tile_count = base_tiles + (pid_k < rem_tiles).to(tl.int32)
    k_start = k_tile_start * BK
    k_end = tl.minimum((k_tile_start + k_tile_count) * BK, K)

    rows = tl.arange(0, MP)
    acc = tl.zeros((MP, BN), tl.float32)
    for k0 in range(k_start, k_end, BK):
        ks = k0 + tl.arange(0, BK)
        w = tl.load(
            W + cols[None, :].to(tl.int64) * SW + ks[:, None],
            (cols[None, :] < N) & (ks[:, None] < k_end),
            other=0,
        )
        x = tl.load(
            X + rows[:, None] * SX + ks[None, :],
            (rows[:, None] < M) & (ks[None, :] < k_end),
            other=0,
        )
        acc += tl.dot(x, w.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16))

    p_base = Partial + pid_k.to(tl.int64) * SP_K
    tl.store(
        p_base + rows[:, None].to(tl.int64) * SP_M + cols[None, :],
        acc,
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@triton.jit
def _e22_splitk_reduce_kernel(
    Partial,
    S,
    B,
    Y,
    N,
    SP_K,
    SP_M,
    SY,
    HAS_BIAS: tl.constexpr,
    SPLIT_K: tl.constexpr,
    RBN: tl.constexpr,
    SOFTCAP: tl.constexpr = 0.0,
    SC_INV: tl.constexpr = 0.0,
):
    """Deterministic fixed-order FP32 Split-K Stage 2 reduction + scale/bias/softcap."""
    pid_n = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    cols = pid_n * RBN + tl.arange(0, RBN)
    cm = cols < N
    scale = tl.load(S + cols, cm, other=0.0)
    if HAS_BIAS:
        bias = tl.load(B + cols, cm, other=0.0).to(tl.float32)
    sp_k = SP_K.to(tl.int64)
    base = Partial + row * SP_M + cols
    acc = tl.zeros((RBN,), tl.float32)
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(base + s * sp_k, cm, other=0.0)
    acc *= scale
    if HAS_BIAS:
        acc += bias
    if SOFTCAP > 0.0:
        sc = acc.to(Y.dtype.element_ty).to(tl.float32) * SC_INV
        sc = _e22_libdevice.tanh(sc.to(Y.dtype.element_ty).to(tl.float32))
        acc = sc.to(Y.dtype.element_ty).to(tl.float32) * SOFTCAP
    tl.store(Y + row * SY + cols, acc.to(Y.dtype.element_ty), cm)


_E22_FP8_DFLASH_OPT = __import__("os").environ.get("E22_FP8_DFLASH_OPT", "0") == "1"


def _e22_fp8_splitk_config(n: int, k: int, m: int = 1) -> tuple[int, int, int, int, int] | None:
    """Wave-aligned Split-K for DFlash 2 starved FP8 GEMVs (100% disjoint from target shapes).

    - conv_proj (N=576, K=2304): BN=32, BK=256, SK=9 -> 162 CTAs (1.41-1.54x at M=1..32).
    - DFlash fc/down/o_proj (N<=2560, K>=4096) when E22_FP8_DFLASH_OPT=1:
      M<=16: BN=32, BK=128/256, SK=4 (df_down 1.09x, df_fc 1.04x).
      M>16:  BN=64 (or 32 for K>=9216), BK=128, SK=4 (df_fc 1.37x, df_down 1.28x, df_o_proj 1.17x).
    """
    if not _E22_FP8_SPLITK or k < 1024:
        return None
    if n <= 1024:
        bn = 32
        bk = 128 if m > 32 else (256 if k >= 2048 else 128)
        n_tiles = triton.cdiv(n, bn)
        k_tiles = triton.cdiv(k, bk)
        max_sk = min(k_tiles, 16, max(1, _SM120_NUM_SMS // max(n_tiles, 1)))
        if max_sk < 2:
            return None
        divisors = [s for s in range(2, max_sk + 1) if k_tiles % s == 0]
        sk = divisors[-1] if (divisors and n_tiles * divisors[-1] >= int(0.80 * n_tiles * max_sk)) else max_sk
        stages = 2 if triton.cdiv(k_tiles, sk) <= 2 else 3
        return bn, bk, sk, 4, stages
    if _E22_FP8_DFLASH_OPT and n <= 2560 and k >= 4096:
        if m > 16:
            bn = 32 if k >= 9216 else 64
            return bn, 128, 4, 4, 3
        if k >= 6144:
            bk = 256 if k >= 9216 else 128
            return 32, bk, 4, 4, 3
    return None


def _e22_fp8_weight(weight: torch.Tensor):
    """(uint8 E4M3 codes, fp32 row scales) for a bf16 weight, quantized on first use; None during capture."""
    if _E22_FP8_FULL:
        full = _e22_fp8_full_lookup(weight)
        if full is not None:
            return full
    key = (weight.data_ptr(), tuple(weight.shape), weight.stride(0))
    hit = _E22_FP8_WEIGHTS.get(key)
    if hit is not None:
        return hit
    # Allowlist: only model parameters (or views of one, e.g. attention's q/k/v row slices) are cached. A weight
    # built per call has a fresh data_ptr each time; caching it would leak a copy per call.
    base = weight if weight._base is None else weight._base
    if not isinstance(base, torch.nn.Parameter):
        _E22_FP8_SKIPPED[0] += 1
        if _E22_FP8_SKIPPED[0] == 1:
            from vllm.logger import init_logger

            init_logger(__name__).warning("E22_DENSE_FP8: non-parameter weight %s stays bf16", tuple(weight.shape))
        return None
    if torch.cuda.is_current_stream_capturing():
        _E22_FP8_MISSES[0] += 1
        if _E22_FP8_MISSES[0] == 1:
            from vllm.logger import init_logger

            init_logger(__name__).warning("E22_DENSE_FP8: weight %s first seen in capture; bf16 there", key[1:])
        return None
    # Row chunks bound the fp32 temporaries (~110 MB): this runs inside vLLM's memory-profiling pass, whose peak is
    # charged to the KV-cache budget (whole-matrix temporaries of the 0.9 GB head cost ~10 GB of KV cache).
    rows = weight.shape[0]
    codes = torch.empty(weight.shape, dtype=torch.uint8, device=weight.device)
    scale = torch.empty(rows, dtype=torch.float32, device=weight.device)
    for start in range(0, rows, 4096):
        w = weight[start : start + 4096].float()
        s = (w.abs().amax(1) / 448.0).clamp_min(1e-30)
        scale[start : start + 4096] = s
        codes[start : start + 4096] = (w / s[:, None]).clamp_(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
        del w, s
    # Return the chunk temporaries' cached blocks: vLLM sizes the KV cache from device memory after warm-up and
    # capture, and the leftover reservations otherwise cost ~0.3-4 GB (measured: 6.52 GiB KV vs 6.79 needed).
    torch.cuda.empty_cache()
    assert codes.shape == weight.shape and codes.is_contiguous() and scale.shape == (rows,)
    hit = (codes, scale, weight)  # keep the bf16 weight alive so its data_ptr is never reused
    _E22_FP8_WEIGHTS[key] = hit
    total = sum(c.numel() + 4 * s.numel() for c, s, _ in _E22_FP8_WEIGHTS.values())
    if total >> 28 != (total - codes.numel() - 4 * rows) >> 28:  # log every 256 MB
        from vllm.logger import init_logger

        init_logger(__name__).warning("E22_DENSE_FP8: %d weights, %.2f GB of FP8 copies (skipped %d)",
                                      len(_E22_FP8_WEIGHTS), total / 1e9, _E22_FP8_SKIPPED[0])
    return hit


_E22_FP8_TILES = __import__("os").environ.get("E22_FP8_TILES", "1")
assert _E22_FP8_TILES in ("1", "2"), f"E22_FP8_TILES must be 1 or 2, got {_E22_FP8_TILES!r}"
_E22_FP8_TILES = int(_E22_FP8_TILES)


def _e22_fp8_config(n: int, k: int, m: int = 1) -> tuple[int, int, int, int]:
    """(BN, BK, warps, stages) from host/gemv_bench.py on the 5090; E22_FP8_TILES=2 adds the row count
    (r2/gemv_tune.py): the N <= 3072 shapes take BN 16, and above 16 rows the large ones take BN 64 / BK 128."""
    if m > 32:
        # MP=64: keep A(64x128 bf16 = 16KB) + B(128x64 fp8 = 8KB) well within 100KB SMEM.
        if n <= 3072:
            return 32, 128, 4, 3
        return 64, 128, 4, 3
    if _E22_FP8_DFLASH_OPT and m > 16:
        if n == 6144 and k == 2304:  # DFlash2 qkv_proj at 4-stream: 1.42x faster!
            return 32, 256, 2, 3
        if n == 13824 and k == 2304:  # DFlash2 gate_up_proj at 4-stream: 1.19x faster!
            return 128, 128, 4, 3
    if _E22_FP8_DFLASH_OPT and m <= 16 and k == 2304 and 6000 <= n <= 10000:
        return 32, 128, 4, 4  # qkvr & DFlash2 qkv_proj at 1-stream: -0.51 us/call, 0-ULP bit-exact!
    if _E22_FP8_TILES == 2 and k < 9216:
        if n <= 3072:
            return 16, 256, 4, 4
        if m > 16 and n < 100_000:
            return 64, 128, 4, 4
    if n > 100_000:
        return (128, 128, 4, 3) if (_E22_FP8_DFLASH_OPT and m > 16) else (32, 128, 4, 3)
    if n <= 1024 or k >= 9216:
        return 16, 256, 4, 4 if n > 1024 else 3
    if n >= 9216:
        return 32, 128, 4, 4
    return 32, 256, 4, 4


def sm12x_bf16_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    out: torch.Tensor | None = None,
    softcap: float = 0.0,
) -> torch.Tensor:
    """`softcap` > 0 (E22_HEAD_SOFTCAP) also returns `tanh(y / softcap) * softcap` as PyTorch computes it."""
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    m, k = x2.shape
    is_target = weight.untyped_storage().data_ptr() in _E22_TARGET_FULL_PTRS
    assert m <= (MAX_M if is_target else DRAFT_MAX_M)
    n = weight.shape[0]
    if out is None:
        out = torch.empty((m, n), device=x.device, dtype=out_dtype or x.dtype)
    if m and _E22_FP8:
        q = _e22_fp8_weight(weight)
        if q is not None:
            sk_cfg = _e22_fp8_splitk_config(n, k, m)
            if sk_cfg is not None:
                bn, bk, split_k, warps, stages = sk_cfg
                partial = torch.empty((split_k, m, n), device=x2.device, dtype=torch.float32)
                _e22_gemv_fp8_splitk_kernel[(triton.cdiv(n, bn), split_k)](
                    x2,
                    q[0],
                    partial,
                    m,
                    n,
                    k,
                    x2.stride(0),
                    q[0].stride(0),
                    m * n,
                    n,
                    BN=bn,
                    BK=bk,
                    MP=_e22_mp(m),
                    SPLIT_K=split_k,
                    num_warps=warps,
                    num_stages=stages,
                )
                rbn = 64 if n <= 2304 else 128
                _e22_splitk_reduce_kernel[(triton.cdiv(n, rbn), m)](
                    partial,
                    q[1],
                    bias,
                    out,
                    n,
                    m * n,
                    n,
                    out.stride(0),
                    HAS_BIAS=bias is not None,
                    SPLIT_K=split_k,
                    RBN=rbn,
                    SOFTCAP=float(softcap),
                    SC_INV=float(_e22_np.float32(1.0) / _e22_np.float32(softcap)) if softcap else 0.0,
                    num_warps=2 if rbn == 64 else 4,
                )
                return out.view(*lead, n)
            bn, bk, warps, stages = _e22_fp8_config(n, k, m)
            _e22_gemv_fp8_kernel[(triton.cdiv(n, bn),)](
                x2,
                q[0],
                q[1],
                bias,
                out,
                m,
                n,
                k,
                x2.stride(0),
                q[0].stride(0),
                out.stride(0),
                HAS_BIAS=bias is not None,
                BN=bn,
                BK=bk,
                MP=_e22_mp(m),
                PF=(
                    (min(_E22_PDL_LINES, triton.next_power_of_2(triton.cdiv(k, 128))) if _E22_PDL_LINES
                     else triton.next_power_of_2(triton.cdiv(k, 128)))
                    if _E22_FP8_PDL and q[0].stride(1) == 1 and n * k <= _PF_MAX_BYTES
                    else 0
                ),
                USE_PDL=_E22_FP8_PDL,
                SOFTCAP=float(softcap),
                SC_INV=float(_e22_np.float32(1.0) / _e22_np.float32(softcap)) if softcap else 0.0,
                num_warps=warps,
                num_stages=stages,
                launch_pdl=_E22_FP8_PDL,
            )
            return out.view(*lead, n)
    if m:
        _gemv_kernel[(triton.cdiv(n, _BN),)](
            x2,
            weight,
            bias,
            out,
            m,
            n,
            k,
            x2.stride(0),
            weight.stride(0),
            out.stride(0),
            HAS_BIAS=bias is not None,
            BN=_BN,
            BK=128 if m > 32 else _BK,
            MP=_e22_mp(m),
            PF=(
                triton.next_power_of_2(triton.cdiv(k, 64))
                if _E22B_PDL and weight.stride(1) == 1 and 2 * n * k <= _PF_MAX_BYTES
                else 0
            ),
            USE_PDL=_E22B_PDL,
            num_warps=4,
            launch_pdl=_E22B_PDL,
        )
    if softcap and m:  # not the FP8 GEMV: LogitsProcessor's ops
        out.div_(softcap)
        torch.tanh(out, out=out)
        out.mul_(softcap)  # in place: same kernels and values, less memory
    return out.view(*lead, n)


def use_sm12x_bf16_gemv(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> bool:
    is_full = _e22_full_entry(weight) is not None
    is_target = weight.untyped_storage().data_ptr() in _E22_TARGET_FULL_PTRS
    m_cap = MAX_M if is_target else DRAFT_MAX_M
    return (
        x.is_cuda
        and weight.device == x.device
        and x.dtype == weight.dtype == torch.bfloat16
        and x.ndim >= 2
        and weight.ndim == 2
        and x.shape[-1] == weight.shape[1]
        and x.stride(-1) == 1
        and (weight.stride(-1) == 1 or is_full)
        and 0 < x.numel() // x.shape[-1] <= m_cap
        and (
            bias is None
            or (
                bias.dtype == torch.bfloat16
                and bias.device == x.device
                and bias.stride(0) == 1
            )
        )
        and current_platform.is_device_capability_family(120)
    )


_E22_MSEG = __import__("os").environ.get("E22_MSEG", "0")
assert _E22_MSEG in ("0", "1"), f"E22_MSEG must be 0 or 1, got {_E22_MSEG!r}"
_E22_MSEG = _E22_MSEG == "1"


@triton.jit
def _e22_gemv3_kernel(
    X0,
    X1,
    X2,
    W,
    Y,
    M,
    N0,
    N1,
    N2,
    R1,
    R2,
    C1,
    C2,
    P0,
    P01,
    K,
    SX0,
    SX1,
    SX2,
    SW,
    SY,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MP: tl.constexpr,
    PF: tl.constexpr = 0,
    USE_PDL: tl.constexpr = False,
):
    # E22 phase 4: segment s = 0, 1, 2 owns programs [0, P0), [P0, P01), [P01, grid); weight rows start at
    # 0 / R1 / R2 and output columns at 0 / C1 / C2. The body below is _gemv_kernel's, on the segment's
    # X / N / SX and the shifted W / Y bases.
    pid = tl.program_id(0)
    if pid < P0:
        X = X0
        SX = SX0
        N = N0
        Wb = W
        Yb = Y
        lp = pid
    elif pid < P01:
        X = X1
        SX = SX1
        N = N1
        Wb = W + R1.to(tl.int64) * SW
        Yb = Y + C1
        lp = pid - P0
    else:
        X = X2
        SX = SX2
        N = N2
        Wb = W + R2.to(tl.int64) * SW
        Yb = Y + C2
        lp = pid - P01
    cols = lp * BN + tl.arange(0, BN)
    if PF > 0:
        lines = tl.arange(0, PF) * 64
        tl.inline_asm_elementwise(
            "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p prefetch.global.L2 [$1]; mov.b32 $0, 0; }",
            "=r,l,r",
            [
                Wb + cols[:, None].to(tl.int64) * SW + lines[None, :],
                ((cols[:, None] < N) & (lines[None, :] < K)).to(tl.int32),
            ],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    rows = tl.arange(0, MP)
    acc = tl.zeros((MP, BN), tl.float32)
    for k0 in range(0, K, BK):
        if _E22_FP8_LATE and not USE_PDL and k0 + 2 * BK >= K:
            tl.extra.cuda.gdc_launch_dependents()  # E22: let the PDL successor launch for the last steps
        ks = k0 + tl.arange(0, BK)
        w = tl.load(
            Wb + cols[None, :].to(tl.int64) * SW + ks[:, None],
            (cols[None, :] < N) & (ks[:, None] < K),
            other=0,
        )
        x = tl.load(
            X + rows[:, None] * SX + ks[None, :],
            (rows[:, None] < M) & (ks[None, :] < K),
            other=0,
        )
        acc += tl.dot(x, w)
    tl.store(
        Yb + rows[:, None] * SY + cols[None, :],
        acc.to(Y.dtype.element_ty),
        (rows[:, None] < M) & (cols[None, :] < N),
    )


def e22_gemv3(xs, weight, row_ranges):
    """E22 phase 4: bf16 `[x_s @ weight[r0_s:r1_s].T for s in 0..2]` in one launch, as column views
    of one `(m, sum n_s)` buffer; None when the allowlist does not hold (caller takes the 3-launch path)."""
    if _E22_FP8 and _E22_FP8_MSEG and len(xs) == 3 and len(row_ranges) == 3:
        return _e22_gemv3_fp8(xs, weight, row_ranges)
    if not _E22_MSEG or _E22_FP8 or len(xs) != 3 or len(row_ranges) != 3:
        return None
    x2s = [x.reshape(-1, x.shape[-1]) for x in xs]
    m, k = x2s[0].shape
    ns = [r1 - r0 for r0, r1 in row_ranges]
    ok = (
        weight.ndim == 2
        and weight.stride(1) == 1
        and all(0 <= r0 < r1 <= weight.shape[0] for r0, r1 in row_ranges)
        and all(tuple(x2.shape) == (m, k) for x2 in x2s)
        and all(use_sm12x_bf16_gemv(x, weight[r0:r1]) for x, (r0, r1) in zip(xs, row_ranges))
    )
    if not ok:
        return None
    assert row_ranges[0][0] == 0 and 0 < m <= MAX_M, (row_ranges, m)
    out = torch.empty((m, sum(ns)), device=x2s[0].device, dtype=x2s[0].dtype)
    p0 = triton.cdiv(ns[0], _BN)
    p01 = p0 + triton.cdiv(ns[1], _BN)
    grid = p01 + triton.cdiv(ns[2], _BN)
    _e22_gemv3_kernel[(grid,)](
        x2s[0],
        x2s[1],
        x2s[2],
        weight,
        out,
        m,
        ns[0],
        ns[1],
        ns[2],
        row_ranges[1][0],
        row_ranges[2][0],
        ns[0],
        ns[0] + ns[1],
        p0,
        p01,
        k,
        x2s[0].stride(0),
        x2s[1].stride(0),
        x2s[2].stride(0),
        weight.stride(0),
        out.stride(0),
        BN=_BN,
        BK=_BK,
        MP=_e22_mp(m),
        # Track B's per-launch prefetch rule, on each segment's own matrix size (all three are far below it).
        PF=(
            triton.next_power_of_2(triton.cdiv(k, 64))
            if _E22B_PDL and all(2 * n * k <= _PF_MAX_BYTES for n in ns)
            else 0
        ),
        USE_PDL=_E22B_PDL,
        num_warps=4,
        launch_pdl=_E22B_PDL,
    )
    c1, c2 = ns[0], ns[0] + ns[1]
    return out[:, :c1], out[:, c1:c2], out[:, c2:]


_E22_FP8_PREFILL = __import__("os").environ.get("E22_FP8_PREFILL", "w8a8")
assert _E22_FP8_PREFILL in ("w8a8", "w8"), f"E22_FP8_PREFILL must be w8a8 or w8, got {_E22_FP8_PREFILL!r}"
# sentinel storage data_ptr -> (codes uint8 [rows_pad, K], fp32 scales [rows_pad], sentinel, rows)
_E22_FULL: dict = {}
_E22_TARGET_FULL_PTRS: set[int] = set()
_E22_FULL_DONE = [False]
_E22_CUTLASS = []  # [bool] FP8 MMA available, once probed
_E22_FULL_ALLOW = {
    ("Inkling2Attention", "qkvr"),
    ("Inkling2Attention", "wo_ud"),
    ("Inkling2DraftSelfAttention", "qkv_proj"),
    ("Inkling2DraftSelfAttention", "kv_proj_ctx"),
    ("Inkling2DraftSelfAttention", "o_proj"),
    ("Inkling2DraftMLP", "gate_up_proj"),
    ("Inkling2DraftMLP", "down_proj"),
    ("Inkling2ForConditionalGeneration", "lm_head"),
}
_E22_FULL_REQUIRED = {("Inkling2Attention", "qkvr"), ("Inkling2Attention", "wo_ud"),
                      ("Inkling2ForConditionalGeneration", "lm_head")}


def e22_fp8_full_done() -> bool:
    return _E22_FULL_DONE[0]


def _e22_full_entry(weight: torch.Tensor):
    """(codes, scales, first row, rows) of a full-mode sentinel weight or a row slice of one; None otherwise."""
    if not _E22_FULL or weight.ndim != 2 or weight.dtype != torch.bfloat16 or weight.stride(1) != 0:
        return None
    hit = _E22_FULL.get(weight.untyped_storage().data_ptr())
    if hit is None:
        return None
    codes, scale, _, rows = hit
    off, n = weight.storage_offset(), weight.shape[0]
    assert weight.stride(0) == 1 and weight.shape[1] == codes.shape[1] and 0 <= off and off + n <= rows, (
        tuple(weight.shape), weight.stride(), off, rows)
    return codes, scale, off, n


def _e22_fp8_full_lookup(weight: torch.Tensor):
    """(codes, scales) rows of a full-mode weight (or slice), else None."""
    e = _e22_full_entry(weight)
    if e is None:
        return None
    codes, scale, off, n = e
    return codes[off : off + n], scale[off : off + n]


def _e22_quantize_rows(weight: torch.Tensor, pad: int):
    """E4M3 codes + fp32 per-row scales (scale = amax / 448), rows zero-padded to a multiple of `pad`."""
    rows, k = weight.shape
    rows_pad = triton.cdiv(rows, pad) * pad
    codes = torch.zeros((rows_pad, k), dtype=torch.uint8, device=weight.device)
    scale = torch.zeros(rows_pad, dtype=torch.float32, device=weight.device)
    for start in range(0, rows, 4096):  # bounded fp32 temporaries
        w = weight[start : start + 4096].float()
        s = (w.abs().amax(1) / 448.0).clamp_min(1e-30)
        scale[start : start + s.numel()] = s
        codes[start : start + s.numel()] = (w / s[:, None]).clamp_(-448.0, 448.0).to(torch.float8_e4m3fn).view(
            torch.uint8)
        del w, s
    return codes, scale


@torch.no_grad()
def e22_fp8_finalize(*models) -> None:
    """Quantize the allowlisted dense weights of `models` and free their bf16 storage (E22_DENSE_FP8=2)."""
    import gc

    from vllm.logger import init_logger

    log = init_logger(__name__)
    assert _E22_FP8_FULL and not _E22_FULL_DONE[0]
    params, found = {}, set()
    for model in models:
        if model is None:
            continue
        for parent in model.modules():
            for attr, child in parent.named_children():
                # allowlisted by (class or base class, attribute): the loop model subclasses the base model
                keys = {(c.__name__, attr) for c in type(parent).__mro__} & _E22_FULL_ALLOW
                if not keys:
                    continue
                assert len(keys) == 1, keys
                key = keys.pop()
                p = child.weight
                assert isinstance(p, torch.nn.Parameter) and p.is_cuda and p.dtype == torch.bfloat16, key
                assert p.ndim == 2 and p.is_contiguous(), (key, tuple(p.shape), p.stride())
                assert type(child.quant_method).__name__ in ("UnquantizedLinearMethod", "UnquantizedEmbeddingMethod"), (
                    key, type(child.quant_method).__name__)
                assert not hasattr(child, "base_layer"), f"E22_DENSE_FP8=2 does not support LoRA ({key})"
                found.add(key)
                params[id(p)] = p
    missing = _E22_FULL_REQUIRED - found
    assert not missing, f"E22_DENSE_FP8=2: no {missing} in the model"
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    bf16_bytes = fp8_bytes = 0
    for p in params.values():
        rows = p.shape[0]
        codes, scale = _e22_quantize_rows(p.data, 16)
        sentinel = torch.full((rows,), float("nan"), dtype=torch.bfloat16, device=p.device).as_strided(
            tuple(p.shape), (1, 0))
        bf16_bytes += p.numel() * 2
        fp8_bytes += codes.numel() + 4 * scale.numel() + 2 * rows
        p.data = sentinel
        ptr = sentinel.untyped_storage().data_ptr()
        _E22_FULL[ptr] = (codes, scale, sentinel, rows)
        _E22_TARGET_FULL_PTRS.add(ptr)
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    freed = before - torch.cuda.memory_allocated()
    log.warning("E22_DENSE_FP8=2: %d weights (%s) now FP8 only: bf16 %.3f GB -> FP8 %.3f GB, freed %.3f GB; "
                "prefill %s", len(params), sorted(f"{a}.{b}" for a, b in found), bf16_bytes / 1e9, fp8_bytes / 1e9,
                freed / 1e9, _E22_FP8_PREFILL)
    # Invariant: the bf16 storage really went away (nothing else held a reference to it).
    assert freed >= 0.9 * (bf16_bytes - fp8_bytes), (freed, bf16_bytes, fp8_bytes)
    _E22_FULL_DONE[0] = True


@triton.jit
def _e22_mm_fp8w_kernel(
    X, W, S, B, Y, M, N, K, SX, SW, SY,
    HAS_BIAS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr,
):
    pid = tl.program_id(0)
    npm = tl.cdiv(M, BM)
    npn = tl.cdiv(N, BN)
    width = GROUP * npn
    first_m = (pid // width) * GROUP
    gs = min(npm - first_m, GROUP)
    pm = first_m + (pid % width) % gs
    pn = (pid % width) // gs
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        x = tl.load(X + rm[:, None].to(tl.int64) * SX + ks[None, :], (rm[:, None] < M) & (ks[None, :] < K), other=0)
        w = tl.load(W + rn[None, :].to(tl.int64) * SW + ks[:, None], (rn[None, :] < N) & (ks[:, None] < K), other=0)
        acc += tl.dot(x, w.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16))
    acc *= tl.load(S + rn, rn < N, other=0)[None, :]
    if HAS_BIAS:
        acc += tl.load(B + rn, rn < N, other=0).to(tl.float32)[None, :]
    tl.store(Y + rm[:, None].to(tl.int64) * SY + rn[None, :], acc.to(Y.dtype.element_ty),
             (rm[:, None] < M) & (rn[None, :] < N))


def _e22_mm_w8(x2, codes, scale, bias, out):
    m, k = x2.shape
    n = out.shape[1]
    assert x2.stride(1) == 1 and out.stride(1) == 1 and codes.shape[1] == k and codes.stride(1) == 1
    bm, bn, bk = 128, 128, 64
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    _e22_mm_fp8w_kernel[grid](x2, codes, scale, bias, out, m, n, k, x2.stride(0), codes.stride(0), out.stride(0),
                              HAS_BIAS=bias is not None, BM=bm, BN=bn, BK=bk, GROUP=8, num_warps=8, num_stages=3)
    return out


@triton.jit
def _e22_mm_fp8xx_kernel(
    X, XS, W, S, B, Y, M, N, K, SX, SW, SY,
    HAS_BIAS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr,
):
    # W8A8: E4M3 activations (per-token scales XS) x E4M3 weights (per-row scales S) on FP8 tensor cores.
    pid = tl.program_id(0)
    npm = tl.cdiv(M, BM)
    npn = tl.cdiv(N, BN)
    width = GROUP * npn
    first_m = (pid // width) * GROUP
    gs = min(npm - first_m, GROUP)
    pm = first_m + (pid % width) % gs
    pn = (pid % width) // gs
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        x = tl.load(X + rm[:, None].to(tl.int64) * SX + ks[None, :], (rm[:, None] < M) & (ks[None, :] < K), other=0)
        w = tl.load(W + rn[:, None].to(tl.int64) * SW + ks[None, :], (rn[:, None] < N) & (ks[None, :] < K), other=0)
        acc = tl.dot(x.to(tl.float8e4nv, bitcast=True), tl.trans(w.to(tl.float8e4nv, bitcast=True)), acc)
    acc *= tl.load(XS + rm, rm < M, other=0)[:, None] * tl.load(S + rn, rn < N, other=0)[None, :]
    if HAS_BIAS:
        acc += tl.load(B + rn, rn < N, other=0).to(tl.float32)[None, :]
    tl.store(Y + rm[:, None].to(tl.int64) * SY + rn[None, :], acc.to(Y.dtype.element_ty),
             (rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def _e22_act_quant_kernel(X, Q, XS, K, SX, SQ, BLOCK: tl.constexpr):
    # Per-token dynamic E4M3: scale = amax(row) / 448 (vLLM's CUDA quant has no sm_120 image in this build).
    r = tl.program_id(0).to(tl.int64)
    ks = tl.arange(0, BLOCK)
    x = tl.load(X + r * SX + ks, ks < K, other=0).to(tl.float32)
    s = tl.maximum(tl.max(tl.abs(x), 0) / 448.0, 1e-12)
    q = tl.clamp(x / s, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(Q + r * SQ + ks, q.to(tl.uint8, bitcast=True), ks < K)
    tl.store(XS + r, s)


def _e22_w8a8_ok() -> bool:
    # FP8 x FP8 MMA needs sm_89+. (This image's CUTLASS scaled_mm has no sm_120 FP8 kernels: it dispatches
    # to the sm80 path and raises, so the GEMM is Triton.)
    if not _E22_CUTLASS:
        _E22_CUTLASS.append(torch.cuda.get_device_capability() >= (8, 9))
    return _E22_CUTLASS[0]


def _e22_mm_w8a8(x2, codes, scale, bias, out):
    """out [m, n] = (per-token FP8 x) @ codes.T, scaled by x's token scales and the weight row scales."""
    m, k = x2.shape
    n = out.shape[1]
    assert codes.shape == (n, k) and codes.stride(1) == 1 and out.stride(1) == 1 and x2.stride(1) == 1, (
        codes.shape, out.shape)
    xq = torch.empty((m, k), dtype=torch.uint8, device=x2.device)
    xs = torch.empty(m, dtype=torch.float32, device=x2.device)
    _e22_act_quant_kernel[(m,)](x2, xq, xs, k, x2.stride(0), xq.stride(0), BLOCK=triton.next_power_of_2(k),
                                num_warps=8)
    if n <= 1536 or n >= 4096:
        bm, bn, bk, nw, ns = 128, 64, 128, 4, 4
    else:
        bm, bn, bk, nw, ns = 128, 128, 64, 8, 4
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    _e22_mm_fp8xx_kernel[grid](xq, xs, codes, scale, bias, out, m, n, k, xq.stride(0),
                               codes.stride(0), out.stride(0), HAS_BIAS=bias is not None, BM=bm, BN=bn, BK=bk,
                               GROUP=8, num_warps=nw, num_stages=ns)
    return out


def e22_fp8_linear(x, weight, bias=None, out_dtype=None, out=None, softcap=0.0):
    """`x @ weight.T` for a full-mode FP8 weight (or row slice): GEMV for M <= MAX_M, prefill GEMM above."""
    e = _e22_full_entry(weight)
    assert e is not None, "e22_fp8_linear needs an E22_DENSE_FP8=2 weight"
    codes, scale, off, n = e
    lead = x.shape[:-1]
    k = x.shape[-1]
    assert k == codes.shape[1] and x.dtype == torch.bfloat16, (tuple(x.shape), codes.shape, x.dtype)
    x2 = x.reshape(-1, k)
    if x2.stride(1) != 1:
        x2 = x2.contiguous()
    m = x2.shape[0]
    dtype = out.dtype if out is not None else (out_dtype or x.dtype)
    is_target = weight.untyped_storage().data_ptr() in _E22_TARGET_FULL_PTRS
    m_cap = MAX_M if is_target else DRAFT_MAX_M
    if out is None and m <= m_cap:
        return sm12x_bf16_gemv(x2, weight, bias, out_dtype=dtype, softcap=softcap).view(*lead, n)
    if softcap:  # E22_HEAD_SOFTCAP outside the GEMV: LogitsProcessor's ops
        y = e22_fp8_linear(x, weight, bias, out_dtype, out)
        y.div_(softcap)
        torch.tanh(y, out=y)
        y.mul_(softcap)  # in place: same kernels and values, less memory
        return y
    if m == 0:
        return torch.empty((*lead, n), dtype=dtype, device=x.device) if out is None else out
    y = out.view(m, n) if out is not None else torch.empty((m, n), dtype=dtype, device=x.device)
    if _E22_FP8_PREFILL == "w8a8" and dtype == torch.bfloat16 and _e22_w8a8_ok():
        _e22_mm_w8a8(x2.contiguous(), codes[off : off + n], scale[off : off + n], bias, y)
    else:
        _e22_mm_w8(x2, codes[off : off + n], scale[off : off + n], bias, y)
    return out if out is not None else y.view(*lead, n)


_E22_FP8_MSEG = __import__("os").environ.get("E22_FP8_MSEG", "0")
assert _E22_FP8_MSEG in ("0", "1"), f"E22_FP8_MSEG must be 0 or 1, got {_E22_FP8_MSEG!r}"
_E22_FP8_MSEG = _E22_FP8_MSEG == "1"


@triton.jit
def _e22_gemv3_fp8_kernel(
    X0,
    X1,
    X2,
    W,
    S,
    Y,
    M,
    N0,
    N1,
    N2,
    R1,
    R2,
    C1,
    C2,
    P0,
    P01,
    K,
    SX0,
    SX1,
    SX2,
    SW,
    SY,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MP: tl.constexpr,
    USE_PDL: tl.constexpr = False,
    PF: tl.constexpr = 0,
):
    # Segment s = 0, 1, 2 owns programs [0, P0), [P0, P01), [P01, grid); its weight rows and scales start at
    # 0 / R1 / R2 and its output columns at 0 / C1 / C2. The body is _e22_gemv_fp8_kernel's.
    pid = tl.program_id(0)
    if pid < P0:
        X = X0
        SX = SX0
        N = N0
        Wb = W
        Sb = S
        Yb = Y
        lp = pid
    elif pid < P01:
        X = X1
        SX = SX1
        N = N1
        Wb = W + R1.to(tl.int64) * SW
        Sb = S + R1
        Yb = Y + C1
        lp = pid - P0
    else:
        X = X2
        SX = SX2
        N = N2
        Wb = W + R2.to(tl.int64) * SW
        Sb = S + R2
        Yb = Y + C2
        lp = pid - P01
    cols = lp * BN + tl.arange(0, BN)
    if PF > 0:  # E22_FP8_PDL_LINES: the first PF lines of this program's static weight rows -> L2
        lines = tl.arange(0, PF) * 128
        tl.inline_asm_elementwise(
            "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p prefetch.global.L2 [$1]; mov.b32 $0, 0; }",
            "=r,l,r",
            [
                Wb + cols[:, None].to(tl.int64) * SW + lines[None, :],
                ((cols[:, None] < N) & (lines[None, :] < K)).to(tl.int32),
            ],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        if not _E22_FP8_LATE:
            tl.extra.cuda.gdc_launch_dependents()
    rows = tl.arange(0, MP)
    acc = tl.zeros((MP, BN), tl.float32)
    for k0 in range(0, K, BK):
        if _E22_FP8_LATE and k0 + 2 * BK >= K:  # after the wait when PDL-launched
            tl.extra.cuda.gdc_launch_dependents()  # E22: let the PDL successor launch for the last steps
        ks = k0 + tl.arange(0, BK)
        w = tl.load(
            Wb + cols[None, :].to(tl.int64) * SW + ks[:, None],
            (cols[None, :] < N) & (ks[:, None] < K),
            other=0,
        )
        x = tl.load(
            X + rows[:, None] * SX + ks[None, :],
            (rows[:, None] < M) & (ks[None, :] < K),
            other=0,
        )
        acc += tl.dot(x, w.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16))
    acc *= tl.load(Sb + cols, cols < N, other=0)[None, :]
    tl.store(
        Yb + rows[:, None] * SY + cols[None, :],
        acc.to(Y.dtype.element_ty),
        (rows[:, None] < M) & (cols[None, :] < N),
    )


def _e22_gemv3_fp8(xs, weight, row_ranges):
    """E22_FP8_MSEG: the FP8 version of e22_gemv3 (same contract); None when the allowlist does not hold."""
    if weight.ndim != 2 or not all(0 <= r0 < r1 <= weight.shape[0] for r0, r1 in row_ranges):
        return None
    x2s = [x.reshape(-1, x.shape[-1]) for x in xs]
    m, k = x2s[0].shape
    if not (0 < m <= MAX_M and all(tuple(x2.shape) == (m, k) and x2.dtype == torch.bfloat16 for x2 in x2s)):
        return None
    if not all(use_sm12x_bf16_gemv(x, weight[r0:r1]) for x, (r0, r1) in zip(xs, row_ranges)):
        return None
    q = _e22_fp8_weight(weight)  # mode 2: the codes of the whole matrix; mode 1: quantized on first use
    if q is None:
        return None
    codes, scale = q[0], q[1]
    assert codes.shape[1] == k and codes.stride(1) == 1, (tuple(codes.shape), k)
    x2s = [x2 if x2.stride(1) == 1 else x2.contiguous() for x2 in x2s]
    assert row_ranges[0][0] == 0, row_ranges
    ns = [r1 - r0 for r0, r1 in row_ranges]
    out = torch.empty((m, sum(ns)), device=x2s[0].device, dtype=x2s[0].dtype)
    bn, bk, warps, stages = _e22_fp8_config(sum(ns), k, m)  # the fused-projection tile
    p0 = triton.cdiv(ns[0], bn)
    p01 = p0 + triton.cdiv(ns[1], bn)
    grid = p01 + triton.cdiv(ns[2], bn)
    _e22_gemv3_fp8_kernel[(grid,)](
        x2s[0],
        x2s[1],
        x2s[2],
        codes,
        scale,
        out,
        m,
        ns[0],
        ns[1],
        ns[2],
        row_ranges[1][0],
        row_ranges[2][0],
        ns[0],
        ns[0] + ns[1],
        p0,
        p01,
        k,
        x2s[0].stride(0),
        x2s[1].stride(0),
        x2s[2].stride(0),
        codes.stride(0),
        out.stride(0),
        BN=bn,
        BK=bk,
        MP=_e22_mp(m),
        USE_PDL=_E22_FP8_PDL,
        PF=min(_E22_PDL_LINES, triton.next_power_of_2(triton.cdiv(k, 128))) if _E22_FP8_PDL else 0,
        num_warps=warps,
        num_stages=stages,
        launch_pdl=_E22_FP8_PDL,
    )
    c1, c2 = ns[0], ns[0] + ns[1]
    return out[:, :c1], out[:, c1:c2], out[:, c2:]
