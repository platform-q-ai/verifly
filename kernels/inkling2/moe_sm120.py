# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM120/121 expert GEMMs with native NVFP4 MMA and dequantized MXFP8.

Weights remain row-major, while activations retain Inkling2's tile-padded
R8c4/R128c4 layout and its four-or-six quantization and outer row scales.
"""

import torch

from vllm.triton_utils import tl, triton

from .block_scales import _scale_offsets
from .trtllm_bmm import ExpertPlan

_E22_MXFP8_PRELOAD = __import__("os").environ.get("E22_MXFP8_PRELOAD", "0")
assert _E22_MXFP8_PRELOAD in ("0", "1"), f"E22_MXFP8_PRELOAD must be 0 or 1, got {_E22_MXFP8_PRELOAD!r}"
_E22_MXFP8_PRELOAD = _E22_MXFP8_PRELOAD == "1"

_E22_MXFP8_TILE = __import__("os").environ.get("E22_MXFP8_TILE", "")
_E22_MXFP8_TILE = tuple(int(v) for v in _E22_MXFP8_TILE.split(",")) if _E22_MXFP8_TILE else None
assert _E22_MXFP8_TILE is None or (len(_E22_MXFP8_TILE) == 2 and _E22_MXFP8_TILE[0] in (32, 64, 128)
                                   and _E22_MXFP8_TILE[1] in (2, 4, 8)), _E22_MXFP8_TILE

_E22_MOE_TILES = __import__("os").environ.get("E22_MOE_TILES", "0")
assert _E22_MOE_TILES in ("0", "1"), f"E22_MOE_TILES must be 0 or 1, got {_E22_MOE_TILES!r}"
_E22_MOE_TILES = _E22_MOE_TILES == "1"
_E22_XPDL = __import__("os").environ.get("E22_XPDL", "0")
assert _E22_XPDL in ("0", "1", "2"), f"E22_XPDL must be 0, 1 or 2, got {_E22_XPDL!r}"
_E22_XPDL = int(_E22_XPDL)  # 1: PDL + first down weight tile before the wait; 2: also bulk-prefetch the rest
_E22_MOE_TRIGGER = __import__("os").environ.get("E22_MOE_TRIGGER", "0")
assert _E22_MOE_TRIGGER in ("0", "1"), f"E22_MOE_TRIGGER must be 0 or 1, got {_E22_MOE_TRIGGER!r}"
_E22_MOE_TRIGGER_BOOL = _E22_MOE_TRIGGER == "1"
E22_TRIG = tl.constexpr(_E22_MOE_TRIGGER_BOOL)
_E22_MXFP8_DECODE_SCALED = __import__("os").environ.get("E22_MXFP8_DECODE_SCALED", "0") == "1"
_E22_MXFP8_EXACT_TILES = __import__("os").environ.get("E22_MXFP8_EXACT_TILES", "0") == "1"
_E22_MOE_PROJ_TILES = __import__("os").environ.get("E22_MOE_PROJ_TILES", "0") == "1"
_E22_MOE_CUDA_SM120 = __import__("os").environ.get("E22_MOE_CUDA_SM120", "0") == "1"
_E22_MOE_CUDA_PDL = __import__("os").environ.get("E22_MOE_CUDA_PDL", "auto")
_E22_MOE_CUDA_SCOPE = __import__("os").environ.get("E22_MOE_CUDA_SCOPE", "tile16_only")
assert _E22_MOE_CUDA_PDL in ("auto", "0", "1"), _E22_MOE_CUDA_PDL
assert _E22_MOE_CUDA_SCOPE in ("all", "tile16_only", "tile16_p1_only", "p1_only", "tile16_and_p1"), _E22_MOE_CUDA_SCOPE


@triton.jit
def _expert_gemm(
    Act,
    ActScale,
    RowScale,
    Weight,
    WeightScale,
    ExpertScale,
    Out,
    Tiles,
    MAX_CTAS: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    PDL_WAIT: tl.constexpr = False,
    PRELOAD: tl.constexpr = 0,
    TRIG: tl.constexpr = False,
    SWAP_GRID: tl.constexpr = False,
):
    # E22_XPDL: PDL_WAIT waits at entry (the tiles come from the predecessor); PRELOAD (down GEMM) reads the tiles
    # and its first weight K-tile before the wait (see patch_xpdl.py for why the tiles are complete by then).
    if PDL_WAIT:
        tl.extra.cuda.gdc_wait()
    if SWAP_GRID:
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        tile = tl.program_id(2)
    else:
        tile = tl.program_id(0)
        pid_m = tl.program_id(1)
        pid_n = tl.program_id(2)
    if tile >= tl.load(Tiles + 2 * MAX_CTAS):
        if PRELOAD > 0 and tile == 0:
            tl.extra.cuda.gdc_wait()
        return
    expert = tl.load(Tiles + tile).to(tl.int64)
    row_end = tl.load(Tiles + MAX_CTAS + tile)
    rows = tile * TILE + pid_m * BM + tl.arange(0, BM)
    valid = rows < tl.minimum(row_end, (tile + 1) * TILE)
    cols = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    k_first = 0
    if PRELOAD > 0:
        tl.static_assert(not PDL_WAIT)
        tl.static_assert((K // 2) % 16 == 0)
        # E22_XPDL=2: the rest of this program's weight columns -> L2 (contiguous K // 2 bytes per column)
        if PRELOAD == 2:
          tl.inline_asm_elementwise(
            "{ .reg .pred p; setp.ne.b32 p, $2, 0; "
            "@p cp.async.bulk.prefetch.L2.global [$1], $3; mov.b32 $0, 0; }",
            "=r,l,r,r",
            [Weight + (expert * N + cols) * (K // 2), (cols < N).to(tl.int32), (K // 2) + 0 * cols],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
          )
        packed0 = tl.arange(0, BK // 2)
        groups0 = tl.arange(0, BK // 16)
        w0 = tl.load(
            Weight + (expert * N + cols[None, :]) * (K // 2) + packed0[:, None],
            (cols[None, :] < N) & (packed0[:, None] < K // 2),
            other=0,
        )
        w_scale0 = tl.load(
            WeightScale + (expert * N + cols[:, None]) * (K // 16) + groups0[None, :],
            (cols[:, None] < N) & (groups0[None, :] < K // 16),
            other=0.0,
        )
        tl.extra.cuda.gdc_wait()
        a0 = tl.load(
            Act + rows[:, None].to(tl.int64) * (K // 2) + packed0[None, :],
            valid[:, None] & (packed0[None, :] < K // 2),
            other=0,
        )
        a_scale0 = tl.load(
            ActScale + _scale_offsets(rows[:, None], groups0[None, :], K // 16, TILE),
            valid[:, None] & (groups0[None, :] < K // 16),
            other=0.0,
        )
        acc = tl.dot_scaled(a0, a_scale0, "e2m1", w0, w_scale0, "e2m1", acc)
        k_first = 1
    for k in range(k_first, tl.cdiv(K, BK)):
        packed = k * (BK // 2) + tl.arange(0, BK // 2)
        groups = k * (BK // 16) + tl.arange(0, BK // 16)
        a = tl.load(
            Act + rows[:, None].to(tl.int64) * (K // 2) + packed[None, :],
            valid[:, None] & (packed[None, :] < K // 2),
            other=0,
        )
        a_scale = tl.load(
            ActScale + _scale_offsets(rows[:, None], groups[None, :], K // 16, TILE),
            valid[:, None] & (groups[None, :] < K // 16),
            other=0.0,
        )
        w = tl.load(
            Weight + (expert * N + cols[None, :]) * (K // 2) + packed[:, None],
            (cols[None, :] < N) & (packed[:, None] < K // 2),
            other=0,
        )
        w_scale = tl.load(
            WeightScale + (expert * N + cols[:, None]) * (K // 16) + groups[None, :],
            (cols[:, None] < N) & (groups[None, :] < K // 16),
            other=0.0,
        )
        acc = tl.dot_scaled(a, a_scale, "e2m1", w, w_scale, "e2m1", acc)
    if TRIG:
        tl.extra.cuda.gdc_launch_dependents()
    acc *= tl.load(ExpertScale + expert)
    acc *= tl.load(RowScale + rows, valid, other=0)[:, None]
    tl.store(
        Out + rows[:, None].to(tl.int64) * N + cols[None, :],
        acc,
        valid[:, None] & (cols[None, :] < N),
    )


@triton.jit
def _dequant_e4m3(values, exponents):
    exponents = exponents.to(tl.uint32)
    scales = tl.where(exponents == 0, 0x00400000, exponents << 23)
    scales = scales.to(tl.float32, bitcast=True)
    return (values.to(tl.float32) * scales).to(tl.bfloat16)


@triton.jit
def _expand_scales(scales):
    rows: tl.constexpr = scales.shape[0]
    groups: tl.constexpr = scales.shape[1]
    scales = tl.broadcast_to(scales[:, :, None], (rows, groups, 32))
    return tl.reshape(scales, (rows, groups * 32))


@triton.jit
def _mxfp8_gemm(
    Act,
    ActScale,
    Weight,
    WeightScale,
    ExpertScale,
    Out,
    Tiles,
    MAX_CTAS: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
    BN: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    PRELOAD: tl.constexpr = False,
    TRIG: tl.constexpr = False,
):
    T_BLOCKS: tl.constexpr = tl.cdiv(TILE, BT)
    if not PRELOAD:
        tl.extra.cuda.gdc_wait()
    pid_t = tl.program_id(1)
    tile = pid_t // T_BLOCKS
    if tile >= tl.load(Tiles + 2 * MAX_CTAS):
        if PRELOAD and tile == 0:
            tl.extra.cuda.gdc_wait()
        return
    expert = tl.load(Tiles + tile).to(tl.int64)
    row_end = tl.load(Tiles + MAX_CTAS + tile)
    rows = tile * TILE + (pid_t % T_BLOCKS) * BT + tl.arange(0, BT)
    row_mask = rows < tl.minimum(row_end, (tile + 1) * TILE)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    col_mask = cols < N
    weight = Weight + expert * N * K
    weight_scale = WeightScale + expert * N * (K // 32)
    acc = tl.zeros((BN, BT), tl.float32)
    k_first = 0
    if PRELOAD:  # E22_MXFP8_PRELOAD (down GEMM): the first weight K-tile before the wait
        kp0 = tl.arange(0, BK)
        kg0 = tl.arange(0, BK // 32)
        w0 = tl.load(weight + cols[:, None].to(tl.int64) * K + kp0[None, :], col_mask[:, None])
        w_scale0 = tl.load(weight_scale + cols[:, None] * (K // 32) + kg0[None, :], col_mask[:, None])
        tl.extra.cuda.gdc_wait()
        a0 = tl.load(Act + rows[:, None].to(tl.int64) * K + kp0[None, :], row_mask[:, None])
        a_scale0 = _expand_scales(
            tl.load(ActScale + _scale_offsets(rows[:, None], kg0[None, :], K // 32, TILE), row_mask[:, None])
        )
        acc = tl.dot(
            _dequant_e4m3(w0, _expand_scales(w_scale0)), tl.trans(_dequant_e4m3(a0, a_scale0)), acc
        )
        k_first = BK
    for k in range(k_first, K, BK):
        kp = k + tl.arange(0, BK)
        kg = k // 32 + tl.arange(0, BK // 32)
        w = tl.load(
            weight + cols[:, None].to(tl.int64) * K + kp[None, :],
            col_mask[:, None],
        )
        w_scale = _expand_scales(
            tl.load(
                weight_scale + cols[:, None] * (K // 32) + kg[None, :],
                col_mask[:, None],
            )
        )
        a = tl.load(
            Act + rows[:, None].to(tl.int64) * K + kp[None, :],
            row_mask[:, None],
        )
        a_scale = _expand_scales(
            tl.load(
                ActScale + _scale_offsets(rows[:, None], kg[None, :], K // 32, TILE),
                row_mask[:, None],
            )
        )
        acc = tl.dot(
            _dequant_e4m3(w, w_scale), tl.trans(_dequant_e4m3(a, a_scale)), acc
        )
    if TRIG:
        tl.extra.cuda.gdc_launch_dependents()
    acc = acc * tl.load(ExpertScale + expert)
    tl.store(
        Out + rows[None, :].to(tl.int64) * N + cols[:, None],
        acc.to(tl.bfloat16),
        row_mask[None, :] & col_mask[:, None],
    )



@triton.jit
def _mxfp8_gemm_scaled(
    Act,
    ActScale,
    Weight,
    WeightScale,
    ExpertScale,
    Out,
    Tiles,
    MAX_CTAS: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
    BN: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    PRELOAD: tl.constexpr = False,
    TRIG: tl.constexpr = False,
):
    T_BLOCKS: tl.constexpr = tl.cdiv(TILE, BT)
    if not PRELOAD:
        tl.extra.cuda.gdc_wait()
    pid_t = tl.program_id(1)
    tile = pid_t // T_BLOCKS
    if tile >= tl.load(Tiles + 2 * MAX_CTAS):
        if PRELOAD and tile == 0:
            tl.extra.cuda.gdc_wait()
        return
    expert = tl.load(Tiles + tile).to(tl.int64)
    row_end = tl.load(Tiles + MAX_CTAS + tile)
    rows = tile * TILE + (pid_t % T_BLOCKS) * BT + tl.arange(0, BT)
    row_mask = rows < tl.minimum(row_end, (tile + 1) * TILE)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    col_mask = cols < N
    weight = Weight + expert * N * K
    weight_scale = WeightScale + expert * N * (K // 32)
    acc = tl.zeros((BN, BT), tl.float32)
    k_first = 0
    if PRELOAD:
        kp0 = tl.arange(0, BK)
        kg0 = tl.arange(0, BK // 32)
        w0 = tl.load(weight + cols[:, None].to(tl.int64) * K + kp0[None, :], col_mask[:, None], other=0.0)
        w_scale0 = tl.load(weight_scale + cols[:, None] * (K // 32) + kg0[None, :], col_mask[:, None], other=0)
        tl.extra.cuda.gdc_wait()
        a0 = tl.load(Act + rows[:, None].to(tl.int64) * K + kp0[None, :], row_mask[:, None], other=0.0)
        a_scale0 = tl.load(ActScale + _scale_offsets(rows[:, None], kg0[None, :], K // 32, TILE), row_mask[:, None], other=0)
        acc = tl.dot_scaled(w0, w_scale0, "e4m3", tl.trans(a0), a_scale0, "e4m3", acc)
        k_first = BK
    for k in range(k_first, K, BK):
        kp = k + tl.arange(0, BK)
        kg = k // 32 + tl.arange(0, BK // 32)
        w = tl.load(weight + cols[:, None].to(tl.int64) * K + kp[None, :], col_mask[:, None], other=0.0)
        w_scale = tl.load(weight_scale + cols[:, None] * (K // 32) + kg[None, :], col_mask[:, None], other=0)
        a = tl.load(Act + rows[:, None].to(tl.int64) * K + kp[None, :], row_mask[:, None], other=0.0)
        a_scale = tl.load(ActScale + _scale_offsets(rows[:, None], kg[None, :], K // 32, TILE), row_mask[:, None], other=0)
        acc = tl.dot_scaled(w, w_scale, "e4m3", tl.trans(a), a_scale, "e4m3", acc)
    if TRIG:
        tl.extra.cuda.gdc_launch_dependents()
    acc = acc * tl.load(ExpertScale + expert)
    tl.store(
        Out + rows[None, :].to(tl.int64) * N + cols[:, None],
        acc.to(tl.bfloat16),
        row_mask[None, :] & col_mask[:, None],
    )

def bmm(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    row_scale: torch.Tensor | None,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    ones: torch.Tensor,
    tiles: torch.Tensor,
    plan: ExpertPlan,
    projection: int,
) -> torch.Tensor:
    """Multiply quantized expert rows, returning bf16 `[plan.rows, N]`."""
    if weight.dtype == torch.float8_e4m3fn:
        n, k = weight.shape[1:]
        assert k % 128 == 0
        out = torch.empty((plan.rows, n), dtype=torch.bfloat16, device=act.device)
        if plan.tile > 16:
            block_n, block_t, block_k = 128, 64, 256 if k % 256 == 0 else 128
            _mxfp8_gemm_scaled[
                (triton.cdiv(n, block_n), plan.max_ctas * triton.cdiv(plan.tile, block_t))
            ](
                act,
                act_scale,
                weight,
                weight_scale,
                ones,
                out,
                tiles,
                MAX_CTAS=plan.max_ctas,
                N=n,
                K=k,
                TILE=plan.tile,
                BN=block_n,
                BT=block_t,
                BK=block_k,
                num_warps=4,
                num_stages=3,
                launch_pdl=True,
            )
            return out
        if _E22_MXFP8_DECODE_SCALED:
            if plan.max_ctas >= 96:
                if projection == 0 and k % 256 == 0:
                    block_n, block_t, block_k, num_warps, num_stages = 64, 16, 256, 4, 2
                else:
                    block_n, block_t, block_k, num_warps, num_stages = 32, 16, 128, 2, 3
            else:
                if projection == 0:
                    block_n, block_t, block_k, num_warps, num_stages = 128, 16, 128, 4, 2
                else:
                    block_n, block_t, block_k, num_warps, num_stages = 32, 16, 128, 4, 3
            _mxfp8_gemm_scaled[
                (triton.cdiv(n, block_n), plan.max_ctas * triton.cdiv(plan.tile, block_t))
            ](
                act,
                act_scale,
                weight,
                weight_scale,
                ones,
                out,
                tiles,
                MAX_CTAS=plan.max_ctas,
                N=n,
                K=k,
                TILE=plan.tile,
                BN=block_n,
                BT=block_t,
                BK=block_k,
                PRELOAD=_E22_MXFP8_PRELOAD and projection == 1 and plan.tile <= 16,
                TRIG=_E22_MOE_TRIGGER_BOOL and plan.tile <= 16,
                num_warps=num_warps,
                num_stages=num_stages,
                launch_pdl=True,
            )
            return out
        block_n, block_t, block_k, num_warps, num_stages = 128, 16, 128, 4, 3
        if _E22_MXFP8_EXACT_TILES:
            if k % 256 == 0:
                block_n, block_k, num_warps, num_stages = 64, 256, 4, 2
            else:
                block_n, block_k, num_warps, num_stages = (128 if plan.tile <= 8 else 64), 128, 4, 2
        elif _E22_MXFP8_TILE:
            block_n, num_warps = _E22_MXFP8_TILE
        _mxfp8_gemm[
            (triton.cdiv(n, block_n), plan.max_ctas * triton.cdiv(plan.tile, block_t))
        ](
            act,
            act_scale,
            weight,
            weight_scale,
            ones,
            out,
            tiles,
            MAX_CTAS=plan.max_ctas,
            N=n,
            K=k,
            TILE=plan.tile,
            BN=block_n,
            BT=block_t,
            BK=block_k,
            PRELOAD=_E22_MXFP8_PRELOAD and projection == 1 and plan.tile <= 16,
            TRIG=_E22_MOE_TRIGGER_BOOL and plan.tile <= 16,
            num_warps=num_warps,
            num_stages=num_stages,
            launch_pdl=True,
        )
        return out
    assert weight.dtype == torch.uint8
    n, k = weight.shape[1], weight.shape[2] * 2
    if _E22_MOE_CUDA_SM120 and row_scale is not None and plan.tile in (8, 16) and n == 2304 and k in (2304, 1152):
        use_cuda = (
            _E22_MOE_CUDA_SCOPE == "all"
            or (_E22_MOE_CUDA_SCOPE == "tile16_only" and plan.tile == 16 and plan.max_ctas >= 96)
            or (_E22_MOE_CUDA_SCOPE == "tile16_p1_only" and plan.tile == 16 and plan.max_ctas >= 96 and projection == 1)
            or (_E22_MOE_CUDA_SCOPE == "p1_only" and projection == 1)
            or (_E22_MOE_CUDA_SCOPE == "tile16_and_p1" and ((plan.tile == 16 and plan.max_ctas >= 96) or projection == 1))
        )
        if use_cuda:
            from .moe_sm120_cuda import bmm_cuda_nvfp4
            cuda_out = bmm_cuda_nvfp4(
                act, act_scale, row_scale, weight, weight_scale, ones, tiles,
                plan.max_ctas, plan.tile, n, k, projection, _E22_MOE_CUDA_PDL,
            )
            if cuda_out is not None:
                return cuda_out
    block_m, block_n, num_warps = 32, 64, 4
    block_k, num_stages = 512, 2
    swap_grid = False
    if _E22_MOE_TILES and plan.tile <= 16:
        if plan.max_ctas >= 96:
            if _E22_MOE_PROJ_TILES and projection == 1 and k == 1152:
                block_m, block_n, block_k, num_warps, num_stages = 16, 64, 128, 2, 3
                swap_grid = True
            else:
                block_m, block_n, block_k, num_warps, num_stages = 16, 64, 512, 4, 3
        else:
            block_m, block_n, block_k, num_warps, num_stages = 16, 32, 256, 2, 3
    if plan.tile >= 128 and n == 2304 and k in (1152, 2304):
        # Mini's prefill tiles reuse each weight load across more routed rows.
        block_m = 128
        block_n = 128 if plan.tile >= 256 else 64
        block_k = 256
        num_warps = 4 if block_n == 64 else 8
        num_stages = 3
    out = torch.empty((plan.rows, n), dtype=torch.bfloat16, device=act.device)
    assert projection in (0, 1), projection
    grid = (
        (triton.cdiv(n, block_n), triton.cdiv(plan.tile, block_m), plan.max_ctas)
        if swap_grid
        else (plan.max_ctas, triton.cdiv(plan.tile, block_m), triton.cdiv(n, block_n))
    )
    _expert_gemm[grid](
        act,
        act_scale,
        row_scale,
        weight,
        weight_scale,
        ones,
        out,
        tiles,
        MAX_CTAS=plan.max_ctas,
        N=n,
        K=k,
        TILE=plan.tile,
        BM=block_m,
        BN=block_n,
        BK=block_k,
        PDL_WAIT=_E22_XPDL > 0 and projection == 0,
        PRELOAD=_E22_XPDL if projection == 1 else 0,
        TRIG=_E22_MOE_TRIGGER_BOOL and plan.tile <= 16,
        SWAP_GRID=swap_grid,
        num_warps=num_warps,
        num_stages=num_stages,
        launch_pdl=_E22_XPDL > 0,
    )
    return out
