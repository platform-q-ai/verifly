# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Loop message controllers, batched over streams.

A controller blends a fp32 message into a fp32 sublayer input `dest`: from
`h = down(rms([dest, message]))` (bf16), `out = (1 - tanh(forget(h))) * dest +
tanh(gain(h)) * message` in fp32, unfused as the reference. The output feeds
the sublayer's RMSNorm, applied in the same kernel.
"""

import torch

from vllm.triton_utils import tl, tldevice, triton

_E22_PDL2_PY = __import__("os").environ.get("E22_PDL2", "0")
assert _E22_PDL2_PY in ("0", "1"), f"E22_PDL2 must be 0 or 1, got {_E22_PDL2_PY!r}"
_E22_PDL2_PY = _E22_PDL2_PY == "1"
_E22_PDL2 = tl.constexpr(_E22_PDL2_PY)

from .norm import rsqrt


_E22_GF_TRITON = __import__("os").environ.get("E22_GF_TRITON", "0")
assert _E22_GF_TRITON in ("0", "1"), f"E22_GF_TRITON must be 0 or 1, got {_E22_GF_TRITON!r}"
_E22_GF_TRITON = _E22_GF_TRITON == "1"
_E22_GF_WAVE = __import__("os").environ.get("E22_GF_WAVE", "0") == "1"  # patch 45
_E22_FUSED_LOOP_CUDA_RAW = __import__("os").environ.get("E22_FUSED_LOOP_CUDA", "0")
_E22_LOOP_CUDA_PARTS = (
    {"pair", "gf", "blend"}
    if _E22_FUSED_LOOP_CUDA_RAW == "1"
    else (set() if _E22_FUSED_LOOP_CUDA_RAW in ("0", "") else {p.strip() for p in _E22_FUSED_LOOP_CUDA_RAW.split(",") if p.strip()})
)


@triton.jit
def _e22_gain_forget_kernel(
    H, W, Out, T, sh_s, sh_t, sw_s, sw_n, N: tl.constexpr, K: tl.constexpr, MP: tl.constexpr, BN: tl.constexpr
):
    # E22_GF_TRITON: tanh(hidden @ W.T) for one stream and BN columns (K fits in one tile).
    s = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    rows = tl.arange(0, MP)
    ks = tl.arange(0, K)
    w = tl.load(W + s * sw_s + cols[None, :].to(tl.int64) * sw_n + ks[:, None], cols[None, :] < N, other=0)  # static
    tl.extra.cuda.gdc_launch_dependents()
    tl.extra.cuda.gdc_wait()
    h = tl.load(H + s * sh_s + rows[:, None] * sh_t + ks[None, :], rows[:, None] < T, other=0)
    acc = tldevice.tanh(tl.dot(h, w))
    tl.store(Out + (s * T + rows[:, None]) * N + cols[None, :], acc, (rows[:, None] < T) & (cols[None, :] < N))


def e22_gain_forget(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    """tanh(hidden @ weight.T) in fp32 (S, T, N) for bf16 hidden (S, T, K) and weight (S, N, K); None if unsupported."""
    s, t, k = hidden.shape
    n = weight.shape[1]
    if (
        not _E22_GF_TRITON
        or t == 0
        or t > 32
        or (s == 1 and t == 1)  # cuBLAS takes another kernel (another sum order) for one row
        or k not in (16, 32, 64, 128)
        or hidden.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or weight.shape != (s, n, k)
        or hidden.stride(2) != 1
        or weight.stride(2) != 1
    ):
        return None
    if "gf" in _E22_LOOP_CUDA_PARTS:
        from .loop_sm120_cuda import e22_gain_forget_cuda

        out_cuda = e22_gain_forget_cuda(hidden, weight, use_pdl=True)
        if out_cuda is not None:
            return out_cuda
    out = torch.empty((s, t, n), device=hidden.device, dtype=torch.float32)
    bn = 128 if _E22_GF_WAVE and s > 1 else 64  # E22_GF_WAVE: one wave of programs for 3 streams
    _e22_gain_forget_kernel[(s, triton.cdiv(n, bn))](
        hidden, weight, out, t, hidden.stride(0), hidden.stride(1), weight.stride(0), weight.stride(1),
        N=n, K=k, MP=16 if t <= 16 else 32, BN=bn, num_warps=4, enable_fp_fusion=False, launch_pdl=True,
    )
    return out


@triton.jit
def _pair_rms_norm_kernel(
    Dest,
    Message,
    Out,
    stride_dest_s,
    T,
    eps,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    MSG_READY: tl.constexpr = False,
):
    if _E22_PDL2:
        tl.extra.cuda.gdc_launch_dependents()
    s = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    if MSG_READY:  # E22: written before the predecessor; load it (and its rstd) before the wait
        message = tl.load(Message + (s * T + t) * D + cols, mask, other=0)
        message_rstd = rsqrt(tl.div_rn(tl.sum(message * message), D) + eps)
    if _E22_PDL2:
        tl.extra.cuda.gdc_wait()
    dest = tl.load(Dest + s * stride_dest_s + t * D + cols, mask, other=0)
    if not MSG_READY:
        message = tl.load(Message + (s * T + t) * D + cols, mask, other=0)
    dest_rstd = rsqrt(tl.div_rn(tl.sum(dest * dest), D) + eps)
    if not MSG_READY:
        message_rstd = rsqrt(tl.div_rn(tl.sum(message * message), D) + eps)
    out = Out + (s * T + t) * (2 * D)
    tl.store(out + cols, (dest * dest_rstd).to(Out.dtype.element_ty), mask)
    tl.store(out + D + cols, (message * message_rstd).to(Out.dtype.element_ty), mask)


def pair_rms_norm(dest: torch.Tensor, message: torch.Tensor, msg_ready: bool = False) -> torch.Tensor:
    """bf16 `(S, T, 2D)` `[rms(dest), rms(message)]` of fp32 `(S, T, D)`
    inputs, weightless; `dest` may broadcast over streams (stride 0)."""
    num_streams, num_tokens, d = message.shape
    assert dest.shape == message.shape and message.is_contiguous()
    assert dest.stride(1) == d and dest.stride(2) == 1
    assert dest.dtype == message.dtype == torch.float32
    if num_tokens and "pair" in _E22_LOOP_CUDA_PARTS:
        from .loop_sm120_cuda import pair_rms_norm_cuda

        out_cuda = pair_rms_norm_cuda(dest, message, msg_ready=msg_ready, use_pdl=_E22_PDL2_PY)
        if out_cuda is not None:
            return out_cuda
    out = message.new_empty((num_streams, num_tokens, 2 * d), dtype=torch.bfloat16)
    if num_tokens:
        _pair_rms_norm_kernel[(num_streams, num_tokens)](
            dest,
            message,
            out,
            dest.stride(0),
            num_tokens,
            1e-6,
            D=d,
            BLOCK=triton.next_power_of_2(d),
            MSG_READY=msg_ready,
            num_warps=8,
            launch_pdl=_E22_PDL2_PY,
        )
    return out


@triton.jit
def _blend_rms_norm_kernel(
    Dest,
    Message,
    GainForget,
    NormW,
    Out,
    stride_dest_s,
    stride_w_s,
    T,
    norm_eps,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    PRE_TANH: tl.constexpr = False,
):
    s = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    row = s * T + t
    if PRE_TANH:
        # E22_GF_TRITON: launched after the gain/forget kernel waited on its predecessor, so dest, message
        # and the norm weight are complete; gain/forget (tanh applied) come after the wait.
        if _E22_PDL2:
            tl.extra.cuda.gdc_launch_dependents()
        dest = tl.load(Dest + s * stride_dest_s + t * D + cols, mask, other=0)
        message = tl.load(Message + row * D + cols, mask, other=0)
        norm_w = tl.load(NormW + s * stride_w_s + cols, mask, other=0).to(tl.float32)
        if _E22_PDL2:
            tl.extra.cuda.gdc_wait()
        gain = tl.load(GainForget + row * (2 * D) + cols, mask, other=0)
        forget = tl.load(GainForget + row * (2 * D) + D + cols, mask, other=0)
    else:
        if _E22_PDL2:
            tl.extra.cuda.gdc_launch_dependents()
            tl.extra.cuda.gdc_wait()
        dest = tl.load(Dest + s * stride_dest_s + t * D + cols, mask, other=0)
        message = tl.load(Message + row * D + cols, mask, other=0)
        gain = tldevice.tanh(tl.load(GainForget + row * (2 * D) + cols, mask, other=0))
        forget = tldevice.tanh(
            tl.load(GainForget + row * (2 * D) + D + cols, mask, other=0)
        )
        norm_w = tl.load(NormW + s * stride_w_s + cols, mask, other=0).to(tl.float32)
    x = (1.0 - forget) * dest + gain * message
    rstd = rsqrt(tl.div_rn(tl.sum(x * x), D) + norm_eps)
    y = x * rstd
    y = y * norm_w
    tl.store(Out + row * D + cols, y.to(Out.dtype.element_ty), mask)


def blend_rms_norm(
    dest: torch.Tensor,
    message: torch.Tensor,
    gain_forget: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    pre_tanh: bool = False,
) -> torch.Tensor:
    """(E22_GF_TRITON: `pre_tanh` = gain_forget already holds the tanh, from e22_gain_forget.)
    bf16 `(S, T, D)` RMSNorm (row `s` of `norm_weight` `(S, D)`) of
    `(1 - tanh(forget)) * dest + tanh(gain) * message`, with fp32 `(S, T, D)`
    `dest` (may broadcast over streams) and `message`, and fp32 `(S, T, 2D)`
    `gain_forget` = `[gain, forget]`. `norm_weight` may broadcast too."""
    num_streams, num_tokens, d = message.shape
    assert dest.shape == message.shape and message.is_contiguous()
    assert dest.stride(1) == d and dest.stride(2) == 1
    assert gain_forget.shape == (num_streams, num_tokens, 2 * d)
    assert gain_forget.is_contiguous() and gain_forget.dtype == torch.float32
    assert norm_weight.shape == (num_streams, d) and norm_weight.stride(1) == 1
    if num_tokens and "blend" in _E22_LOOP_CUDA_PARTS:
        from .loop_sm120_cuda import blend_rms_norm_cuda

        out_cuda = blend_rms_norm_cuda(
            dest, message, gain_forget, norm_weight, norm_eps,
            pre_tanh=pre_tanh, use_pdl=_E22_PDL2_PY,
        )
        if out_cuda is not None:
            return out_cuda
    out = message.new_empty((num_streams, num_tokens, d), dtype=torch.bfloat16)
    if num_tokens:
        _blend_rms_norm_kernel[(num_streams, num_tokens)](
            dest,
            message,
            gain_forget,
            norm_weight,
            out,
            dest.stride(0),
            norm_weight.stride(0),
            num_tokens,
            norm_eps,
            D=d,
            BLOCK=triton.next_power_of_2(d),
            PRE_TANH=pre_tanh,
            num_warps=8,
            # The blend is unfused (no FMA), as the reference.
            enable_fp_fusion=False,
            launch_pdl=_E22_PDL2_PY,
        )
    return out
