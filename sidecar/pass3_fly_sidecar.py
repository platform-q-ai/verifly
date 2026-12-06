# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Platform Q.ai
"""Risk-Aware Pass-3 + Dynamic FLy Sidecar for Inkling 2 Mini on vLLM (RTX 5090).

Enhancements over standalone read-only pass3_sidecar.py:
  1. Preserves 100% of the existing :8101 HTTP API (/health, /reset, /risks, /range).
  2. Runs the 2.4 MB Pass-3 MLP in BF16 on Tensor Cores and skips large prefill
     chunks (num_tokens > 32) by default so decode tax drops from ~50 us -> ~10-15 us
     and prefill remains at full 20k tok/s (set PASS3_SCORE_PREFILL=1 to score prefill).
  3. Exposes a CUDA-graph-safe GPU control tensor `_FLY_CTRL` ([4] int64):
       [0] strict_until_pos      : FLy is OFF for pos < strict_until_pos, ON for pos >= strict_until_pos
       [1] strict_suppressed     : atomic count of FLy deferrals suppressed while strict
       [2] fly_deferred          : atomic count of FLy deferrals allowed
       [3] auto_brake_events     : atomic count of GPU auto-brake triggers
  4. Dynamic HTTP control endpoints on :8101 (zero restart, mid-stream effect):
       GET  /fly_status
       POST /fly_strict {"until_pos": int} | {"strict": bool}
       POST /fly_auto_brake {"thresh": float, "tokens": int}
  5. Optional zero-sync GPU auto-brake: when Pass-3 risk spikes >= auto_brake_thresh
     during decode, GPU immediately bumps strict_until_pos >= max_pos + auto_brake_tokens
     so FLy yields to strict exact verification automatically, then resumes afterwards.
"""
from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_PATCHED = False
_STATE_LOCK = threading.Lock()
_RISK_BUF: torch.Tensor | None = None
_SCORER: "_Pass3Scorer | None" = None
_FLY_CTRL: torch.Tensor | None = None  # [32] int64 on GPU (2x 128B cache lines)
_CTRL_STREAM: torch.cuda.Stream | None = None  # dedicated non-capturing stream for HTTP writes
_AUTO_BRAKE_CFG: torch.Tensor | None = None  # [2] fp32: [thresh, tokens] on GPU
_AUTO_BRAKE_ENABLED = False
_ALL_STRICT = False
_SERVER_STARTED = False
_MAX_POS = 344_064
_SCORE_PREFILL = os.environ.get("PASS3_SCORE_PREFILL", "0") == "1"

# Cache-line separated indices inside _FLY_CTRL ([32] int64 = 256 bytes):
#   Cache line 0 (byte 0..127, read-mostly): [0] strict_start, [1] strict_until
#   Cache line 1 (byte 128..255, atomics):   [16] suppressed, [17] deferred, [18] auto_brake
_FLY_CTRL_SIZE = 32
_IDX_START = 0
_IDX_UNTIL = 1
_IDX_SUPPRESSED = 16
_IDX_DEFERRED = 17
_IDX_AUTO_BRAKE = 18


def get_fly_ctrl_tensor(device: torch.device | None = None) -> torch.Tensor:
    """Return the fixed-address [32] int64 GPU FLy control tensor (CUDA-graph safe).

    Separates read-only window bounds ([0..1]) from atomic counters ([16..18])
    onto distinct 128-byte cache lines to eliminate multi-stream false sharing.
    """
    global _FLY_CTRL
    if _FLY_CTRL is None:
        dev = device if device is not None else (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
        _FLY_CTRL = torch.zeros(_FLY_CTRL_SIZE, dtype=torch.int64, device=dev)
    return _FLY_CTRL


def is_all_strict() -> bool:
    """True when /fly_strict globally forces strict verification across all positions."""
    return _ALL_STRICT


class _ResidualEnergyHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.0),
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Dropout(0.0),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


_TRITON_KERNELS: tuple[Any, Any] | None = None


def _get_triton_kernels() -> tuple[Any, Any] | None:
    """Lazily compile/cache the fused Triton Pass-3 scorer kernels (safe for sitecustomize)."""
    global _TRITON_KERNELS
    if _TRITON_KERNELS is not None:
        return _TRITON_KERNELS
    try:
        import triton
        import triton.language as tl
    except Exception:
        return None

    @triton.jit
    def _pass3_proj_splitk_kernel(
        X, Mean, Wt, Bias, Part, M,
        K: tl.constexpr, N: tl.constexpr,
        SX, SWT,
        MP: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, KCHUNK: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        rows = tl.arange(0, MP)
        cols = pid_n * BN + tl.arange(0, BN)
        rm = rows < M
        cm = cols < N
        acc = tl.zeros((MP, BN), tl.float32)
        k_lo = pid_k * KCHUNK
        for k0 in range(0, KCHUNK, BK):
            ks = k_lo + k0 + tl.arange(0, BK)
            km = ks < K
            x = tl.load(X + rows[:, None] * SX + ks[None, :], rm[:, None] & km[None, :], other=0.0).to(tl.float32)
            mu = tl.load(Mean + ks, km, other=0.0)
            xc = (x - mu[None, :]).to(tl.bfloat16)
            w = tl.load(Wt + ks[:, None] * SWT + cols[None, :], km[:, None] & cm[None, :], other=0)
            acc += tl.dot(xc, w)
        if HAS_BIAS and pid_k == 0:
            acc += tl.load(Bias + cols, cm, other=0.0)[None, :]
        tl.store(Part + ((pid_k * MP + rows[:, None]) * N + cols[None, :]), acc, rm[:, None] & cm[None, :])

    @triton.jit
    def _pass3_tail_fused_kernel(
        Part_b3, Part_fin, LnW, LnB, W2T, B2, W3, B3_scalar, Out, Pos, RiskBuf,
        FlyCtrl, AutoBrakeCfg, ActiveTokens,
        M, MAX_POS, MP: tl.constexpr, NK: tl.constexpr,
        WRITE_OUT: tl.constexpr, SCATTER_BUF: tl.constexpr, CHECK_AB: tl.constexpr,
        USE_ACTIVE_LIM: tl.constexpr = False,
    ):
        row = tl.program_id(0)
        if row >= M:
            return
        if USE_ACTIVE_LIM:
            if row >= tl.load(ActiveTokens):
                return
        c256 = tl.arange(0, 256)
        h1 = tl.zeros((256,), tl.float32)
        for k in tl.static_range(NK):
            off = (k * MP + row) * 256 + c256
            h1 += tl.load(Part_b3 + off) + tl.load(Part_fin + off)
        mean = tl.sum(h1, 0) * (1.0 / 256.0)
        diff = h1 - mean
        var = tl.sum(diff * diff, 0) * (1.0 / 256.0)
        inv_std = tl.math.rsqrt(var + 1e-5)
        x1 = diff * inv_std * tl.load(LnW + c256) + tl.load(LnB + c256)
        a1 = 0.5 * x1 * (1.0 + tl.extra.cuda.libdevice.erf(x1 * 0.7071067811865475))
        c64 = tl.arange(0, 64)
        w2 = tl.load(W2T + c256[:, None] * 64 + c64[None, :])
        h2 = tl.sum(a1[:, None] * w2, axis=0) + tl.load(B2 + c64)
        a2 = 0.5 * h2 * (1.0 + tl.extra.cuda.libdevice.erf(h2 * 0.7071067811865475))
        logit = tl.sum(a2 * tl.load(W3 + c64), axis=0) + B3_scalar
        risk = tl.sigmoid(logit)
        is_ok = (risk == risk) & (risk >= 0.0) & (risk <= 1.0)
        if WRITE_OUT:
            tl.store(Out + row, tl.where(is_ok, risk, 0.0))
        if SCATTER_BUF and is_ok:
            p = tl.load(Pos + row).to(tl.int64)
            if (p >= 0) & (p < MAX_POS):
                tl.store(RiskBuf + p, risk)
        if CHECK_AB and is_ok:
            ab_thresh = tl.load(AutoBrakeCfg + 0)
            if (ab_thresh <= 1.0) & (risk >= ab_thresh):
                p_ab = tl.load(Pos + row).to(tl.int64)
                if (p_ab >= 0) & (p_ab < MAX_POS):
                    ab_toks = tl.load(AutoBrakeCfg + 1).to(tl.int64)
                    p_end = tl.minimum(p_ab + ab_toks, MAX_POS)
                    tl.atomic_max(FlyCtrl + 1, p_end)
                    tl.atomic_add(FlyCtrl + 18, 1)

    _TRITON_KERNELS = (_pass3_proj_splitk_kernel, _pass3_tail_fused_kernel)
    return _TRITON_KERNELS


class _Pass3Scorer(nn.Module):
    def __init__(self, ckpt_path: str, device: torch.device) -> None:
        super().__init__()
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        in_dim = int(blob["in_dim"])
        head = _ResidualEnergyHead(in_dim=in_dim, hidden_dim=256)
        head.load_state_dict(blob["head_state"])

        # Fold purely-multiplicative inv_std into Linear1 in FP32 and split W1 = [W1_b3, W1_fin]
        # so B3 is projected immediately at Layer 17 Pass 3 (no stack.clone(), no torch.cat,
        # no mul!). Keep (x - mean) BEFORE the BF16 matmul to prevent catastrophic cancellation
        # on high-magnitude outlier channels (tgt_mean norm ~215, std down to 0.088).
        lin1: nn.Linear = head.net[0]  # type: ignore[assignment]
        w1 = lin1.weight.detach().float()
        b1 = lin1.bias.detach().float()
        tgt_mean = blob["tgt_mean"].to(device=w1.device, dtype=torch.float32).view(1, -1)
        tgt_inv_std = (1.0 / blob["tgt_std"].to(device=w1.device, dtype=torch.float32).clamp_min(1e-8)).view(1, -1)
        w1_eff = w1 * tgt_inv_std
        half = in_dim // 2

        self.in_half = half
        self.hidden_dim = int(w1.shape[0])
        self.register_buffer("mean_b3", tgt_mean[:, :half].to(dtype=torch.bfloat16).contiguous())
        self.register_buffer("mean_fin", tgt_mean[:, half:].to(dtype=torch.bfloat16).contiguous())
        self.register_buffer("mean_b3_f32", tgt_mean[0, :half].contiguous())
        self.register_buffer("mean_fin_f32", tgt_mean[0, half:].contiguous())
        self.register_buffer("w1_b3_t", w1_eff[:, :half].t().to(dtype=torch.bfloat16).contiguous())
        self.register_buffer("w1_fin_t", w1_eff[:, half:].t().to(dtype=torch.bfloat16).contiguous())
        self.register_buffer("b1", b1.to(dtype=torch.bfloat16).contiguous())
        self.register_buffer("b1_f32", b1.contiguous())

        # Pre-extracted FP32 tail params for the 3-kernel fused Triton decode path (8.5x faster
        # at M=32, avoiding a 52.6 us cuBLASLt split-K heuristic bug on F.linear tn layout).
        ln1: nn.LayerNorm = head.net[1]  # type: ignore[assignment]
        lin2: nn.Linear = head.net[4]  # type: ignore[assignment]
        lin3: nn.Linear = head.net[7]  # type: ignore[assignment]
        self.register_buffer("ln_w_f32", ln1.weight.detach().float().contiguous())
        self.register_buffer("ln_b_f32", ln1.bias.detach().float().contiguous())
        self.register_buffer("w2_t_f32", lin2.weight.detach().float().t().contiguous())
        self.register_buffer("b2_f32", lin2.bias.detach().float().contiguous())
        self.register_buffer("w3_f32", lin3.weight.detach().float().view(-1).contiguous())
        self.b3_scalar = float(lin3.bias.detach().float().item())
        self._triton_kernels = (
            _get_triton_kernels()
            if (self.in_half % 384 == 0 and self.hidden_dim == 256 and int(lin2.out_features) == 64)
            else None
        )

        self.tail = nn.Sequential(*list(head.net.children())[1:]).to(device=device, dtype=torch.bfloat16)
        self.to(device=device)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def score_b3(self, b3: torch.Tensor) -> torch.Tensor:
        """Project centered B3 hidden state at Layer 17 Pass 3 (no clone/cat/mul)."""
        m = b3.shape[0]
        if self._triton_kernels is not None and b3.is_cuda and 0 < m <= 64 and b3.stride(-1) == 1:
            mp = 16 if m <= 16 else (32 if m <= 32 else 64)
            nk = self.in_half // 384  # 6 for K=2304
            part = torch.empty((nk, mp, 256), device=b3.device, dtype=torch.float32)
            self._triton_kernels[0][(16, nk)](
                b3, self.mean_b3_f32, self.w1_b3_t, self.b1_f32, part, m,
                K=self.in_half, N=256, SX=b3.stride(0), SWT=self.w1_b3_t.stride(0),
                MP=mp, BN=16, BK=128, KCHUNK=384, HAS_BIAS=True,
                num_warps=4, num_stages=3,
            )
            return part
        return torch.addmm(self.b1, b3.to(torch.bfloat16) - self.mean_b3, self.w1_b3_t)

    def finish(
        self,
        h_b3: torch.Tensor,
        fin: torch.Tensor,
        positions: torch.Tensor | None = None,
        risk_buf: torch.Tensor | None = None,
        return_risks: bool = True,
        fly_ctrl: torch.Tensor | None = None,
        auto_brake_cfg: torch.Tensor | None = None,
        active_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Fuse centered Final projection + LayerNorm + GELU + Linear2 + GELU + Linear3 + sigmoid + NaN-safe risk scatter + optional GPU auto-brake."""
        if h_b3.ndim == 3 and self._triton_kernels is not None:
            m = fin.shape[0]
            nk, mp = h_b3.shape[0], h_b3.shape[1]
            part_fin = torch.empty_like(h_b3)
            self._triton_kernels[0][(16, nk)](
                fin, self.mean_fin_f32, self.w1_fin_t, self.b1_f32, part_fin, m,
                K=self.in_half, N=256, SX=fin.stride(0), SWT=self.w1_fin_t.stride(0),
                MP=mp, BN=16, BK=128, KCHUNK=384, HAS_BIAS=False,
                num_warps=4, num_stages=3,
            )
            scatter = positions is not None and risk_buf is not None
            check_ab = scatter and fly_ctrl is not None and auto_brake_cfg is not None
            out = torch.empty((m,), device=fin.device, dtype=torch.float32) if return_risks else self.b2_f32
            pos_ptr = positions if scatter else self.b2_f32
            buf_ptr = risk_buf if scatter else self.b2_f32
            fc_ptr = fly_ctrl if check_ab else self.b2_f32
            ab_ptr = auto_brake_cfg if check_ab else self.b2_f32
            act_ptr = active_tokens if active_tokens is not None else self.b2_f32
            self._triton_kernels[1][(m,)](
                h_b3, part_fin,
                self.ln_w_f32, self.ln_b_f32, self.w2_t_f32, self.b2_f32,
                self.w3_f32, self.b3_scalar, out, pos_ptr, buf_ptr,
                fc_ptr, ab_ptr, act_ptr,
                m, _MAX_POS, MP=mp, NK=nk,
                WRITE_OUT=return_risks, SCATTER_BUF=scatter, CHECK_AB=check_ab,
                USE_ACTIVE_LIM=active_tokens is not None, num_warps=4,
            )
            return out if return_risks else None
        h1 = torch.addmm(h_b3, fin.to(torch.bfloat16) - self.mean_fin, self.w1_fin_t)
        risks = torch.sigmoid(self.tail(h1).squeeze(-1).float())
        if positions is not None and risk_buf is not None:
            valid_pos = positions.to(dtype=torch.long).clamp(0, _MAX_POS - 1)
            finite = torch.isfinite(risks)
            risk_buf.index_copy_(0, valid_pos, torch.where(finite, risks, risk_buf[valid_pos]))
        return risks if return_risks else None

    def forward(self, b3: torch.Tensor, fin: torch.Tensor) -> torch.Tensor:
        return self.finish(self.score_b3(b3), fin)


def _start_http_sidecar(port: int) -> None:
    global _SERVER_STARTED
    with _STATE_LOCK:
        if _SERVER_STARTED:
            return
        _SERVER_STARTED = True

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {
                    "ok": _RISK_BUF is not None,
                    "max_pos": _MAX_POS,
                    "fly_ctrl": _FLY_CTRL is not None,
                })
                return
            if self.path == "/fly_status":
                ctrl = _FLY_CTRL
                cfg = _AUTO_BRAKE_CFG
                if ctrl is None or cfg is None:
                    self._send_json(503, {"error": "fly_ctrl not initialized"})
                    return
                c = ctrl.detach().cpu().tolist()
                g = cfg.detach().cpu().tolist()
                self._send_json(200, {
                    "strict_start_pos": int(c[_IDX_START]),
                    "strict_until_pos": int(c[_IDX_UNTIL]),
                    "strict_suppressed_steps": int(c[_IDX_SUPPRESSED]),
                    "fly_deferred_steps": int(c[_IDX_DEFERRED]),
                    "auto_brake_events": int(c[_IDX_AUTO_BRAKE]),
                    "auto_brake_thresh": round(float(g[0]), 4),
                    "auto_brake_tokens": int(g[1]),
                    "auto_brake_in_graph": _AUTO_BRAKE_ENABLED,
                })
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(body.decode("utf-8")) if body else {}
            except Exception:
                self._send_json(400, {"error": "invalid json"})
                return

            buf = _RISK_BUF
            if buf is None:
                self._send_json(503, {"error": "risk buffer not initialized yet"})
                return

            if self.path == "/reset":
                global _ALL_STRICT, _CTRL_STREAM
                buf.zero_()
                if _FLY_CTRL is not None and data.get("reset_fly", False):
                    _FLY_CTRL.zero_()
                    _ALL_STRICT = False
                self._send_json(200, {"ok": True})
                return

            if self.path == "/fly_strict":
                ctrl = _FLY_CTRL
                if ctrl is None:
                    self._send_json(503, {"error": "fly_ctrl not initialized"})
                    return
                if "until_pos" in data:
                    start_pos = max(0, int(data.get("start_pos", 0)))
                    until_pos = max(0, int(data["until_pos"]))
                elif "strict" in data:
                    start_pos = 0
                    until_pos = _MAX_POS if bool(data["strict"]) else 0
                else:
                    self._send_json(400, {"error": "provide until_pos (int) or strict (bool)"})
                    return
                with _STATE_LOCK:
                    pair = torch.tensor([start_pos, until_pos], dtype=torch.int64, device=ctrl.device)
                    if ctrl.is_cuda:
                        if _CTRL_STREAM is None:
                            _CTRL_STREAM = torch.cuda.Stream(device=ctrl.device)
                        with torch.cuda.stream(_CTRL_STREAM):
                            ctrl[_IDX_START : _IDX_UNTIL + 1].copy_(pair, non_blocking=True)
                            if data.get("reset_counters", False):
                                ctrl[_IDX_SUPPRESSED : _IDX_AUTO_BRAKE + 1].zero_()
                        _CTRL_STREAM.synchronize()
                    else:
                        ctrl[_IDX_START : _IDX_UNTIL + 1].copy_(pair)
                        if data.get("reset_counters", False):
                            ctrl[_IDX_SUPPRESSED : _IDX_AUTO_BRAKE + 1].zero_()
                    _ALL_STRICT = (start_pos == 0 and until_pos >= _MAX_POS)
                self._send_json(200, {
                    "ok": True,
                    "strict_start_pos": start_pos,
                    "strict_until_pos": until_pos,
                })
                return

            if self.path == "/fly_auto_brake":
                cfg = _AUTO_BRAKE_CFG
                if cfg is None:
                    self._send_json(503, {"error": "auto_brake_cfg not initialized"})
                    return
                thresh = float(data.get("thresh", float(cfg[0].item())))
                tokens = max(0, int(data.get("tokens", int(cfg[1].item()))))
                with _STATE_LOCK:
                    pair = torch.tensor([thresh, float(tokens)], dtype=torch.float32, device=cfg.device)
                    if cfg.is_cuda:
                        if _CTRL_STREAM is None:
                            _CTRL_STREAM = torch.cuda.Stream(device=cfg.device)
                        with torch.cuda.stream(_CTRL_STREAM):
                            cfg[0:2].copy_(pair, non_blocking=True)
                        _CTRL_STREAM.synchronize()
                    else:
                        cfg[0:2].copy_(pair)
                self._send_json(200, {
                    "ok": True,
                    "auto_brake_thresh": thresh,
                    "auto_brake_tokens": tokens,
                    "auto_brake_in_graph": _AUTO_BRAKE_ENABLED,
                })
                return

            if self.path == "/risks":
                pos = data.get("positions", [])
                if not isinstance(pos, list):
                    self._send_json(400, {"error": "positions must be list[int]"})
                    return
                if not pos:
                    self._send_json(200, {"risks": []})
                    return
                idx = torch.tensor(
                    [max(0, min(_MAX_POS - 1, int(p))) for p in pos],
                    dtype=torch.long,
                    device=buf.device,
                )
                vals = buf[idx].detach().cpu().tolist()
                self._send_json(200, {"risks": [round(float(v), 5) for v in vals]})
                return

            if self.path == "/range":
                start = max(0, int(data.get("start", 0)))
                end = min(_MAX_POS, int(data.get("end", start)))
                vals = buf[start:end].detach().cpu().tolist()
                self._send_json(200, {"risks": [round(float(v), 5) for v in vals]})
                return

            self._send_json(404, {"error": "not found"})

    srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    print(f"[pass3-fly-sidecar] HTTP sidecar listening on 0.0.0.0:{port}", flush=True)


def install_pass3_hook() -> None:
    global _PATCHED
    if _PATCHED:
        return
    ckpt_path = os.environ.get("PASS3_SIDECAR_CKPT", "/pass3_sidecar/pass3_universal_v2.pt")
    if not os.path.exists(ckpt_path):
        return
    port = int(os.environ.get("PASS3_SIDECAR_PORT", "8101"))
    auto_thresh = float(os.environ.get("PASS3_AUTO_BRAKE_THRESH", "0.75"))
    auto_tokens = int(os.environ.get("PASS3_AUTO_BRAKE_TOKENS", "64"))

    try:
        from vllm.models.inkling2.nvidia import loop as loop_mod
    except Exception:
        return

    _PATCHED = True
    orig_init = loop_mod.Inkling2LoopModel.__init__

    def _patched_init(self: Any, config: Any, quant_config: Any, prefix: str) -> None:
        global _RISK_BUF, _SCORER, _FLY_CTRL, _AUTO_BRAKE_CFG, _AUTO_BRAKE_ENABLED
        orig_init(self, config, quant_config, prefix)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _SCORER = _Pass3Scorer(ckpt_path, device=device)
        _RISK_BUF = torch.zeros(_MAX_POS, dtype=torch.float32, device=device)
        _FLY_CTRL = get_fly_ctrl_tensor(device)
        # Auto-brake check is fused directly into _pass3_tail_fused_kernel (0 extra launches),
        # so runtime POST /fly_auto_brake always works inside captured CUDA graphs.
        _AUTO_BRAKE_ENABLED = True
        _AUTO_BRAKE_CFG = torch.tensor(
            [auto_thresh, float(auto_tokens)], dtype=torch.float32, device=device
        )
        _start_http_sidecar(port)
        print(
            f"[pass3-fly-sidecar] Hooked Inkling2LoopModel (ckpt={ckpt_path}, "
            f"bf16_folded=True, auto_brake={auto_thresh}/{auto_tokens}tok, "
            f"in_graph={_AUTO_BRAKE_ENABLED})",
            flush=True,
        )

    def _patched_forward(
        self: Any,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor,
    ) -> Any:
        num_tokens, hidden = inputs_embeds.shape
        core = self.loop_core
        num_passes = self.config.num_loop_passes
        stack = inputs_embeds.new_empty((self._max_loop_blocks() + 1, num_tokens, hidden))
        stack[0].copy_(inputs_embeds)
        tau_pos = positions
        if (
            os.environ.get("E22_DFLASH_TREE", "0") == "1"
            and num_tokens <= 128
            and self.config.log_scaling_n_floor is not None
        ):
            from vllm.v1.worker.gpu.spec_decode.dflash2.tree_state import get_tree_state

            tau_pos = positions + get_tree_state(positions.device).batch_pos_delta[:num_tokens]
        tau = self._log_scaling_tau(tau_pos)
        workspace = self.allreduce_workspace
        plan = [(False, False)] * 2
        if workspace is not None and loop_mod.conv_metadata(self.layers[0].conv_state) is not None:
            plan = workspace.plan(num_tokens)

        visits = [(i, 0) for i in range(core.start)]
        visits += [(i, p) for p in range(num_passes) for i in core]
        visits += [(i, 0) for i in range(core.stop, len(self.layers))]
        aux_hidden_states = []
        self._e22_messages = None
        sink = getattr(self, "_e22_aux_sink", None)
        if sink is not None and not (
            num_tokens <= sink.shape[0]
            and sink.shape[1] == (len(self.aux_hidden_state_layers) + 1) * hidden
            and sink.dtype == inputs_embeds.dtype
        ):
            sink = None
        num_blocks = 0
        inputs = bank = prelude_blocks = prelude_partial = prelude_dests = None
        nocopy = loop_mod._E22_PASS_NOCOPY and core.start % self.block_size == 0
        self._e22_nocopy = False

        score_this_step = _SCORE_PREFILL or num_tokens <= 64
        h_b3: torch.Tensor | None = None
        last_core_layer = core.stop - 1
        last_pass_idx = num_passes - 1

        for visit, (i, pass_idx) in enumerate(visits):
            looped = pass_idx > 0
            if i == core.start and not looped:
                prelude_blocks = num_blocks
                prelude_partial = stack[num_blocks] if nocopy else stack[num_blocks].clone()
            elif i == core.start:
                assert prelude_blocks is not None and prelude_partial is not None
                batch_msgs = (
                    loop_mod._E22_MSG_BATCH
                    and num_tokens * self.message_queries.shape[1] <= 256
                )
                self._e22_nocopy = nocopy and batch_msgs
                if self._e22_nocopy:
                    bank = stack[prelude_blocks + 1 : num_blocks + 1]
                else:
                    bank = stack[prelude_blocks + 1 : num_blocks + 1].clone()
                if batch_msgs:
                    self._e22_messages = loop_mod.attn_res(
                        bank[:1],
                        bank[1],
                        None,
                        self.message_queries.view(-1, hidden),
                        None,
                        0.0,
                        True,
                        force_row=True,
                    )
                num_blocks = prelude_blocks
                if not nocopy:
                    stack[num_blocks].copy_(prelude_partial)
                if prelude_dests is None:
                    query = self.attn_res.attn_queries[i - 1]
                    prelude_dests = loop_mod.attn_res(
                        stack[:num_blocks],
                        prelude_partial,
                        None,
                        query,
                        None,
                        0.0,
                        True,
                    )
                inputs = prelude_dests
            if visit in self.aux_hidden_state_layers:
                if sink is not None:
                    k = len(aux_hidden_states)
                    dst = sink[:num_tokens, k * hidden : (k + 1) * hidden]
                    dst.copy_(stack[num_blocks])
                    aux_hidden_states.append(dst)
                else:
                    aux_hidden_states.append(stack[num_blocks].clone())
            if visit + 1 == len(visits):
                next_query, next_norm = self.attn_res.output_query, self.norm
            else:
                next_i, next_pass = visits[visit + 1]
                next_query = self.attn_res.attn_queries[next_i - 1]
                next_norm = None if next_pass else self.layers[next_i].attn_norm
            self._e22_discard_mix = (
                visit + 1 < len(visits)
                and visits[visit + 1][0] == core.start
                and visits[visit + 1][1] > 0
            )
            num_blocks, inputs = self._run_layer(
                i,
                pass_idx,
                stack,
                num_blocks,
                inputs,
                bank if looped else None,
                next_query,
                next_norm,
                positions,
                tau,
                plan,
            )
            if score_this_step and i == last_core_layer and pass_idx == last_pass_idx and _SCORER is not None:
                h_b3 = _SCORER.score_b3(stack[num_blocks])

        assert inputs is not None
        out = inputs[0]

        # Score [B3, Final] purely on GPU (folded BF16 Tensor Cores + fused NaN-safe risk scatter
        # + fused runtime-toggleable GPU auto-brake, 0 extra launches, 100% CUDA-graph safe)
        active_buf = None
        if os.environ.get("E22_AV_GPU_FRESH", "0") == "1" and num_tokens <= 16:
            from vllm.models.inkling2.nvidia.ops.moe import get_active_tokens_buf

            active_buf = get_active_tokens_buf(out.device)
        if h_b3 is not None and _SCORER is not None and _RISK_BUF is not None:
            _SCORER.finish(
                h_b3,
                out,
                positions=positions,
                risk_buf=_RISK_BUF,
                return_risks=False,
                fly_ctrl=_FLY_CTRL,
                auto_brake_cfg=_AUTO_BRAKE_CFG,
                active_tokens=active_buf,
            )
        if active_buf is not None:
            # Always reset active_tokens at the end of a T<=16 target forward (inside CUDAGraph)
            # so a subsequent prefill or multi-stream step can never observe a stale bs=1 mask.
            active_buf.fill_(65536)

        if self.aux_hidden_state_layers:
            if sink is not None:
                k = len(aux_hidden_states)
                dst = sink[:num_tokens, k * hidden : (k + 1) * hidden]
                dst.copy_(out)
                return out, [*aux_hidden_states, dst]
            return out, [*aux_hidden_states, out]
        return out

    loop_mod.Inkling2LoopModel.__init__ = _patched_init
    loop_mod.Inkling2LoopModel.forward = _patched_forward
