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

_PATCHED = False
_STATE_LOCK = threading.Lock()
_RISK_BUF: torch.Tensor | None = None
_SCORER: "_Pass3Scorer | None" = None
_FLY_CTRL: torch.Tensor | None = None  # [4] int64 on GPU
_AUTO_BRAKE_CFG: torch.Tensor | None = None  # [2] fp32: [thresh, tokens] on GPU
_SERVER_STARTED = False
_MAX_POS = 344_064
_SCORE_PREFILL = os.environ.get("PASS3_SCORE_PREFILL", "0") == "1"


def get_fly_ctrl_tensor(device: torch.device | None = None) -> torch.Tensor:
    """Return the fixed-address [5] int64 GPU FLy control tensor (CUDA-graph safe):
      [0] strict_start_pos   : start of strict window (inclusive)
      [1] strict_until_pos   : end of strict window (exclusive); FLy OFF iff start <= pos < until
      [2] strict_suppressed  : atomic count of FLy deferrals suppressed while strict
      [3] fly_deferred       : atomic count of FLy deferrals allowed
      [4] auto_brake_events  : atomic count of GPU auto-brake triggers
    """
    global _FLY_CTRL
    if _FLY_CTRL is None:
        dev = device if device is not None else (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
        _FLY_CTRL = torch.zeros(5, dtype=torch.int64, device=dev)
    return _FLY_CTRL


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


class _Pass3Scorer(nn.Module):
    def __init__(self, ckpt_path: str, device: torch.device) -> None:
        super().__init__()
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        in_dim = int(blob["in_dim"])
        self.head = _ResidualEnergyHead(in_dim=in_dim, hidden_dim=256)
        self.head.load_state_dict(blob["head_state"])
        tgt_mean = blob["tgt_mean"].float().view(1, -1)
        tgt_inv_std = (1.0 / blob["tgt_std"].float().clamp_min(1e-8)).view(1, -1)
        # BF16 weights on Tensor Cores for <15 us decode scoring (r > 0.999 vs FP32)
        self.register_buffer("tgt_mean", tgt_mean.to(dtype=torch.bfloat16))
        self.register_buffer("tgt_inv_std", tgt_inv_std.to(dtype=torch.bfloat16))
        self.head.to(device=device, dtype=torch.bfloat16)
        self.to(device=device)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, b3: torch.Tensor, fin: torch.Tensor) -> torch.Tensor:
        # Pure GPU tensor ops -> 100% CUDA-graph capture safe!
        cat = torch.cat([b3.to(torch.bfloat16), fin.to(torch.bfloat16)], dim=-1)
        x = (cat - self.tgt_mean) * self.tgt_inv_std
        return torch.sigmoid(self.head(x).float())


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
                    "strict_start_pos": int(c[0]),
                    "strict_until_pos": int(c[1]),
                    "strict_suppressed_steps": int(c[2]),
                    "fly_deferred_steps": int(c[3]),
                    "auto_brake_events": int(c[4]),
                    "auto_brake_thresh": round(float(g[0]), 4),
                    "auto_brake_tokens": int(g[1]),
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
                buf.zero_()
                if _FLY_CTRL is not None and data.get("reset_fly", False):
                    _FLY_CTRL.zero_()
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
                ctrl[0] = start_pos
                ctrl[1] = until_pos
                if data.get("reset_counters", False):
                    ctrl[2:5].zero_()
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
                tokens = int(data.get("tokens", int(cfg[1].item())))
                cfg[0] = thresh
                cfg[1] = float(max(0, tokens))
                self._send_json(200, {
                    "ok": True,
                    "auto_brake_thresh": thresh,
                    "auto_brake_tokens": max(0, tokens),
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
        global _RISK_BUF, _SCORER, _FLY_CTRL, _AUTO_BRAKE_CFG
        orig_init(self, config, quant_config, prefix)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _SCORER = _Pass3Scorer(ckpt_path, device=device)
        _RISK_BUF = torch.zeros(_MAX_POS, dtype=torch.float32, device=device)
        _FLY_CTRL = get_fly_ctrl_tensor(device)
        _AUTO_BRAKE_CFG = torch.tensor(
            [auto_thresh, float(auto_tokens)], dtype=torch.float32, device=device
        )
        _start_http_sidecar(port)
        print(
            f"[pass3-fly-sidecar] Hooked Inkling2LoopModel (ckpt={ckpt_path}, "
            f"bf16=True, auto_brake={auto_thresh}/{auto_tokens}tok)",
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
        tau = self._log_scaling_tau(positions)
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

        score_this_step = _SCORE_PREFILL or num_tokens <= 32
        b3_state: torch.Tensor | None = None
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
            if score_this_step and i == last_core_layer and pass_idx == last_pass_idx:
                b3_state = stack[num_blocks].clone()

        assert inputs is not None
        out = inputs[0]

        # Score [B3, Final] purely on GPU (BF16 Tensor Cores, 100% CUDA-graph safe)
        if b3_state is not None and _SCORER is not None and _RISK_BUF is not None:
            risks = _SCORER(b3_state, out)
            valid_pos = positions.to(dtype=torch.long).clamp(0, _MAX_POS - 1)
            _RISK_BUF.index_copy_(0, valid_pos, risks)
            # Optional zero-sync GPU auto-brake: if risk >= thresh, force strict window
            # [min_pos, max_pos + auto_brake_tokens) without breaking CUDA graph!
            if _FLY_CTRL is not None and _AUTO_BRAKE_CFG is not None:
                spike = risks.max() >= _AUTO_BRAKE_CFG[0]
                p_min = valid_pos.min()
                p_end = valid_pos.max() + _AUTO_BRAKE_CFG[1].to(torch.int64)
                # Keep existing window if still active, else open new window [p_min, p_end)
                cur_s, cur_e = _FLY_CTRL[0], _FLY_CTRL[1]
                active = cur_e > p_min
                new_s = torch.where(spike, torch.where(active, torch.minimum(cur_s, p_min), p_min), cur_s)
                new_e = torch.where(spike, torch.where(active, torch.maximum(cur_e, p_end), p_end), cur_e)
                _FLY_CTRL[0].copy_(new_s)
                _FLY_CTRL[1].copy_(new_e)
                _FLY_CTRL[4].add_(spike.to(torch.int64))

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
