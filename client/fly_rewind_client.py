# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Platform Q.ai
"""Self-Healing Pass-3 Rewind + Dynamic FLy Client for VeriFly (Inkling 2 Mini).

Uses exact token-ID streaming via `/tokenize` + `/v1/completions` (`return_token_ids=True`):
  1. Exact prompt length & token positions (zero heuristic offsets, zero re-tokenization drift,
     100% KV prefix-cache hits on rewind).
  2. Queries ONLY the single exact slot `pos_of_68014 - 1` immediately before `\\n\\n`
     (token ID 68014), avoiding false 0.99+ alarms on `p` / `p + 1` in healthy traces.
  3. Monitors BOTH `<|content_thinking|>` (when `reasoning_effort > 0`) and final
     `<|content_text|>` seamlessly.
  4. On a Pass-3 risk spike, silently rewinds `-3` paragraphs by default (`rewind_paragraphs=3`),
     disables FLy across `[rewind_pos, rewind_pos + strict_recovery_tokens)` via
     `POST :8101/fly_strict` for 100% strict exact recovery, and automatically resumes FLy
     afterwards.
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.request
from typing import Any

_DEFAULT_DOUBLE_NL_ID = 68014
_THINK_RE = re.compile(r"<\|content_thinking\|>(.*?)<\|end_message\|>", re.S)
_TEXT_RE = re.compile(r"<\|content_text\|>(.*?)(?:<\|end_message\|>|$)", re.S)
_SPECIAL_RE = re.compile(r"<\|[a-z_]+\|>")


def _http_json(
    url: str, payload: dict[str, Any] | None = None, timeout: float = 30.0
) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _split_inkling_segments(raw_text: str) -> tuple[str, str]:
    """Split Inkling 2 special-token completion into (thinking, final_text)."""
    think_parts = _THINK_RE.findall(raw_text)
    text_parts = _TEXT_RE.findall(raw_text)
    if think_parts or text_parts:
        thinking = "\n".join(p.strip() for p in think_parts if p.strip())
        final_text = "".join(text_parts).strip()
        return thinking, final_text
    cleaned = _SPECIAL_RE.sub("", raw_text).strip()
    return "", cleaned


def generate_with_self_healing_fly(
    prompt: str,
    *,
    vllm_base: str = "http://127.0.0.1:8100",
    sidecar_base: str = "http://127.0.0.1:8101",
    model: str = "inkling-2-mini",
    max_tokens: int = 2048,
    temperature: float = 0.0,
    reasoning_effort: float = 0.0,
    spike_thresh: float = 0.70,
    resume_thresh: float = 0.25,
    strict_recovery_tokens: int = 160,
    rewind_paragraphs: int = 3,
    max_rewinds: int = 3,
    force_spike_after_boundaries: int | None = None,  # deterministic E2E test hook
) -> dict[str, Any]:
    """Stream exact token IDs from `/v1/completions` with Pass-3 `pos_of_68014 - 1`
    monitoring across thinking & final content -> silent `-N` paragraph rewind
    -> strict exact recovery -> automatic FLy resume."""
    _http_json(f"{sidecar_base}/reset", {"reset_fly": True})
    # Keep blind per-token GPU auto-brake off; this client checks exact pos_of_68014 - 1.
    _http_json(f"{sidecar_base}/fly_auto_brake", {"thresh": 2.0, "tokens": 64})

    # 1) Exact chat-templated prompt token IDs (zero heuristic offset)
    tok_resp = _http_json(
        f"{vllm_base}/tokenize",
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "add_generation_prompt": True,
            "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
        },
    )
    base_prompt_ids: list[int] = [int(t) for t in tok_resp["tokens"]]
    p0 = len(base_prompt_ids)

    # Resolve exact `\n\n` token ID (68014 on Inkling 2 Mini)
    nn_toks = _http_json(
        f"{vllm_base}/tokenize",
        {"model": model, "prompt": "\n\n", "add_special_tokens": False},
    ).get("tokens", [])
    nn_id = int(nn_toks[0]) if len(nn_toks) == 1 else _DEFAULT_DOUBLE_NL_ID

    gen_ids: list[int] = []
    # Exact generated token offsets where each paragraph begins (0 = start of generation)
    para_starts: list[int] = [0]
    boundary_risks: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    rewinds = 0
    total_streamed_tokens = 0
    boundaries_seen = 0
    forced_once = False
    t_wall0 = time.perf_counter()

    while True:
        remaining = max_tokens - len(gen_ids)
        if remaining <= 0:
            break

        full_prompt_ids = base_prompt_ids + gen_ids
        body: dict[str, Any] = {
            "model": model,
            "prompt": full_prompt_ids,
            "max_tokens": remaining,
            "temperature": temperature,
            "stream": True,
            "return_token_ids": True,
            "skip_special_tokens": False,
            "vllm_xargs": {"think_nudge": "off"},
        }
        req = urllib.request.Request(
            f"{vllm_base}/v1/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

        st_before = _http_json(f"{sidecar_base}/fly_status")
        strict_until_target = int(st_before["strict_until_pos"])
        strict_active = strict_until_target > int(st_before["strict_start_pos"])
        strict_resume_min_g = len(gen_ids) + 60
        triggered_rewind = False

        with urllib.request.urlopen(req, timeout=300) as resp:
            for raw in resp:
                s = raw.decode("utf-8").strip()
                if not s.startswith("data: ") or s == "data: [DONE]":
                    continue
                j = json.loads(s[6:])
                for choice in j.get("choices", []):
                    new_ids = choice.get("token_ids") or []
                    if not new_ids:
                        continue
                    for raw_tid in new_ids:
                        tid = int(raw_tid)
                        g_idx = len(gen_ids)
                        exact_pos = p0 + g_idx
                        gen_ids.append(tid)
                        total_streamed_tokens += 1

                        if tid != nn_id or exact_pos <= 0:
                            continue

                        # Query ONLY the single exact slot immediately before 68014 (\n\n)
                        pos_check = exact_pos - 1
                        risk = float(
                            _http_json(
                                f"{sidecar_base}/risks", {"positions": [pos_check]}
                            )["risks"][0]
                        )
                        boundaries_seen += 1
                        boundary_risks.append({"pos": pos_check, "risk": round(risk, 5)})

                        synthetic_spike = (
                            force_spike_after_boundaries is not None
                            and not forced_once
                            and boundaries_seen >= force_spike_after_boundaries
                        )
                        eff_risk = max(risk, 0.99) if synthetic_spike else risk
                        if synthetic_spike:
                            forced_once = True

                        if strict_active:
                            if (
                                exact_pos >= strict_until_target
                                or (len(gen_ids) >= strict_resume_min_g and eff_risk < resume_thresh)
                            ):
                                _http_json(f"{sidecar_base}/fly_strict", {"strict": False})
                                strict_active = False
                                events.append({
                                    "event": "fly_resumed_after_strict",
                                    "pos": pos_check,
                                    "risk": round(eff_risk, 5),
                                })
                        elif eff_risk >= spike_thresh and rewinds < max_rewinds:
                            # Silent -N paragraph rewind (default -3, clamped to 0)
                            idx = max(0, len(para_starts) - max(1, rewind_paragraphs))
                            rewind_g_idx = para_starts[idx]
                            gen_ids = gen_ids[:rewind_g_idx]
                            para_starts = [p for p in para_starts if p <= rewind_g_idx]
                            if not para_starts:
                                para_starts = [0]
                            rewind_pos = p0 + rewind_g_idx
                            until_pos = rewind_pos + strict_recovery_tokens
                            _http_json(
                                f"{sidecar_base}/fly_strict",
                                {"start_pos": rewind_pos, "until_pos": until_pos},
                            )
                            rewinds += 1
                            triggered_rewind = True
                            events.append({
                                "event": "spike_rewind_to_strict",
                                "spike_pos": pos_check,
                                "rewind_pos": rewind_pos,
                                "rewind_paragraphs": rewind_paragraphs,
                                "strict_until_pos": until_pos,
                                "risk": round(eff_risk, 5),
                                "synthetic": synthetic_spike,
                            })
                            break

                        para_starts.append(g_idx + 1)

                    if triggered_rewind:
                        break
                if triggered_rewind:
                    break

        if not triggered_rewind:
            break

    wall_s = max(time.perf_counter() - t_wall0, 1e-6)
    detok = _http_json(
        f"{vllm_base}/detokenize", {"model": model, "tokens": gen_ids}
    )
    raw_text = str(detok.get("prompt", ""))
    thinking, final_text = _split_inkling_segments(raw_text)
    final_status = _http_json(f"{sidecar_base}/fly_status")
    return {
        "text": final_text,
        "thinking": thinking,
        "raw_text": raw_text,
        "token_ids": gen_ids,
        "prompt_tokens": p0,
        "committed_tokens": len(gen_ids),
        "total_streamed_tokens": total_streamed_tokens,
        "rewinds": rewinds,
        "events": events,
        "boundary_risks": boundary_risks,
        "wall_s": round(wall_s, 3),
        "fly_status": final_status,
    }


if __name__ == "__main__":
    prompt = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "Write a complete Python LRUCache class with O(1) get/put and unit tests. Output only the code."
    )
    effort = float(sys.argv[2]) if len(sys.argv) > 2 else 0.99
    res = generate_with_self_healing_fly(prompt, reasoning_effort=effort)
    summary = {k: v for k, v in res.items() if k not in ("text", "thinking", "raw_text", "token_ids")}
    print(json.dumps(summary, indent=2))
    print(f"Thinking chars: {len(res['thinking'])} | Final chars: {len(res['text'])}")
