# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Platform Q.ai
"""Self-Healing Pass-3 Rewind + Dynamic FLy Client for Inkling 2 Mini (V7.1).

Streams generation at ~845 tok/s (FLy ON), monitors Pass-3 risk at paragraph
boundaries (`\\n\\n`) via :8101/risks, and on a risk spike:
  1. Silently rewinds to just before the spike (instant KV prefix-cache hit).
  2. Turns FLy OFF (`POST :8101/fly_strict`) across the recovery window so
     the rewound section runs under 100% strict exact verification.
  3. Automatically turns FLy BACK ON once generation crosses `until_pos`
     (or the next clean paragraph clears below `resume_thresh`).
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from typing import Any


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 30.0) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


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
    max_rewinds: int = 3,
    force_spike_after_chars: int | None = None,  # for deterministic end-to-end testing
) -> dict[str, Any]:
    """Run streaming generation with live Pass-3 spike detection -> silent rewind
    -> strict exact recovery -> automatic FLy re-enable."""
    _http_json(f"{sidecar_base}/reset", {"reset_fly": True})
    # Disable blind per-token auto-brake: pass3_universal_v2.pt is calibrated for
    # \n\n paragraph boundaries (0.0% FPR), so this controller gates FLy at \n\n.
    _http_json(f"{sidecar_base}/fly_auto_brake", {"thresh": 2.0, "tokens": 64})

    # Query exact prompt token length via vLLM /tokenize once (< 2 ms)
    base_prompt_toks = len(
        _http_json(f"{vllm_base}/tokenize", {"model": model, "prompt": prompt}).get("tokens", [])
    ) + 12  # chat template wrapper tokens

    prefix_text = ""
    rewinds = 0
    events: list[dict[str, Any]] = []
    total_gen_tokens = 0
    t_wall0 = time.perf_counter()
    forced_once = False

    while True:
        messages: list[dict[str, str]] = [{"role": "user", "content": prompt}]
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max(64, max_tokens - total_gen_tokens),
            "temperature": temperature,
            "stream": True,
            "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
            "vllm_xargs": {"think_nudge": "off"},
            "stream_options": {"include_usage": True},
        }
        if prefix_text:
            messages.append({"role": "assistant", "content": prefix_text})
            body["continue_final_message"] = True
            body["add_generation_prompt"] = False

        req = urllib.request.Request(
            f"{vllm_base}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

        chunk_buf = ""
        para_starts: list[tuple[int, int]] = [(0, 0)]  # (char_offset_in_chunk, approx_tok_offset)
        prefix_toks = (
            len(_http_json(f"{vllm_base}/tokenize", {"model": model, "prompt": prefix_text}).get("tokens", []))
            if prefix_text
            else 0
        )
        prompt_toks = base_prompt_toks + prefix_toks
        chunk_toks = 0
        triggered_rewind = False
        strict_active = False
        strict_checked_para = False

        st_before = _http_json(f"{sidecar_base}/fly_status")
        if st_before["strict_until_pos"] > st_before["strict_start_pos"]:
            strict_active = True

        with urllib.request.urlopen(req, timeout=300) as resp:
            for raw in resp:
                s = raw.decode("utf-8").strip()
                if not s.startswith("data: ") or s == "data: [DONE]":
                    continue
                j = json.loads(s[6:])
                if j.get("usage"):
                    prompt_toks = int(j["usage"].get("prompt_tokens", prompt_toks))
                    chunk_toks = int(j["usage"].get("completion_tokens", chunk_toks))
                for c in j.get("choices", []):
                    d = c.get("delta", {})
                    piece = d.get("content") or ""
                    if not piece:
                        if d.get("reasoning_content") or d.get("reasoning"):
                            chunk_toks += 1
                        continue
                    prev_len = len(chunk_buf)
                    chunk_buf += piece
                    chunk_toks += 1

                    # Check paragraph boundaries (\n\n) or closing code-fence (```)
                    window = chunk_buf[max(0, prev_len - 3) :]
                    if "\n\n" in window or ("\n```" in window and len(chunk_buf) > 20):
                        cur_pos = max(1, prompt_toks + chunk_toks - 1)
                        risk_vals = _http_json(
                            f"{sidecar_base}/risks",
                            {"positions": list(range(max(0, cur_pos - 4), cur_pos + 1))},
                        )["risks"]
                        max_risk = max(risk_vals) if risk_vals else 0.0

                        synthetic_spike = (
                            force_spike_after_chars is not None
                            and not forced_once
                            and len(chunk_buf) >= force_spike_after_chars
                        )
                        if synthetic_spike:
                            forced_once = True
                            max_risk = max(max_risk, 0.99)

                        if strict_active:
                            # Wait until recovery crosses strict_until_pos OR a substantial
                            # clean paragraph (>= 60 tokens) clears below resume_thresh.
                            if (
                                cur_pos >= st_before["strict_until_pos"]
                                or (chunk_toks >= 60 and max_risk < resume_thresh)
                            ):
                                _http_json(f"{sidecar_base}/fly_strict", {"strict": False})
                                strict_active = False
                                events.append({
                                    "event": "fly_resumed_after_strict",
                                    "pos": cur_pos,
                                    "risk": round(max_risk, 4),
                                })
                        elif max_risk >= spike_thresh and rewinds < max_rewinds:
                            rewind_char, _ = para_starts[-1]
                            prefix_text = prefix_text + chunk_buf[:rewind_char]
                            # Compute exact token position of the rewound assistant prefix!
                            rewound_prefix_toks = (
                                len(
                                    _http_json(
                                        f"{vllm_base}/tokenize",
                                        {"model": model, "prompt": prefix_text},
                                    ).get("tokens", [])
                                )
                                if prefix_text
                                else 0
                            )
                            rewind_pos = max(0, base_prompt_toks + rewound_prefix_toks - 16)
                            until_pos = base_prompt_toks + rewound_prefix_toks + strict_recovery_tokens
                            _http_json(
                                f"{sidecar_base}/fly_strict",
                                {"start_pos": rewind_pos, "until_pos": until_pos},
                            )
                            rewinds += 1
                            triggered_rewind = True
                            events.append({
                                "event": "spike_rewind_to_strict",
                                "pos": cur_pos,
                                "rewind_pos": rewind_pos,
                                "strict_until_pos": until_pos,
                                "risk": round(max_risk, 4),
                                "synthetic": synthetic_spike,
                            })
                            break

                        para_starts.append((len(chunk_buf), chunk_toks))

                if triggered_rewind:
                    break

        total_gen_tokens += chunk_toks
        if not triggered_rewind:
            prefix_text += chunk_buf
            break

    wall_s = max(time.perf_counter() - t_wall0, 1e-6)
    final_status = _http_json(f"{sidecar_base}/fly_status")
    return {
        "text": prefix_text,
        "rewinds": rewinds,
        "events": events,
        "wall_s": round(wall_s, 3),
        "approx_tokens": total_gen_tokens,
        "fly_status": final_status,
    }


if __name__ == "__main__":
    prompt = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "Write a complete Python LRUCache class with O(1) get/put and unit tests. Output only the code."
    )
    res = generate_with_self_healing_fly(prompt)
    print(json.dumps({k: v for k, v in res.items() if k != "text"}, indent=2))
    print(f"Output chars: {len(res['text'])}")
