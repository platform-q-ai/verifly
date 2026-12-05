#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify VeriFly's live zero-restart Strict <-> FLy toggle and end-to-end
spike -> silent rewind -> strict recovery -> automatic FLy resume loop."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "client"))
from fly_rewind_client import _http_json, generate_with_self_healing_fly  # noqa: E402

VLLM_BASE = os.environ.get("VERIFLY_URL", "http://127.0.0.1:8100")
SIDECAR_BASE = os.environ.get("VERIFLY_SIDECAR_URL", "http://127.0.0.1:8101")
MODEL = os.environ.get("VERIFLY_MODEL", "inkling-2-mini")


def _gen(prompt: str, max_tokens: int = 512) -> tuple[float, str]:
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "ignore_eos": True,
        "chat_template_kwargs": {"reasoning_effort": 0.0},
        "vllm_xargs": {"think_nudge": "off"},
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{VLLM_BASE}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    f = l = None
    usage = None
    chunks: list[str] = []
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw in resp:
            s = raw.decode("utf-8").strip()
            if not s.startswith("data: ") or s == "data: [DONE]":
                continue
            j = json.loads(s[6:])
            if j.get("usage"):
                usage = j["usage"]
            for c in j.get("choices", []):
                d = c.get("delta", {})
                ch = (d.get("content") or "") + (
                    d.get("reasoning_content") or d.get("reasoning") or ""
                )
                if ch:
                    now = time.perf_counter()
                    if f is None:
                        f = now
                    l = now
                    chunks.append(ch)
    assert f is not None and l is not None and usage is not None
    tps = usage["completion_tokens"] / max(l - f, 1e-6)
    digest = hashlib.sha256("".join(chunks).encode("utf-8")).hexdigest()[:12]
    return tps, digest


def main() -> None:
    print("1) Checking sidecar health...")
    health = _http_json(f"{SIDECAR_BASE}/health")
    assert health.get("ok") and health.get("fly_ctrl"), health
    _http_json(f"{SIDECAR_BASE}/reset", {"reset_fly": True})

    prompt = (
        "Write a complete Rust module implementing an LRU cache with O(1) get and put, "
        "generic over key and value, with unit tests. Output only the code."
    )
    _gen(prompt, max_tokens=128)  # warmup

    print("2) Testing live Strict <-> FLy toggle (zero restart)...")
    _http_json(f"{SIDECAR_BASE}/fly_strict", {"strict": True, "reset_counters": True})
    tps_s1, h_s1 = _gen(prompt)
    st_s = _http_json(f"{SIDECAR_BASE}/fly_status")
    tps_s2, h_s2 = _gen(prompt)

    _http_json(f"{SIDECAR_BASE}/fly_strict", {"strict": False, "reset_counters": True})
    tps_f, h_f = _gen(prompt)
    st_f = _http_json(f"{SIDECAR_BASE}/fly_status")

    print(f"   STRICT: {tps_s1:.1f} / {tps_s2:.1f} tok/s | det={h_s1 == h_s2} | suppressed={st_s['strict_suppressed_steps']} deferred={st_s['fly_deferred_steps']}")
    print(f"   FLy   : {tps_f:.1f} tok/s | suppressed={st_f['strict_suppressed_steps']} deferred={st_f['fly_deferred_steps']}")
    assert h_s1 == h_s2
    assert st_s["strict_suppressed_steps"] > 0 and st_s["fly_deferred_steps"] == 0
    assert st_f["fly_deferred_steps"] > 0 and st_f["strict_suppressed_steps"] == 0

    print("3) Testing end-to-end spike -> silent rewind -> strict recovery -> FLy resume...")
    res = generate_with_self_healing_fly(
        "Implement class LRUCache(capacity: int) with get(key)->int (-1 if missing) and put(key, value), "
        "plus function merge_intervals(intervals: list[list[int]]) -> list[list[int]], "
        "plus function edit_distance(a: str, b: str) -> int. Output only Python code, no tests.",
        vllm_base=VLLM_BASE,
        sidecar_base=SIDECAR_BASE,
        model=MODEL,
        max_tokens=1536,
        force_spike_after_chars=200,
        strict_recovery_tokens=160,
    )
    m = re.findall(r"```(?:python)?\n(.*?)```", res["text"], flags=re.S)
    code = m[0] if m else res["text"]
    ns: dict = {}
    exec(compile(code, "<verifly_rewind>", "exec"), ns)
    c = ns["LRUCache"](2)
    c.put(1, 1)
    c.put(2, 2)
    assert c.get(1) == 1
    c.put(3, 3)
    assert c.get(2) == -1
    assert ns["merge_intervals"]([[1, 3], [2, 6], [8, 10]]) == [[1, 6], [8, 10]]
    assert ns["edit_distance"]("horse", "ros") == 3
    assert res["rewinds"] >= 1
    assert res["fly_status"]["strict_suppressed_steps"] > 0
    assert res["fly_status"]["fly_deferred_steps"] > 0
    _http_json(f"{SIDECAR_BASE}/reset", {"reset_fly": True})
    print("ALL VERIFLY CHECKS PASSED!")


if __name__ == "__main__":
    main()
