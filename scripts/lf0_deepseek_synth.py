# SPDX-License-Identifier: Apache-2.0
"""Optional grounded DeepSeek pilot generator for lf0_jax WSD decay (Astra S2.4).

Generates bounded, grounded, filler-free synthetic text across 6 targeted families
using DeepSeek's OpenAI-compatible chat endpoint (`deepseek-flash` default), enforces
a strict USD budget cap, tracks billed input/output tokens, warns or pauses during
peak hours, and outputs JSONL compatible with `lf0_daytona_build_v2.py --split decay
--deepseek-jsonl`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import random
import re
import threading
import time
import urllib.request

# Off-peak rates for deepseek-flash (USD per 1M tokens)
OFFPEAK_IN_USD_PER_M = 0.15
OFFPEAK_OUT_USD_PER_M = 0.60
PEAK_IN_USD_PER_M = 0.30
PEAK_OUT_USD_PER_M = 1.20

PROMPT_FAMILIES: list[tuple[str, float, str]] = [
    (
        "science_explain",
        0.30,
        "Write a clear, factual elementary science explanation grounded strictly in the passage below. "
        "No greetings, no assistant framing, no headings that say 'Sure' or 'Explanation'. Plain prose only.",
    ),
    (
        "science_qa",
        0.25,
        "From the passage below, write 2 concise science questions with direct grounded answers formatted as "
        "'Question: ... Answer: ...'. Output only the QA pairs with no preamble.",
    ),
    (
        "procedural_causal",
        0.15,
        "Rewrite the core everyday procedure or causal sequence from the passage below as natural, concrete "
        "step-by-step English prose describing what happens next and why. Output only the rewritten text.",
    ),
    (
        "narrative_cont",
        0.15,
        "Rewrite the passage below into crisp, cohesive narrative prose preserving every entity, place, and "
        "causal link so the final sentence follows tightly from context. Output only the narrative.",
    ),
    (
        "coref_counterfactual",
        0.10,
        "Using the facts in the passage below, write one brief scenario and its counterfactual variant where "
        "changing a single constraint switches which entity acts or what occurs. Output only the text.",
    ),
    (
        "verified_reasoning",
        0.05,
        "Summarize the passage below into a compact two-to-four-step logical chain ending in a grounded "
        "conclusion. Do not invent facts outside the passage. Output only the reasoning text.",
    ),
]

_FILLER_RE = re.compile(
    r"^\s*(?:sure[,!.:]?|certainly[,!.:]?|here(?:'s| is)\b|as an ai\b|of course[,!.:]?|below is\b)",
    re.IGNORECASE,
)


def is_manila_peak(utc_now: datetime | None = None) -> bool:
    """DeepSeek peak hours: weekdays 01:00-04:00 & 06:00-10:00 UTC (09:00-12:00 & 14:00-18:00 UTC+8)."""
    now = utc_now or datetime.now(timezone.utc)
    if now.weekday() >= 5:
        return False
    hm = now.hour * 60 + now.minute
    return (60 <= hm < 240) or (360 <= hm < 600)


def is_clean_generation(text: str, min_chars: int = 120) -> bool:
    if not text or len(text.strip()) < min_chars:
        return False
    if _FILLER_RE.match(text):
        return False
    return True


def _pick_family(rng: random.Random) -> tuple[str, str]:
    names = [f[0] for f in PROMPT_FAMILIES]
    weights = [f[1] for f in PROMPT_FAMILIES]
    p_map = {f[0]: f[2] for f in PROMPT_FAMILIES}
    chosen = rng.choices(names, weights=weights, k=1)[0]
    return chosen, p_map[chosen]


def _estimate_cost(in_tok: int, out_tok: int, peak: bool) -> float:
    ir = PEAK_IN_USD_PER_M if peak else OFFPEAK_IN_USD_PER_M
    or_ = PEAK_OUT_USD_PER_M if peak else OFFPEAK_OUT_USD_PER_M
    return (in_tok * ir + out_tok * or_) / 1_000_000.0


def _call_deepseek(
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    passage: str,
    max_tokens: int,
    timeout_s: float = 60.0,
) -> tuple[str, int, int]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": passage[:3500]},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "stream": False,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    msg = body["choices"][0]["message"]["content"] or ""
    usage = body.get("usage") or {}
    return msg.strip(), int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))


def _load_seeds(seed_jsonl: Path | None, limit: int) -> list[str]:
    if seed_jsonl is not None:
        out: list[str] = []
        with seed_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                txt = obj.get("text") or ""
                if len(txt) >= 120:
                    out.append(txt)
                    if len(out) >= limit:
                        break
        return out
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    out = []
    for row in ds:
        txt = row.get("text") or ""
        if len(txt) >= 240:
            out.append(txt)
            if len(out) >= limit:
                break
    return out


def _run_smoke_test(out_path: Path) -> int:
    rng = random.Random(2026)
    seen_fams: set[str] = set()
    accepted = 0
    rejected = 0
    total_cost = 0.0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mock_good = (
        "Sunlight warms the surface soil while dry air pulls moisture upward from shallow roots. "
        "When cloud cover blocks incoming light, evaporation drops and surface temperatures cool steadily."
    )
    mock_bad = "Sure, here is the rewritten explanation of the passage you provided for your research model."
    assert not is_clean_generation(mock_bad), "Filler rejection failed"
    assert is_clean_generation(mock_good), "Clean sample wrongly rejected"

    # Verify Manila peak helper on explicit UTC timestamps
    assert is_manila_peak(datetime(2026, 12, 23, 2, 0, tzinfo=timezone.utc))   # Wed 10:00 Manila (peak)
    assert not is_manila_peak(datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc))  # Wed 20:00 Manila (off-peak)
    assert not is_manila_peak(datetime(2026, 12, 26, 2, 0, tzinfo=timezone.utc))   # Sat 10:00 Manila (off-peak)

    with out_path.open("w", encoding="utf-8") as fh:
        for i in range(40):
            fam, _ = _pick_family(rng)
            seen_fams.add(fam)
            cand = mock_bad if (i % 8 == 0) else f"[{fam} #{i}] {mock_good}"
            if not is_clean_generation(cand):
                rejected += 1
                continue
            cost = _estimate_cost(200, 180, peak=False)
            total_cost += cost
            rec = {
                "text": cand,
                "family": fam,
                "source": "deepseek_smoke",
                "in_tokens": 200,
                "out_tokens": 180,
                "est_usd": round(cost, 6),
            }
            fh.write(json.dumps(rec) + "\n")
            accepted += 1
    assert len(seen_fams) >= 5, f"Expected broad family coverage, got {seen_fams}"
    assert rejected == 5 and accepted == 35
    print(
        f"[DEEPSEEK SMOKE OK] accepted={accepted} rejected_filler={rejected} "
        f"families={len(seen_fams)}/6 est_usd={total_cost:.5f} out={out_path}",
        flush=True,
    )
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Optional grounded DeepSeek synthetic pilot generator for lf0_jax decay.")
    p.add_argument("--seed-jsonl", type=Path, default=None)
    p.add_argument("--out", type=Path, default=Path("./deepseek_pilot.jsonl"))
    p.add_argument("--base-url", type=str, default="https://api.deepseek.com/v1")
    p.add_argument("--model", type=str, default="deepseek-flash")
    p.add_argument("--api-key-env", type=str, default="DEEPSEEK_API_KEY")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--target-tokens", type=int, default=12_500_000)
    p.add_argument("--max-usd", type=float, default=12.0)
    p.add_argument("--seed-limit", type=int, default=35_000)
    p.add_argument("--off-peak-only", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()

    if args.smoke_test:
        return _run_smoke_test(args.out)

    api_key = os.environ.get(args.api_key_env, "")
    if not api_key:
        raise RuntimeError(f"Environment variable {args.api_key_env} is not set.")

    if is_manila_peak():
        manila = (datetime.now(timezone.utc) + timedelta(hours=8)).strftime("%Y-%m-%d %H:%M UTC+8")
        print(f"[WARN] Current time ({manila}) is inside DeepSeek 2x peak window.", flush=True)

    seeds = _load_seeds(args.seed_jsonl, args.seed_limit)
    print(f"Loaded {len(seeds):,} seed passages | model={args.model} | target={args.target_tokens:,} tok | max_usd=${args.max_usd:.2f}", flush=True)

    lock = threading.Lock()
    state = {"in_tok": 0, "out_tok": 0, "usd": 0.0, "accepted": 0, "rejected": 0, "stop": False}
    rng = random.Random(2026)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def _worker(idx: int, passage: str):
        with lock:
            if state["stop"]:
                return None
        while args.off_peak_only and is_manila_peak():
            time.sleep(60)
        fam, sys_prompt = _pick_family(random.Random(2026 + idx))
        peak = is_manila_peak()
        txt, in_t, out_t = _call_deepseek(
            args.base_url, api_key, args.model, sys_prompt, passage, args.max_tokens
        )
        cost = _estimate_cost(in_t, out_t, peak=peak)
        ok = is_clean_generation(txt)
        return fam, txt, in_t, out_t, cost, ok

    with args.out.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = [pool.submit(_worker, i, s) for i, s in enumerate(seeds)]
        for fut in as_completed(futs):
            try:
                res = fut.result()
            except Exception as exc:
                print(f"[WARN] Request failed: {exc}", flush=True)
                continue
            if res is None:
                continue
            fam, txt, in_t, out_t, cost, ok = res
            with lock:
                state["in_tok"] += in_t
                state["out_tok"] += out_t
                state["usd"] += cost
                if ok:
                    state["accepted"] += 1
                    fh.write(
                        json.dumps(
                            {
                                "text": txt,
                                "family": fam,
                                "model": args.model,
                                "in_tokens": in_t,
                                "out_tokens": out_t,
                                "est_usd": round(cost, 6),
                            }
                        )
                        + "\n"
                    )
                    fh.flush()
                else:
                    state["rejected"] += 1
                if state["out_tok"] >= args.target_tokens or state["usd"] >= args.max_usd:
                    state["stop"] = True
                if (state["accepted"] + state["rejected"]) % 50 == 0:
                    print(
                        f"[DEEPSEEK] acc={state['accepted']} rej={state['rejected']} "
                        f"out_tok={state['out_tok']:,}/{args.target_tokens:,} usd=${state['usd']:.3f}/{args.max_usd:.2f}",
                        flush=True,
                    )
            if state["stop"]:
                break

    print(f"[DEEPSEEK DONE] {json.dumps(state)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
