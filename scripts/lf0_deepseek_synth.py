# SPDX-License-Identifier: Apache-2.0
"""Grounded DeepSeek synthetic generator for lf0_jax (`technical_cot` & `general_decay`).

Supports OpenCode Go (`deepseek-v4.1-flash`) with automatic quota failover to OpenCode
Free (`deepseek-v4.1-flash-free`) and periodic probe-back to Go when usage resets, plus
TokenHarbor and direct DeepSeek endpoints. Features 40/35/25 technical prose / crisp CoT /
internalized-CoT pairing, <think> tag stripping, filler rejection, HTTP 429 exponential
backoff, USD budget tracking, Manila peak-hour checks, and exact resume-from-JSONL.
"""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import random
import re
import signal
import threading
import time
import urllib.error
import urllib.request
import uuid

_SESSION_ID = f"ses_{uuid.uuid4().hex}"

# Off-peak / peak reference rates for deepseek-v4.1-flash (USD per 1M tokens)
OFFPEAK_IN_USD_PER_M = 0.15
OFFPEAK_OUT_USD_PER_M = 0.60
PEAK_IN_USD_PER_M = 0.30
PEAK_OUT_USD_PER_M = 1.20

PROVIDER_DEFAULTS: dict[str, dict] = {
    "opencode-go": {
        "base_url": "https://opencode.ai/zen/go/v1",
        "model": "deepseek-v4.1-flash",
        "key_envs": ("OPENCODE_API_KEY", "OPENCODE_GO_API_KEY"),
        "fallback_base_url": "https://opencode.ai/zen/v1",
        "fallback_model": "deepseek-v4.1-flash-free",
    },
    "opencode-free": {
        "base_url": "https://opencode.ai/zen/v1",
        "model": "deepseek-v4.1-flash-free",
        "key_envs": ("OPENCODE_API_KEY", "OPENCODE_GO_API_KEY"),
        "fallback_base_url": None,
        "fallback_model": None,
    },
    "tokenharbor": {
        "base_url": "https://tokenharbor.ai/v1",
        "model": "deepseek-v4.1-flash",
        "key_envs": ("TOKENHARBOR_API_KEY",),
        "fallback_base_url": "https://tokenharbor.ai/v1",
        "fallback_model": "deepseek-v4.1-flash:free",
    },
    "tokenharbor-free": {
        "base_url": "https://tokenharbor.ai/v1",
        "model": "deepseek-v4.1-flash:free",
        "key_envs": ("TOKENHARBOR_API_KEY",),
        "fallback_base_url": "https://tokenharbor.ai/v1",
        "fallback_model": "deepseek-v4-flash:free",
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-flash",
        "key_envs": ("DEEPSEEK_API_KEY",),
        "fallback_base_url": None,
        "fallback_model": None,
    },
}

TECHNICAL_COT_FAMILIES: list[tuple[str, float, str]] = [
    (
        "tech_textbook",
        0.20,
        "Rewrite the technical or scientific passage below as dense, accurate textbook prose with clear "
        "definitions and equations where present. No greetings, no assistant framing, no filler. Plain prose only.",
    ),
    (
        "tech_mechanism",
        0.20,
        "Distill the causal mechanism, engineering trade-off, or scientific principle in the passage below into "
        "crisp technical prose explaining what causes what and under which conditions. Output only the prose.",
    ),
    (
        "tech_cot",
        0.35,
        "From the technical passage below, formulate one concrete science, math, or systems problem and solve it "
        "in 3 to 6 concise, verified reasoning steps with no dead ends or rambling. Format strictly as:\n"
        "Problem: <problem>\nReasoning: <3-6 concise steps>\nAnswer: <concise final answer>\n"
        "Output only those three sections.",
    ),
    (
        "tech_icot",
        0.25,
        "From the technical passage below, formulate one concrete science, math, or systems question, verify your "
        "solution internally, and format strictly with these three tags so the reasoning can be verified and stripped:\n"
        "[PROBLEM] <question>\n[STEPS] <3-6 concise reasoning steps>\n[ANSWER] <direct concise answer>\n"
        "Output only those three tagged sections.",
    ),
]

GENERAL_DECAY_FAMILIES: list[tuple[str, float, str]] = [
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

RESEARCH_2026_FAMILIES: list[tuple[str, float, str]] = [
    (
        "res_worked",
        0.40,
        "Using the 2026 math, computer science, or quantitative science research summary below as inspiration, "
        "write one original, self-contained exercise with accessible prerequisites and solve it in 3 to 6 concise, "
        "verified reasoning steps. Format strictly as:\n"
        "Problem: <self-contained problem>\nReasoning: <3-6 verified steps>\nAnswer: <concise final answer>\n"
        "Do not cite paper titles or authors. Output only those three sections.",
    ),
    (
        "res_icot",
        0.30,
        "Using the 2026 math, computer science, or quantitative science research summary below as inspiration, "
        "write one original, self-contained problem with accessible prerequisites, solve and verify it internally, "
        "and format strictly with these three tags so the steps can be verified and stripped:\n"
        "[PROBLEM] <self-contained problem>\n[STEPS] <3-6 concise verified steps>\n[ANSWER] <direct concise answer>\n"
        "Do not cite paper titles or authors. Output only those three tagged sections.",
    ),
    (
        "res_textbook",
        0.20,
        "Distill the core transferable definition, mathematical mechanism, or quantitative principle from the "
        "research summary below into crisp, self-contained textbook prose with clear equations in plain ASCII "
        "(use x^2, 10^(-3), a_1). No greetings, no citations, no assistant framing. Plain prose only.",
    ),
    (
        "res_counterexample",
        0.10,
        "From the research summary below, formulate one concrete statement or hypothesis check and explain clearly "
        "why a specific condition or assumption is required (or give a simple counterexample when it is dropped). "
        "No greetings, no citations, no filler. Plain prose only.",
    ),
]

_THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_FILLER_RE = re.compile(
    r"^\s*(?:sure[,!.:]?|certainly[,!.:]?|here(?:'s| is)\b|as an ai\b|of course[,!.:]?|below is\b)",
    re.IGNORECASE,
)
_ICOT_RE = re.compile(
    r"\[PROBLEM\]\s*(?P<prob>.+?)\s*\[STEPS\]\s*(?P<steps>.+?)\s*\[ANSWER\]\s*(?P<ans>.+)",
    re.IGNORECASE | re.DOTALL,
)


def is_manila_peak(utc_now: datetime | None = None) -> bool:
    """DeepSeek peak hours: weekdays 01:00-04:00 & 06:00-10:00 UTC (09:00-12:00 & 14:00-18:00 UTC+8)."""
    now = utc_now or datetime.now(timezone.utc)
    if now.weekday() >= 5:
        return False
    hm = now.hour * 60 + now.minute
    return (60 <= hm < 240) or (360 <= hm < 600)


def strip_thinking(text: str) -> str:
    return _THINK_RE.sub("", text or "").strip()


def postprocess_generation(family: str, raw_text: str, min_chars: int = 80, max_words: int = 450) -> tuple[bool, str, str]:
    """Strip <think>, reject filler/verbosity, and strip [STEPS] for internalized CoT."""
    cleaned = strip_thinking(raw_text)
    if not cleaned:
        return False, "", "empty"
    if _FILLER_RE.match(cleaned):
        return False, "", "filler"

    if family in ("tech_icot", "res_icot"):
        m = _ICOT_RE.search(cleaned)
        if not m:
            return False, "", "bad_icot_tags"
        prob = m.group("prob").strip()
        steps = m.group("steps").strip()
        ans = m.group("ans").strip()
        if not prob or not steps or not ans or len(steps.split()) > max_words:
            return False, "", "invalid_icot_fields"
        direct = f"Question: {prob}\nAnswer: {ans}"
        if len(direct) < 24:
            return False, "", "icot_too_short"
        return True, direct, "ok"

    if len(cleaned) < min_chars:
        return False, "", "too_short"
    if family in ("tech_cot", "res_worked") and len(cleaned.split()) > max_words:
        return False, "", "cot_too_verbose"
    return True, cleaned, "ok"


def _assert_no_fast_deepseek(model: str) -> None:
    ml = (model or "").lower()
    if "deepseek" in ml and any(tok in ml for tok in ("-fast", "ultrafast", "ultra-fast")):
        raise ValueError(
            f"Fast DeepSeek variants are forbidden ({model!r}); use standard 'deepseek-v4.1-flash'."
        )


def _pick_family(rng: random.Random, profile: str) -> tuple[str, str]:
    if profile == "technical_cot":
        families = TECHNICAL_COT_FAMILIES
    elif profile == "research_2026":
        families = RESEARCH_2026_FAMILIES
    else:
        families = GENERAL_DECAY_FAMILIES
    names = [f[0] for f in families]
    weights = [f[1] for f in families]
    p_map = {f[0]: f[2] for f in families}
    chosen = rng.choices(names, weights=weights, k=1)[0]
    return chosen, p_map[chosen]


def _estimate_cost(in_tok: int, out_tok: int, peak: bool, is_free: bool) -> float:
    if is_free:
        return 0.0
    ir = PEAK_IN_USD_PER_M if peak else OFFPEAK_IN_USD_PER_M
    or_ = PEAK_OUT_USD_PER_M if peak else OFFPEAK_OUT_USD_PER_M
    return (in_tok * ir + out_tok * or_) / 1_000_000.0


def _is_quota_error(code: int, body: str) -> bool:
    if code in (402, 429):
        return True
    if code == 403:
        bl = (body or "").lower()
        return any(k in bl for k in ("quota", "limit", "exhausted", "credit", "billing", "rate", "exceeded"))
    return False


class TierRouter:
    """Thread-safe failover router: primary (`opencode-go`) <-> fallback (`opencode-free`)."""

    def __init__(self, has_fallback: bool, go_probe_seconds: float = 1800.0, clock_fn=time.monotonic):
        self.has_fallback = has_fallback
        self.go_probe_seconds = float(go_probe_seconds)
        self._clock = clock_fn
        self._lock = threading.Lock()
        self.active = "primary"
        self.next_go_probe = 0.0
        self._probe_in_flight = False
        self.switches_to_free = 0
        self.switches_to_go = 0

    def pick_tier(self) -> tuple[str, bool]:
        """Return (tier_name, is_recovery_probe)."""
        if not self.has_fallback:
            return "primary", False
        with self._lock:
            now = self._clock()
            if self.active == "primary":
                return "primary", False
            if now >= self.next_go_probe and not self._probe_in_flight:
                self._probe_in_flight = True
                return "primary", True
            return "fallback", False

    def record_primary_quota_hit(self, retry_after_s: float = 0.0) -> None:
        if not self.has_fallback:
            return
        with self._lock:
            wait_s = max(float(retry_after_s or 0.0), self.go_probe_seconds)
            self.next_go_probe = self._clock() + wait_s
            self._probe_in_flight = False
            if self.active != "fallback":
                self.active = "fallback"
                self.switches_to_free += 1
                print(
                    f"[TIER SWITCH] opencode-go -> opencode-free (quota/429; next Go probe in {wait_s/60.0:.1f}m)",
                    flush=True,
                )

    def record_primary_success(self, was_probe: bool) -> None:
        with self._lock:
            if was_probe:
                self._probe_in_flight = False
                if self.active != "primary":
                    self.active = "primary"
                    self.switches_to_go += 1
                    print("[TIER SWITCH] opencode-free -> opencode-go (usage reset detected)", flush=True)

    def record_probe_failure(self, retry_after_s: float = 0.0) -> None:
        with self._lock:
            self._probe_in_flight = False
            wait_s = max(float(retry_after_s or 0.0), self.go_probe_seconds)
            self.next_go_probe = self._clock() + wait_s


def _call_chat_completions(
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    passage: str,
    max_tokens: int,
    timeout_s: float = 45.0,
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
        "thinking": {"type": "disabled"},
    }
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "opencode/1.0",
        "x-opencode-session": _SESSION_ID,
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    msg = body["choices"][0]["message"]["content"] or ""
    usage = body.get("usage") or {}
    return msg.strip(), int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))


def _load_existing_resume(out_path: Path) -> tuple[set[int], int, int, float, int]:
    done_idxs: set[int] = set()
    in_tok = 0
    out_tok = 0
    usd = 0.0
    accepted = 0
    if not out_path.is_file():
        return done_idxs, in_tok, out_tok, usd, accepted
    with out_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if "seed_idx" in obj:
                done_idxs.add(int(obj["seed_idx"]))
            in_tok += int(obj.get("in_tokens", 0))
            out_tok += int(obj.get("out_tokens", 0))
            usd += float(obj.get("est_usd", 0.0))
            accepted += 1
    return done_idxs, in_tok, out_tok, usd, accepted


def _iter_seeds(seed_jsonl: Path | None, limit: int, profile: str):
    """Lazily yield (seed_idx, passage_text, meta) without preloading the whole corpus into RAM."""
    emitted = 0
    if seed_jsonl is not None:
        with seed_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                txt = obj.get("text") or ""
                if len(txt) >= 120:
                    meta = {
                        k: obj[k]
                        for k in ("source_id", "source_type", "category", "date")
                        if k in obj and obj[k] is not None
                    }
                    yield emitted, txt, meta
                    emitted += 1
                    if emitted >= limit:
                        return
        return

    from datasets import load_dataset

    if profile == "technical_cot":
        streams = []
        try:
            ds_edu = load_dataset("HuggingFaceFW/fineweb-edu", "sample-100BT", split="train", streaming=True)
            streams.append(("edu", iter(ds_edu)))
        except Exception:
            ds_edu = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
            streams.append(("edu", iter(ds_edu)))
        try:
            ds_math = load_dataset("HuggingFaceTB/finemath", "finemath-4plus", split="train", streaming=True)
            streams.append(("math", iter(ds_math)))
        except Exception as exc:
            print(f"[WARN] finemath-4plus unavailable ({exc}); using fineweb-edu only.", flush=True)

        idx = 0
        while emitted < limit and streams:
            pos = idx % len(streams)
            tag, it = streams[pos]
            try:
                row = next(it)
            except StopIteration:
                streams.pop(pos)
                continue
            idx += 1
            if tag == "edu":
                sc = row.get("int_score")
                if sc is not None and int(sc) < 4:
                    continue
            txt = row.get("text") or ""
            if len(txt) >= 240:
                yield emitted, txt, {"source_type": tag}
                emitted += 1
        return

    ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    for row in ds:
        txt = row.get("text") or ""
        if len(txt) >= 240:
            yield emitted, txt, {"source_type": "fineweb_edu"}
            emitted += 1
            if emitted >= limit:
                return


def _resolve_api_key(key_envs: tuple[str, ...], override_env: str | None) -> str:
    names = ([override_env] if override_env else []) + list(key_envs)
    for nm in names:
        val = os.environ.get(nm, "").strip()
        if val:
            return val
    return ""


def _run_smoke_test(out_path: Path) -> int:
    # 1. Verify technical_cot postprocessing (<think> strip, filler reject, iCoT scratchpad strip)
    ok_t, txt_t, r_t = postprocess_generation(
        "tech_textbook",
        "<think>internal scratch</think>Ohm's law relates voltage, current, and resistance across a linear conductor "
        "through V = I R. Raising series resistance halves current at fixed supply voltage.",
    )
    assert ok_t and "<think>" not in txt_t and r_t == "ok"

    ok_f, _, r_f = postprocess_generation("tech_mechanism", "Sure, here is a summary of your technical passage.")
    assert not ok_f and r_f == "filler"

    ok_i, txt_i, r_i = postprocess_generation(
        "tech_icot",
        "[PROBLEM] Two 6-ohm resistors are placed in series across 12 V. What is the current?\n"
        "[STEPS] 1. R_total = 6 + 6 = 12 ohm. 2. I = V / R_total = 12 / 12 = 1 A.\n"
        "[ANSWER] 1 A.",
    )
    assert ok_i and r_i == "ok" and "STEPS" not in txt_i and "12 / 12" not in txt_i and "Answer: 1 A." in txt_i

    # 2. Verify TierRouter go -> free failover and free -> go probe recovery
    fake_now = [100.0]
    router = TierRouter(has_fallback=True, go_probe_seconds=60.0, clock_fn=lambda: fake_now[0])
    assert router.pick_tier() == ("primary", False)
    router.record_primary_quota_hit(retry_after_s=0.0)
    assert router.pick_tier() == ("fallback", False)
    fake_now[0] = 161.0
    assert router.pick_tier() == ("primary", True)
    router.record_primary_success(was_probe=True)
    assert router.pick_tier() == ("primary", False)
    assert router.switches_to_free == 1 and router.switches_to_go == 1

    # 3. Verify Manila peak check
    assert is_manila_peak(datetime(2026, 12, 23, 2, 0, tzinfo=timezone.utc))
    assert not is_manila_peak(datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc))
    assert not is_manila_peak(datetime(2026, 12, 26, 2, 0, tzinfo=timezone.utc))

    # 4. Write smoke JSONL & verify resume-from-JSONL skips completed seed_idx values
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    rng = random.Random(2026)
    seen_fams: set[str] = set()
    accepted = 0
    rejected = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for i in range(40):
            fam, _ = _pick_family(rng, "technical_cot")
            seen_fams.add(fam)
            if i % 10 == 0:
                raw = "Sure, here is the requested technical text."
            elif fam == "tech_icot":
                raw = (
                    f"[PROBLEM] Sample {i}: compute current for V=12V and R={i+1} ohm?\n"
                    f"[STEPS] Apply I = V/R = 12/{i+1}.\n"
                    f"[ANSWER] {12.0/(i+1):.3f} A."
                )
            else:
                raw = (
                    f"<think>plan {i}</think>In a closed series circuit #{i}, voltage divides across resistors in proportion "
                    f"to resistance, while the identical current flows through every element in the loop."
                )
            ok, final_txt, _ = postprocess_generation(fam, raw)
            if not ok:
                rejected += 1
                continue
            accepted += 1
            fh.write(json.dumps({
                "seed_idx": i,
                "text": final_txt,
                "family": fam,
                "tier": "opencode-go",
                "in_tokens": 180,
                "out_tokens": 140,
                "est_usd": 0.0,
            }) + "\n")

    done_idxs, _, out_t, _, acc_resumed = _load_existing_resume(out_path)
    for bad in ("deepseek-v4.1-flash-fast", "deepseek-v4.1-flash-1214-fast", "deepseek-v4.1-flash-ultra-fast"):
        try:
            _assert_no_fast_deepseek(bad)
            raise AssertionError(f"Expected rejection for {bad}")
        except ValueError:
            pass
    _assert_no_fast_deepseek("deepseek-v4.1-flash")
    _assert_no_fast_deepseek("deepseek-v4.1-flash:free")
    assert len(seen_fams) == 4, f"Expected all 4 technical_cot families, got {seen_fams}"
    assert accepted == 36 and rejected == 4 and acc_resumed == 36 and len(done_idxs) == 36 and out_t == 36 * 140
    print(
        f"[DEEPSEEK TECH_COT SMOKE OK] accepted={accepted} rejected={rejected} families={sorted(seen_fams)} "
        f"router_switches=({router.switches_to_free},{router.switches_to_go}) resume_seen={len(done_idxs)}",
        flush=True,
    )
    return 0


def _maybe_pull_hf(hf_repo: str | None, hf_path: str, out_path: Path) -> None:
    if not hf_repo or out_path.is_file():
        return
    try:
        from huggingface_hub import hf_hub_download

        tok = os.environ.get("HF_TOKEN") or None
        local = hf_hub_download(repo_id=hf_repo, filename=hf_path, repo_type="dataset", token=tok)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(Path(local).read_bytes())
        print(f"[HF RESUME] Downloaded {hf_repo}/{hf_path} -> {out_path}", flush=True)
    except Exception as exc:
        print(f"[HF RESUME] No prior remote file ({type(exc).__name__}: {str(exc)[:120]})", flush=True)


def _is_hf_rate_limit(exc: Exception) -> tuple[bool, float]:
    """Detect HTTP 429 / rate limit from huggingface_hub exceptions and extract Retry-After."""
    resp = getattr(exc, "response", None)
    status = getattr(resp, "status_code", None)
    msg = str(exc).lower()
    is_rl = (status == 429) or ("429" in msg) or ("too many requests" in msg) or ("rate limit" in msg)
    retry_after = 0.0
    if resp is not None:
        headers = getattr(resp, "headers", None) or {}
        ra = headers.get("Retry-After") or headers.get("retry-after")
        if ra:
            try:
                retry_after = float(ra)
            except Exception:
                pass
    return is_rl, retry_after


def _maybe_push_hf(hf_repo: str | None, hf_path: str, out_path: Path, accepted: int, out_tok: int) -> bool:
    if not hf_repo or not out_path.is_file():
        return False
    from huggingface_hub import HfApi

    tok = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=tok)
    wait_schedule = (60.0, 180.0, 180.0)
    for attempt in range(1, 4):
        try:
            api.upload_file(
                path_or_fileobj=str(out_path),
                path_in_repo=hf_path,
                repo_id=hf_repo,
                repo_type="dataset",
                commit_message=f"Sync synth checkpoint: {accepted} docs ({out_tok} out_tok)",
            )
            print(f"[HF SYNC] Uploaded {hf_repo}/{hf_path} ({accepted} docs, {out_tok:,} out_tok)", flush=True)
            return True
        except Exception as exc:
            is_rl, retry_after = _is_hf_rate_limit(exc)
            if attempt < 3:
                sleep_s = max(retry_after, wait_schedule[attempt - 1] if is_rl else 10.0 * attempt)
                tag = "429 rate limit" if is_rl else type(exc).__name__
                print(
                    f"[HF SYNC WARN] Upload attempt {attempt}/3 failed ({tag}); sleeping {sleep_s:.0f}s...",
                    flush=True,
                )
                time.sleep(sleep_s)
                continue
            print(f"[HF SYNC WARN] Upload failed after 3 attempts ({type(exc).__name__}: {str(exc)[:160]})", flush=True)
    return False


def main() -> int:
    p = argparse.ArgumentParser(description="Grounded DeepSeek generator with opencode-go <-> free failover.")
    p.add_argument("--provider", choices=tuple(PROVIDER_DEFAULTS.keys()), default="opencode-go")
    p.add_argument("--profile", choices=("technical_cot", "general_decay", "research_2026"), default="technical_cot")
    p.add_argument("--seed-jsonl", type=Path, default=None)
    p.add_argument("--out", type=Path, default=Path("./deepseek_tech_cot.jsonl"))
    p.add_argument("--hf-repo", type=str, default=None)
    p.add_argument("--hf-path", type=str, default="synth/deepseek_tech_cot.jsonl")
    p.add_argument("--hf-sync-every", type=int, default=2500)
    p.add_argument("--hf-sync-minutes", type=float, default=20.0, help="Minimum minutes between HF repo commits (0 = doc-count only)")
    p.add_argument("--base-url", type=str, default=None)
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--api-key-env", type=str, default=None)
    p.add_argument("--fallback-free", dest="fallback_free", action="store_true", default=None)
    p.add_argument("--no-fallback-free", dest="fallback_free", action="store_false")
    p.add_argument("--go-probe-minutes", type=float, default=30.0)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=768)
    p.add_argument("--target-tokens", type=int, default=50_000_000)
    p.add_argument("--max-docs", type=int, default=0, help="Stop cleanly once total accepted docs reaches this count (0 = unlimited)")
    p.add_argument("--max-consecutive-errors", type=int, default=15, help="Stop cleanly after this many consecutive failed requests (0 = unlimited)")
    p.add_argument("--max-usd", type=float, default=0.0, help="0 = no USD stop (subscription/free mode)")
    p.add_argument("--seed-limit", type=int, default=120_000)
    p.add_argument("--off-peak-only", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()

    if args.smoke_test:
        return _run_smoke_test(args.out)

    pdef = PROVIDER_DEFAULTS[args.provider]
    base_url = args.base_url or pdef["base_url"]
    model = args.model or pdef["model"]
    fallback_url = pdef["fallback_base_url"]
    fallback_model = pdef["fallback_model"]
    _assert_no_fast_deepseek(model)
    if fallback_model:
        _assert_no_fast_deepseek(fallback_model)
    use_fallback = (
        bool(args.fallback_free)
        if args.fallback_free is not None
        else (fallback_url is not None and fallback_model is not None)
    )
    if use_fallback and (not fallback_url or not fallback_model):
        use_fallback = False

    api_key = _resolve_api_key(pdef["key_envs"], args.api_key_env)
    if not api_key and args.provider != "opencode-free":
        raise RuntimeError(f"Missing API key env for {args.provider} (tried: {args.api_key_env or pdef['key_envs']})")

    if args.provider == "deepseek" and is_manila_peak():
        manila = (datetime.now(timezone.utc) + timedelta(hours=8)).strftime("%Y-%m-%d %H:%M UTC+8")
        print(f"[WARN] Current time ({manila}) is inside DeepSeek 2x peak window.", flush=True)

    _maybe_pull_hf(args.hf_repo, args.hf_path, args.out)
    done_idxs, r_in, r_out, r_usd, r_acc = _load_existing_resume(args.out)
    print(
        f"Provider={args.provider} ({model}) | fallback_free={use_fallback} | profile={args.profile} | "
        f"hf_repo={args.hf_repo or 'none'} | resumed={r_acc} docs ({r_out:,} out_tok)",
        flush=True,
    )
    if args.max_docs > 0 and r_acc >= args.max_docs:
        print(f"[SYNTH] Already at max_docs={args.max_docs} (resumed={r_acc}); exiting cleanly.", flush=True)
        return 0

    router = TierRouter(has_fallback=use_fallback, go_probe_seconds=max(60.0, args.go_probe_minutes * 60.0))
    lock = threading.Lock()
    state = {
        "in_tok": r_in,
        "out_tok": r_out,
        "usd": r_usd,
        "accepted": r_acc,
        "rejected": 0,
        "consecutive_errors": 0,
        "stop": False,
    }

    def _handle_stop(_signum, _frame):
        with lock:
            if not state["stop"]:
                state["stop"] = True
                print("[SYNTH] Received stop signal; draining and syncing...", flush=True)

    for _sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(_sig, _handle_stop)
        except Exception:
            pass

    t_run = time.perf_counter()
    last_sync_t = time.monotonic()
    last_sync_acc = r_acc
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"Streaming seeds lazily (limit={args.seed_limit:,}, target={args.target_tokens:,} tok, "
        f"max_docs={args.max_docs}, conc={args.concurrency}, hf_sync_every={args.hf_sync_every}, "
        f"hf_sync_minutes={args.hf_sync_minutes})...",
        flush=True,
    )

    def _call_with_retry(sys_prompt: str, passage: str):
        max_retries = 2 if args.provider == "opencode-free" else 5
        for attempt in range(max_retries):
            tier, is_probe = router.pick_tier()
            t_url = fallback_url if (tier == "fallback" and fallback_url) else base_url
            t_mod = fallback_model if (tier == "fallback" and fallback_model) else model
            use_free = (tier == "fallback") or (args.provider in ("opencode-free", "tokenharbor-free")) or (":free" in t_mod)
            t_tok = 16 if is_probe else args.max_tokens
            try:
                if is_probe:
                    _call_chat_completions(t_url, api_key, t_mod, "Reply OK.", "OK", 16, timeout_s=30.0)
                    router.record_primary_success(was_probe=True)
                    # Now run the real request on primary immediately.
                    tier, is_probe = "primary", False
                    use_free = False
                    t_url, t_mod, t_tok = base_url, model, args.max_tokens
                txt, in_t, out_t = _call_chat_completions(t_url, api_key, t_mod, sys_prompt, passage, t_tok)
                if tier == "primary":
                    router.record_primary_success(was_probe=False)
                return txt, in_t, out_t, t_mod, use_free
            except urllib.error.HTTPError as exc:
                body = ""
                try:
                    body = exc.read().decode("utf-8", errors="ignore")[:300]
                except Exception:
                    pass
                retry_after = 0.0
                try:
                    ra = exc.headers.get("Retry-After")
                    if ra:
                        retry_after = float(ra)
                except Exception:
                    pass
                if _is_quota_error(exc.code, body):
                    if is_probe:
                        router.record_probe_failure(retry_after_s=retry_after)
                        continue
                    if tier == "primary" and use_fallback:
                        router.record_primary_quota_hit(retry_after_s=retry_after)
                        continue
                if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                    if args.provider == "opencode-free" and exc.code == 429:
                        sleep_s = max(retry_after, 3.0)
                    else:
                        sleep_s = max(retry_after, min(60.0, (2.0 ** attempt) + random.random()))
                    time.sleep(sleep_s)
                    continue
                if exc.code == 400 and "thinking" in body.lower():
                    raise
                raise
            except Exception:
                if is_probe:
                    router.record_probe_failure()
                    continue
                if attempt < max_retries - 1:
                    time.sleep(min(30.0, (1.5 ** attempt) + random.random()))
                    continue
                raise
        raise RuntimeError("Exhausted retries")

    def _worker(idx: int, passage: str, meta: dict):
        with lock:
            if state["stop"]:
                return None
        while args.off_peak_only and args.provider == "deepseek" and is_manila_peak():
            time.sleep(60)
        fam, sys_prompt = _pick_family(random.Random(2026 + idx), args.profile)
        raw_txt, in_t, out_t, used_mod, is_free = _call_with_retry(sys_prompt, passage)
        ok, final_txt, reason = postprocess_generation(fam, raw_txt)
        cost = _estimate_cost(in_t, out_t, peak=is_manila_peak(), is_free=is_free)
        return idx, fam, final_txt, in_t, out_t, cost, ok, reason, used_mod, meta

    max_in_flight = max(args.concurrency * 4, 16)
    seed_iter = _iter_seeds(args.seed_jsonl, args.seed_limit, args.profile)
    exhausted = False
    in_flight = set()

    def _submit_next(pool):
        nonlocal exhausted
        while not exhausted and len(in_flight) < max_in_flight:
            with lock:
                if state["stop"]:
                    exhausted = True
                    return
            try:
                idx, s, meta = next(seed_iter)
            except StopIteration:
                exhausted = True
                return
            if idx in done_idxs:
                continue
            in_flight.add(pool.submit(_worker, idx, s, meta))

    with args.out.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        _submit_next(pool)
        while in_flight:
            done_set, in_flight = wait(in_flight, return_when=FIRST_COMPLETED, timeout=120.0)
            if not done_set:
                print(f"[SYNTH HEARTBEAT] waiting on {len(in_flight)} in-flight request(s)...", flush=True)
                continue
            for fut in done_set:
                try:
                    res = fut.result()
                except Exception as exc:
                    print(f"[WARN] Request failed: {exc}", flush=True)
                    with lock:
                        state["consecutive_errors"] += 1
                        ce = state["consecutive_errors"]
                        if args.max_consecutive_errors > 0 and ce >= args.max_consecutive_errors:
                            state["stop"] = True
                            print(f"[SYNTH] Reached {ce} consecutive request errors; stopping cleanly.", flush=True)
                    continue
                if res is None:
                    continue
                idx, fam, final_txt, in_t, out_t, cost, ok, reason, used_mod, meta = res
                sync_snap = None
                with lock:
                    state["consecutive_errors"] = 0
                    state["in_tok"] += in_t
                    state["out_tok"] += out_t
                    state["usd"] += cost
                    if ok:
                        state["accepted"] += 1
                        rec = {
                            "seed_idx": idx,
                            "text": final_txt,
                            "family": fam,
                            "model": used_mod,
                            "in_tokens": in_t,
                            "out_tokens": out_t,
                            "est_usd": round(cost, 6),
                        }
                        if meta:
                            rec.update(meta)
                        fh.write(json.dumps(rec) + "\n")
                        fh.flush()
                        if args.hf_repo:
                            if args.hf_sync_minutes > 0:
                                due = (state["accepted"] > last_sync_acc) and ((time.monotonic() - last_sync_t) >= args.hf_sync_minutes * 60.0)
                            elif args.hf_sync_every > 0:
                                due = (state["accepted"] - last_sync_acc) >= args.hf_sync_every
                            else:
                                due = False
                            if due:
                                last_sync_t = time.monotonic()
                                sync_snap = (state["accepted"], state["out_tok"])
                    else:
                        state["rejected"] += 1
                    hit_tok = state["out_tok"] >= args.target_tokens
                    hit_usd = (args.max_usd > 0.0 and state["usd"] >= args.max_usd)
                    hit_docs = (args.max_docs > 0 and state["accepted"] >= args.max_docs)
                    if hit_tok or hit_usd or hit_docs:
                        state["stop"] = True
                    total_done = (state["accepted"] - r_acc) + state["rejected"]
                    if total_done == 1 or total_done % 25 == 0:
                        elapsed_s = max(1e-6, time.perf_counter() - t_run)
                        tps = (state["out_tok"] - r_out) / elapsed_s
                        print(
                            f"[SYNTH] acc={state['accepted']} rej={state['rejected']} "
                            f"out_tok={state['out_tok']:,}/{args.target_tokens:,} tok/s={tps:,.1f} "
                            f"tier={router.active} last={used_mod} usd=${state['usd']:.3f}",
                            flush=True,
                        )
                if sync_snap is not None:
                    acc_snap, out_snap = sync_snap
                    if _maybe_push_hf(args.hf_repo, args.hf_path, args.out, acc_snap, out_snap):
                        with lock:
                            last_sync_acc = max(last_sync_acc, acc_snap)
            if not state["stop"]:
                _submit_next(pool)
            else:
                break

    if args.hf_repo and state["accepted"] > last_sync_acc:
        _maybe_push_hf(args.hf_repo, args.hf_path, args.out, state["accepted"], state["out_tok"])
    print(
        f"[SYNTH DONE] {json.dumps(state)} switches_to_free={router.switches_to_free} switches_to_go={router.switches_to_go}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
