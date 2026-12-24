# SPDX-License-Identifier: Apache-2.0
"""Batched Codex CLI distiller for June-Dec 2026 science/math seeds.

Runs `codex exec` (ChatGPT auth) in read-only ephemeral mode with batches of 10-30
seeds per invocation to amortize harness startup overhead. Emits lf0-compatible
JSONL matching `research_2026` families (40/30/20/10), strips [STEPS] for res_icot,
enforces plain ASCII math and zero citations, tracks provenance, and syncs to private
Hugging Face dataset storage on a throttled interval with 429 retry backoff.
"""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
import os
from pathlib import Path
import random
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import winreg

_THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_FILLER_RE = re.compile(
    r"^\s*(?:sure[,!.:]?|certainly[,!.:]?|here(?:'s| is)\b|as an ai\b|of course[,!.:]?|below is\b)",
    re.IGNORECASE,
)
_TOKENS_USED_RE = re.compile(r"tokens used\s*\r?\n\s*([\d,]+)", re.IGNORECASE)

_FAMILY_NAMES = ["res_worked", "res_icot", "res_textbook", "res_counterexample"]
_FAMILY_WEIGHTS = [0.40, 0.30, 0.20, 0.10]


def _pick_family(seed_idx: int) -> str:
    return random.Random(2026 + seed_idx).choices(_FAMILY_NAMES, weights=_FAMILY_WEIGHTS, k=1)[0]


def _clean_env() -> dict[str, str]:
    env = dict(os.environ)
    for k in (
        "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
        "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
    ):
        env.pop(k, None)
    return env


def _get_hf_token() -> str | None:
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment") as rk:
            rv, _ = winreg.QueryValueEx(rk, "HF_TOKEN")
            if isinstance(rv, str) and rv.strip():
                return rv.strip()
    except Exception:
        pass
    val = os.environ.get("HF_TOKEN", "").strip()
    return val or None


def _is_hf_rate_limit(exc: Exception) -> tuple[bool, float]:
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


def _push_hf(hf_repo: str | None, hf_path: str, out_path: Path, accepted: int, out_tok: int) -> bool:
    if not hf_repo or not out_path.is_file():
        return False
    from huggingface_hub import HfApi

    api = HfApi(token=_get_hf_token())
    wait_schedule = (60.0, 180.0, 180.0)
    for attempt in range(1, 4):
        try:
            api.upload_file(
                path_or_fileobj=str(out_path),
                path_in_repo=hf_path,
                repo_id=hf_repo,
                repo_type="dataset",
                commit_message=f"Sync research_2026 codex distill: {accepted} docs ({out_tok} est_out_tok)",
            )
            print(f"[HF SYNC] Uploaded {hf_repo}/{hf_path} ({accepted} docs, {out_tok:,} out_tok)", flush=True)
            return True
        except Exception as exc:
            is_rl, retry_after = _is_hf_rate_limit(exc)
            if attempt < 3:
                sleep_s = max(retry_after, wait_schedule[attempt - 1] if is_rl else 10.0 * attempt)
                tag = "429 rate limit" if is_rl else type(exc).__name__
                print(f"[HF SYNC WARN] attempt {attempt}/3 failed ({tag}); sleep {sleep_s:.0f}s", flush=True)
                time.sleep(sleep_s)
                continue
            print(f"[HF SYNC WARN] Upload failed after 3 attempts: {str(exc)[:180]}", flush=True)
    return False


def _load_existing(out_path: Path) -> tuple[set[int], int, int, int]:
    done_idxs: set[int] = set()
    max_idx = -1
    out_tok = 0
    accepted = 0
    if not out_path.is_file():
        return done_idxs, max_idx, out_tok, accepted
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
                si = int(obj["seed_idx"])
                done_idxs.add(si)
                if si > max_idx:
                    max_idx = si
            out_tok += int(obj.get("out_tokens", 0))
            accepted += 1
    return done_idxs, max_idx, out_tok, accepted


def _load_seeds(seed_jsonl: Path, done_idxs: set[int], max_seen_idx: int) -> list[dict]:
    untouched: list[dict] = []
    retry_old: list[dict] = []
    emitted = 0
    with seed_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            txt = obj.get("text") or ""
            if len(txt) < 120:
                continue
            idx = emitted
            emitted += 1
            if idx in done_idxs:
                continue
            meta = {
                k: obj[k]
                for k in ("source_id", "source_type", "category", "date")
                if k in obj and obj[k] is not None
            }
            item = {
                "seed_idx": idx,
                "family": _pick_family(idx),
                "text": txt[:2200],
                "meta": meta,
            }
            if idx > max_seen_idx:
                untouched.append(item)
            else:
                retry_old.append(item)
    return untouched + retry_old


def _build_batch_prompt(batch: list[dict]) -> str:
    lines = [
        "Distill each science/math research seed below into ONE self-contained training record.",
        "CRITICAL OUTPUT RULES:",
        "- Output ONLY raw JSONL: exactly one valid JSON object per line, zero markdown fences, zero commentary.",
        "- Do NOT run any shell commands or tools. Answer directly from the provided text.",
        "- Use plain ASCII math ONLY (examples: x^2, 10^(-3), a_1, sqrt(2), <=, >=). Never use LaTeX delimiters or Unicode superscripts/subscripts.",
        "- Never cite paper titles, authors, arXiv IDs, or institutions. No greetings or assistant framing.",
        "- Every problem must be self-contained with accessible prerequisites and mathematically accurate.",
        "- Match the requested JSON schema per family:",
        '  * res_worked: {"seed_idx": N, "family": "res_worked", "text": "Problem: ...\\nReasoning: <3-6 concise verified steps>\\nAnswer: ..."}',
        '  * res_icot: {"seed_idx": N, "family": "res_icot", "problem": "<question>", "steps": "<3-6 concise verified steps>", "answer": "<direct concise answer>"}',
        '  * res_textbook: {"seed_idx": N, "family": "res_textbook", "text": "<dense self-contained textbook prose with clear definitions and equations>"}',
        '  * res_counterexample: {"seed_idx": N, "family": "res_counterexample", "text": "<concrete statement/hypothesis check + why a condition is needed or simple counterexample>"}',
        "",
        "SEEDS:",
    ]
    for item in batch:
        lines.append(f"--- SEED_IDX={item['seed_idx']} FAMILY={item['family']} ---")
        lines.append(item["text"])
        lines.append("")
    return "\n".join(lines)


def _strip_think(s: str) -> str:
    return _THINK_RE.sub("", s or "").strip()


def _parse_and_validate_output(
    raw_out: str,
    batch: list[dict],
    model_tag: str,
) -> tuple[list[dict], int]:
    batch_map = {item["seed_idx"]: item for item in batch}
    accepted: list[dict] = []
    seen_in_batch: set[int] = set()
    rejected = 0

    for line in raw_out.splitlines():
        ln = line.strip()
        if not ln or ln.startswith("```"):
            continue
        if not (ln.startswith("{") and ln.endswith("}")):
            # Tolerate leading/trailing chatter only if a JSON object sits inside the line
            s_i = ln.find("{")
            e_i = ln.rfind("}")
            if s_i == -1 or e_i <= s_i:
                continue
            ln = ln[s_i : e_i + 1]
        try:
            obj = json.loads(ln)
        except Exception:
            rejected += 1
            continue
        if not isinstance(obj, dict) or "seed_idx" not in obj:
            rejected += 1
            continue
        try:
            sidx = int(obj["seed_idx"])
        except Exception:
            rejected += 1
            continue
        if sidx not in batch_map or sidx in seen_in_batch:
            continue
        item = batch_map[sidx]
        fam = item["family"]

        if fam == "res_icot":
            prob = _strip_think(str(obj.get("problem") or ""))
            steps = _strip_think(str(obj.get("steps") or ""))
            ans = _strip_think(str(obj.get("answer") or ""))
            if not prob or not steps or not ans or _FILLER_RE.match(prob) or len(steps.split()) > 750:
                rejected += 1
                continue
            final_txt = f"Question: {prob}\nAnswer: {ans}"
            if len(final_txt) < 24:
                rejected += 1
                continue
            extra = {"steps_words": len(steps.split())}
        else:
            txt = _strip_think(str(obj.get("text") or ""))
            if not txt or _FILLER_RE.match(txt) or len(txt) < 80:
                rejected += 1
                continue
            if fam == "res_worked" and len(txt.split()) > 750:
                rejected += 1
                continue
            final_txt = txt
            extra = {}

        seen_in_batch.add(sidx)
        rec = {
            "seed_idx": sidx,
            "text": final_txt,
            "family": fam,
            "model": model_tag,
            "out_tokens": max(1, int(len(final_txt.split()) * 1.35)),
        }
        rec.update(extra)
        if item["meta"]:
            rec.update(item["meta"])
        accepted.append(rec)

    missing = len(batch) - len(seen_in_batch)
    return accepted, max(rejected, missing)


def _run_codex_batch(
    codex_bin: str,
    model: str,
    effort: str,
    batch: list[dict],
    timeout_s: float,
    disable_mcp: bool,
) -> tuple[list[dict], int, int, float]:
    prompt = _build_batch_prompt(batch)
    with tempfile.NamedTemporaryFile(prefix="lf0_codex_", suffix=".txt", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        cmd = [
            codex_bin, "exec",
            "-m", model,
            "-c", f'model_reasoning_effort="{effort}"',
        ]
        if disable_mcp:
            cmd.extend(["-c", "mcp_servers={}"])
        cmd.extend([
            "-s", "read-only",
            "--ephemeral",
            "-o", str(tmp_path),
            "-",
        ])
        t0 = time.perf_counter()
        res = subprocess.run(
            cmd,
            input=prompt,
            env=_clean_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        elapsed = time.perf_counter() - t0
        combined = (res.stdout or "") + "\n" + (res.stderr or "")
        if res.returncode != 0:
            raise RuntimeError(f"codex exec rc={res.returncode}: {combined.strip()[-400:]}")
        raw_out = tmp_path.read_text(encoding="utf-8", errors="replace") if tmp_path.is_file() else ""
        tok_used = 0
        mt = _TOKENS_USED_RE.findall(combined)
        if mt:
            try:
                tok_used = int(mt[-1].replace(",", ""))
            except Exception:
                tok_used = 0
        accepted, rejected = _parse_and_validate_output(raw_out, batch, f"{model}-{effort}")
        return accepted, rejected, tok_used, elapsed
    finally:
        tmp_path.unlink(missing_ok=True)


def main() -> int:
    p = argparse.ArgumentParser(description="Batched Codex CLI distiller for research_2026 seeds.")
    p.add_argument("--model", default="gpt-6.3-astra")
    p.add_argument("--reasoning-effort", default="low")
    p.add_argument("--seed-jsonl", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=20)
    p.add_argument("--concurrency", type=int, default=3)
    p.add_argument("--max-batches", type=int, default=0)
    p.add_argument("--max-consecutive-errors", type=int, default=5)
    p.add_argument("--timeout-s", type=float, default=240.0)
    p.add_argument("--disable-mcp", action="store_true")
    p.add_argument("--hf-repo", type=str, default=None)
    p.add_argument("--hf-path", type=str, default="synth/research_2026_distill.jsonl")
    p.add_argument("--hf-sync-minutes", type=float, default=20.0)
    args = p.parse_args()

    codex_bin = shutil.which("codex")
    if not codex_bin:
        raise RuntimeError("codex CLI not found on PATH")

    done_idxs, max_seen_idx, r_out_tok, r_acc = _load_existing(args.out)
    pending = _load_seeds(args.seed_jsonl, done_idxs, max_seen_idx)
    batches = [pending[i : i + args.batch_size] for i in range(0, len(pending), args.batch_size)]
    if args.max_batches > 0:
        batches = batches[: args.max_batches]

    print(
        f"[CODEX DISTILL] model={args.model} effort={args.reasoning_effort} disable_mcp={args.disable_mcp} | "
        f"resumed={r_acc} docs ({r_out_tok:,} out_tok, max_seen_idx={max_seen_idx}) | "
        f"pending_seeds={len(pending)} batches={len(batches)} (bs={args.batch_size}, conc={args.concurrency})",
        flush=True,
    )
    if not batches:
        print("[CODEX DISTILL] Nothing to do.", flush=True)
        return 0

    lock = threading.Lock()
    state = {
        "accepted": r_acc,
        "new_accepted": 0,
        "rejected": 0,
        "out_tok": r_out_tok,
        "codex_tok": 0,
        "batches_done": 0,
        "consec_err": 0,
        "stop": False,
    }

    def _on_stop(_signum, _frame):
        with lock:
            if not state["stop"]:
                state["stop"] = True
                print("[CODEX DISTILL] Stop signal received; draining and syncing...", flush=True)

    for _sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(_sig, _on_stop)
        except Exception:
            pass

    args.out.parent.mkdir(parents=True, exist_ok=True)
    t_run = time.perf_counter()
    last_sync_t = time.monotonic()
    last_sync_acc = r_acc
    b_iter = iter(enumerate(batches))

    with args.out.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        in_flight: dict = {}

        def _fill():
            while len(in_flight) < args.concurrency:
                with lock:
                    if state["stop"]:
                        return
                try:
                    bi, batch = next(b_iter)
                except StopIteration:
                    return
                fut = pool.submit(
                    _run_codex_batch,
                    codex_bin,
                    args.model,
                    args.reasoning_effort,
                    batch,
                    args.timeout_s,
                    args.disable_mcp,
                )
                in_flight[fut] = (bi, len(batch))

        _fill()
        while in_flight:
            done_set, _ = wait(set(in_flight.keys()), return_when=FIRST_COMPLETED, timeout=120.0)
            if not done_set:
                print(f"[CODEX HEARTBEAT] waiting on {len(in_flight)} batch(es)...", flush=True)
                continue
            for fut in done_set:
                bi, bsz = in_flight.pop(fut)
                try:
                    recs, rej, c_tok, elapsed = fut.result()
                except Exception as exc:
                    print(f"[CODEX WARN] batch={bi} failed: {exc}", flush=True)
                    with lock:
                        state["consec_err"] += 1
                        if args.max_consecutive_errors > 0 and state["consec_err"] >= args.max_consecutive_errors:
                            state["stop"] = True
                            print(f"[CODEX STOP] Reached {state['consec_err']} consecutive batch failures.", flush=True)
                    continue

                sync_snap = None
                with lock:
                    state["consec_err"] = 0
                    state["batches_done"] += 1
                    state["codex_tok"] += c_tok
                    state["rejected"] += rej
                    for rec in recs:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        state["accepted"] += 1
                        state["new_accepted"] += 1
                        state["out_tok"] += int(rec["out_tokens"])
                    fh.flush()
                    wall_min = (time.perf_counter() - t_run) / 60.0
                    print(
                        f"[BATCH {state['batches_done']}/{len(batches)}] idx={bi} got={len(recs)}/{bsz} rej={rej} "
                        f"dt={elapsed:.1f}s c_tok={c_tok:,} | total_acc={state['accepted']} (+{state['new_accepted']}) "
                        f"est_out={state['out_tok']:,} wall={wall_min:.1f}m",
                        flush=True,
                    )
                    if args.hf_repo and args.hf_sync_minutes > 0:
                        if state["accepted"] > last_sync_acc and (time.monotonic() - last_sync_t) >= args.hf_sync_minutes * 60.0:
                            last_sync_t = time.monotonic()
                            sync_snap = (state["accepted"], state["out_tok"])
                if sync_snap is not None:
                    a_s, o_s = sync_snap
                    if _push_hf(args.hf_repo, args.hf_path, args.out, a_s, o_s):
                        with lock:
                            last_sync_acc = max(last_sync_acc, a_s)
            if not state["stop"]:
                _fill()

    if args.hf_repo and state["accepted"] > last_sync_acc:
        _push_hf(args.hf_repo, args.hf_path, args.out, state["accepted"], state["out_tok"])
    print(f"[CODEX DISTILL DONE] {json.dumps(state)}", flush=True)
    return 0 if state["consec_err"] < max(1, args.max_consecutive_errors) else 2


if __name__ == "__main__":
    raise SystemExit(main())
