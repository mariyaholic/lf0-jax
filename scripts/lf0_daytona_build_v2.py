# SPDX-License-Identifier: Apache-2.0
"""Daytona Tier-1 CPU streaming v2 corpus packer for lf0_jax.

Streams non-gated HuggingFace datasets plus deterministic loop-demanding programmatic
traces, deduplicates via a fixed-memory Bloom filter, packs uint16 shards with uint64
.docidx offsets, uploads each finished shard directly to Modal, and deletes local
temp files immediately so Daytona disk stays under 2 GB.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
import unicodedata

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
VOCAB_SIZE = 24576
DEFAULT_SHARD_TOKENS = 134_217_728  # 256 MiB of uint16
DEFAULT_TARGET_TOKENS = 5_000_000_000

SOURCE_SPECS: list[dict] = [
    {
        "name": "fineweb_edu",
        "weight": 0.50,
        "hf_path": "HuggingFaceFW/fineweb-edu",
        "hf_name": "sample-10BT",
        "split": "train",
        "text_field": "text",
    },
    {
        "name": "cosmopedia_v2",
        "weight": 0.20,
        "hf_path": "HuggingFaceTB/smollm-corpus",
        "hf_name": "cosmopedia-v2",
        "split": "train",
        "text_field": "text",
    },
    {
        "name": "finemath_4plus",
        "weight": 0.15,
        "hf_path": "HuggingFaceTB/finemath",
        "hf_name": "finemath-4plus",
        "split": "train",
        "text_field": "text",
    },
    {
        "name": "codeparrot_clean",
        "weight": 0.10,
        "hf_path": "codeparrot/codeparrot-clean-train",
        "hf_name": None,
        "split": "train",
        "text_field": "content",
    },
    {
        "name": "programmatic_loop",
        "weight": 0.05,
        "hf_path": None,
        "hf_name": None,
        "split": None,
        "text_field": "text",
    },
]

_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_KEY_RE = re.compile(
    r"(?:sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)"
)


def _clean_text(text: str) -> str:
    txt = unicodedata.normalize("NFKC", text)
    txt = _CTRL_RE.sub("", txt)
    return txt.strip()


def _passes_privacy_filter(text: str) -> bool:
    if _KEY_RE.search(text):
        return False
    if len(_EMAIL_RE.findall(text)) >= 3:
        return False
    return True


class FixedBloomFilter:
    """Fixed-RAM Bloom filter using 3 blake2b-derived bit indices."""

    def __init__(self, size_mb: int = 256):
        size_mb = max(1, int(size_mb))
        self.num_bytes = size_mb * 1024 * 1024
        self.num_bits = self.num_bytes * 8
        self.bits = bytearray(self.num_bytes)

    def _positions(self, normalized_text: str) -> tuple[int, int, int]:
        digest = hashlib.blake2b(normalized_text.encode("utf-8", errors="replace"), digest_size=24).digest()
        h1 = int.from_bytes(digest[0:8], "little") % self.num_bits
        h2 = int.from_bytes(digest[8:16], "little") % self.num_bits
        h3 = int.from_bytes(digest[16:24], "little") % self.num_bits
        return h1, h2, h3

    def check_and_add(self, text: str) -> bool:
        """Return True if probably already seen; otherwise add and return False."""
        norm = " ".join(text.lower().split())
        p1, p2, p3 = self._positions(norm)
        b1, m1 = p1 >> 3, 1 << (p1 & 7)
        b2, m2 = p2 >> 3, 1 << (p2 & 7)
        b3, m3 = p3 >> 3, 1 << (p3 & 7)
        seen = bool((self.bits[b1] & m1) and (self.bits[b2] & m2) and (self.bits[b3] & m3))
        if not seen:
            self.bits[b1] |= m1
            self.bits[b2] |= m2
            self.bits[b3] |= m3
        return seen


def _make_state_trace(rng: random.Random) -> str:
    vars_pool = ["a", "b", "c", "d", "x", "y", "z"]
    names = rng.sample(vars_pool, k=rng.randint(3, 5))
    vals = {n: rng.randint(-20, 40) for n in names}
    steps = rng.randint(5, 10)
    lines = ["Task: Trace the variable state step by step."]
    lines.append("Initial: " + ", ".join(f"{k}={vals[k]}" for k in names))
    for i in range(1, steps + 1):
        dst = rng.choice(names)
        src = rng.choice(names)
        op = rng.choice(["add", "sub", "mul_small", "copy", "neg_add"])
        c = rng.randint(1, 13)
        if op == "add":
            expr = f"{dst} = {src} + {c}"
            vals[dst] = vals[src] + c
        elif op == "sub":
            expr = f"{dst} = {src} - {c}"
            vals[dst] = vals[src] - c
        elif op == "mul_small":
            m = rng.randint(2, 4)
            expr = f"{dst} = {src} * {m} + {c}"
            vals[dst] = vals[src] * m + c
        elif op == "copy":
            expr = f"{dst} = {src}"
            vals[dst] = vals[src]
        else:
            expr = f"{dst} = {dst} - {src} + {c}"
            vals[dst] = vals[dst] - vals[src] + c
        lines.append(f"Step {i}: {expr} -> {dst}={vals[dst]}")
    lines.append("Final: " + ", ".join(f"{k}={vals[k]}" for k in names))
    return "\n".join(lines)


def _make_arithmetic_trace(rng: random.Random) -> str:
    a = rng.randint(120, 9999)
    b = rng.randint(12, 999)
    mode = rng.choice(["mul", "add_chain", "divmod"])
    if mode == "mul":
        digits = [int(ch) for ch in str(b)][::-1]
        lines = [f"Compute {a} * {b} using partial products:"]
        total = 0
        for p_idx, d in enumerate(digits):
            part = a * d * (10 ** p_idx)
            total += part
            lines.append(f"  {a} * {d} * 10^{p_idx} = {part} (running sum = {total})")
        lines.append(f"Answer: {total}")
        return "\n".join(lines)
    if mode == "divmod":
        d = rng.randint(3, 97)
        q, r = divmod(a, d)
        return (
            f"Divide {a} by {d} with remainder.\n"
            f"Check: {d} * {q} = {d * q}, remainder = {a} - {d * q} = {r}.\n"
            f"Answer: quotient={q}, remainder={r}"
        )
    terms = [rng.randint(-500, 900) for _ in range(rng.randint(5, 8))]
    lines = ["Evaluate running total: " + " ".join(f"{t:+d}" for t in terms)]
    acc = 0
    for i, t in enumerate(terms, 1):
        prev = acc
        acc += t
        lines.append(f"  {i}. {prev} + ({t}) = {acc}")
    lines.append(f"Answer: {acc}")
    return "\n".join(lines)


def _make_list_sort_filter_trace(rng: random.Random) -> str:
    nums = [rng.randint(-30, 99) for _ in range(rng.randint(7, 12))]
    threshold = rng.randint(0, 40)
    keep_even = rng.choice([True, False])
    filtered = [n for n in nums if n >= threshold and ((n % 2 == 0) if keep_even else (n % 2 != 0))]
    sorted_vals = sorted(filtered)
    parity = "even" if keep_even else "odd"
    lines = [
        f"Input list: {nums}",
        f"Rule: keep {parity} numbers >= {threshold}, then sort ascending.",
        "Pass 1 (filter):",
    ]
    kept_so_far = []
    for n in nums:
        ok = n >= threshold and ((n % 2 == 0) if keep_even else (n % 2 != 0))
        if ok:
            kept_so_far.append(n)
        lines.append(f"  {n}: {'keep' if ok else 'drop'} -> {kept_so_far}")
    lines.append(f"Pass 2 (sort): {sorted_vals}")
    lines.append(f"Sum: {sum(sorted_vals)}")
    return "\n".join(lines)


def _make_bracket_json_trace(rng: random.Random) -> str:
    depth = rng.randint(2, 4)
    tokens: list[str] = []
    stack: list[str] = []
    pairs = {"(": ")", "[": "]", "{": "}"}
    opens = list(pairs.keys())
    lines = ["Validate and trace bracket nesting depth:"]
    cur_depth = 0
    for _ in range(depth * 3):
        if not stack or (len(stack) < depth and rng.random() < 0.6):
            ch = rng.choice(opens)
            tokens.append(ch)
            stack.append(pairs[ch])
            cur_depth += 1
        else:
            tokens.append(stack.pop())
            cur_depth -= 1
    while stack:
        tokens.append(stack.pop())
    seq = "".join(tokens)
    lines.append(f"Sequence: {seq}")
    chk: list[str] = []
    valid = True
    for i, ch in enumerate(seq):
        if ch in pairs:
            chk.append(pairs[ch])
            lines.append(f"  pos {i}: push {ch} (expect {''.join(chk)})")
        else:
            expected = chk.pop() if chk else None
            if expected != ch:
                valid = False
                lines.append(f"  pos {i}: mismatch got {ch}, expected {expected}")
                break
            lines.append(f"  pos {i}: match {ch} (remaining {''.join(chk)})")
    lines.append(f"Valid: {valid and not chk}")
    return "\n".join(lines)


def iter_programmatic_loop_docs(seed: int):
    rng = random.Random(seed)
    builders = (
        _make_state_trace,
        _make_arithmetic_trace,
        _make_list_sort_filter_trace,
        _make_bracket_json_trace,
    )
    while True:
        # Join 2-3 short traces per doc so documents stay dense and >= 120 chars.
        parts = [rng.choice(builders)(rng) for _ in range(rng.randint(2, 3))]
        yield "\n\n---\n\n".join(parts)


class _FallbackByteTokenizer:
    """Offline fallback tokenizer used only by --smoke-test if tokenizers is missing."""

    class _Enc:
        def __init__(self, ids: list[int]):
            self.ids = ids

    def get_vocab_size(self) -> int:
        return VOCAB_SIZE

    def token_to_id(self, token: str) -> int | None:
        return {"<pad>": 0, "<eos>": 1, "<unk>": 2}.get(token)

    def encode_batch(self, texts: list[str]) -> list[_Enc]:
        out = []
        for t in texts:
            raw = t.encode("utf-8", errors="replace")
            # Offset byte values by +3 so 0/1/2 stay reserved for special tokens.
            out.append(self._Enc([b + 3 for b in raw]))
        return out


def _clean_modal_env() -> dict[str, str]:
    env = dict(os.environ)
    for k in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "http_proxy",
        "https_proxy",
        "SSL_CERT_FILE",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
    ):
        env.pop(k, None)
    return env


def _modal_get(volume: str, remote_path: str, local_dir: Path, check: bool = True) -> bool:
    local_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "modal", "volume", "get", "--force", volume, remote_path, str(local_dir)]
    res = subprocess.run(cmd, env=_clean_modal_env(), capture_output=not check, text=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"modal volume get failed for {remote_path}")
    return res.returncode == 0


def _modal_put(volume: str, local_path: Path, remote_path: str) -> None:
    cmd = [sys.executable, "-m", "modal", "volume", "put", "--force", volume, str(local_path), remote_path]
    for attempt in range(1, 4):
        res = subprocess.run(cmd, env=_clean_modal_env(), capture_output=True, text=True)
        if res.returncode == 0:
            return
        print(f"[WARN] modal put attempt {attempt} failed for {remote_path}: {res.stderr.strip()[:240]}", flush=True)
        time.sleep(3 * attempt)
    raise RuntimeError(f"modal volume put failed after 3 attempts: {remote_path}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _load_tokenizer(work_dir: Path, args: argparse.Namespace):
    if args.smoke_test:
        tok_local = work_dir / "tokenizer.json"
        if tok_local.is_file():
            try:
                from tokenizers import Tokenizer

                tok = Tokenizer.from_file(str(tok_local))
                if tok.get_vocab_size() == VOCAB_SIZE and tok.token_to_id("<eos>") == 1:
                    return tok, "tokenizers_local"
            except Exception:
                pass
        return _FallbackByteTokenizer(), "fallback_byte_smoke"

    from tokenizers import Tokenizer

    tok_local = work_dir / "tokenizer.json"
    if not tok_local.is_file():
        if args.no_upload:
            raise FileNotFoundError(f"Missing {tok_local} (pass tokenizer.json in --work-dir when using --no-upload)")
        print(f"Pulling {args.remote_v1_dir}/tokenizer.json from Modal {args.modal_volume}...", flush=True)
        _modal_get(args.modal_volume, f"{args.remote_v1_dir}/tokenizer.json", work_dir, check=True)
    tok = Tokenizer.from_file(str(tok_local))
    assert tok.get_vocab_size() == VOCAB_SIZE, f"Expected vocab_size={VOCAB_SIZE}, got {tok.get_vocab_size()}"
    eos_id = tok.token_to_id("<eos>")
    assert eos_id == 1, f"Expected <eos> token id 1, got {eos_id}"
    return tok, "tokenizers_v1"


def _open_hf_stream(spec: dict, seed: int):
    from datasets import load_dataset

    kwargs = {"split": spec["split"], "streaming": True}
    if spec["hf_name"] is not None:
        ds = load_dataset(spec["hf_path"], spec["hf_name"], **kwargs)
    else:
        ds = load_dataset(spec["hf_path"], **kwargs)
    try:
        ds = ds.shuffle(seed=seed, buffer_size=2000)
    except Exception:
        pass
    field = spec["text_field"]
    for row in ds:
        val = row.get(field)
        if isinstance(val, str) and val:
            yield val


def _init_manifest(work_dir: Path, args: argparse.Namespace) -> tuple[dict, Path]:
    man_path = work_dir / "manifest.json"
    if not args.smoke_test and not args.no_upload and not man_path.is_file():
        found = _modal_get(args.modal_volume, f"{args.remote_v2_dir}/manifest.json", work_dir, check=False)
        if found:
            print(f"Resumed existing manifest from {args.remote_v2_dir}/manifest.json", flush=True)
    if man_path.is_file():
        man = json.loads(man_path.read_text(encoding="utf-8"))
        man.setdefault("splits", {}).setdefault("v2_train", {"tokens": 0, "docs": 0, "shards": []})
        return man, man_path
    man = {
        "vocab_size": VOCAB_SIZE,
        "tokenizer_path": f"/vol{args.remote_v1_dir}/tokenizer.json",
        "eos_token_id": 1,
        "splits": {"v2_train": {"tokens": 0, "docs": 0, "shards": []}},
    }
    return man, man_path


def _write_and_publish_shard(
    shard_idx: int,
    source_name: str,
    token_chunks: list[np.ndarray],
    doc_ends: list[int],
    work_dir: Path,
    manifest: dict,
    man_path: Path,
    args: argparse.Namespace,
) -> dict:
    train_dir = work_dir / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    bin_name = f"shard_{shard_idx:04d}.bin"
    idx_name = f"shard_{shard_idx:04d}.docidx"
    bin_path = train_dir / bin_name
    idx_path = train_dir / idx_name

    arr = np.concatenate(token_chunks) if len(token_chunks) > 1 else token_chunks[0]
    arr = arr.astype(np.uint16, copy=False)
    arr.tofile(bin_path)
    doc_arr = np.asarray(doc_ends, dtype=np.uint64)
    doc_arr.tofile(idx_path)

    digest = _sha256_file(bin_path)
    n_tok = int(arr.size)
    n_docs = int(doc_arr.size)

    remote_bin = f"{args.remote_v2_dir}/train/{bin_name}"
    remote_idx = f"{args.remote_v2_dir}/train/{idx_name}"
    entry = {
        "path": f"/vol{remote_bin}",
        "docidx_path": f"/vol{remote_idx}",
        "tokens": n_tok,
        "docs": n_docs,
        "sha256": digest,
        "source": source_name,
    }
    manifest["splits"]["v2_train"]["shards"].append(entry)
    manifest["splits"]["v2_train"]["tokens"] = sum(int(s["tokens"]) for s in manifest["splits"]["v2_train"]["shards"])
    manifest["splits"]["v2_train"]["docs"] = sum(int(s["docs"]) for s in manifest["splits"]["v2_train"]["shards"])
    tmp_man = man_path.with_suffix(".json.tmp")
    tmp_man.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp_man, man_path)

    if not args.no_upload and not args.smoke_test:
        print(f"Uploading {remote_bin} ({n_tok:,} tok, {bin_path.stat().st_size / (1024*1024):.1f} MiB)...", flush=True)
        _modal_put(args.modal_volume, bin_path, remote_bin)
        _modal_put(args.modal_volume, idx_path, remote_idx)
        _modal_put(args.modal_volume, man_path, f"{args.remote_v2_dir}/manifest.json")
        bin_path.unlink(missing_ok=True)
        idx_path.unlink(missing_ok=True)
    return entry


def _verify_local_smoke(work_dir: Path, manifest: dict) -> None:
    shards = manifest["splits"]["v2_train"]["shards"]
    assert shards, "Smoke test produced zero shards"
    total_tok = 0
    for s in shards:
        name = Path(s["path"]).name
        idx_name = Path(s["docidx_path"]).name
        bin_path = work_dir / "train" / name
        idx_path = work_dir / "train" / idx_name
        assert bin_path.is_file() and idx_path.is_file(), f"Missing smoke output: {bin_path}"
        arr = np.fromfile(bin_path, dtype=np.uint16)
        doc_arr = np.fromfile(idx_path, dtype=np.uint64)
        assert arr.size == s["tokens"], f"Token count mismatch in {name}"
        assert doc_arr.size == s["docs"], f"Doc count mismatch in {idx_name}"
        assert int(doc_arr[-1]) == int(arr.size), "Final .docidx offset must equal total tokens"
        assert _sha256_file(bin_path) == s["sha256"], f"SHA256 mismatch in {name}"
        assert int(arr.max()) < VOCAB_SIZE, "Token ID exceeded vocab_size"
        total_tok += int(arr.size)
    assert total_tok >= 200_000, f"Smoke test produced only {total_tok} tokens"
    print(f"[SMOKE OK] shards={len(shards)} tokens={total_tok:,} docs={manifest['splits']['v2_train']['docs']:,}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build streaming v2 corpus shards for lf0_jax on Daytona CPU.")
    parser.add_argument("--target-tokens", type=int, default=DEFAULT_TARGET_TOKENS)
    parser.add_argument("--shard-tokens", type=int, default=DEFAULT_SHARD_TOKENS)
    parser.add_argument("--modal-volume", type=str, default="loopforge-vol")
    parser.add_argument("--remote-v1-dir", type=str, default="/lf0_data/v1")
    parser.add_argument("--remote-v2-dir", type=str, default="/lf0_data/v2")
    parser.add_argument("--work-dir", type=Path, default=Path("./v2_build_tmp"))
    parser.add_argument("--bloom-mb", type=int, default=256)
    parser.add_argument("--batch-docs", type=int, default=512)
    parser.add_argument("--seed", type=int, default=202604)
    parser.add_argument("--no-upload", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    if args.smoke_test:
        args.target_tokens = 200_000
        args.shard_tokens = 120_000
        args.bloom_mb = 8
        args.no_upload = True

    t0 = time.perf_counter()
    tok, tok_mode = _load_tokenizer(work_dir, args)
    eos_id = tok.token_to_id("<eos>")
    assert eos_id == 1
    print(f"Tokenizer ready ({tok_mode}, vocab={tok.get_vocab_size()}, eos={eos_id})", flush=True)

    manifest, man_path = _init_manifest(work_dir, args)
    existing_shards = manifest["splits"]["v2_train"]["shards"]
    done_by_source: dict[str, int] = {s["name"]: 0 for s in SOURCE_SPECS}
    for sh in existing_shards:
        src = sh.get("source", "fineweb_edu")
        done_by_source[src] = done_by_source.get(src, 0) + int(sh["tokens"])
    next_shard_idx = len(existing_shards)
    total_done = sum(done_by_source.values())
    if total_done >= args.target_tokens:
        print(f"Target already met: {total_done:,} >= {args.target_tokens:,} tokens.", flush=True)
        return 0

    bloom = FixedBloomFilter(size_mb=args.bloom_mb)
    print(f"Bloom filter allocated: {args.bloom_mb} MiB | target={args.target_tokens:,} | already_done={total_done:,}", flush=True)

    remaining_budget: dict[str, int] = {}
    for spec in SOURCE_SPECS:
        want = int(args.target_tokens * spec["weight"])
        remaining_budget[spec["name"]] = max(0, want - done_by_source.get(spec["name"], 0))
    # Assign rounding remainder to fineweb_edu (or programmatic_loop in smoke test).
    deficit = (args.target_tokens - total_done) - sum(remaining_budget.values())
    if deficit > 0:
        remaining_budget["fineweb_edu"] += deficit

    def _run_source(spec: dict, budget: int) -> int:
        nonlocal next_shard_idx
        if budget <= 0:
            return 0
        name = spec["name"]
        print(f"[SOURCE START] {name} | budget={budget:,} tokens", flush=True)
        if name == "programmatic_loop":
            doc_iter = iter_programmatic_loop_docs(args.seed + 17)
        else:
            doc_iter = _open_hf_stream(spec, args.seed)

        collected = 0
        dups = 0
        drops_short = 0
        drops_priv = 0
        pending: list[str] = []
        shard_chunks: list[np.ndarray] = []
        doc_ends: list[int] = []
        shard_tok = 0

        def _flush_batch():
            nonlocal collected, shard_tok, next_shard_idx, shard_chunks, doc_ends
            if not pending:
                return
            encs = tok.encode_batch(pending)
            pending.clear()
            for enc in encs:
                ids = enc.ids
                if not ids:
                    continue
                arr = np.asarray(ids + [eos_id], dtype=np.uint16)
                shard_chunks.append(arr)
                shard_tok += int(arr.size)
                collected += int(arr.size)
                doc_ends.append(shard_tok)
                if shard_tok >= args.shard_tokens:
                    entry = _write_and_publish_shard(
                        next_shard_idx, name, shard_chunks, doc_ends, work_dir, manifest, man_path, args
                    )
                    print(
                        f"  [SHARD {next_shard_idx:04d}] {name} tok={entry['tokens']:,} docs={entry['docs']:,} "
                        f"src_prog={collected:,}/{budget:,} dups={dups:,} priv={drops_priv:,}",
                        flush=True,
                    )
                    next_shard_idx += 1
                    shard_chunks = []
                    doc_ends = []
                    shard_tok = 0
                if collected >= budget:
                    break

        try:
            for raw_text in doc_iter:
                txt = _clean_text(raw_text)
                if len(txt) < 120:
                    drops_short += 1
                    continue
                if not _passes_privacy_filter(txt):
                    drops_priv += 1
                    continue
                if bloom.check_and_add(txt):
                    dups += 1
                    continue
                pending.append(txt)
                if len(pending) >= args.batch_docs:
                    _flush_batch()
                    if collected >= budget:
                        break
        except StopIteration:
            pass
        except Exception as exc:
            print(f"[WARN] Source {name} stopped early: {exc}", flush=True)

        if collected < budget and pending:
            _flush_batch()
        if shard_chunks:
            entry = _write_and_publish_shard(
                next_shard_idx, name, shard_chunks, doc_ends, work_dir, manifest, man_path, args
            )
            print(
                f"  [SHARD {next_shard_idx:04d} FINAL] {name} tok={entry['tokens']:,} docs={entry['docs']:,} "
                f"dups={dups:,} short={drops_short:,} priv={drops_priv:,}",
                flush=True,
            )
            next_shard_idx += 1
        print(f"[SOURCE DONE] {name} | built={collected:,}/{budget:,} | dups={dups:,}", flush=True)
        return collected

    if args.smoke_test:
        # Exercise Bloom duplicate detection explicitly before packing.
        bf_check = FixedBloomFilter(size_mb=1)
        assert not bf_check.check_and_add("alpha beta gamma delta")
        assert bf_check.check_and_add("alpha beta gamma delta")
        prog_spec = next(s for s in SOURCE_SPECS if s["name"] == "programmatic_loop")
        _run_source(prog_spec, args.target_tokens)
        _verify_local_smoke(work_dir, manifest)
        return 0

    leftover = 0
    for spec in SOURCE_SPECS:
        name = spec["name"]
        budget = remaining_budget.get(name, 0)
        if budget <= 0:
            continue
        try:
            got = _run_source(spec, budget)
        except Exception as exc:
            print(f"[WARN] Failed to open source {name}: {exc}", flush=True)
            got = 0
        if got < budget:
            leftover += budget - got

    if leftover > 0:
        print(f"[FALLBACK] Redistributing {leftover:,} leftover tokens across fineweb_edu / cosmopedia_v2 / programmatic_loop", flush=True)
        fb_shares = [
            ("fineweb_edu", int(leftover * 0.55)),
            ("cosmopedia_v2", int(leftover * 0.30)),
            ("programmatic_loop", leftover - int(leftover * 0.55) - int(leftover * 0.30)),
        ]
        spec_map = {s["name"]: s for s in SOURCE_SPECS}
        for name, fb_budget in fb_shares:
            if fb_budget <= 0:
                continue
            try:
                _run_source(spec_map[name], fb_budget)
            except Exception as exc:
                print(f"[WARN] Fallback source {name} failed: {exc}", flush=True)

    final_tok = int(manifest["splits"]["v2_train"]["tokens"])
    final_docs = int(manifest["splits"]["v2_train"]["docs"])
    elapsed_m = (time.perf_counter() - t0) / 60.0
    print(
        f"[V2 BUILD COMPLETE] shards={len(manifest['splits']['v2_train']['shards'])} "
        f"tokens={final_tok:,} docs={final_docs:,} elapsed={elapsed_m:.1f}m",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
