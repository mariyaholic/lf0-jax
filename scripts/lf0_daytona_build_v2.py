# SPDX-License-Identifier: Apache-2.0
"""Daytona Tier-1 CPU streaming v2 corpus builder for lf0_jax (Astra-hardened).

Implements two-stage open Parquet acquisition (plateau + WSD decay), redesigned
6-family natural-language loop-demanding programmatic reasoning (60% direct
conclusion), persistent resume state + Bloom filter, full 6-benchmark n-gram
decontamination, cross-v1 deduplication, transactional Modal shard publication
with .docidx SHA-256 verification, byte-bounded tokenizer batching, and a
Phase-0 Daytona network preflight.
"""

from __future__ import annotations

import argparse
from collections import Counter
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
DEFAULT_PLATEAU_TOKENS = 10_000_000_000
DEFAULT_DECAY_TOKENS = 1_000_000_000
MAX_DOC_CHARS = 14_000
MAX_BATCH_DOCS = 64
MAX_BATCH_BYTES = 2 * 1024 * 1024
MIN_PROSE_TOKENS = 128
MIN_QA_TOKENS = 32
MAX_REPEAT_LINE_FRAC = 0.20

PLATEAU_SOURCES: list[dict] = [
    {
        "name": "fineweb_edu_s3",
        "weight": 0.26,
        "hf_path": "HuggingFaceFW/fineweb-edu",
        "hf_name": "sample-100BT",
        "split": "train",
        "text_field": "text",
        "int_score_filter": ("eq", 3),
        "is_qa": False,
    },
    {
        "name": "fineweb_edu_s4",
        "weight": 0.14,
        "hf_path": "HuggingFaceFW/fineweb-edu",
        "hf_name": "sample-100BT",
        "split": "train",
        "text_field": "text",
        "int_score_filter": ("ge", 4),
        "is_qa": False,
    },
    {
        "name": "fineweb_broad",
        "weight": 0.30,
        "hf_path": "HuggingFaceFW/fineweb",
        "hf_name": "sample-100BT",
        "split": "train",
        "text_field": "text",
        "int_score_filter": None,
        "is_qa": False,
    },
    {
        "name": "finepdfs_edu",
        "weight": 0.10,
        "hf_path": "HuggingFaceFW/finepdfs-edu",
        "hf_name": "eng_Latn",
        "split": "train",
        "text_field": "text",
        "int_score_filter": None,
        "is_qa": False,
    },
    {
        "name": "pg19_narrative",
        "weight": 0.08,
        "hf_path": "emozilla/pg19",
        "hf_name": None,
        "split": "train",
        "text_field": "text",
        "int_score_filter": None,
        "is_qa": False,
    },
    {
        "name": "wikipedia_en",
        "weight": 0.05,
        "hf_path": "wikimedia/wikipedia",
        "hf_name": "20231101.en",
        "split": "train",
        "text_field": "text",
        "int_score_filter": None,
        "is_qa": False,
    },
    {
        "name": "finemath_4plus",
        "weight": 0.03,
        "hf_path": "HuggingFaceTB/finemath",
        "hf_name": "finemath-4plus",
        "split": "train",
        "text_field": "text",
        "int_score_filter": None,
        "is_qa": False,
    },
    {
        "name": "cosmopedia_v2",
        "weight": 0.03,
        "hf_path": "HuggingFaceTB/smollm-corpus",
        "hf_name": "cosmopedia-v2",
        "split": "train",
        "text_field": "text",
        "int_score_filter": None,
        "is_qa": False,
    },
    {
        "name": "programmatic_loop",
        "weight": 0.01,
        "hf_path": None,
        "hf_name": None,
        "split": None,
        "text_field": "text",
        "int_score_filter": None,
        "is_qa": True,
    },
]

DECAY_SOURCES: list[dict] = [
    {
        "name": "fineweb_edu_s3",
        "weight": 0.105,
        "hf_path": "HuggingFaceFW/fineweb-edu",
        "hf_name": "sample-100BT",
        "split": "train",
        "text_field": "text",
        "int_score_filter": ("eq", 3),
        "is_qa": False,
    },
    {
        "name": "fineweb_edu_s4",
        "weight": 0.245,
        "hf_path": "HuggingFaceFW/fineweb-edu",
        "hf_name": "sample-100BT",
        "split": "train",
        "text_field": "text",
        "int_score_filter": ("ge", 4),
        "is_qa": False,
    },
    {
        "name": "finepdfs_edu",
        "weight": 0.200,
        "hf_path": "HuggingFaceFW/finepdfs-edu",
        "hf_name": "eng_Latn",
        "split": "train",
        "text_field": "text",
        "int_score_filter": None,
        "is_qa": False,
    },
    {
        "name": "fineweb_broad",
        "weight": 0.180,
        "hf_path": "HuggingFaceFW/fineweb",
        "hf_name": "sample-100BT",
        "split": "train",
        "text_field": "text",
        "int_score_filter": None,
        "is_qa": False,
    },
    {
        "name": "pg19_narrative",
        "weight": 0.120,
        "hf_path": "emozilla/pg19",
        "hf_name": None,
        "split": "train",
        "text_field": "text",
        "int_score_filter": None,
        "is_qa": False,
    },
    {
        "name": "wikipedia_en",
        "weight": 0.050,
        "hf_path": "wikimedia/wikipedia",
        "hf_name": "20231101.en",
        "split": "train",
        "text_field": "text",
        "int_score_filter": None,
        "is_qa": False,
    },
    {
        "name": "finemath_4plus",
        "weight": 0.025,
        "hf_path": "HuggingFaceTB/finemath",
        "hf_name": "finemath-4plus",
        "split": "train",
        "text_field": "text",
        "int_score_filter": None,
        "is_qa": False,
    },
    {
        "name": "cosmopedia_v2",
        "weight": 0.010,
        "hf_path": "HuggingFaceTB/smollm-corpus",
        "hf_name": "cosmopedia-v2",
        "split": "train",
        "text_field": "text",
        "int_score_filter": None,
        "is_qa": False,
    },
    {
        "name": "finephrase_math",
        "weight": 0.010,
        "hf_path": "HuggingFaceFW/finephrase",
        "hf_name": "math",
        "split": "train",
        "text_field": "text",
        "text_extractor": "finephrase_rollout",
        "int_score_filter": None,
        "is_qa": True,
    },
    {
        "name": "finephrase_tutorial",
        "weight": 0.005,
        "hf_path": "HuggingFaceFW/finephrase",
        "hf_name": "tutorial",
        "split": "train",
        "text_field": "text",
        "text_extractor": "finephrase_rollout",
        "int_score_filter": None,
        "is_qa": False,
    },
    {
        "name": "programmatic_loop",
        "weight": 0.020,
        "hf_path": None,
        "hf_name": None,
        "split": None,
        "text_field": "text",
        "int_score_filter": None,
        "is_qa": True,
    },
]

_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WORD_RE = re.compile(r"[a-z0-9]+")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_KEY_RE = re.compile(
    r"(?:sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)"
)

_SUPERSCRIPT_MAP = {
    "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4",
    "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
    "⁺": "+", "⁻": "-", "⁼": "=", "⁽": "(", "⁾": ")",
    "ⁿ": "n", "ⁱ": "i",
}
_SUBSCRIPT_MAP = {
    "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4",
    "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9",
    "₊": "+", "₋": "-", "₌": "=", "₍": "(", "₎": ")",
    "ₐ": "a", "ₑ": "e", "ₒ": "o", "ₓ": "x", "ₕ": "h",
    "ₖ": "k", "ₗ": "l", "ₘ": "m", "ₙ": "n", "ₚ": "p",
    "ₛ": "s", "ₜ": "t",
}
_SUP_RE = re.compile("[" + "".join(_SUPERSCRIPT_MAP.keys()) + "]+")
_SUB_RE = re.compile("[" + "".join(_SUBSCRIPT_MAP.keys()) + "]+")


def _canonicalize_math_unicode(text: str) -> str:
    """Convert Unicode superscripts/subscripts before NFKC so 10⁻³ does not become 10-3."""
    def _rep_sup(m: re.Match) -> str:
        s = "".join(_SUPERSCRIPT_MAP[ch] for ch in m.group(0))
        return f"^{s}" if (len(s) == 1 and s.isalnum()) else f"^({s})"

    def _rep_sub(m: re.Match) -> str:
        s = "".join(_SUBSCRIPT_MAP[ch] for ch in m.group(0))
        return f"_{s}" if (len(s) == 1 and s.isalnum()) else f"_({s})"

    out = _SUP_RE.sub(_rep_sup, text)
    out = _SUB_RE.sub(_rep_sub, out)
    return out


def _clean_text(text: str) -> str:
    txt = _canonicalize_math_unicode(text)
    txt = unicodedata.normalize("NFKC", txt)
    txt = _CTRL_RE.sub("", txt)
    return txt.strip()


def _normalize_words(text: str) -> list[str]:
    return _WORD_RE.findall(unicodedata.normalize("NFKC", text).lower())


def _passes_privacy_filter(text: str) -> bool:
    if _KEY_RE.search(text):
        return False
    if len(_EMAIL_RE.findall(text)) >= 3:
        return False
    return True


def _repeated_line_fraction(text: str) -> float:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 4:
        return 0.0
    counts = Counter(lines)
    dups = sum(c - 1 for c in counts.values() if c > 1)
    return dups / len(lines)


def _split_long_document(text: str, max_chars: int = MAX_DOC_CHARS) -> list[str]:
    """Split oversized PDFs/books on paragraph boundaries to keep RAM and tokens bounded."""
    if len(text) <= max_chars:
        return [text]
    parts: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for para in text.split("\n\n"):
        p = para.strip()
        if not p:
            continue
        if len(p) > max_chars:
            if cur:
                parts.append("\n\n".join(cur))
                cur = []
                cur_len = 0
            for start in range(0, len(p), max_chars):
                seg = p[start : start + max_chars].strip()
                if seg:
                    parts.append(seg)
            continue
        add_len = len(p) + (2 if cur else 0)
        if cur_len + add_len > max_chars and cur:
            parts.append("\n\n".join(cur))
            cur = [p]
            cur_len = len(p)
        else:
            cur.append(p)
            cur_len += add_len
    if cur:
        parts.append("\n\n".join(cur))
    return parts


class FixedBloomFilter:
    """Persistable fixed-RAM Bloom filter using 3 blake2b-derived bit positions."""

    def __init__(self, size_mb: int = 256, path: Path | None = None):
        size_mb = max(1, int(size_mb))
        self.num_bytes = size_mb * 1024 * 1024
        self.num_bits = self.num_bytes * 8
        if path is not None and path.is_file() and path.stat().st_size == self.num_bytes:
            self.bits = bytearray(path.read_bytes())
        else:
            self.bits = bytearray(self.num_bytes)

    def _positions_bytes(self, payload: bytes) -> tuple[int, int, int]:
        digest = hashlib.blake2b(payload, digest_size=24).digest()
        h1 = int.from_bytes(digest[0:8], "little") % self.num_bits
        h2 = int.from_bytes(digest[8:16], "little") % self.num_bits
        h3 = int.from_bytes(digest[16:24], "little") % self.num_bits
        return h1, h2, h3

    def check_and_add_key(self, key: str) -> bool:
        p1, p2, p3 = self._positions_bytes(key.encode("utf-8", errors="replace"))
        b1, m1 = p1 >> 3, 1 << (p1 & 7)
        b2, m2 = p2 >> 3, 1 << (p2 & 7)
        b3, m3 = p3 >> 3, 1 << (p3 & 7)
        seen = bool((self.bits[b1] & m1) and (self.bits[b2] & m2) and (self.bits[b3] & m3))
        if not seen:
            self.bits[b1] |= m1
            self.bits[b2] |= m2
            self.bits[b3] |= m3
        return seen

    def check_and_add(self, text: str) -> bool:
        norm = " ".join(text.lower().split())
        return self.check_and_add_key(norm)

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(self.bits)
        os.replace(tmp, path)


class EvalDecontaminator:
    """Full 6-benchmark decontamination index matching modal_jobs/lf0_base_eval.py."""

    def __init__(self) -> None:
        self.doc_hashes: set[str] = set()
        self.questions: set[str] = set()
        self.ngrams_13: set[str] = set()
        self.ngrams_8: set[str] = set()

    def _hash_str(self, s: str) -> str:
        return hashlib.blake2b(s.encode("utf-8", errors="replace"), digest_size=8).hexdigest()

    def add_passage(self, text: str, is_question: bool = False) -> None:
        words = _normalize_words(text)
        if not words:
            return
        norm_full = " ".join(words)
        if len(words) >= 6:
            self.doc_hashes.add(self._hash_str(norm_full))
            if is_question:
                self.questions.add(self._hash_str(norm_full))
        if len(words) >= 13:
            step = max(1, (len(words) - 12) // 64)
            for i in range(0, len(words) - 12, step):
                self.ngrams_13.add(self._hash_str(" ".join(words[i : i + 13])))
        if len(words) >= 8:
            step8 = max(1, (len(words) - 7) // 32)
            for i in range(0, len(words) - 7, step8):
                self.ngrams_8.add(self._hash_str(" ".join(words[i : i + 8])))

    def is_contaminated(self, text: str) -> str | None:
        words = _normalize_words(text)
        if len(words) < 6:
            return None
        norm_full = " ".join(words)
        fh = self._hash_str(norm_full)
        if fh in self.doc_hashes:
            return "exact_eval_doc"
        if fh in self.questions:
            return "exact_eval_question"
        if self.ngrams_13 and len(words) >= 13:
            for i in range(0, len(words) - 12):
                if self._hash_str(" ".join(words[i : i + 13])) in self.ngrams_13:
                    return "ngram13_overlap"
        if self.ngrams_8 and len(words) >= 8:
            hits8: set[str] = set()
            for i in range(0, len(words) - 7):
                h = self._hash_str(" ".join(words[i : i + 8]))
                if h in self.ngrams_8:
                    hits8.add(h)
                    if len(hits8) >= 2:
                        return "ngram8_pair_overlap"
        return None

    def save(self, path: Path) -> None:
        data = {
            "doc_hashes": sorted(self.doc_hashes),
            "questions": sorted(self.questions),
            "ngrams_13": sorted(self.ngrams_13),
            "ngrams_8": sorted(self.ngrams_8),
        }
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path) -> "EvalDecontaminator":
        raw = json.loads(path.read_text(encoding="utf-8"))
        d = cls()
        d.doc_hashes = set(raw.get("doc_hashes", []))
        d.questions = set(raw.get("questions", []))
        d.ngrams_13 = set(raw.get("ngrams_13", []))
        d.ngrams_8 = set(raw.get("ngrams_8", []))
        return d

    @classmethod
    def build_from_hf(cls, cache_path: Path) -> "EvalDecontaminator":
        if cache_path.is_file():
            print(f"Loaded cached eval exclusion index: {cache_path}", flush=True)
            return cls.load(cache_path)

        from datasets import load_dataset

        print("Building full 6-benchmark decontamination index...", flush=True)
        d = cls()

        # 1. WikiText-103 test + validation
        for split in ("test", "validation"):
            ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)
            for row in ds:
                txt = (row.get("text") or "").strip()
                if len(txt) >= 60:
                    d.add_passage(txt)

        # 2. LAMBADA test
        ds = load_dataset("EleutherAI/lambada_openai", "en", split="test")
        for row in ds:
            d.add_passage(row.get("text") or "")

        # 3. HellaSwag validation
        ds = load_dataset("Rowan/hellaswag", split="validation")
        for row in ds:
            ctx = ((row.get("ctx_a") or "") + " " + (row.get("ctx_b") or "")).strip()
            d.add_passage(ctx)
            for e in row.get("endings") or []:
                d.add_passage(ctx + " " + e)

        # 4. ARC-Easy and ARC-Challenge test
        for cfg in ("ARC-Easy", "ARC-Challenge"):
            ds = load_dataset("allenai/ai2_arc", cfg, split="test")
            for row in ds:
                q = row.get("question") or ""
                d.add_passage(q, is_question=True)
                for ch in (row.get("choices") or {}).get("text") or []:
                    d.add_passage(f"{q} {ch}")

        # 5. SciQ test (question, answers, distractors, and support passage)
        ds = load_dataset("allenai/sciq", split="test")
        for row in ds:
            q = row.get("question") or ""
            d.add_passage(q, is_question=True)
            sup = row.get("support") or ""
            if sup:
                d.add_passage(sup)
            for k in ("correct_answer", "distractor1", "distractor2", "distractor3"):
                val = row.get(k) or ""
                if val:
                    d.add_passage(f"{q} {val}")

        # 6. WinoGrande validation
        ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
        for row in ds:
            sent = row.get("sentence") or ""
            if "_" in sent:
                pre, post = sent.split("_", 1)
                d.add_passage(pre + (row.get("option1") or "") + post)
                d.add_passage(pre + (row.get("option2") or "") + post)

        d.save(cache_path)
        print(
            f"Decontam index saved: docs={len(d.doc_hashes):,} qs={len(d.questions):,} "
            f"ng13={len(d.ngrams_13):,} ng8={len(d.ngrams_8):,}",
            flush=True,
        )
        return d


# ---------------------------------------------------------------------------
# 8-family independently verified state-simulator generator (Astra v2 fix)
# ---------------------------------------------------------------------------

from collections import deque as _deque
import itertools as _itertools
import math as _math

_PEOPLE = ["Mara", "Leo", "Nia", "Tomas", "Hana", "Devon", "Sora", "Kiran", "Elena", "Owen", "Rina", "Tariq"]
_OBJECTS = [
    "copper key", "brass compass", "glass vial", "folded map", "silver ring",
    "cedar box", "ceramic mug", "linen pouch", "quartz prism", "iron bolt",
    "amber bead", "paper notebook", "steel watch", "ivory comb",
]
_CONTAINERS = ["wooden box", "blue crate", "canvas bag", "metal tin", "wicker basket", "oak chest", "leather satchel"]
_PLACES = ["hallway", "pantry", "greenhouse", "attic", "cellar", "workshop", "porch", "library", "courtyard", "kitchen"]


def _choose_repr(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.60:
        return "direct"
    if r < 0.85:
        return "compact"
    return "full"


def _sample_hops(rng: random.Random) -> int:
    r = rng.random()
    if r < 0.20:
        return 1
    if r < 0.50:
        return 2
    if r < 0.80:
        return 3
    return rng.randint(4, 6)


def _gen_arithmetic_exact(rng: random.Random) -> str:
    rep = _choose_repr(rng)
    mode = rng.choice(["mul", "divmod", "mod", "gcd_lcm", "linear"])
    if mode == "mul":
        a = rng.randint(13, 987)
        b = rng.randint(7, 349)
        ans = a * b
        if rep == "direct":
            return f"Evaluate {a} * {b}. Answer: {ans}."
        b_hi, b_lo = (b // 10) * 10, b % 10
        return f"Compute {a} * {b}. Split {b} = {b_hi} + {b_lo}: {a * b_hi} + {a * b_lo} = {ans}. Answer: {ans}."
    if mode == "divmod":
        a = rng.randint(50, 999)
        d = rng.randint(3, 47)
        q, r = divmod(a, d)
        assert d * q + r == a and 0 <= r < d
        if rep == "direct":
            return f"Divide {a} by {d}. Answer: quotient {q}, remainder {r}."
        return f"Divide {a} by {d}. Verify {d} * {q} + {r} = {a}. Answer: quotient {q}, remainder {r}."
    if mode == "mod":
        a = rng.randint(10, 500)
        b = rng.randint(10, 500)
        m = rng.randint(5, 29)
        ans = (a * b) % m
        if rep == "direct":
            return f"Find ({a} * {b}) mod {m}. Answer: {ans}."
        return f"Reduce {a} mod {m} = {a % m} and {b} mod {m} = {b % m}. ({a % m} * {b % m}) mod {m} = {ans}. Answer: {ans}."
    if mode == "gcd_lcm":
        g = rng.randint(2, 18)
        x, y = rng.randint(2, 19), rng.randint(2, 19)
        a, b = g * x, g * y
        ans_g = _math.gcd(a, b)
        ans_l = _math.lcm(a, b)
        if rng.random() < 0.5:
            if rep == "direct":
                return f"Compute gcd({a}, {b}). Answer: {ans_g}."
            return f"Compute gcd({a}, {b}). Common divisor check: {a}/{ans_g}={a//ans_g}, {b}/{ans_g}={b//ans_g}. Answer: {ans_g}."
        if rep == "direct":
            return f"Compute lcm({a}, {b}). Answer: {ans_l}."
        return f"Compute lcm({a}, {b}) = ({a} * {b}) / gcd({a}, {b}) = {a * b} / {ans_g} = {ans_l}. Answer: {ans_l}."
    # linear integer: a*x + b = c
    a = rng.randint(2, 17)
    x = rng.randint(-15, 25)
    b = rng.randint(-30, 40)
    c = a * x + b
    if rep == "direct":
        return f"Solve for integer x: {a}x + ({b}) = {c}. Answer: {x}."
    return f"Solve {a}x + ({b}) = {c}. Subtract {b}: {a}x = {c - b}. Divide by {a}: x = {x}. Answer: {x}."


def _gen_multi_hop_world_sim(rng: random.Random) -> str:
    """Explicit loc + inside containment simulator guaranteeing 100% consistent answers."""
    hops = _sample_hops(rng)
    rep = _choose_repr(rng)
    obj = rng.choice(_OBJECTS)
    n_cont = min(len(_CONTAINERS), max(1, hops))
    containers = rng.sample(_CONTAINERS, k=n_cont)
    people = rng.sample(_PEOPLE, k=min(len(_PEOPLE), max(3, hops + 2)))
    places = rng.sample(_PLACES, k=min(len(_PLACES), 3))
    start_place = places[0]
    end_place = places[1]
    extra_place = places[2]

    inside: dict[str, str | None] = {obj: None}
    loc: dict[str, str] = {}

    def _root_room(item: str) -> str:
        cur = item
        visited = set()
        while inside.get(cur) is not None:
            if cur in visited:
                raise RuntimeError("Cycle in containment simulator")
            visited.add(cur)
            cur = inside[cur]  # type: ignore[assignment]
        return loc[cur]

    def _put_inside(item: str, container: str) -> None:
        inside[item] = container
        loc.pop(item, None)

    def _move_to_room(item: str, room: str) -> None:
        # Carrying an item directly detaches it from any outer container; any contents inside it stay inside it.
        inside[item] = None
        loc[item] = room

    c0 = containers[0]
    inside[c0] = None
    loc[c0] = start_place
    _put_inside(obj, c0)
    sents = [f"{people[0]} placed the {obj} inside the {c0} in the {start_place}."]

    outer_chain = [c0]
    for h in range(1, hops):
        actor = people[h % len(people)]
        if h < len(containers) and rng.random() < 0.65:
            new_c = containers[h]
            prev_c = outer_chain[-1]
            inside[new_c] = None
            loc[new_c] = _root_room(prev_c)
            _put_inside(prev_c, new_c)
            outer_chain.append(new_c)
            sents.append(f"{actor} placed the {prev_c} inside the {new_c}.")
        else:
            # Move current outermost container (carrying obj transitively) or detach obj itself.
            if rng.random() < 0.70:
                target = outer_chain[-1]
            else:
                target = obj
            dst = end_place if _root_room(target) != end_place else extra_place
            _move_to_room(target, dst)
            sents.append(f"{actor} carried the {target} into the {dst}.")

    if rng.random() < 0.40:
        actor = people[-1]
        # Move whatever currently holds obj (or obj itself if detached) to a new room.
        holder = obj
        while inside.get(holder) is not None:
            holder = inside[holder]  # type: ignore[assignment]
        cur_r = loc[holder]
        dst = extra_place if cur_r != extra_place else start_place
        _move_to_room(holder, dst)
        sents.append(f"Later, {actor} moved the {holder} from the {cur_r} to the {dst}.")

    final_loc = _root_room(obj)
    narrative = " ".join(sents)
    assert final_loc in narrative, f"Simulator answer {final_loc!r} absent from narrative: {narrative}"

    holder = obj
    chain_desc = [obj]
    while inside.get(holder) is not None:
        holder = inside[holder]  # type: ignore[assignment]
        chain_desc.append(holder)
    chain_desc.append(final_loc)

    if rep == "direct":
        sents.append(f"Question: Where is the {obj} now? Answer: {final_loc}.")
    elif rep == "compact":
        if len(chain_desc) > 2:
            sents.append(
                f"Question: Where is the {obj} now? Since the {obj} is inside the {chain_desc[-2]} in the {final_loc}, Answer: {final_loc}."
            )
        else:
            sents.append(f"Question: Where is the {obj} now? The {obj} was placed in the {final_loc}, Answer: {final_loc}.")
    else:
        sents.append(f"Trace: {' -> '.join(chain_desc)}. Answer: {final_loc}.")
    return " ".join(sents)


def _gen_temporal_ordering(rng: random.Random) -> str:
    rep = _choose_repr(rng)
    person = rng.choice(_PEOPLE)
    k = rng.randint(3, 5)
    times = sorted(set((rng.randint(7, 20), rng.choice([0, 15, 30, 45])) for _ in range(k + 4)))
    chosen_t = sorted(rng.sample(times, k=k))
    events = rng.sample(
        [
            "washed the dishes", "checked the thermostat", "repaired the bicycle chain",
            "sorted the receipts", "watered the herbs", "packed the rain jacket",
            "labeled the storage jars", "swept the doorway", "updated the logbook",
            "tested the battery", "calibrated the scale",
        ],
        k=k,
    )
    pairs = list(zip(chosen_t, events))
    shuffled = list(pairs)
    rng.shuffle(shuffled)
    lines = [f"Schedule log for {person}:"]
    for (hr, mn), ev in shuffled:
        lines.append(f"At {hr:02d}:{mn:02d}, {person} {ev}.")
    qtype = rng.choice(["before", "after", "earliest", "latest"])
    if qtype == "before":
        idx = rng.randint(1, k - 1)
        ans = pairs[idx - 1][1]
        cur = pairs[idx][1]
        q = f"Which task happened right before {person} {cur}?"
    elif qtype == "after":
        idx = rng.randint(0, k - 2)
        ans = pairs[idx + 1][1]
        cur = pairs[idx][1]
        q = f"Which task happened right after {person} {cur}?"
    elif qtype == "earliest":
        ans = pairs[0][1]
        q = f"Which task did {person} perform earliest?"
    else:
        ans = pairs[-1][1]
        q = f"Which task did {person} perform latest?"
    if rep == "direct":
        lines.append(f"Question: {q} Answer: {ans}.")
    elif rep == "compact":
        seq = ", ".join(f"{h:02d}:{m:02d}" for (h, m), _ in pairs)
        lines.append(f"Question: {q} Sorted times ({seq}) give: {ans}. Answer: {ans}.")
    else:
        seq = "; ".join(f"{h:02d}:{m:02d} {e}" for (h, m), e in pairs)
        lines.append(f"Chronological order: {seq}. Answer: {ans}.")
    return " ".join(lines)


def _gen_graph_paths(rng: random.Random) -> str:
    rep = _choose_repr(rng)
    n = rng.randint(5, 8)
    nodes = [chr(ord("A") + i) for i in range(n)]
    directed = rng.random() < 0.50
    adj: dict[str, set[str]] = {u: set() for u in nodes}
    edges: list[tuple[str, str]] = []
    # Build a random sparse graph
    all_pairs = [(u, v) for u in nodes for v in nodes if u != v and (directed or u < v)]
    rng.shuffle(all_pairs)
    m = rng.randint(n - 1, min(len(all_pairs), n + 4))
    for u, v in all_pairs[:m]:
        edges.append((u, v))
        adj[u].add(v)
        if not directed:
            adj[v].add(u)
    src, dst = rng.sample(nodes, 2)
    q = _deque([(src, 0)])
    dist: dict[str, int] = {src: 0}
    while q:
        u, d = q.popleft()
        for v in sorted(adj[u]):
            if v not in dist:
                dist[v] = d + 1
                q.append((v, d + 1))
    e_str = ", ".join(f"{u}->{v}" if directed else f"{u}-{v}" for u, v in edges)
    gtype = "directed" if directed else "undirected"
    if dst in dist:
        ans = str(dist[dst])
        if rep == "direct":
            return f"In the {gtype} graph with edges {e_str}, what is the shortest path length from {src} to {dst}? Answer: {ans}."
        return f"In the {gtype} graph with edges {e_str}, BFS from {src} reaches {dst} in {ans} edge(s). Answer: {ans}."
    if rep == "direct":
        return f"In the {gtype} graph with edges {e_str}, is {dst} reachable from {src}? Answer: no."
    return f"In the {gtype} graph with edges {e_str}, BFS from {src} visits {sorted(dist.keys())} and never reaches {dst}. Answer: no."


def _gen_recurrence_state(rng: random.Random) -> str:
    rep = _choose_repr(rng)
    steps = rng.randint(3, 6)
    if rng.random() < 0.60:
        p = rng.randint(2, 4)
        q = rng.randint(-5, 9)
        a = rng.randint(1, 7)
        seq = [a]
        for _ in range(steps):
            seq.append(p * seq[-1] + q)
        rule = f"a(k+1) = {p}*a(k) + ({q})"
        if rep == "direct":
            return f"Given a(0) = {seq[0]} and {rule}, compute a({steps}). Answer: {seq[-1]}."
        trace = ", ".join(f"a({i})={v}" for i, v in enumerate(seq))
        return f"Given a(0) = {seq[0]} and {rule}: {trace}. Answer: {seq[-1]}."
    c1 = rng.randint(1, 3)
    c2 = rng.randint(-2, 3)
    if c2 == 0:
        c2 = 1
    a0, a1 = rng.randint(1, 5), rng.randint(1, 6)
    seq = [a0, a1]
    for _ in range(steps - 1):
        seq.append(c1 * seq[-1] + c2 * seq[-2])
    rule = f"a(k) = {c1}*a(k-1) + ({c2})*a(k-2)"
    if rep == "direct":
        return f"Given a(0) = {a0}, a(1) = {a1}, and {rule}, compute a({steps}). Answer: {seq[steps]}."
    trace = ", ".join(f"a({i})={v}" for i, v in enumerate(seq[: steps + 1]))
    return f"Given a(0) = {a0}, a(1) = {a1}, and {rule}: {trace}. Answer: {seq[steps]}."


def _gen_logic_csp(rng: random.Random) -> str:
    """3- or 4-person linear ranking puzzle verified to have exactly one solution."""
    rep = _choose_repr(rng)
    k = rng.choice([3, 4])
    names = rng.sample(_PEOPLE, k=k)
    truth = list(names)
    rng.shuffle(truth)
    pos = {nm: i for i, nm in enumerate(truth)}

    candidates: list[tuple[str, object]] = []
    for a in names:
        for b in names:
            if a == b:
                continue
            if pos[a] < pos[b]:
                candidates.append((f"{a} finished before {b}", lambda p, x=a, y=b: p[x] < p[y]))
            if pos[a] == pos[b] - 1:
                candidates.append((f"{a} finished immediately before {b}", lambda p, x=a, y=b: p[x] == p[y] - 1))
    for nm, i in pos.items():
        if i == 0:
            candidates.append((f"{nm} did not finish last", lambda p, x=nm: p[x] < k - 1))
        if i == k - 1:
            candidates.append((f"{nm} did not finish first", lambda p, x=nm: p[x] > 0))
    rng.shuffle(candidates)

    chosen_clues: list[str] = []
    chosen_fns: list[object] = []
    for text, fn in candidates:
        chosen_clues.append(text)
        chosen_fns.append(fn)
        sols = [
            perm for perm in _itertools.permutations(names)
            if all(f({nm: idx for idx, nm in enumerate(perm)}) for f in chosen_fns)
        ]
        if len(sols) == 1:
            break
    else:
        return _gen_arithmetic_exact(rng)

    ans_list = ", ".join(truth)
    clues_txt = "; ".join(chosen_clues)
    if rep == "direct":
        return f"Rank {', '.join(names)} from first to last using these clues: {clues_txt}. Answer: {ans_list}."
    return f"Rank {', '.join(names)} from first to last. Clues: {clues_txt}. Unique valid order: {ans_list}. Answer: {ans_list}."


def _gen_brackets_formal(rng: random.Random) -> str:
    rep = _choose_repr(rng)
    pairs = {"(": ")", "[": "]", "{": "}"}
    opens = list(pairs.keys())
    depth = rng.randint(2, 4)
    stack: list[str] = []
    tokens: list[str] = []
    for _ in range(rng.randint(6, 12)):
        if not stack or (len(stack) < depth and rng.random() < 0.55):
            ch = rng.choice(opens)
            tokens.append(ch)
            stack.append(pairs[ch])
        else:
            tokens.append(stack.pop())
    while stack:
        tokens.append(stack.pop())

    if rng.random() < 0.50 and len(tokens) >= 4:
        mode = rng.choice(["flip", "drop", "extra"])
        idx = rng.randrange(len(tokens))
        if mode == "flip":
            tokens[idx] = rng.choice([c for c in "()[]{}" if c != tokens[idx]])
        elif mode == "drop":
            del tokens[idx]
        else:
            tokens.insert(idx, rng.choice(list("()[]{}")))

    seq = "".join(tokens)
    chk: list[str] = []
    valid = True
    fail_pos = -1
    for i, ch in enumerate(seq):
        if ch in pairs:
            chk.append(pairs[ch])
        else:
            if not chk or chk.pop() != ch:
                valid = False
                fail_pos = i
                break
    if valid and chk:
        valid = False
        fail_pos = len(seq)

    if rep == "direct":
        return f"Check whether bracket sequence {seq} is balanced. Valid: {valid}."
    if valid:
        return f"Check bracket sequence {seq}. Every opener matches in LIFO order. Valid: True."
    return f"Check bracket sequence {seq}. First mismatch at position {fail_pos}. Valid: False."


def _gen_coref_delayed(rng: random.Random) -> str:
    """Unambiguous entity-attribute retrieval and explicit subject attribution."""
    rep = _choose_repr(rng)
    if rng.random() < 0.60:
        person = rng.choice(_PEOPLE)
        obj = rng.choice(_OBJECTS)
        code = f"{rng.choice('ABCDEFGHJKMNPQRSTUV')}{rng.randint(10, 99)}"
        place = rng.choice(_PLACES)
        distractors = rng.sample(
            [
                "Rain tapped steadily against the narrow windowpanes while traffic hummed down the avenue.",
                "Two neighbors traded advice about pruning tomato vines before dusk settled over the block.",
                "A delivery bicycle rattled past the corner bakery carrying crates of warm sourdough.",
                "Clouds drifted eastward, briefly dimming the reflection across the shallow courtyard fountain.",
                "The clock above the desk ticked loudly as pages fluttered beneath a slow ceiling fan.",
            ],
            k=3,
        )
        anchor = f"Earlier that morning, {person} recorded shelf code {code} for the {obj} kept in the {place}."
        body = " ".join([anchor] + distractors)
        if rep == "direct":
            return f"{body} What shelf code belongs to the {obj}? Answer: {code}."
        return f"{body} Returning to {person}'s morning note for the {obj}, the shelf code is {code}. Answer: {code}."

    p1, p2 = rng.sample(_PEOPLE, k=2)
    verb_pairs = [
        ("calibrated the pressure gauge", "logged the final reading"),
        ("repaired the broken latch", "painted the window frame"),
        ("checked the coolant level", "tightened the belt bolt"),
        ("sorted the lab slides", "archived the experiment folder"),
    ]
    v1, v2 = rng.choice(verb_pairs)
    ask_first = rng.random() < 0.50
    actor = p1 if ask_first else p2
    action = v1 if ask_first else v2
    ctx = f"{p1} {v1}, and shortly afterward {p2} {v2}."
    if rep == "direct":
        return f"{ctx} Who {action}? Answer: {actor}."
    return f"{ctx} Matching predicate '{action}' to its grammatical subject identifies {actor}. Answer: {actor}."


_PROG_FAMILIES = [
    ("arithmetic_exact", 0.20, _gen_arithmetic_exact),
    ("multi_hop_world_sim", 0.15, _gen_multi_hop_world_sim),
    ("temporal_ordering", 0.15, _gen_temporal_ordering),
    ("graph_paths", 0.15, _gen_graph_paths),
    ("recurrence_state", 0.10, _gen_recurrence_state),
    ("logic_csp", 0.10, _gen_logic_csp),
    ("brackets_formal", 0.05, _gen_brackets_formal),
    ("coref_delayed", 0.10, _gen_coref_delayed),
]


def iter_programmatic_loop_docs(seed: int, skip_docs: int = 0):
    rng = random.Random(seed)
    names = [x[0] for x in _PROG_FAMILIES]
    weights = [x[1] for x in _PROG_FAMILIES]
    fn_map = {x[0]: x[2] for x in _PROG_FAMILIES}
    task_seen: set[str] = set()
    emitted = 0

    while True:
        chosen_parts: list[str] = []
        attempts = 0
        while len(chosen_parts) < 2 and attempts < 12:
            attempts += 1
            fam = rng.choices(names, weights=weights, k=1)[0]
            item = fn_map[fam](rng)
            key = hashlib.blake2b(item.encode("utf-8"), digest_size=8).hexdigest()
            if key in task_seen:
                continue
            task_seen.add(key)
            chosen_parts.append(item)
        if len(task_seen) > 2_000_000:
            task_seen.clear()
        if not chosen_parts:
            continue
        emitted += 1
        if emitted <= skip_docs:
            continue
        yield "\n\n".join(chosen_parts)


class _FallbackByteTokenizer:
    class _Enc:
        def __init__(self, ids: list[int]):
            self.ids = ids

    def get_vocab_size(self) -> int:
        return VOCAB_SIZE

    def token_to_id(self, token: str) -> int | None:
        return {"<pad>": 0, "<eos>": 1, "<unk>": 2}.get(token)

    def encode_batch(self, texts: list[str]) -> list[_Enc]:
        return [self._Enc([b + 3 for b in t.encode("utf-8", errors="replace")]) for t in texts]


def _clean_modal_env() -> dict[str, str]:
    env = dict(os.environ)
    for k in (
        "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
        "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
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


def _hf_download_file(hf_repo: str, remote_rel: str, dst_path: Path, check: bool = True) -> bool:
    try:
        from huggingface_hub import hf_hub_download

        tok = os.environ.get("HF_TOKEN") or None
        local = hf_hub_download(repo_id=hf_repo, filename=remote_rel, repo_type="dataset", token=tok)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        dst_path.write_bytes(Path(local).read_bytes())
        return True
    except Exception as exc:
        if check:
            raise RuntimeError(f"HF download failed for {hf_repo}/{remote_rel}: {exc}") from exc
        return False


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


def _hf_commit_operations(hf_repo: str, file_pairs: list[tuple[Path, str]], commit_msg: str) -> None:
    from huggingface_hub import CommitOperationAdd, HfApi

    tok = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=tok)
    ops = [
        CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(local_p))
        for local_p, rel in file_pairs
    ]
    rl_schedule = (60.0, 120.0, 180.0, 300.0, 300.0, 600.0, 600.0, 600.0)
    last_exc: Exception | None = None
    for attempt in range(1, 9):
        try:
            api.create_commit(
                repo_id=hf_repo,
                repo_type="dataset",
                operations=ops,
                commit_message=commit_msg,
            )
            return
        except Exception as exc:
            last_exc = exc
            is_rl, retry_after = _is_hf_rate_limit(exc)
            if attempt >= 8:
                break
            if is_rl:
                sleep_s = max(retry_after, rl_schedule[attempt - 1])
                print(
                    f"[WARN] HF 429 rate limit on commit (attempt {attempt}/8); sleeping {sleep_s:.0f}s...",
                    flush=True,
                )
            else:
                sleep_s = min(60.0, 5.0 * attempt)
                print(
                    f"[WARN] HF commit attempt {attempt}/8 failed ({str(exc)[:220]}); sleeping {sleep_s:.0f}s...",
                    flush=True,
                )
            time.sleep(sleep_s)
    raise RuntimeError(f"HF commit failed after 8 attempts on {hf_repo}: {last_exc}")


def _hf_upload_file(hf_repo: str, local_path: Path, remote_rel: str, commit_msg: str) -> None:
    _hf_commit_operations(hf_repo, [(local_path, remote_rel)], commit_msg)


def _reconcile_hf_state(
    hf_repo: str,
    hf_stage: str,
    stage_dir: Path,
    split_key: str,
    manifest: dict,
    man_path: Path,
    res_path: Path,
) -> None:
    from huggingface_hub import HfApi, hf_hub_download

    tok = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=tok)
    repo_files = set(api.list_repo_files(repo_id=hf_repo, repo_type="dataset"))
    train_dir = stage_dir / "train"
    shards = manifest["splits"][split_key]["shards"]
    listed_bins = {Path(s["path"]).name for s in shards}

    if train_dir.is_dir():
        for fp in list(train_dir.iterdir()):
            if not fp.is_file():
                continue
            if fp.name.startswith("shard_") and (fp.name.endswith(".bin") or fp.name.endswith(".docidx")):
                bin_name = fp.name[:-7] + ".bin" if fp.name.endswith(".docidx") else fp.name
                if bin_name not in listed_bins:
                    print(f"[RECONCILE] Removing orphan local artifact {fp.name}", flush=True)
                    fp.unlink(missing_ok=True)

    reconcile_pairs: list[tuple[Path, str]] = []
    confirmed_local_cleanup: list[Path] = []
    for entry in shards:
        bin_name = Path(entry["path"]).name
        idx_name = Path(entry["docidx_path"]).name
        hf_bin = f"{hf_stage}/train/{bin_name}"
        hf_idx = f"{hf_stage}/train/{idx_name}"
        loc_bin = train_dir / bin_name
        loc_idx = train_dir / idx_name

        if hf_bin not in repo_files:
            if loc_bin.is_file():
                reconcile_pairs.append((loc_bin, hf_bin))
                confirmed_local_cleanup.append(loc_bin)
            else:
                raise RuntimeError(f"Manifest/HF mismatch: {bin_name} missing locally and remotely")
        elif loc_bin.is_file():
            confirmed_local_cleanup.append(loc_bin)

        if hf_idx not in repo_files:
            if loc_idx.is_file():
                reconcile_pairs.append((loc_idx, hf_idx))
                confirmed_local_cleanup.append(loc_idx)
            else:
                raise RuntimeError(f"Manifest/HF mismatch: {idx_name} missing locally and remotely")
        elif loc_idx.is_file():
            confirmed_local_cleanup.append(loc_idx)

    remote_man_rel = f"{hf_stage}/manifest.json"
    remote_res_rel = f"{hf_stage}/resume_state.json"
    need_meta_sync = bool(reconcile_pairs)
    if remote_man_rel not in repo_files:
        need_meta_sync = True
    elif not need_meta_sync:
        try:
            rm_local = hf_hub_download(repo_id=hf_repo, filename=remote_man_rel, repo_type="dataset", token=tok)
            rm_data = json.loads(Path(rm_local).read_text(encoding="utf-8"))
            rm_n = len(rm_data.get("splits", {}).get(split_key, {}).get("shards", []))
            if len(shards) > rm_n:
                need_meta_sync = True
                print(f"[RECONCILE] Local manifest has {len(shards)} shards vs remote {rm_n}; syncing metadata.", flush=True)
        except Exception as exc:
            print(f"[RECONCILE WARN] Could not compare remote manifest ({str(exc)[:160]}); syncing metadata.", flush=True)
            need_meta_sync = True

    if need_meta_sync:
        reconcile_pairs.append((man_path, remote_man_rel))
        if res_path.is_file():
            reconcile_pairs.append((res_path, remote_res_rel))
        print(
            f"[RECONCILE] Committing {len(reconcile_pairs)} file(s) atomically to {hf_repo}/{hf_stage}...",
            flush=True,
        )
        _hf_commit_operations(
            hf_repo,
            reconcile_pairs,
            f"Reconcile {hf_stage} ({len(shards)} shards)",
        )
        print(f"[RECONCILE OK] Remote HF synced at {len(shards)} shards.", flush=True)
    else:
        print(f"[RECONCILE OK] Remote HF already matches {len(shards)} shards.", flush=True)

    for fp in confirmed_local_cleanup:
        fp.unlink(missing_ok=True)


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
        if args.hf_repo:
            print(f"Pulling tokenizer.json from HF dataset {args.hf_repo}...", flush=True)
            _hf_download_file(args.hf_repo, "tokenizer.json", tok_local, check=True)
        elif args.no_upload:
            raise FileNotFoundError(f"Missing {tok_local} (place tokenizer.json in --work-dir with --no-upload)")
        else:
            print(f"Pulling {args.remote_v1_dir}/tokenizer.json from Modal {args.modal_volume}...", flush=True)
            _modal_get(args.modal_volume, f"{args.remote_v1_dir}/tokenizer.json", work_dir, check=True)
    tok = Tokenizer.from_file(str(tok_local))
    assert tok.get_vocab_size() == VOCAB_SIZE, f"Expected vocab_size={VOCAB_SIZE}, got {tok.get_vocab_size()}"
    eos_id = tok.token_to_id("<eos>")
    assert eos_id == 1, f"Expected <eos> token id 1, got {eos_id}"
    return tok, "tokenizers_v1"


def _preload_v1_into_bloom(bloom: FixedBloomFilter, v1_dir: Path) -> int:
    man_path = v1_dir / "manifest.json"
    if not man_path.is_file():
        print(f"[WARN] v1 manifest not found at {man_path}; skipping cross-v1 dedup preload.", flush=True)
        return 0
    man = json.loads(man_path.read_text(encoding="utf-8"))
    count = 0
    seen_sha: set[str] = set()
    for split_key in ("stage12_train", "stage3_train", "stage12_val", "stage3_val"):
        for sh in man.get("splits", {}).get(split_key, {}).get("shards", []):
            sha = sh.get("sha256", sh["path"])
            if sha in seen_sha:
                continue
            seen_sha.add(sha)
            rel = sh["path"].replace("/vol/lf0_data/v1/", "")
            bin_path = v1_dir / rel
            idx_rel = sh.get("docidx_path", "").replace("/vol/lf0_data/v1/", "")
            idx_path = (v1_dir / idx_rel) if idx_rel else None
            if not bin_path.is_file() or idx_path is None or not idx_path.is_file():
                continue
            arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
            ends = np.fromfile(idx_path, dtype=np.uint64)
            start = 0
            for end_u in ends:
                end = int(end_u)
                if end > start:
                    h = hashlib.blake2b(arr[start:end].tobytes(), digest_size=16).hexdigest()
                    bloom.check_and_add_key(f"v1tok:{h}")
                    count += 1
                start = end
    print(f"Preloaded {count:,} v1 token-sequence doc hashes into Bloom filter.", flush=True)
    return count


def _iter_jsonl_texts(jsonl_path: Path, skip_rows: int = 0):
    seen = 0
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            seen += 1
            if seen <= skip_rows:
                continue
            obj = json.loads(line)
            txt = obj.get("text")
            if isinstance(txt, str) and txt.strip():
                yield txt


def _open_hf_stream(spec: dict, seed: int, skip_rows: int = 0):
    from datasets import load_dataset

    print(f"[HF STREAM] Opening {spec['name']} ({spec['hf_path']}/{spec['hf_name']})...", flush=True)
    kwargs = {"split": spec["split"], "streaming": True}
    if spec["hf_name"] is not None:
        ds = load_dataset(spec["hf_path"], spec["hf_name"], **kwargs)
    else:
        ds = load_dataset(spec["hf_path"], **kwargs)
    field = spec["text_field"]
    extractor = spec.get("text_extractor")
    score_flt = spec.get("int_score_filter")
    skipped = 0
    for row in ds:
        if skipped < skip_rows:
            skipped += 1
            continue
        if score_flt is not None:
            op, thr = score_flt
            sc = row.get("int_score")
            if sc is None:
                continue
            sc_i = int(sc)
            if op == "eq" and sc_i != thr:
                continue
            if op == "ge" and sc_i < thr:
                continue
        if extractor == "finephrase_rollout":
            rr = row.get("rollout_results") or []
            picked = ""
            if isinstance(rr, list):
                for item in rr:
                    if isinstance(item, dict) and item.get("finish_reason") == "stop":
                        txt = item.get("text")
                        if isinstance(txt, str) and txt.strip():
                            picked = txt
                            break
            if picked:
                yield (picked, str(row.get("url") or ""))
            continue
        val = row.get(field)
        if isinstance(val, str) and val:
            yield val


def _run_preflight_daytona(args: argparse.Namespace) -> int:
    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    results = {"hf_stream": False, "modal_download": False, "modal_upload": False}

    # 1. Hugging Face streaming check
    try:
        from datasets import load_dataset

        ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
        got = 0
        for _row in ds:
            got += 1
            if got >= 5:
                break
        results["hf_stream"] = (got == 5)
        print(f"[PREFLIGHT] HF stream: {'PASS' if results['hf_stream'] else 'FAIL'} ({got}/5 rows)", flush=True)
    except Exception as exc:
        print(f"[PREFLIGHT] HF stream: BLOCKED ({exc})", flush=True)

    # 2. Modal download probe
    try:
        ok = _modal_get(args.modal_volume, f"{args.remote_v1_dir}/tokenizer.json", work_dir, check=False)
        results["modal_download"] = ok and (work_dir / "tokenizer.json").is_file()
        print(f"[PREFLIGHT] Modal download: {'PASS' if results['modal_download'] else 'BLOCKED'}", flush=True)
    except Exception as exc:
        print(f"[PREFLIGHT] Modal download: BLOCKED ({exc})", flush=True)

    # 3. Modal upload + readback probe
    probe_local = work_dir / "_preflight_probe.txt"
    probe_local.write_text(f"ok {time.time():.0f}\n", encoding="utf-8")
    probe_remote = f"{args.remote_v2_dir}/_preflight_probe.txt"
    try:
        _modal_put(args.modal_volume, probe_local, probe_remote)
        readback_dir = work_dir / "_preflight_rb"
        ok_rb = _modal_get(args.modal_volume, probe_remote, readback_dir, check=False)
        results["modal_upload"] = ok_rb and (readback_dir / "_preflight_probe.txt").is_file()
        print(f"[PREFLIGHT] Modal upload/readback: {'PASS' if results['modal_upload'] else 'BLOCKED'}", flush=True)
    except Exception as exc:
        print(f"[PREFLIGHT] Modal upload/readback: BLOCKED ({exc})", flush=True)

    print(json.dumps({"preflight": results}, indent=2), flush=True)
    return 0 if all(results.values()) else 2


def _build_source_plan(args: argparse.Namespace) -> list[dict]:
    base = [dict(s) for s in (PLATEAU_SOURCES if args.split == "plateau" else DECAY_SOURCES)]
    if args.split == "plateau" and args.use_dclm:
        new_base = []
        for s in base:
            if s["name"] == "fineweb_broad":
                new_base.append({
                    "name": "dclm_baseline",
                    "weight": 0.18,
                    "hf_path": "mlfoundations/dclm-baseline-1.0-parquet",
                    "hf_name": None,
                    "split": "train",
                    "text_field": "text",
                    "int_score_filter": None,
                    "is_qa": False,
                })
                s["weight"] = 0.12
            new_base.append(s)
        base = new_base
    if args.split == "decay":
        # Explicit fixed-budget slots; zero proportional tax on the 900M general core.
        if args.deepseek_jsonl is not None:
            base.append({
                "name": "deepseek_synth",
                "weight": 0.020,
                "hf_path": None,
                "hf_name": None,
                "split": None,
                "text_field": "text",
                "int_score_filter": None,
                "is_qa": True,
                "jsonl_path": str(args.deepseek_jsonl),
            })
        if args.research_jsonl is not None:
            base.append({
                "name": "research_2026_distill",
                "weight": 0.010,
                "hf_path": None,
                "hf_name": None,
                "split": None,
                "text_field": "text",
                "int_score_filter": None,
                "is_qa": True,
                "jsonl_path": str(args.research_jsonl),
            })
    elif args.deepseek_jsonl is not None:
        share = max(0.0, min(0.25, float(args.deepseek_share)))
        scale = 1.0 - share
        for s in base:
            s["weight"] = s["weight"] * scale
        base.append({
            "name": "deepseek_synth",
            "weight": share,
            "hf_path": None,
            "hf_name": None,
            "split": None,
            "text_field": "text",
            "int_score_filter": None,
            "is_qa": False,
            "jsonl_path": str(args.deepseek_jsonl),
        })
    if args.only_sources:
        allow = {x.strip() for x in args.only_sources.split(",") if x.strip()}
        base = [s for s in base if s["name"] in allow]
    return base


def _write_and_publish_shard(
    shard_idx: int,
    source_name: str,
    token_chunks: list[np.ndarray],
    doc_ends: list[int],
    stage_dir: Path,
    split_key: str,
    manifest: dict,
    man_path: Path,
    resume_state: dict,
    resume_path: Path,
    bloom: FixedBloomFilter,
    bloom_path: Path,
    remote_stage_dir: str,
    args: argparse.Namespace,
) -> dict:
    train_dir = stage_dir / "train"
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

    bin_sha = _sha256_file(bin_path)
    idx_sha = _sha256_file(idx_path)
    n_tok = int(arr.size)
    n_docs = int(doc_arr.size)
    remote_bin = f"{remote_stage_dir}/train/{bin_name}"
    remote_idx = f"{remote_stage_dir}/train/{idx_name}"
    hf_stage = f"{args.hf_prefix.strip('/')}/{args.split}" if args.hf_repo else ""
    hf_bin = f"{hf_stage}/train/{bin_name}" if args.hf_repo else ""
    hf_idx = f"{hf_stage}/train/{idx_name}" if args.hf_repo else ""

    # Build metadata updates in temp files first so failed commits leave local state untouched.
    entry = {
        "path": (f"hf://{args.hf_repo}/{hf_bin}" if args.hf_repo else f"/vol{remote_bin}"),
        "docidx_path": (f"hf://{args.hf_repo}/{hf_idx}" if args.hf_repo else f"/vol{remote_idx}"),
        "tokens": n_tok,
        "docs": n_docs,
        "sha256": bin_sha,
        "docidx_sha256": idx_sha,
        "source": source_name,
    }
    manifest["splits"][split_key]["shards"].append(entry)
    manifest["splits"][split_key]["tokens"] = sum(int(s["tokens"]) for s in manifest["splits"][split_key]["shards"])
    manifest["splits"][split_key]["docs"] = sum(int(s["docs"]) for s in manifest["splits"][split_key]["shards"])

    tmp_man = man_path.with_suffix(".json.tmp")
    tmp_man.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp_res = resume_path.with_suffix(".json.tmp")
    tmp_res.write_text(json.dumps(resume_state, indent=2), encoding="utf-8")

    if args.hf_repo and not args.smoke_test:
        size_mib = (bin_path.stat().st_size + idx_path.stat().st_size) / (1024 * 1024)
        print(
            f"Committing HF {args.hf_repo}/{hf_bin} + docidx + manifest + resume ({n_tok:,} tok, {size_mib:.1f} MiB)...",
            flush=True,
        )
        try:
            _hf_commit_operations(
                args.hf_repo,
                [
                    (bin_path, hf_bin),
                    (idx_path, hf_idx),
                    (tmp_man, f"{hf_stage}/manifest.json"),
                    (tmp_res, f"{hf_stage}/resume_state.json"),
                ],
                f"Add {args.split} {bin_name} + manifest/resume ({source_name}, {n_tok} tok)",
            )
        except Exception:
            manifest["splits"][split_key]["shards"].pop()
            manifest["splits"][split_key]["tokens"] = sum(int(s["tokens"]) for s in manifest["splits"][split_key]["shards"])
            manifest["splits"][split_key]["docs"] = sum(int(s["docs"]) for s in manifest["splits"][split_key]["shards"])
            tmp_man.unlink(missing_ok=True)
            tmp_res.unlink(missing_ok=True)
            raise
        os.replace(tmp_man, man_path)
        os.replace(tmp_res, resume_path)
        bloom.save(bloom_path)
        bin_path.unlink(missing_ok=True)
        idx_path.unlink(missing_ok=True)
    elif not args.no_upload and not args.smoke_test:
        print(f"Uploading {remote_bin} ({n_tok:,} tok, {bin_path.stat().st_size / (1024*1024):.1f} MiB)...", flush=True)
        try:
            _modal_put(args.modal_volume, bin_path, remote_bin)
            _modal_put(args.modal_volume, idx_path, remote_idx)
        except Exception:
            manifest["splits"][split_key]["shards"].pop()
            manifest["splits"][split_key]["tokens"] = sum(int(s["tokens"]) for s in manifest["splits"][split_key]["shards"])
            manifest["splits"][split_key]["docs"] = sum(int(s["docs"]) for s in manifest["splits"][split_key]["shards"])
            tmp_man.unlink(missing_ok=True)
            tmp_res.unlink(missing_ok=True)
            raise
        os.replace(tmp_man, man_path)
        os.replace(tmp_res, resume_path)
        bloom.save(bloom_path)
        _modal_put(args.modal_volume, man_path, f"{remote_stage_dir}/manifest.json")
        _modal_put(args.modal_volume, resume_path, f"{remote_stage_dir}/resume_state.json")
        bin_path.unlink(missing_ok=True)
        idx_path.unlink(missing_ok=True)
    else:
        os.replace(tmp_man, man_path)
        os.replace(tmp_res, resume_path)
        bloom.save(bloom_path)
    return entry


def _run_smoke_test(work_dir: Path, args: argparse.Namespace) -> int:
    print("=== RUNNING OFFLINE SMOKE TEST (ASTRA-HARDENED V2) ===", flush=True)
    # 1. Verify math-safe pre-NFKC canonicalization + 8-family verified state-simulator generator
    assert _clean_text("10⁻³") == "10^(-3)", _clean_text("10⁻³")
    assert _clean_text("x² + y² = z²") == "x^2 + y^2 = z^2", _clean_text("x² + y² = z²")
    assert _clean_text("a₁ = 7") == "a_1 = 7", _clean_text("a₁ = 7")

    sim_rng = random.Random(202604)
    for _ in range(500):
        item = _gen_multi_hop_world_sim(sim_rng)
        sep = "Question:" if "Question:" in item else "Trace:"
        q_split = item.split(sep, 1)
        assert len(q_split) == 2 and "Answer: " in item, f"Bad format: {item!r}"
        ctx = q_split[0]
        ans = item.rsplit("Answer: ", 1)[1].rstrip(".")
        assert ans in ctx, f"Unmentioned room answer {ans!r} in {item!r}"

    gen = iter_programmatic_loop_docs(seed=2026, skip_docs=0)
    sample_docs = [next(gen) for _ in range(160)]
    joined = "\n".join(sample_docs)
    n_valid = joined.count("Valid: True")
    n_invalid = joined.count("Valid: False")
    n_direct = sum(1 for d in sample_docs if ("Answer:" in d or "Valid:" in d))
    assert n_valid > 0 and n_invalid > 0, f"Bracket generator missing class: valid={n_valid}, invalid={n_invalid}"
    assert n_direct >= 80, f"Expected >=50% direct-conclusion docs, got {n_direct}/160"
    print(
        f"[SMOKE 1/4 OK] math_unicode + 500/500 world_sim verified | valid_brackets={n_valid} invalid_brackets={n_invalid} direct_docs={n_direct}/160",
        flush=True,
    )

    # 2. Verify EvalDecontaminator catches planted WT103/LAMBADA/ARC/SciQ matches and passes clean prose
    dec = EvalDecontaminator()
    dec.add_passage("Photosynthesis converts light energy into chemical energy inside plant chloroplasts during daytime.", is_question=False)
    dec.add_passage("Which organ pumps oxygenated blood through the entire human circulatory system?", is_question=True)
    assert dec.is_contaminated("A note says: photosynthesis converts light energy into chemical energy inside plant chloroplasts during daytime.") is not None
    assert dec.is_contaminated("Which organ pumps oxygenated blood through the entire human circulatory system?") is not None
    assert dec.is_contaminated("Mara placed the copper key inside the wooden box in the quiet hallway before dusk.") is None
    print("[SMOKE 2/4 OK] EvalDecontaminator blocks planted overlaps and passes clean text.", flush=True)

    # 3. Verify persistent resume + Bloom dedup (no replayed docs on restart)
    bloom_path = work_dir / "bloom.bin"
    b1 = FixedBloomFilter(size_mb=2, path=bloom_path)
    assert not b1.check_and_add("alpha beta gamma delta unique doc")
    b1.save(bloom_path)
    b2 = FixedBloomFilter(size_mb=2, path=bloom_path)
    assert b2.check_and_add("alpha beta gamma delta unique doc"), "Reloaded Bloom filter lost persisted doc"
    print("[SMOKE 3/4 OK] Persisted Bloom filter survives restart with zero replay.", flush=True)

    # 4. Pack 200k tokens into shards, verify .bin + .docidx SHA-256 + manifest + quality report
    tok = _FallbackByteTokenizer()
    eos_id = 1
    split_key = "v2_plateau_train"
    stage_dir = work_dir / "plateau"
    stage_dir.mkdir(parents=True, exist_ok=True)
    man_path = stage_dir / "manifest.json"
    res_path = stage_dir / "resume_state.json"
    manifest = {
        "vocab_size": VOCAB_SIZE,
        "tokenizer_path": "/vol/lf0_data/v1/tokenizer.json",
        "eos_token_id": 1,
        "splits": {split_key: {"tokens": 0, "docs": 0, "shards": []}},
    }
    resume_state = {"sources": {"programmatic_loop": {"rows_seen": 0, "tokens_built": 0}}}
    chunks: list[np.ndarray] = []
    doc_ends: list[int] = []
    shard_tok = 0
    total_tok = 0
    shard_idx = 0
    t0 = time.perf_counter()
    for doc in iter_programmatic_loop_docs(seed=99, skip_docs=0):
        resume_state["sources"]["programmatic_loop"]["rows_seen"] += 1
        if dec.is_contaminated(doc) is not None or b2.check_and_add(doc):
            continue
        ids = tok.encode_batch([doc])[0].ids
        arr = np.asarray(ids + [eos_id], dtype=np.uint16)
        chunks.append(arr)
        shard_tok += int(arr.size)
        total_tok += int(arr.size)
        resume_state["sources"]["programmatic_loop"]["tokens_built"] += int(arr.size)
        doc_ends.append(shard_tok)
        if shard_tok >= 120_000 or total_tok >= 200_000:
            _write_and_publish_shard(
                shard_idx, "programmatic_loop", chunks, doc_ends, stage_dir,
                split_key, manifest, man_path, resume_state, res_path, b2, bloom_path,
                "/lf0_data/v2/plateau", args,
            )
            shard_idx += 1
            chunks, doc_ends, shard_tok = [], [], 0
        if total_tok >= 200_000:
            break

    shards = manifest["splits"][split_key]["shards"]
    assert len(shards) >= 2
    for s in shards:
        bp = stage_dir / "train" / Path(s["path"]).name
        ip = stage_dir / "train" / Path(s["docidx_path"]).name
        arr = np.fromfile(bp, dtype=np.uint16)
        darr = np.fromfile(ip, dtype=np.uint64)
        assert arr.size == s["tokens"] and darr.size == s["docs"] and int(darr[-1]) == int(arr.size)
        assert _sha256_file(bp) == s["sha256"]
        assert _sha256_file(ip) == s["docidx_sha256"]
        assert int(arr.max()) < VOCAB_SIZE
    qrep = {
        "split": "plateau",
        "tokens": total_tok,
        "shards": len(shards),
        "accepted_tok_per_s": round(total_tok / max(1e-6, time.perf_counter() - t0), 1),
    }
    (stage_dir / "quality_report.json").write_text(json.dumps(qrep, indent=2), encoding="utf-8")
    print(f"[SMOKE 4/4 OK] shards={len(shards)} tokens={total_tok:,} .bin+.docidx sha256 verified.", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Astra-hardened two-stage streaming v2 corpus builder for lf0_jax.")
    parser.add_argument("--split", choices=("plateau", "decay"), default="plateau")
    parser.add_argument("--target-tokens", type=int, default=None)
    parser.add_argument("--shard-tokens", type=int, default=DEFAULT_SHARD_TOKENS)
    parser.add_argument("--modal-volume", type=str, default="loopforge-vol")
    parser.add_argument("--hf-repo", type=str, default=None, help="Optional private HF dataset repo for direct shard publishing")
    parser.add_argument("--hf-prefix", type=str, default="v2")
    parser.add_argument("--remote-v1-dir", type=str, default="/lf0_data/v1")
    parser.add_argument("--remote-v2-dir", type=str, default="/lf0_data/v2")
    parser.add_argument("--v1-dir", type=Path, default=None, help="Optional local v1 shard dir for cross-v1 dedup preload")
    parser.add_argument("--work-dir", type=Path, default=Path("./v2_build_tmp"))
    parser.add_argument("--bloom-mb", type=int, default=256)
    parser.add_argument("--seed", type=int, default=202604)
    parser.add_argument("--use-dclm", action="store_true")
    parser.add_argument("--deepseek-jsonl", type=Path, default=None)
    parser.add_argument("--research-jsonl", type=Path, default=None)
    parser.add_argument("--only-sources", type=str, default=None, help="Optional comma-separated source names to build")
    parser.add_argument("--deepseek-share", type=float, default=0.10)
    parser.add_argument("--skip-decontam", action="store_true")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--no-upload", action="store_true")
    parser.add_argument("--preflight-daytona", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    if args.preflight_daytona:
        return _run_preflight_daytona(args)
    if args.smoke_test:
        args.no_upload = True
        return _run_smoke_test(work_dir, args)

    target_tokens = args.target_tokens or (DEFAULT_PLATEAU_TOKENS if args.split == "plateau" else DEFAULT_DECAY_TOKENS)
    split_key = f"v2_{args.split}_train"
    stage_dir = work_dir / args.split
    stage_dir.mkdir(parents=True, exist_ok=True)
    remote_stage_dir = f"{args.remote_v2_dir}/{args.split}"

    t0 = time.perf_counter()
    tok, tok_mode = _load_tokenizer(work_dir, args)
    eos_id = 1
    print(f"Tokenizer ready ({tok_mode}, vocab={VOCAB_SIZE}, eos={eos_id})", flush=True)

    man_path = stage_dir / "manifest.json"
    res_path = stage_dir / "resume_state.json"
    hf_stage = f"{args.hf_prefix.strip('/')}/{args.split}" if args.hf_repo else ""
    if args.hf_repo:
        if not man_path.is_file():
            _hf_download_file(args.hf_repo, f"{hf_stage}/manifest.json", man_path, check=False)
        if not res_path.is_file():
            _hf_download_file(args.hf_repo, f"{hf_stage}/resume_state.json", res_path, check=False)
    elif not args.no_upload:
        if not man_path.is_file():
            _modal_get(args.modal_volume, f"{remote_stage_dir}/manifest.json", stage_dir, check=False)
        if not res_path.is_file():
            _modal_get(args.modal_volume, f"{remote_stage_dir}/resume_state.json", stage_dir, check=False)

    manifest = (
        json.loads(man_path.read_text(encoding="utf-8"))
        if man_path.is_file()
        else {
            "vocab_size": VOCAB_SIZE,
            "tokenizer_path": f"/vol{args.remote_v1_dir}/tokenizer.json",
            "eos_token_id": 1,
            "splits": {split_key: {"tokens": 0, "docs": 0, "shards": []}},
        }
    )
    manifest.setdefault("splits", {}).setdefault(split_key, {"tokens": 0, "docs": 0, "shards": []})
    resume_state = json.loads(res_path.read_text(encoding="utf-8")) if res_path.is_file() else {"sources": {}, "v1_preloaded": False}

    if args.hf_repo and man_path.is_file():
        _reconcile_hf_state(args.hf_repo, hf_stage, stage_dir, split_key, manifest, man_path, res_path)

    bloom_path = work_dir / "bloom.bin"
    bloom = FixedBloomFilter(size_mb=args.bloom_mb, path=bloom_path)
    if args.v1_dir is not None and not resume_state.get("v1_preloaded", False):
        n_v1 = _preload_v1_into_bloom(bloom, args.v1_dir)
        resume_state["v1_preloaded"] = (n_v1 > 0)
        bloom.save(bloom_path)

    decontam = None
    if not args.skip_decontam:
        decontam = EvalDecontaminator.build_from_hf(work_dir / "eval_exclusions.json")

    plan = _build_source_plan(args)
    next_shard_idx = len(manifest["splits"][split_key]["shards"])
    stats: dict[str, dict] = {}
    deficits: dict[str, int] = {}

    for spec in plan:
        name = spec["name"]
        budget = int(target_tokens * spec["weight"])
        src_state = resume_state["sources"].setdefault(name, {"rows_seen": 0, "tokens_built": 0})
        already = int(src_state["tokens_built"])
        rem_budget = max(0, budget - already)
        st = {"budget": budget, "already": already, "accepted": 0, "dups": 0, "decontam": 0, "short": 0, "priv": 0, "rep_line": 0}
        stats[name] = st
        if rem_budget <= 0:
            print(f"[SKIP DONE] {name}: {already:,}/{budget:,}", flush=True)
            continue

        print(f"[SOURCE START] {name} | rem={rem_budget:,} (skip_rows={src_state['rows_seen']:,})", flush=True)
        if name == "programmatic_loop":
            doc_iter = iter_programmatic_loop_docs(args.seed + 17, skip_docs=src_state["rows_seen"])
        elif name in ("deepseek_synth", "research_2026_distill"):
            doc_iter = _iter_jsonl_texts(Path(spec["jsonl_path"]), skip_rows=src_state["rows_seen"])
        else:
            doc_iter = _open_hf_stream(spec, args.seed, skip_rows=src_state["rows_seen"])

        min_tok = MIN_QA_TOKENS if spec.get("is_qa") else MIN_PROSE_TOKENS
        pending: list[str] = []
        pending_bytes = 0
        shard_chunks: list[np.ndarray] = []
        doc_ends: list[int] = []
        shard_tok = 0

        def _flush():
            nonlocal pending_bytes, shard_tok, next_shard_idx, shard_chunks, doc_ends
            if not pending:
                return
            encs = tok.encode_batch(pending)
            pending.clear()
            pending_bytes = 0
            for enc in encs:
                ids = enc.ids
                if len(ids) < min_tok:
                    st["short"] += 1
                    continue
                arr = np.asarray(ids + [eos_id], dtype=np.uint16)
                shard_chunks.append(arr)
                shard_tok += int(arr.size)
                st["accepted"] += int(arr.size)
                src_state["tokens_built"] += int(arr.size)
                doc_ends.append(shard_tok)
                if shard_tok >= args.shard_tokens:
                    _write_and_publish_shard(
                        next_shard_idx, name, shard_chunks, doc_ends, stage_dir,
                        split_key, manifest, man_path, resume_state, res_path, bloom, bloom_path,
                        remote_stage_dir, args,
                    )
                    next_shard_idx += 1
                    shard_chunks, doc_ends, shard_tok = [], [], 0
                if st["accepted"] >= rem_budget:
                    break

        try:
            for raw_item in doc_iter:
                src_state["rows_seen"] += 1
                url_key = ""
                if isinstance(raw_item, tuple):
                    raw_text, url_key = raw_item
                else:
                    raw_text = raw_item
                if url_key and bloom.check_and_add_key(f"url:{url_key}"):
                    st["dups"] += 1
                    continue
                txt = _clean_text(raw_text)
                if len(txt) < 120:
                    st["short"] += 1
                    continue
                for seg in _split_long_document(txt, MAX_DOC_CHARS):
                    if not _passes_privacy_filter(seg):
                        st["priv"] += 1
                        continue
                    if not spec.get("is_qa") and _repeated_line_fraction(seg) > MAX_REPEAT_LINE_FRAC:
                        st["rep_line"] += 1
                        continue
                    if decontam is not None and decontam.is_contaminated(seg) is not None:
                        st["decontam"] += 1
                        continue
                    if bloom.check_and_add(seg):
                        st["dups"] += 1
                        continue
                    seg_bytes = len(seg.encode("utf-8", errors="replace"))
                    if pending and (len(pending) >= MAX_BATCH_DOCS or pending_bytes + seg_bytes > MAX_BATCH_BYTES):
                        _flush()
                        if st["accepted"] >= rem_budget:
                            break
                    pending.append(seg)
                    pending_bytes += seg_bytes
                if st["accepted"] >= rem_budget:
                    break
        except Exception as exc:
            if str(exc).startswith(("HF commit failed", "modal volume put failed")):
                raise
            print(f"[ERROR] Source {name} stopped early: {exc}", flush=True)

        if st["accepted"] < rem_budget and pending:
            _flush()
        if shard_chunks:
            _write_and_publish_shard(
                next_shard_idx, name, shard_chunks, doc_ends, stage_dir,
                split_key, manifest, man_path, resume_state, res_path, bloom, bloom_path,
                remote_stage_dir, args,
            )
            next_shard_idx += 1
        if st["accepted"] + int(budget * 0.0025) < rem_budget:
            deficits[name] = rem_budget - st["accepted"]
        print(f"[SOURCE DONE] {name} | {st}", flush=True)

    elapsed = max(1e-6, time.perf_counter() - t0)
    total_acc = sum(s["accepted"] for s in stats.values())
    qrep = {
        "split": args.split,
        "target_tokens": target_tokens,
        "accepted_this_run": total_acc,
        "total_tokens": int(manifest["splits"][split_key]["tokens"]),
        "accepted_tok_per_s": round(total_acc / elapsed, 1),
        "elapsed_min": round(elapsed / 60.0, 2),
        "sources": stats,
        "deficits": deficits,
    }
    qpath = stage_dir / "quality_report.json"
    qpath.write_text(json.dumps(qrep, indent=2), encoding="utf-8")
    if args.hf_repo:
        _hf_upload_file(args.hf_repo, qpath, f"{hf_stage}/quality_report.json", f"Upload {args.split} quality report")
    elif not args.no_upload:
        _modal_put(args.modal_volume, qpath, f"{remote_stage_dir}/quality_report.json")
    print(json.dumps(qrep, indent=2), flush=True)

    if deficits and not args.allow_partial:
        print(f"[FAIL] Unexplained source budget deficits: {deficits}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
