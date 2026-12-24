# SPDX-License-Identifier: Apache-2.0
"""Harvest MathArena-decontaminated June-Dec 2026 arXiv science/math + GitHub math seeds.

Builds:
  1. matharena_arxiv_denylist.json (all versionless arXiv IDs from MathArena/arxivmath-* eval repos)
  2. research_2026_seeds.jsonl (shuffled, decontaminated abstracts + conceptual GitHub docs)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import winreg
import xml.etree.ElementTree as ET

from datasets import load_dataset
from huggingface_hub import HfApi

MATH_SCIENCE_CATS = [
    # Core math & discrete CS theory
    "math.CO", "math.NT", "math.PR", "math.OC", "math.LO", "math.NA",
    "cs.DS", "cs.DM", "cs.LO",
    # Quantitative science
    "math-ph", "quant-ph", "physics.class-ph", "physics.optics",
    "physics.flu-dyn", "cond-mat.stat-mech", "astro-ph.EP", "q-bio.PE",
]

_ARXIV_ID_RE = re.compile(r"(?:arxiv\.org/(?:abs|pdf)/)?(\d{4}\.\d{4,5})(?:v\d+)?", re.IGNORECASE)
_NS = {
    "a": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}


def _clean_versionless(raw: str) -> str | None:
    if not raw:
        return None
    m = _ARXIV_ID_RE.search(str(raw))
    return m.group(1) if m else None


def _get_hf_token() -> str | None:
    val = os.environ.get("HF_TOKEN", "").strip()
    if val:
        return val
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment") as rk:
            rv, _ = winreg.QueryValueEx(rk, "HF_TOKEN")
            if isinstance(rv, str) and rv.strip():
                return rv.strip()
    except Exception:
        pass
    return None


def build_matharena_denylist(out_path: Path) -> set[str]:
    tok = _get_hf_token()
    api = HfApi(token=tok)
    repos = sorted(
        d.id for d in api.list_datasets(author="MathArena", search="arxivmath")
        if "_outputs" not in d.id and d.id != "MathArena/arxivmath-training"
    )
    print(f"[DENYLIST] Scanning {len(repos)} MathArena eval repo(s): {repos}", flush=True)
    deny: set[str] = set()
    for rid in repos:
        try:
            ds = load_dataset(rid, split="train", streaming=True)
            cnt = 0
            for row in ds:
                for k in ("source", "arxiv_id", "paper_id", "url"):
                    aid = _clean_versionless(row.get(k) or "")
                    if aid:
                        deny.add(aid)
                        cnt += 1
                        break
            print(f"  {rid}: extracted {cnt} source ID(s)", flush=True)
        except Exception as exc:
            print(f"  [WARN] {rid}: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(sorted(deny), indent=2), encoding="utf-8")
    print(f"[DENYLIST OK] Saved {len(deny)} unique MathArena source IDs -> {out_path}", flush=True)
    return deny


def _http_get_text(url: str, headers: dict[str, str] | None = None, timeout: float = 30.0) -> str:
    hdr = {"User-Agent": "lf0-research-harvester/1.0 (https://github.com/mariyaholic/lf0-jax)"}
    if headers:
        hdr.update(headers)
    req = urllib.request.Request(url, headers=hdr, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def harvest_arxiv_window(
    categories: list[str],
    date_from: str,
    date_to: str,
    per_cat: int,
    denylist: set[str],
) -> tuple[list[dict], dict[str, int]]:
    seeds: list[dict] = []
    seen_ids: set[str] = set()
    cat_counts: dict[str, int] = {}
    denied_hits = 0

    for cat in categories:
        got_cat = 0
        query = f"cat:{cat}+AND+submittedDate:[{date_from}0000+TO+{date_to}2359]"
        start = 0
        batch_size = min(200, per_cat)
        while got_cat < per_cat:
            url = (
                "https://export.arxiv.org/api/query?"
                f"search_query={query}&start={start}&max_results={batch_size}"
                "&sortBy=submittedDate&sortOrder=descending"
            )
            xml_txt = ""
            for attempt in range(3):
                try:
                    xml_txt = _http_get_text(url, timeout=35.0)
                    break
                except Exception as exc:
                    wait_s = 5.0 * (attempt + 1)
                    print(f"  [arXiv WARN] {cat} start={start} attempt {attempt+1}: {str(exc)[:120]}; sleep {wait_s:.0f}s", flush=True)
                    time.sleep(wait_s)
            if not xml_txt:
                break

            try:
                root = ET.fromstring(xml_txt)
            except Exception as exc:
                print(f"  [arXiv WARN] XML parse failed for {cat}: {exc}", flush=True)
                break

            entries = root.findall("a:entry", _NS)
            if not entries:
                break

            for ent in entries:
                id_el = ent.find("a:id", _NS)
                title_el = ent.find("a:title", _NS)
                sum_el = ent.find("a:summary", _NS)
                pub_el = ent.find("a:published", _NS)
                aid = _clean_versionless(id_el.text if id_el is not None else "")
                if not aid:
                    continue
                if aid in denylist:
                    denied_hits += 1
                    continue
                if aid in seen_ids:
                    continue
                title = " ".join((title_el.text if title_el is not None else "").split())
                summary = " ".join((sum_el.text if sum_el is not None else "").split())
                pub = (pub_el.text if pub_el is not None else "")[:10]
                if len(summary) < 220 or not title:
                    continue
                seen_ids.add(aid)
                text = f"Topic ({cat}, {pub}): {title}\n\nAbstract: {summary}"
                seeds.append({
                    "source_id": f"arxiv:{aid}",
                    "source_type": "arxiv_2026",
                    "category": cat,
                    "date": pub,
                    "text": text,
                })
                got_cat += 1
                if got_cat >= per_cat:
                    break

            start += len(entries)
            if len(entries) < batch_size:
                break
            time.sleep(3.1)

        cat_counts[cat] = got_cat
        print(f"  [arXiv] {cat:20s}: {got_cat:4d} clean abstracts (total={len(seeds):,})", flush=True)
        time.sleep(3.1)

    print(f"[arXiv OK] total={len(seeds):,} denied_filtered={denied_hits}", flush=True)
    return seeds, cat_counts


def harvest_github_conceptual(denylist: set[str], max_docs: int = 200) -> list[dict]:
    """Pull conceptual README/doc prose from formal-papers and mathlib4 (no raw Lean tactic dumps)."""
    seeds: list[dict] = []
    headers = {"Accept": "application/vnd.github+json"}
    gh_tok = os.environ.get("GITHUB_TOKEN", "").strip()
    if gh_tok:
        headers["Authorization"] = f"Bearer {gh_tok}"

    # 1. google-deepmind/formal-papers README & markdown descriptions
    try:
        tree_txt = _http_get_text(
            "https://api.github.com/repos/google-deepmind/formal-papers/git/trees/HEAD?recursive=1",
            headers=headers,
            timeout=25.0,
        )
        tree = json.loads(tree_txt).get("tree", [])
        md_paths = [
            t["path"] for t in tree
            if t.get("type") == "blob" and t.get("path", "").lower().endswith(".md")
            and "license" not in t.get("path", "").lower()
            and "contributing" not in t.get("path", "").lower()
        ]
        print(f"[GitHub] formal-papers found {len(md_paths)} markdown files", flush=True)
        for path in md_paths[: min(len(md_paths), max_docs // 2)]:
            raw_url = f"https://raw.githubusercontent.com/google-deepmind/formal-papers/HEAD/{urllib.parse.quote(path)}"
            try:
                content = _http_get_text(raw_url, timeout=20.0)
            except Exception:
                continue
            if any(aid in content for aid in denylist):
                continue
            # Strip code fences (Lean tactics/boilerplate)
            prose = re.sub(r"```.*?```", "", content, flags=re.DOTALL)
            prose = "\n".join(ln.strip() for ln in prose.splitlines() if ln.strip())
            if len(prose) < 250:
                continue
            seeds.append({
                "source_id": f"gh:google-deepmind/formal-papers:{path}",
                "source_type": "github_math_doc",
                "category": "formal_papers",
                "date": "2026",
                "text": prose[:3200],
            })
    except Exception as exc:
        print(f"[GitHub WARN] formal-papers skipped: {str(exc)[:160]}", flush=True)

    # 2. leanprover-community/mathlib4 module docstrings (/-! ... -/) from recent Dec/2026 commits or overview markdown
    try:
        rel_txt = _http_get_text(
            "https://api.github.com/repos/leanprover-community/mathlib4/releases?per_page=10",
            headers=headers,
            timeout=25.0,
        )
        releases = json.loads(rel_txt)
        for rel in releases:
            if not isinstance(rel, dict):
                continue
            body = (rel.get("body") or "").strip()
            tag = rel.get("tag_name") or "release"
            pub = (rel.get("published_at") or "")[:10]
            if len(body) >= 240 and not any(aid in body for aid in denylist):
                seeds.append({
                    "source_id": f"gh:mathlib4:{tag}",
                    "source_type": "github_math_doc",
                    "category": "mathlib4_release",
                    "date": pub,
                    "text": f"Mathlib4 release overview ({tag}, {pub}):\n\n{body[:3000]}",
                })
    except Exception as exc:
        print(f"[GitHub WARN] mathlib4 releases skipped: {str(exc)[:160]}", flush=True)

    # 3. Extract prose-only /-! module docs from a small sample of mathlib4 Algebra/Combinatorics/NumberTheory/Probability files
    try:
        tree_txt = _http_get_text(
            "https://api.github.com/repos/leanprover-community/mathlib4/git/trees/HEAD?recursive=1",
            headers=headers,
            timeout=30.0,
        )
        tree = json.loads(tree_txt).get("tree", [])
        lean_paths = [
            t["path"] for t in tree
            if t.get("type") == "blob" and t.get("path", "").endswith(".lean")
            and any(
                t["path"].startswith(pref)
                for pref in (
                    "Mathlib/Combinatorics/",
                    "Mathlib/NumberTheory/",
                    "Mathlib/Probability/",
                    "Mathlib/Data/Nat/",
                    "Mathlib/Data/Finset/",
                )
            )
        ]
        random.Random(2026).shuffle(lean_paths)
        print(f"[GitHub] mathlib4 candidate lean files: {len(lean_paths)}", flush=True)
        fetched = 0
        for path in lean_paths:
            if len(seeds) >= max_docs or fetched >= 160:
                break
            fetched += 1
            raw_url = f"https://raw.githubusercontent.com/leanprover-community/mathlib4/HEAD/{urllib.parse.quote(path)}"
            try:
                content = _http_get_text(raw_url, timeout=15.0)
            except Exception:
                continue
            docs = re.findall(r"/-!(.*?)-/", content, flags=re.DOTALL)
            prose = "\n\n".join(" ".join(d.split()) for d in docs if len(d.strip()) >= 120)
            if len(prose) < 260 or any(aid in prose for aid in denylist):
                continue
            cat = path.split("/", 2)[1] if "/" in path else "mathlib4"
            seeds.append({
                "source_id": f"gh:mathlib4:{path}",
                "source_type": "github_math_doc",
                "category": f"mathlib4_{cat.lower()}",
                "date": "2026",
                "text": f"Mathematical module overview ({cat}):\n\n{prose[:3000]}",
            })
    except Exception as exc:
        print(f"[GitHub WARN] mathlib4 module docs skipped: {str(exc)[:160]}", flush=True)

    print(f"[GitHub OK] collected {len(seeds)} conceptual math docs", flush=True)
    return seeds


def main() -> int:
    p = argparse.ArgumentParser(description="Harvest MathArena-clean June-Dec 2026 arXiv + GitHub science/math seeds.")
    p.add_argument("--date-from", default="20260601")
    p.add_argument("--date-to", default="20261224")
    p.add_argument("--per-cat", type=int, default=450)
    p.add_argument("--max-github", type=int, default=180)
    p.add_argument("--out-seeds", type=Path, required=True)
    p.add_argument("--out-denylist", type=Path, required=True)
    args = p.parse_args()

    denylist = build_matharena_denylist(args.out_denylist)
    arxiv_seeds, cat_counts = harvest_arxiv_window(
        MATH_SCIENCE_CATS,
        args.date_from,
        args.date_to,
        args.per_cat,
        denylist,
    )
    gh_seeds = harvest_github_conceptual(denylist, max_docs=args.max_github)

    all_seeds = arxiv_seeds + gh_seeds
    random.Random(20261224).shuffle(all_seeds)
    args.out_seeds.parent.mkdir(parents=True, exist_ok=True)
    with args.out_seeds.open("w", encoding="utf-8") as fh:
        for rec in all_seeds:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        json.dumps({
            "denylist_ids": len(denylist),
            "arxiv_seeds": len(arxiv_seeds),
            "github_seeds": len(gh_seeds),
            "total_seeds": len(all_seeds),
            "categories": cat_counts,
            "out_seeds": str(args.out_seeds),
        }, indent=2),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
