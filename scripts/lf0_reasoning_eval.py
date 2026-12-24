# SPDX-License-Identifier: Apache-2.0
"""Held-out 10,000-problem multi-step reasoning eval suite for lf0 (d1..d4 loop scaling).

Strictly disjoint from scripts/lf0_daytona_build_v2.py training generator pools and seed:
- Fixed deterministic seed=9999001, 1,250 problems x 8 families = 10,000 problems
- Round-robin interleaved by family so any prefix [:N] is family-balanced
- Unseen entity names, objects, containers, rooms, tasks, distractor sentences, and prompt templates
- Evaluates BOTH multiple-choice length-normalized accuracy AND direct-answer greedy exact match
  + gold NLL across all 4 loop depths (d1..d4), with exact paired McNemar stats for d4 vs d1 and d4 vs d3.
"""

from __future__ import annotations

import argparse
from collections import deque
import itertools
import json
import math
from pathlib import Path
import pickle
import random
import sys
import time
from typing import Any

import numpy as np

EVAL_SEED = 9999001
ITEMS_PER_FAMILY = 1250
FAMILIES = (
    "arithmetic_exact",
    "multi_hop_world_sim",
    "temporal_ordering",
    "graph_paths",
    "recurrence_state",
    "logic_csp",
    "brackets_formal",
    "coref_delayed",
)

# Strictly disjoint entity pools (verified zero overlap against lf0_daytona_build_v2.py).
_EVAL_PEOPLE = [
    "Bram", "Celia", "Darius", "Freya", "Gideon", "Imogen",
    "Jules", "Lukas", "Mina", "Nolan", "Priya", "Zara",
]
_EVAL_OBJECTS = [
    "jade pendant", "tin whistle", "velvet ribbon", "marble cube", "nickel spoon",
    "bamboo flute", "quartz lens", "granite tile", "silk scarf", "flint blade",
    "zinc tube", "maple tile", "pewter ring", "wax seal",
]
_EVAL_CONTAINERS = [
    "mahogany trunk", "felt sleeve", "slate jar", "pine drawer",
    "mesh bin", "walnut case", "linen sack",
]
_EVAL_PLACES = [
    "balcony", "boiler room", "study", "foyer", "loft",
    "terrace", "studio", "sunroom", "annex", "conservatory",
]
_EVAL_TASKS = [
    "tuned the shortwave radio", "ironed the travel shirt", "mended the porch hinge",
    "cataloged the soil vials", "rinsed the ceramic filter", "wound the brass clock",
    "stacked the pine planks", "oiled the shears", "sealed the crate lid",
    "measured the rain gauge", "aligned the tripod head", "copied the shipping manifest",
]
_EVAL_DISTRACTORS = [
    "A gust rattled the awning outside while gulls circled over the harbor.",
    "Someone placed fresh chalk along the slate tray beside the corridor exit.",
    "Distant freight cars clattered northward past the gravel siding.",
    "Sunlight slid across the floorboards, illuminating dust above the workbench.",
    "Steam hissed briefly from the radiator before fading into a low hum.",
    "A stray moth traced wide loops around the frosted ceiling globe.",
]
_EVAL_VERB_PAIRS = [
    ("replaced the fuse cartridge", "documented the voltage drop"),
    ("tightened the pulley flange", "labeled the tension chart"),
    ("cleared the drain screen", "verified the pump flow"),
    ("indexed the glass negatives", "locked the dry cabinet"),
]


def _make_numeric_choices(rng: random.Random, gold: int) -> tuple[list[str], int]:
    vals = {gold}
    span = max(3, int(abs(gold) * 0.12))
    offsets = [1, -1, 2, -2, 3, -3, 5, -5, 10, -10, span, -span, span + 1, -span - 1]
    rng.shuffle(offsets)
    for d in offsets:
        cand = gold + d
        if cand != gold:
            vals.add(cand)
        if len(vals) == 4:
            break
    while len(vals) < 4:
        vals.add(gold + rng.randint(-20, 20))
    items = sorted(vals)
    rng.shuffle(items)
    return [f" {v}" for v in items], items.index(gold)


def _gen_eval_arithmetic(rng: random.Random) -> dict[str, Any]:
    mode = rng.choice(["mul", "divmod", "mod", "gcd_lcm", "linear"])
    if mode == "mul":
        a = rng.randint(17, 991)
        b = rng.randint(11, 353)
        ans = a * b
        choices, gold = _make_numeric_choices(rng, ans)
        prompt = f"Calculate the product {a} * {b}. Result:"
        diff = "easy" if (a < 100 and b < 50) else "hard"
        return {"family": "arithmetic_exact", "sub": mode, "prompt": prompt, "gold_text": f" {ans}", "choices": choices, "gold_idx": gold, "difficulty": diff}
    if mode == "divmod":
        a = rng.randint(75, 998)
        d = rng.randint(4, 49)
        q, r = divmod(a, d)
        assert d * q + r == a and 0 <= r < d
        ans_s = f" {q} rem {r}"
        cset = {ans_s}
        for dq, dr in [(1, 0), (-1, 0), (0, 1), (0, -1), (0, 2)]:
            nq = max(0, q + dq)
            nr = (r + dr) % d
            cset.add(f" {nq} rem {nr}")
            if len(cset) == 4:
                break
        choices = list(cset)
        rng.shuffle(choices)
        return {"family": "arithmetic_exact", "sub": mode, "prompt": f"When {a} is divided by {d}, give quotient and remainder (q rem r). Result:", "gold_text": ans_s, "choices": choices, "gold_idx": choices.index(ans_s), "difficulty": "easy" if d <= 12 else "hard"}
    if mode == "mod":
        a = rng.randint(25, 599)
        b = rng.randint(25, 599)
        m = rng.randint(7, 31)
        ans = (a * b) % m
        vals = {ans}
        for off in (1, -1, 2, -2, 3, -3):
            vals.add((ans + off) % m)
            if len(vals) == 4:
                break
        vlist = list(vals)
        rng.shuffle(vlist)
        return {"family": "arithmetic_exact", "sub": mode, "prompt": f"Compute ({a} * {b}) modulo {m}. Result:", "gold_text": f" {ans}", "choices": [f" {v}" for v in vlist], "gold_idx": vlist.index(ans), "difficulty": "hard"}
    if mode == "gcd_lcm":
        g = rng.randint(3, 19)
        x, y = rng.randint(2, 23), rng.randint(2, 23)
        a, b = g * x, g * y
        if rng.random() < 0.5:
            ans = math.gcd(a, b)
            prompt = f"What is the greatest common divisor of {a} and {b}? Result:"
        else:
            ans = math.lcm(a, b)
            prompt = f"What is the least common multiple of {a} and {b}? Result:"
        choices, gold = _make_numeric_choices(rng, ans)
        return {"family": "arithmetic_exact", "sub": mode, "prompt": prompt, "gold_text": f" {ans}", "choices": choices, "gold_idx": gold, "difficulty": "hard"}
    a = rng.randint(3, 19)
    x = rng.randint(-18, 28)
    b = rng.randint(-35, 45)
    c = a * x + b
    choices, gold = _make_numeric_choices(rng, x)
    return {"family": "arithmetic_exact", "sub": mode, "prompt": f"Find the integer x satisfying {a}x + ({b}) = {c}. Result:", "gold_text": f" {x}", "choices": choices, "gold_idx": gold, "difficulty": "hard"}


def _gen_eval_multi_hop(rng: random.Random) -> dict[str, Any]:
    hops = rng.randint(2, 7)
    obj = rng.choice(_EVAL_OBJECTS)
    n_cont = min(len(_EVAL_CONTAINERS), max(1, hops - 1))
    containers = rng.sample(_EVAL_CONTAINERS, k=n_cont)
    people = rng.sample(_EVAL_PEOPLE, k=min(len(_EVAL_PEOPLE), max(3, hops + 1)))
    places = rng.sample(_EVAL_PLACES, k=4)
    start_p, end_p, alt_p, dec_p = places[0], places[1], places[2], places[3]

    inside: dict[str, str | None] = {obj: None}
    loc: dict[str, str] = {}

    def _root_room(item: str) -> str:
        cur = item
        seen = set()
        while inside.get(cur) is not None:
            if cur in seen:
                raise RuntimeError("cycle")
            seen.add(cur)
            cur = inside[cur]  # type: ignore[assignment]
        return loc[cur]

    def _put_in(item: str, c: str) -> None:
        inside[item] = c
        loc.pop(item, None)

    def _move(item: str, room: str) -> None:
        inside[item] = None
        loc[item] = room

    c0 = containers[0]
    inside[c0] = None
    loc[c0] = start_p
    _put_in(obj, c0)
    sents = [f"At the start, {people[0]} tucked the {obj} inside the {c0} located in the {start_p}."]
    chain = [c0]
    for h in range(1, hops):
        actor = people[h % len(people)]
        if h < len(containers) and rng.random() < 0.60:
            nc = containers[h]
            pc = chain[-1]
            inside[nc] = None
            loc[nc] = _root_room(pc)
            _put_in(pc, nc)
            chain.append(nc)
            sents.append(f"Next, {actor} slipped the {pc} into the {nc}.")
        else:
            target = chain[-1] if rng.random() < 0.70 else obj
            cur_r = _root_room(target)
            dst = rng.choice([p for p in places if p != cur_r])
            _move(target, dst)
            sents.append(f"Then {actor} hauled the {target} over to the {dst}.")

    final_loc = _root_room(obj)
    narrative = " ".join(sents)
    assert final_loc in narrative
    others = [p for p in places if p != final_loc]
    rng.shuffle(others)
    c_rooms = [final_loc] + others[:3]
    rng.shuffle(c_rooms)
    choices = [f" {r}" for r in c_rooms]
    return {
        "family": "multi_hop_world_sim",
        "sub": f"hops_{hops}",
        "prompt": f"{narrative} Where does the {obj} end up? Result:",
        "gold_text": f" {final_loc}",
        "choices": choices,
        "gold_idx": c_rooms.index(final_loc),
        "difficulty": "easy" if hops <= 3 else "hard",
    }


def _gen_eval_temporal(rng: random.Random) -> dict[str, Any]:
    person = rng.choice(_EVAL_PEOPLE)
    k = rng.randint(4, 6)
    times = sorted({(rng.randint(6, 21), rng.choice([0, 10, 20, 30, 40, 50])) for _ in range(k + 8)})
    chosen_t = sorted(rng.sample(times, k=k))
    evs = rng.sample(_EVAL_TASKS, k=k)
    pairs = list(zip(chosen_t, evs))
    shuf = list(pairs)
    rng.shuffle(shuf)
    lines = [f"Field notes for {person}:"] + [f"[{h:02d}:{m:02d}] {person} {ev}." for (h, m), ev in shuf]
    qtype = rng.choice(["before", "after", "earliest", "latest"])
    if qtype == "before":
        idx = rng.randint(1, k - 1)
        ans = pairs[idx - 1][1]
        q = f"What did {person} finish immediately before {person} {pairs[idx][1]}?"
    elif qtype == "after":
        idx = rng.randint(0, k - 2)
        ans = pairs[idx + 1][1]
        q = f"What did {person} do immediately after {person} {pairs[idx][1]}?"
    elif qtype == "earliest":
        ans = pairs[0][1]
        q = f"Which activity occurred first?"
    else:
        ans = pairs[-1][1]
        q = f"Which activity occurred last?"
    others = [e for e in evs if e != ans]
    rng.shuffle(others)
    c_evs = [ans] + others[:3]
    rng.shuffle(c_evs)
    return {
        "family": "temporal_ordering",
        "sub": qtype,
        "prompt": " ".join(lines) + f" {q} Result:",
        "gold_text": f" {ans}",
        "choices": [f" {e}" for e in c_evs],
        "gold_idx": c_evs.index(ans),
        "difficulty": "easy" if k <= 4 else "hard",
    }


def _gen_eval_graph(rng: random.Random) -> dict[str, Any]:
    n = rng.randint(6, 9)
    nodes = [f"N{i}" for i in range(1, n + 1)]
    directed = rng.random() < 0.55
    adj: dict[str, set[str]] = {u: set() for u in nodes}
    edges = []
    all_p = [(u, v) for u in nodes for v in nodes if u != v and (directed or u < v)]
    rng.shuffle(all_p)
    m = rng.randint(n - 1, min(len(all_p), n + 4))
    for u, v in all_p[:m]:
        edges.append((u, v))
        adj[u].add(v)
        if not directed:
            adj[v].add(u)
    src, dst = rng.sample(nodes, 2)
    q = deque([(src, 0)])
    dist = {src: 0}
    while q:
        u, d = q.popleft()
        for v in sorted(adj[u]):
            if v not in dist:
                dist[v] = d + 1
                q.append((v, d + 1))
    e_str = ", ".join(f"{u}->{v}" if directed else f"{u}-{v}" for u, v in edges)
    gtype = "directed" if directed else "undirected"
    if dst in dist:
        gold_s = str(dist[dst])
        pool = [str(k) for k in range(1, 7) if str(k) != gold_s] + ["unreachable"]
        rng.shuffle(pool)
        opts = [gold_s] + pool[:3]
        diff = "easy" if dist[dst] <= 2 else "hard"
    else:
        gold_s = "unreachable"
        opts = ["unreachable", "1", "2", "3"]
        diff = "hard"
    rng.shuffle(opts)
    return {
        "family": "graph_paths",
        "sub": gtype,
        "prompt": f"Given {gtype} edges [{e_str}], find minimum hops from {src} to {dst} (or unreachable). Result:",
        "gold_text": f" {gold_s}",
        "choices": [f" {o}" for o in opts],
        "gold_idx": opts.index(gold_s),
        "difficulty": diff,
    }


def _gen_eval_recurrence(rng: random.Random) -> dict[str, Any]:
    steps = rng.randint(3, 6)
    if rng.random() < 0.55:
        p = rng.randint(2, 4)
        q = rng.randint(-6, 9)
        a = rng.randint(1, 8)
        seq = [a]
        for _ in range(steps):
            seq.append(p * seq[-1] + q)
        ans = seq[-1]
        prompt = f"Sequence rule: f(0) = {a}, f(t+1) = {p}*f(t) + ({q}). Value of f({steps})? Result:"
    else:
        c1 = rng.randint(1, 3)
        c2 = rng.choice([-2, -1, 1, 2, 3])
        a0, a1 = rng.randint(1, 5), rng.randint(1, 6)
        seq = [a0, a1]
        for _ in range(steps - 1):
            seq.append(c1 * seq[-1] + c2 * seq[-2])
        ans = seq[steps]
        prompt = f"Sequence rule: f(0) = {a0}, f(1) = {a1}, f(t) = {c1}*f(t-1) + ({c2})*f(t-2). Value of f({steps})? Result:"
    choices, gold = _make_numeric_choices(rng, ans)
    return {
        "family": "recurrence_state",
        "sub": f"steps_{steps}",
        "prompt": prompt,
        "gold_text": f" {ans}",
        "choices": choices,
        "gold_idx": gold,
        "difficulty": "easy" if steps <= 3 else "hard",
    }


def _gen_eval_logic_csp(rng: random.Random) -> dict[str, Any]:
    k = rng.choice([3, 4])
    names = rng.sample(_EVAL_PEOPLE, k=k)
    truth = list(names)
    rng.shuffle(truth)
    pos = {nm: i for i, nm in enumerate(truth)}

    candidates = []
    for a in names:
        for b in names:
            if a == b:
                continue
            if pos[a] < pos[b]:
                candidates.append((f"{a} placed ahead of {b}", lambda p, x=a, y=b: p[x] < p[y]))
            if pos[a] == pos[b] - 1:
                candidates.append((f"{a} placed directly ahead of {b}", lambda p, x=a, y=b: p[x] == p[y] - 1))
    for nm, i in pos.items():
        if i == 0:
            candidates.append((f"{nm} was not last", lambda p, x=nm: p[x] < k - 1))
        if i == k - 1:
            candidates.append((f"{nm} was not first", lambda p, x=nm: p[x] > 0))
    rng.shuffle(candidates)

    chosen_c = []
    chosen_f = []
    for text, fn in candidates:
        chosen_c.append(text)
        chosen_f.append(fn)
        sols = [
            perm for perm in itertools.permutations(names)
            if all(f({nm: idx for idx, nm in enumerate(perm)}) for f in chosen_f)
        ]
        if len(sols) == 1:
            break
    else:
        return _gen_eval_arithmetic(rng)

    gold_s = ", ".join(truth)
    alts = []
    for perm in itertools.permutations(names):
        if list(perm) != truth:
            alts.append(", ".join(perm))
    rng.shuffle(alts)
    opts = [gold_s] + alts[:3]
    rng.shuffle(opts)
    return {
        "family": "logic_csp",
        "sub": f"n_{k}",
        "prompt": f"Determine the unique order of {', '.join(names)} from first to last. Constraints: {'; '.join(chosen_c)}. Result:",
        "gold_text": f" {gold_s}",
        "choices": [f" {o}" for o in opts],
        "gold_idx": opts.index(gold_s),
        "difficulty": "easy" if k == 3 else "hard",
    }


def _gen_eval_brackets(rng: random.Random) -> dict[str, Any]:
    pairs = {"(": ")", "[": "]", "{": "}"}
    opens = list(pairs.keys())
    depth = rng.randint(2, 5)
    stack: list[str] = []
    toks: list[str] = []
    for _ in range(rng.randint(8, 16)):
        if not stack or (len(stack) < depth and rng.random() < 0.55):
            ch = rng.choice(opens)
            toks.append(ch)
            stack.append(pairs[ch])
        else:
            toks.append(stack.pop())
    while stack:
        toks.append(stack.pop())
    if rng.random() < 0.50 and len(toks) >= 4:
        mode = rng.choice(["flip", "drop", "extra"])
        idx = rng.randrange(len(toks))
        if mode == "flip":
            toks[idx] = rng.choice([c for c in "()[]{}" if c != toks[idx]])
        elif mode == "drop":
            del toks[idx]
        else:
            toks.insert(idx, rng.choice(list("()[]{}")))
    seq = "".join(toks)
    chk: list[str] = []
    valid = True
    for ch in seq:
        if ch in pairs:
            chk.append(pairs[ch])
        else:
            if not chk or chk.pop() != ch:
                valid = False
                break
    if chk:
        valid = False
    gold_s = "True" if valid else "False"
    opts = ["True", "False"]
    return {
        "family": "brackets_formal",
        "sub": "balanced" if valid else "invalid",
        "prompt": f"Is the bracket string {seq} properly balanced (True or False)? Result:",
        "gold_text": f" {gold_s}",
        "choices": [f" {o}" for o in opts],
        "gold_idx": opts.index(gold_s),
        "difficulty": "easy" if len(seq) <= 12 else "hard",
    }


def _gen_eval_coref(rng: random.Random) -> dict[str, Any]:
    if rng.random() < 0.65:
        person = rng.choice(_EVAL_PEOPLE)
        obj = rng.choice(_EVAL_OBJECTS)
        place = rng.choice(_EVAL_PLACES)
        letters = "WXYZLPQRTV"
        code = f"{rng.choice(letters)}{rng.randint(10, 99)}"
        n_dist = rng.randint(3, 5)
        dists = rng.sample(_EVAL_DISTRACTORS, k=n_dist)
        anchor = f"In the morning ledger, {person} logged tag {code} for the {obj} stored inside the {place}."
        body = " ".join([anchor] + dists)
        alt_codes = {code}
        while len(alt_codes) < 4:
            alt_codes.add(f"{rng.choice(letters)}{rng.randint(10, 99)}")
        opts = list(alt_codes)
        rng.shuffle(opts)
        return {
            "family": "coref_delayed",
            "sub": f"dist_{n_dist}",
            "prompt": f"{body} Which tag was logged for the {obj}? Result:",
            "gold_text": f" {code}",
            "choices": [f" {o}" for o in opts],
            "gold_idx": opts.index(code),
            "difficulty": "easy" if n_dist <= 3 else "hard",
        }
    people = rng.sample(_EVAL_PEOPLE, k=4)
    p1, p2 = people[0], people[1]
    v1, v2 = rng.choice(_EVAL_VERB_PAIRS)
    ask_first = rng.random() < 0.50
    actor = p1 if ask_first else p2
    action = v1 if ask_first else v2
    dists = rng.sample(_EVAL_DISTRACTORS, k=2)
    ctx = f"{p1} {v1}, and moments later {p2} {v2}. " + " ".join(dists)
    opts = list(people)
    rng.shuffle(opts)
    return {
        "family": "coref_delayed",
        "sub": "subject_attr",
        "prompt": f"{ctx} Who {action}? Result:",
        "gold_text": f" {actor}",
        "choices": [f" {o}" for o in opts],
        "gold_idx": opts.index(actor),
        "difficulty": "easy",
    }


_FAMILY_GENS = {
    "arithmetic_exact": _gen_eval_arithmetic,
    "multi_hop_world_sim": _gen_eval_multi_hop,
    "temporal_ordering": _gen_eval_temporal,
    "graph_paths": _gen_eval_graph,
    "recurrence_state": _gen_eval_recurrence,
    "logic_csp": _gen_eval_logic_csp,
    "brackets_formal": _gen_eval_brackets,
    "coref_delayed": _gen_eval_coref,
}


def generate_reasoning_suite(
    total_items: int = 10_000,
    seed: int = EVAL_SEED,
) -> list[dict[str, Any]]:
    """Generate a deterministic, round-robin family-balanced held-out reasoning suite."""
    rng_by_fam = {
        fam: random.Random(seed + 1009 * (idx + 1))
        for idx, fam in enumerate(FAMILIES)
    }
    n_fams = len(FAMILIES)
    per_fam = math.ceil(total_items / n_fams)
    buckets: dict[str, list[dict[str, Any]]] = {fam: [] for fam in FAMILIES}
    for fam in FAMILIES:
        gen = _FAMILY_GENS[fam]
        r = rng_by_fam[fam]
        for _ in range(per_fam):
            item = gen(r)
            assert item["gold_text"] == item["choices"][item["gold_idx"]]
            assert len(set(item["choices"])) == len(item["choices"])
            buckets[fam].append(item)

    items: list[dict[str, Any]] = []
    for i in range(per_fam):
        for fam in FAMILIES:
            if len(items) >= total_items:
                return items
            items.append(buckets[fam][i])
    return items


def _exact_mcnemar_p(n01: int, n10: int) -> float:
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return round(min(1.0, 2.0 * tail), 6)


def _paired_stats(a: list[bool], b: list[bool]) -> dict[str, Any]:
    n = max(1, len(a))
    n01 = sum(1 for x, y in zip(a, b) if (not x) and y)
    n10 = sum(1 for x, y in zip(a, b) if x and (not y))
    return {
        "wrong_to_right": n01,
        "right_to_wrong": n10,
        "net_gain_pp": round(100.0 * (n01 - n10) / n, 2),
        "mcnemar_p": _exact_mcnemar_p(n01, n10),
    }


def _verify_disjoint_pools() -> dict[str, int]:
    """Assert zero entity overlap between held-out eval pools and training generator."""
    build_path = Path(__file__).resolve().parent / "lf0_daytona_build_v2.py"
    if not build_path.is_file():
        return {"checked": 0}
    src = build_path.read_text(encoding="utf-8")
    ns: dict[str, Any] = {}
    import re
    for var_name in ("_PEOPLE", "_OBJECTS", "_CONTAINERS", "_PLACES"):
        m = re.search(rf"^{var_name}\s*=\s*(\[.*?\])", src, flags=re.S | re.M)
        if not m:
            raise RuntimeError(f"Could not locate {var_name} in {build_path.name}")
        ns[var_name] = eval(m.group(1), {"__builtins__": {}})
    pairs = (
        ("people", set(ns["_PEOPLE"]), set(_EVAL_PEOPLE)),
        ("objects", set(ns["_OBJECTS"]), set(_EVAL_OBJECTS)),
        ("containers", set(ns["_CONTAINERS"]), set(_EVAL_CONTAINERS)),
        ("places", set(ns["_PLACES"]), set(_EVAL_PLACES)),
    )
    overlaps = {}
    for label, tr, ev in pairs:
        inter = sorted(tr & ev)
        if inter:
            raise AssertionError(f"Overlap in {label}: {inter}")
        overlaps[label] = 0
    return overlaps


def evaluate_lf0_reasoning(
    params,
    buffers,
    cfg,
    tokenizer,
    max_items: int = 10_000,
    batch_size: int = 32,
    seq_pad: int = 384,
) -> dict[str, Any]:
    """Score a loaded JAX lf0 checkpoint across all loop depths (d1..d4)."""
    import jax
    import jax.numpy as jnp

    from lf0_jax.model import forward

    t0 = time.perf_counter()
    items = generate_reasoning_suite(total_items=max_items)
    n_items = len(items)
    loops = int(cfg.loops)

    @jax.jit
    def score_batch(p, b, x_pad, mask):
        logits = forward(p, b, x_pad, cfg, all_exits=True).logits[:, :, :-1, :].astype(jnp.float32)
        targets = x_pad[:, 1:]
        lse = jax.nn.logsumexp(logits, axis=-1)
        picked = jnp.take_along_axis(logits, targets[None, ..., None], axis=-1)[..., 0]
        tok_lp = picked - lse
        sum_lp = jnp.sum(tok_lp * mask[None, :, :], axis=-1)
        preds = jnp.argmax(logits, axis=-1)
        exact_all = jnp.all((preds == targets[None, :, :]) | (mask[None, :, :] == 0.0), axis=-1)
        return sum_lp, exact_all

    def run_pairs(pairs: list[tuple[list[int], list[int]]]) -> tuple[np.ndarray, np.ndarray]:
        n = len(pairs)
        all_lp = np.zeros((loops, n), dtype=np.float64)
        all_ex = np.zeros((loops, n), dtype=bool)
        for st in range(0, n, batch_size):
            ch = pairs[st : st + batch_size]
            x_arr = np.zeros((batch_size, seq_pad), dtype=np.int32)
            m_arr = np.zeros((batch_size, seq_pad - 1), dtype=np.float32)
            for i, (ci, ti) in enumerate(ch):
                if not ti:
                    continue
                mc = seq_pad - len(ti)
                if mc < 1:
                    ti = ti[-(seq_pad - 1) :]
                    ci = ci[-1:] if ci else [0]
                else:
                    ci = ci[-mc:]
                full = ci + ti
                x_arr[i, : len(full)] = full
                m_arr[i, len(ci) - 1 : len(full) - 1] = 1.0
            lp_b, ex_b = score_batch(params, buffers, jnp.asarray(x_arr), jnp.asarray(m_arr))
            k = len(ch)
            all_lp[:, st : st + k] = np.asarray(lp_b[:, :k])
            all_ex[:, st : st + k] = np.asarray(ex_b[:, :k])
        return all_lp, all_ex

    # Build MC pairs and direct-answer gold pairs in one pass.
    mc_pairs: list[tuple[list[int], list[int]]] = []
    mc_lens: list[int] = []
    mc_offs: list[tuple[int, int]] = []
    gold_pairs: list[tuple[list[int], list[int]]] = []
    for it in items:
        c_ids = tokenizer.encode(it["prompt"]).ids
        mc_offs.append((len(mc_pairs), len(it["choices"])))
        for ch_txt in it["choices"]:
            mc_pairs.append((c_ids, tokenizer.encode(ch_txt).ids))
            mc_lens.append(max(1, len(ch_txt.encode("utf-8"))))
        gold_pairs.append((c_ids, tokenizer.encode(it["gold_text"]).ids))

    mc_lp, _ = run_pairs(mc_pairs)
    mc_norm = mc_lp / np.asarray(mc_lens, dtype=np.float64)[None, :]
    gold_lp, gold_ex = run_pairs(gold_pairs)

    mc_corr = [[False] * n_items for _ in range(loops)]
    em_corr = [[bool(gold_ex[d, i]) for i in range(n_items)] for d in range(loops)]
    for d in range(loops):
        for i, it in enumerate(items):
            st, cnt = mc_offs[i]
            mc_corr[d][i] = int(np.argmax(mc_norm[d, st : st + cnt])) == int(it["gold_idx"])

    def _summarize(indices: list[int]) -> dict[str, Any]:
        if not indices:
            return {}
        m_n = len(indices)
        mc_acc = {f"d{d+1}": round(100.0 * sum(mc_corr[d][i] for i in indices) / m_n, 2) for d in range(loops)}
        em_acc = {f"d{d+1}": round(100.0 * sum(em_corr[d][i] for i in indices) / m_n, 2) for d in range(loops)}
        g_nll = {f"d{d+1}": round(float(-np.mean([gold_lp[d, i] for i in indices])), 4) for d in range(loops)}
        out = {
            "n": m_n,
            "mc_acc": mc_acc,
            "direct_em": em_acc,
            "gold_nll": g_nll,
            "mc_d4_vs_d1": _paired_stats([mc_corr[0][i] for i in indices], [mc_corr[-1][i] for i in indices]),
            "em_d4_vs_d1": _paired_stats([em_corr[0][i] for i in indices], [em_corr[-1][i] for i in indices]),
        }
        if loops >= 3:
            out["mc_d4_vs_d3"] = _paired_stats([mc_corr[2][i] for i in indices], [mc_corr[-1][i] for i in indices])
            out["em_d4_vs_d3"] = _paired_stats([em_corr[2][i] for i in indices], [em_corr[-1][i] for i in indices])
        return out

    by_family = {
        fam: _summarize([i for i, it in enumerate(items) if it["family"] == fam])
        for fam in FAMILIES
    }
    by_diff = {
        diff: _summarize([i for i, it in enumerate(items) if it["difficulty"] == diff])
        for diff in ("easy", "hard")
    }
    return {
        "seed": EVAL_SEED,
        "max_items": n_items,
        "seq_pad": seq_pad,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "overall": _summarize(list(range(n_items))),
        "by_difficulty": by_diff,
        "by_family": by_family,
    }


def _smoke_test() -> int:
    overlaps = _verify_disjoint_pools()
    items = generate_reasoning_suite(total_items=10_000, seed=EVAL_SEED)
    assert len(items) == 10_000, f"Expected 10000 items, got {len(items)}"
    fam_counts: dict[str, int] = {}
    diff_counts: dict[str, int] = {}
    seen_prompts = set()
    for it in items:
        fam_counts[it["family"]] = fam_counts.get(it["family"], 0) + 1
        diff_counts[it["difficulty"]] = diff_counts.get(it["difficulty"], 0) + 1
        seen_prompts.add(it["prompt"])
        assert it["gold_text"] == it["choices"][it["gold_idx"]]
        assert len(set(it["choices"])) == len(it["choices"])
    assert all(fam_counts[f] == ITEMS_PER_FAMILY for f in FAMILIES), fam_counts
    print(json.dumps({
        "smoke_test": "PASS",
        "total_items": len(items),
        "unique_prompts": len(seen_prompts),
        "disjoint_entity_overlaps": overlaps,
        "family_counts": fam_counts,
        "difficulty_counts": diff_counts,
        "samples": {fam: next(it for it in items if it["family"] == fam) for fam in FAMILIES},
    }, indent=2), flush=True)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Held-out 10k multi-step reasoning eval for lf0.")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--ckpt-dir", type=Path, default=None)
    p.add_argument("--tokenizer", type=Path, default=None)
    p.add_argument("--max-items", type=int, default=10_000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seq-pad", type=int, default=384)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    if args.smoke_test:
        return _smoke_test()

    if args.ckpt_dir is None or args.tokenizer is None:
        raise SystemExit("Pass --smoke-test OR both --ckpt-dir and --tokenizer")

    repo_root = Path(__file__).resolve().parents[1]
    src_dir = repo_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    import jax
    import jax.numpy as jnp
    from tokenizers import Tokenizer
    from lf0_jax.model import ModelConfig

    tok = Tokenizer.from_file(str(args.tokenizer))
    blob = pickle.loads((args.ckpt_dir / "state.pkl").read_bytes())
    p_raw = blob["params"]
    vocab_sz, d_model = int(p_raw.embedding_w.shape[0]), int(p_raw.embedding_w.shape[1])
    d_ff = int(p_raw.core[0].mlp.gate_w.shape[0])
    n_lag = int(p_raw.core[0].attn.laggard_gamma.shape[0])
    heads = 4 * n_lag
    loops = int(p_raw.step_embedding.shape[0])
    persona_dim = int(p_raw.persona.shape[0])
    skills = int(p_raw.persona_projection_w.shape[1])
    cfg = ModelConfig(
        architecture="A2-GALEFORCE",
        vocab_size=vocab_sz,
        d_model=d_model,
        d_ff=d_ff,
        heads=heads,
        loops=loops,
        skills=skills,
        persona_dim=persona_dim,
        entropy_threshold=1.0,
        attn_mode="dense",
        remat=True,
    )
    params = jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.bfloat16) if a is not None else None, blob["params"])
    buffers = jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.bfloat16) if a is not None else None, blob["buffers"])
    report = evaluate_lf0_reasoning(
        params, buffers, cfg, tok,
        max_items=args.max_items,
        batch_size=args.batch_size,
        seq_pad=args.seq_pad,
    )
    text = json.dumps(report, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text, encoding="utf-8")
    print(text, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
