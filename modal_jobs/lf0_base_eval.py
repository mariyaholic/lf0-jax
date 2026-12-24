# SPDX-License-Identifier: Apache-2.0
"""Reusable Modal L4 base-model evaluation suite for lf0_jax anchors vs Pythia-70M & GPT-2.

Evaluates tokenizer-independent WikiText-103 Bits-Per-Byte (BPB) plus length-normalized
zero-shot log-likelihood tasks (LAMBADA, HellaSwag, ARC-Easy, SciQ, WinoGrande) across
all 4 loop depths (d1..d4) of an lf0_jax checkpoint, with cached PyTorch reference baselines.
"""

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
VOLUME = modal.Volume.from_name("loopforge-vol", create_if_missing=True)

# Reuse cached jax[cuda12]+optax+numpy+torch+tokenizers layer from modal_jobs/lf0_long_train.py.
IMAGE = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("jax[cuda12]", "optax", "numpy", "torch")
    .pip_install("tokenizers")
    .pip_install("datasets", "transformers")
    .env({
        "PYTHONPATH": "/app/src",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
    })
    .add_local_dir(str(ROOT / "src" / "lf0_jax"), remote_path="/app/src/lf0_jax")
    .add_local_file(str(ROOT / "scripts" / "lf0_reasoning_eval.py"), remote_path="/app/scripts/lf0_reasoning_eval.py")
)

app = modal.App("loopforge-lf0-base-eval")


CANARY_PROMPTS = (
    "What is the color of the sunset?",
    "Question: What is the color of the sunset?\nAnswer:",
)


def _run_canary_generations(
    params,
    buffers,
    cfg,
    lf_tok,
    prompts: tuple[str, ...] = CANARY_PROMPTS,
    max_new_tokens: int = 48,
    gen_pad: int = 128,
) -> dict:
    import jax
    import jax.numpy as jnp
    import numpy as np

    from lf0_jax.model import forward

    loops = int(cfg.loops)
    eos_ids = {
        tid
        for tok in ("<|endoftext|>", "</s>", "<eos>", "<|end|>")
        if (tid := lf_tok.token_to_id(tok)) is not None
    }

    @jax.jit
    def next_logits_at(p, b, x_pad, pos):
        out = forward(p, b, x_pad, cfg, all_exits=True).logits[:, 0, :, :]
        return out[:, pos, :].astype(jnp.float32)

    results = {}
    for prompt in prompts:
        p_ids = lf_tok.encode(prompt).ids
        prompt_out = {}
        for d in range(loops):
            cur = list(p_ids[-(gen_pad - 1) :])
            top5 = []
            gen_ids = []
            for step in range(max_new_tokens):
                pos = len(cur) - 1
                if pos >= gen_pad - 1:
                    break
                x_arr = np.zeros((1, gen_pad), dtype=np.int32)
                x_arr[0, : len(cur)] = cur
                lg_all = np.asarray(next_logits_at(params, buffers, jnp.asarray(x_arr), np.int32(pos)))
                lg = lg_all[d]
                if step == 0:
                    lg_s = lg - float(np.max(lg))
                    probs = np.exp(lg_s) / float(np.sum(np.exp(lg_s)))
                    top_idx = np.argsort(probs)[::-1][:5]
                    top5 = [
                        {"token": lf_tok.decode([int(i)]), "id": int(i), "prob_pct": round(float(probs[i]) * 100.0, 2)}
                        for i in top_idx
                    ]
                nxt = int(np.argmax(lg))
                if nxt in eos_ids:
                    break
                gen_ids.append(nxt)
                cur.append(nxt)
            cont = lf_tok.decode(gen_ids)
            prompt_out[f"d{d+1}"] = {
                "top5_first_token": top5,
                "continuation": cont,
                "n_tokens": len(gen_ids),
            }
        results[prompt] = prompt_out
        print(f"[CANARY] {prompt!r}", flush=True)
        for d in range(loops):
            row = prompt_out[f"d{d+1}"]
            t5_s = ", ".join(f"{x['token']!r}:{x['prob_pct']:.1f}%" for x in row["top5_first_token"][:3])
            print(f"  d{d+1} (top3: {t5_s}): {row['continuation']!r}", flush=True)
    return results


@app.function(
    image=IMAGE,
    gpu="L4",
    cpu=4,
    memory=24576,
    timeout=900,
    max_containers=1,
    volumes={"/vol": VOLUME},
)
def run_base_eval(
    run_id: str = "lf0_a2_v1_wsd",
    anchor_tag: str = "anchor_stage1_400m",
    max_items: int = 500,
    eval_refs: bool = True,
    refs_only: bool = False,
    reasoning_items: int = 0,
    canary_only: bool = False,
) -> dict:
    import gc
    import json
    import math
    import pickle
    import random
    import time

    from datasets import load_dataset
    import jax
    import jax.numpy as jnp
    import numpy as np
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    from lf0_jax.model import ModelConfig, forward

    t0 = time.perf_counter()
    data_dir = Path("/vol/lf0_data/v1")
    run_dir = Path("/vol/lf0_runs") / run_id
    refs_cache = Path("/vol/lf0_runs/base_eval_refs_v2.json")
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    lf_tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))

    print(f"Device: {jax.devices()[0].device_kind} | Anchor: {run_dir / anchor_tag}", flush=True)

    # --- Fast canary-only path (skips HF datasets and refs) ---
    if canary_only:
        blob = pickle.loads((run_dir / anchor_tag / "state.pkl").read_bytes())
        p_raw = blob["params"]
        vocab_sz, d_model = int(p_raw.embedding_w.shape[0]), int(p_raw.embedding_w.shape[1])
        d_ff = int(p_raw.core[0].mlp.gate_w.shape[0])
        n_lag = int(p_raw.core[0].attn.laggard_gamma.shape[0])
        heads = 4 * n_lag
        loops = int(p_raw.step_embedding.shape[0])
        persona_dim = int(p_raw.persona.shape[0])
        skills = int(p_raw.persona_projection_w.shape[1])
        n_params = sum(int(a.size) for a in jax.tree.leaves(p_raw) if a is not None)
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
        canary = _run_canary_generations(params, buffers, cfg, lf_tok)
        meta_path = run_dir / anchor_tag / "meta.json"
        ckpt_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        report = {
            "anchor_tag": anchor_tag,
            "stage_step": ckpt_meta.get("stage_step"),
            "global_tokens": ckpt_meta.get("global_tokens"),
            "model_cfg": {"d_model": d_model, "d_ff": d_ff, "heads": heads, "loops": loops, "params": n_params},
            "canary_generations": canary,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        print("\n=== CANARY SUMMARY ===", flush=True)
        print(json.dumps(report, indent=2), flush=True)
        return report

    # --- 1. Load standardized Parquet eval datasets ---
    print("Loading benchmark datasets...", flush=True)
    wt_ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    wt_text = "\n".join(x["text"] for x in wt_ds if x["text"].strip())[:250_000]

    lambada_ds = load_dataset("EleutherAI/lambada_openai", "en", split=f"test[:{max_items}]")
    lambada_items = []
    for row in lambada_ds:
        txt = row["text"].strip()
        parts = txt.rsplit(" ", 1)
        if len(parts) == 2 and parts[0] and parts[1]:
            lambada_items.append((parts[0], " " + parts[1]))

    hs_ds = load_dataset("Rowan/hellaswag", split=f"validation[:{max_items}]")
    hs_items = []
    for row in hs_ds:
        ctx = (row["ctx_a"] + " " + row["ctx_b"]).strip()
        endings = [" " + e.strip() for e in row["endings"]]
        hs_items.append((ctx, endings, int(row["label"])))

    arc_ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split=f"test[:{max_items}]")
    arc_items = []
    for row in arc_ds:
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        if row["answerKey"] in labels:
            gold = labels.index(row["answerKey"])
            ctx = f"Question: {row['question']}\nAnswer:"
            choices = [" " + t.strip() for t in texts]
            arc_items.append((ctx, choices, gold))

    sciq_ds = load_dataset("allenai/sciq", split=f"test[:{max_items}]")
    sciq_items = []
    for idx_sq, row in enumerate(sciq_ds):
        ctx = f"Question: {row['question']}\nAnswer:"
        labeled = [
            (" " + row["correct_answer"].strip(), True),
            (" " + row["distractor1"].strip(), False),
            (" " + row["distractor2"].strip(), False),
            (" " + row["distractor3"].strip(), False),
        ]
        random.Random(42 + idx_sq).shuffle(labeled)
        choices = [t for t, _ in labeled]
        gold_sq = next(i for i, (_, is_g) in enumerate(labeled) if is_g)
        sciq_items.append((ctx, choices, gold_sq))

    wg_ds = load_dataset("allenai/winogrande", "winogrande_xl", split=f"validation[:{max_items}]")
    wg_items = []
    for row in wg_ds:
        sent = row["sentence"]
        if "_" in sent and row["answer"] in ("1", "2"):
            pre, post = sent.split("_", 1)
            c1 = pre + row["option1"]
            c2 = pre + row["option2"]
            wg_items.append(([c1, c2], post, int(row["answer"]) - 1))

    print(
        f"Loaded: WT103={len(wt_text)} chars | LAMBADA={len(lambada_items)} | "
        f"HellaSwag={len(hs_items)} | ARC-Easy={len(arc_items)} | SciQ={len(sciq_items)} | WinoGrande={len(wg_items)}",
        flush=True,
    )

    SEQ_PAD = 256
    EVAL_BS = 32
    wt_n_bytes = len(wt_text.encode("utf-8"))
    lf0_results = None

    if not refs_only:
        # --- 2. Load lf0_jax anchor & build fixed-shape JITted log-prob scorer ---
        blob = pickle.loads((run_dir / anchor_tag / "state.pkl").read_bytes())
        p_raw = blob["params"]
        vocab_sz, d_model = int(p_raw.embedding_w.shape[0]), int(p_raw.embedding_w.shape[1])
        d_ff = int(p_raw.core[0].mlp.gate_w.shape[0])
        n_lag = int(p_raw.core[0].attn.laggard_gamma.shape[0])
        heads = 4 * n_lag
        assert d_model % heads == 0, f"Inferred invalid width/heads: d_model={d_model}, heads={heads}"
        loops = int(p_raw.step_embedding.shape[0])
        persona_dim = int(p_raw.persona.shape[0])
        skills = int(p_raw.persona_projection_w.shape[1])
        n_params = sum(int(a.size) for a in jax.tree.leaves(p_raw) if a is not None)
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
        print(f"Loaded lf0 cfg: d={d_model} ff={d_ff} H={heads} loops={loops} params={n_params:,}", flush=True)
        params = jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.bfloat16) if a is not None else None, blob["params"])
        buffers = jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.bfloat16) if a is not None else None, blob["buffers"])

        @jax.jit
        def lf0_logprobs_batch(p, b, x_pad, mask):
            logits = forward(p, b, x_pad, cfg, all_exits=True).logits[:, :, :-1, :].astype(jnp.float32)
            targets = x_pad[:, 1:]
            lse = jax.nn.logsumexp(logits, axis=-1)
            picked = jnp.take_along_axis(logits, targets[None, ..., None], axis=-1)[..., 0]
            tok_lp = picked - lse
            sum_lp = jnp.sum(tok_lp * mask[None, :, :], axis=-1)
            preds = jnp.argmax(logits, axis=-1)
            exact_all = jnp.all((preds == targets[None, :, :]) | (mask[None, :, :] == 0.0), axis=-1)
            return sum_lp, exact_all

        def score_lf0_pairs(pairs: list[tuple[list[int], list[int]]]) -> tuple[np.ndarray, np.ndarray]:
            n = len(pairs)
            all_lp = np.zeros((cfg.loops, n), dtype=np.float64)
            all_ex = np.zeros((cfg.loops, n), dtype=bool)
            for start in range(0, n, EVAL_BS):
                chunk = pairs[start : start + EVAL_BS]
                x_arr = np.zeros((EVAL_BS, SEQ_PAD), dtype=np.int32)
                m_arr = np.zeros((EVAL_BS, SEQ_PAD - 1), dtype=np.float32)
                for i, (ctx_ids, cont_ids) in enumerate(chunk):
                    if not cont_ids:
                        continue
                    max_ctx = SEQ_PAD - len(cont_ids)
                    if max_ctx < 1:
                        cont_ids = cont_ids[-(SEQ_PAD - 1) :]
                        ctx_ids = ctx_ids[-1:] if ctx_ids else [0]
                    else:
                        ctx_ids = ctx_ids[-max_ctx:]
                    full = ctx_ids + cont_ids
                    x_arr[i, : len(full)] = full
                    c_start = len(ctx_ids) - 1
                    c_end = len(full) - 1
                    m_arr[i, c_start:c_end] = 1.0
                lp_b, ex_b = lf0_logprobs_batch(params, buffers, jnp.asarray(x_arr), jnp.asarray(m_arr))
                k = len(chunk)
                all_lp[:, start : start + k] = np.asarray(lp_b[:, :k])
                all_ex[:, start : start + k] = np.asarray(ex_b[:, :k])
            return all_lp, all_ex

        wt_ids = lf_tok.encode(wt_text).ids
        wt_chunks = []
        stride = SEQ_PAD - 1
        for i in range(0, len(wt_ids) - 2, stride):
            seg = wt_ids[i : i + SEQ_PAD]
            if len(seg) >= 8:
                wt_chunks.append((seg[:1], seg[1:]))
        wt_lp, _ = score_lf0_pairs(wt_chunks)
        wt_n_toks = sum(len(c) for _, c in wt_chunks)
        lf0_wt_bpb = {f"d{d+1}": round(float(-np.sum(wt_lp[d]) / (wt_n_bytes * math.log(2.0))), 4) for d in range(cfg.loops)}
        lf0_wt_ppl = {f"d{d+1}": round(math.exp(min(20.0, float(-np.sum(wt_lp[d]) / max(1, wt_n_toks)))), 2) for d in range(cfg.loops)}
        print(f"[lf0 WT103] BPB={lf0_wt_bpb} PPL={lf0_wt_ppl}", flush=True)

        def _exact_mcnemar_p(n01: int, n10: int) -> float:
            n = n01 + n10
            if n == 0:
                return 1.0
            k = min(n01, n10)
            tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
            return round(min(1.0, 2.0 * tail), 6)

        def _paired_depth_stats(
            correct_d1: list[bool],
            correct_d4: list[bool],
            margins_d1: list[float] | None = None,
            margins_d4: list[float] | None = None,
            ties_d4: int = 0,
        ) -> dict:
            n = max(1, len(correct_d1))
            n01 = sum(1 for a, b in zip(correct_d1, correct_d4) if (not a) and b)
            n10 = sum(1 for a, b in zip(correct_d1, correct_d4) if a and (not b))
            out = {
                "wrong_to_right": n01,
                "right_to_wrong": n10,
                "net_gain_pp": round(100.0 * (n01 - n10) / n, 2),
                "mcnemar_p": _exact_mcnemar_p(n01, n10),
                "tie_count_d4": ties_d4,
            }
            if margins_d1 is not None and margins_d4 is not None:
                m1 = float(np.mean(margins_d1))
                m4 = float(np.mean(margins_d4))
                out["mean_margin_d1"] = round(m1, 5)
                out["mean_margin_d4"] = round(m4, 5)
                out["margin_gain_d4_minus_d1"] = round(m4 - m1, 5)
            return out

        lam_pairs = [(lf_tok.encode(c).ids, lf_tok.encode(t).ids) for c, t in lambada_items]
        lam_lp, lam_ex = score_lf0_pairs(lam_pairs)
        lf0_lam_acc = {f"d{d+1}": round(float(np.mean(lam_ex[d])) * 100.0, 2) for d in range(cfg.loops)}
        lf0_lam_ppl = {f"d{d+1}": round(math.exp(min(20.0, float(-np.mean(lam_lp[d])))), 2) for d in range(cfg.loops)}
        lf0_lam_paired = _paired_depth_stats([bool(x) for x in lam_ex[0]], [bool(x) for x in lam_ex[-1]])
        print(f"[lf0 LAMBADA] acc%={lf0_lam_acc} word_ppl={lf0_lam_ppl} paired={lf0_lam_paired}", flush=True)

        def eval_lf0_mc(items, name: str) -> tuple[dict, dict]:
            pairs = []
            char_lens = []
            offsets = []
            for ctx, choices, _ in items:
                c_ids = lf_tok.encode(ctx).ids
                offsets.append((len(pairs), len(choices)))
                for ch in choices:
                    pairs.append((c_ids, lf_tok.encode(ch).ids))
                    char_lens.append(max(1, len(ch.encode("utf-8"))))
            lp, _ = score_lf0_pairs(pairs)
            norm_lp = lp / np.asarray(char_lens, dtype=np.float64)[None, :]
            acc = {}
            corr_by_d: list[list[bool]] = []
            marg_by_d: list[list[float]] = []
            ties_d4 = 0
            for d in range(cfg.loops):
                hits = 0
                c_list: list[bool] = []
                m_list: list[float] = []
                for idx, (_, _, gold) in enumerate(items):
                    st, cnt = offsets[idx]
                    sc = norm_lp[d, st : st + cnt]
                    best_i = int(np.argmax(sc))
                    is_ok = (best_i == gold)
                    hits += int(is_ok)
                    c_list.append(is_ok)
                    if cnt > 1:
                        gold_sc = float(sc[gold])
                        dist_sc = max(float(sc[j]) for j in range(cnt) if j != gold)
                        m_list.append(gold_sc - dist_sc)
                    if d == cfg.loops - 1 and cnt > 1 and int(np.sum(sc == sc[best_i])) > 1:
                        ties_d4 += 1
                acc[f"d{d+1}"] = round(hits / len(items) * 100.0, 2)
                corr_by_d.append(c_list)
                marg_by_d.append(m_list)
            paired = _paired_depth_stats(
                corr_by_d[0], corr_by_d[-1], marg_by_d[0], marg_by_d[-1], ties_d4=ties_d4
            )
            print(f"[lf0 {name}] acc_norm%={acc} paired={paired}", flush=True)
            return acc, paired

        lf0_hs, lf0_hs_paired = eval_lf0_mc(hs_items, "HellaSwag")
        lf0_arc, lf0_arc_paired = eval_lf0_mc(arc_items, "ARC-Easy")
        lf0_sciq, lf0_sciq_paired = eval_lf0_mc(sciq_items, "SciQ")

        wg_pairs = []
        for prefixes, suffix, _ in wg_items:
            suf_ids = lf_tok.encode(suffix).ids
            for pre in prefixes:
                wg_pairs.append((lf_tok.encode(pre).ids, suf_ids))
        wg_lp, _ = score_lf0_pairs(wg_pairs)
        lf0_wg = {}
        wg_corr: list[list[bool]] = []
        wg_marg: list[list[float]] = []
        wg_ties_d4 = 0
        for d in range(cfg.loops):
            hits = 0
            c_list = []
            m_list = []
            for i, (_, _, gold) in enumerate(wg_items):
                sc = wg_lp[d, 2 * i : 2 * i + 2]
                ok = int(np.argmax(sc)) == gold
                hits += int(ok)
                c_list.append(ok)
                m_list.append(float(sc[gold] - sc[1 - gold]))
                if d == cfg.loops - 1 and float(sc[0]) == float(sc[1]):
                    wg_ties_d4 += 1
            lf0_wg[f"d{d+1}"] = round(hits / len(wg_items) * 100.0, 2)
            wg_corr.append(c_list)
            wg_marg.append(m_list)
        lf0_wg_paired = _paired_depth_stats(
            wg_corr[0], wg_corr[-1], wg_marg[0], wg_marg[-1], ties_d4=wg_ties_d4
        )
        print(f"[lf0 WinoGrande] acc%={lf0_wg} paired={lf0_wg_paired}", flush=True)

        lf0_results = {
            "anchor_tag": anchor_tag,
            "model_cfg": {
                "d_model": d_model,
                "d_ff": d_ff,
                "heads": heads,
                "loops": loops,
                "params": n_params,
            },
            "wikitext103_bpb": lf0_wt_bpb,
            "wikitext103_ppl": lf0_wt_ppl,
            "lambada_acc": lf0_lam_acc,
            "lambada_word_ppl": lf0_lam_ppl,
            "hellaswag_acc": lf0_hs,
            "arc_easy_acc": lf0_arc,
            "sciq_acc": lf0_sciq,
            "winogrande_acc": lf0_wg,
            "paired_d4_vs_d1": {
                "lambada": lf0_lam_paired,
                "hellaswag": lf0_hs_paired,
                "arc_easy": lf0_arc_paired,
                "sciq": lf0_sciq_paired,
                "winogrande": lf0_wg_paired,
            },
        }

        lf0_results["canary_generations"] = _run_canary_generations(params, buffers, cfg, lf_tok)

        if reasoning_items > 0:
            import sys as _sys
            if "/app/scripts" not in _sys.path:
                _sys.path.insert(0, "/app/scripts")
            from lf0_reasoning_eval import evaluate_lf0_reasoning
            print(f"Running held-out reasoning eval ({reasoning_items} items, d1..d4)...", flush=True)
            lf0_results["reasoning_suite"] = evaluate_lf0_reasoning(
                params, buffers, cfg, lf_tok, max_items=reasoning_items, batch_size=EVAL_BS, seq_pad=384
            )
            print(f"[lf0 REASONING] overall={lf0_results['reasoning_suite']['overall']}", flush=True)

        del params, buffers, blob
        jax.clear_caches()
        gc.collect()

    # --- 3. Reference Baselines (Pythia-70M & GPT-2 124M), cached on volume ---
    refs = {}
    if refs_cache.is_file():
        refs = json.loads(refs_cache.read_text(encoding="utf-8"))
        print("Loaded cached reference baselines:", list(refs.keys()), flush=True)

    if eval_refs:
        for model_id in ("EleutherAI/pythia-70m", "openai-community/gpt2", "Qwen/Qwen3.5-0.8B-Base"):
            ref_key = f"{model_id}::n={max_items}::seq={SEQ_PAD}::sciq_shuf=42"
            if ref_key in refs:
                continue
            print(f"Evaluating reference baseline: {model_id}...", flush=True)
            pt_tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            if pt_tok.pad_token_id is None:
                pt_tok.pad_token = pt_tok.eos_token
            try:
                pt_mod = AutoModelForCausalLM.from_pretrained(
                    model_id, dtype=torch.bfloat16, trust_remote_code=True
                ).to("cuda").eval()
            except Exception:
                pt_mod = AutoModelForImageTextToText.from_pretrained(
                    model_id, dtype=torch.bfloat16, trust_remote_code=True
                ).to("cuda").eval()

            @torch.no_grad()
            def score_pt_pairs(pairs: list[tuple[list[int], list[int]]]) -> tuple[np.ndarray, np.ndarray]:
                n = len(pairs)
                out_lp = np.zeros(n, dtype=np.float64)
                out_ex = np.zeros(n, dtype=bool)
                bs = 8 if "qwen" in model_id.lower() else 32
                for st in range(0, n, bs):
                    ch = pairs[st : st + bs]
                    seqs = []
                    masks = []
                    max_l = 2
                    for c_ids, t_ids in ch:
                        if not t_ids:
                            seqs.append([pt_tok.eos_token_id, pt_tok.eos_token_id])
                            masks.append([0.0])
                            continue
                        mc = SEQ_PAD - len(t_ids)
                        if mc < 1:
                            t_ids = t_ids[-(SEQ_PAD - 1) :]
                            c_ids = c_ids[-1:] if c_ids else [pt_tok.eos_token_id]
                        else:
                            c_ids = c_ids[-mc:]
                        full = c_ids + t_ids
                        seqs.append(full)
                        m = [0.0] * (len(c_ids) - 1) + [1.0] * len(t_ids)
                        masks.append(m)
                        max_l = max(max_l, len(full))
                    x = torch.full((len(ch), max_l), pt_tok.pad_token_id, dtype=torch.long, device="cuda")
                    att = torch.zeros((len(ch), max_l), dtype=torch.long, device="cuda")
                    m_t = torch.zeros((len(ch), max_l - 1), dtype=torch.float32, device="cuda")
                    for i, (s, m) in enumerate(zip(seqs, masks)):
                        x[i, : len(s)] = torch.tensor(s, dtype=torch.long)
                        att[i, : len(s)] = 1
                        m_t[i, : len(m)] = torch.tensor(m, dtype=torch.float32)
                    lg = pt_mod(input_ids=x, attention_mask=att).logits[:, :-1, :].float()
                    tgt = x[:, 1:]
                    lse = torch.logsumexp(lg, dim=-1)
                    picked = torch.gather(lg, -1, tgt.unsqueeze(-1)).squeeze(-1)
                    tlp = picked - lse
                    slp = (tlp * m_t).sum(dim=-1)
                    preds = lg.argmax(dim=-1)
                    ex = ((preds == tgt) | (m_t == 0.0)).all(dim=-1)
                    out_lp[st : st + len(ch)] = slp.cpu().numpy()
                    out_ex[st : st + len(ch)] = ex.cpu().numpy()
                return out_lp, out_ex

            # WT103 BPB
            w_ids = pt_tok.encode(wt_text, add_special_tokens=False)
            w_ch = [(w_ids[i : i + 1], w_ids[i + 1 : i + SEQ_PAD]) for i in range(0, len(w_ids) - 2, SEQ_PAD - 1) if len(w_ids[i : i + SEQ_PAD]) >= 8]
            w_lp, _ = score_pt_pairs(w_ch)
            ref_bpb = round(float(-np.sum(w_lp) / (wt_n_bytes * math.log(2.0))), 4)

            # LAMBADA
            lp_l, ex_l = score_pt_pairs([(pt_tok.encode(c, add_special_tokens=False), pt_tok.encode(t, add_special_tokens=False)) for c, t in lambada_items])
            ref_lam_acc = round(float(np.mean(ex_l)) * 100.0, 2)
            ref_lam_ppl = round(math.exp(min(20.0, float(-np.mean(lp_l)))), 2)

            def eval_pt_mc(items):
                ps, lens, offs = [], [], []
                for ctx, chs, _ in items:
                    ci = pt_tok.encode(ctx, add_special_tokens=False)
                    offs.append((len(ps), len(chs)))
                    for ch in chs:
                        ps.append((ci, pt_tok.encode(ch, add_special_tokens=False)))
                        lens.append(max(1, len(ch.encode("utf-8"))))
                lp_m, _ = score_pt_pairs(ps)
                nlp = lp_m / np.asarray(lens, dtype=np.float64)
                hits = sum(1 for i, (_, _, g) in enumerate(items) if int(np.argmax(nlp[offs[i][0] : offs[i][0] + offs[i][1]])) == g)
                return round(hits / len(items) * 100.0, 2)

            ref_hs = eval_pt_mc(hs_items)
            ref_arc = eval_pt_mc(arc_items)
            ref_sciq = eval_pt_mc(sciq_items)

            wg_ps = []
            for pres, suf, _ in wg_items:
                si = pt_tok.encode(suf, add_special_tokens=False)
                for pre in pres:
                    wg_ps.append((pt_tok.encode(pre, add_special_tokens=False), si))
            wg_lp_r, _ = score_pt_pairs(wg_ps)
            ref_wg = round(sum(1 for i, (_, _, g) in enumerate(wg_items) if int(np.argmax(wg_lp_r[2 * i : 2 * i + 2])) == g) / len(wg_items) * 100.0, 2)

            refs[ref_key] = {
                "model_id": model_id,
                "max_items": max_items,
                "seq_pad": SEQ_PAD,
                "sciq_shuffle_seed": 42,
                "wikitext103_bpb": ref_bpb,
                "lambada_acc": ref_lam_acc,
                "lambada_word_ppl": ref_lam_ppl,
                "hellaswag_acc": ref_hs,
                "arc_easy_acc": ref_arc,
                "sciq_acc": ref_sciq,
                "winogrande_acc": ref_wg,
            }
            print(f"[REF {ref_key}] {refs[ref_key]}", flush=True)
            del pt_mod
            torch.cuda.empty_cache()
            gc.collect()

        refs_cache.write_text(json.dumps(refs, indent=2), encoding="utf-8")
        VOLUME.commit()

    report = {
        "lf0": lf0_results,
        "references": refs,
        "max_items": max_items,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    out_path = run_dir / f"{anchor_tag}_base_eval.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    VOLUME.commit()
    print("\n=== BASE EVAL SUMMARY ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return report


@app.local_entrypoint()
def main(
    run_id: str = "lf0_a2_v1_wsd",
    anchor_tag: str = "anchor_stage1_400m",
    max_items: int = 500,
    eval_refs: bool = True,
    refs_only: bool = False,
    reasoning_items: int = 0,
    canary_only: bool = False,
):
    run_base_eval.remote(
        run_id=run_id,
        anchor_tag=anchor_tag,
        max_items=max_items,
        eval_refs=eval_refs,
        refs_only=refs_only,
        reasoning_items=reasoning_items,
        canary_only=canary_only,
    )
