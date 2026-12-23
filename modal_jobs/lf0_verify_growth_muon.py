# SPDX-License-Identifier: Apache-2.0
"""Run all 5 Astra pre-training acceptance tests on REAL anchor_polish_decay + materialize anchor_grow1c_768_step0."""

from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parents[1]
VOLUME = modal.Volume.from_name("loopforge-vol", create_if_missing=True)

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
)

app = modal.App("loopforge-lf0-verify-growth-muon")


@app.function(
    image=IMAGE,
    gpu="L4",
    cpu=4,
    memory=32768,
    timeout=900,
    max_containers=1,
    volumes={"/vol": VOLUME},
)
def verify_and_materialize(
    run_id: str = "lf0_a2_v1_wsd",
    parent_tag: str = "anchor_polish_decay",
    save_tag: str = "anchor_grow1c_768_step0",
) -> dict:
    import gc
    import json
    import math
    import pickle
    import time

    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax

    from lf0_jax.export_lfbin import read_lfbin, write_lfbin
    from lf0_jax.growth import family_weighted_head_entropy, grow_width
    from lf0_jax.model import (
        ModelConfig,
        forecast,
        forward,
        from_pytorch_state_dict,
        init_params,
        to_numpy_state_dict,
    )
    from lf0_jax.optim import (
        build_lf0_optimizer,
        count_optimizer_params,
        label_lf0_params,
        newton_schulz5,
    )
    from lf0_jax.signals import chunked_head_trajectory_loss, trajectory_loss

    t0 = time.perf_counter()
    print(f"JAX {jax.__version__} | Device: {jax.devices()[0].device_kind}", flush=True)
    data_dir = Path("/vol/lf0_data/v1")
    run_dir = Path("/vol/lf0_runs") / run_id
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    V = int(manifest["vocab_size"])

    parent_meta = json.loads((run_dir / parent_tag / "meta.json").read_text(encoding="utf-8"))
    parent_blob = pickle.loads((run_dir / parent_tag / "state.pkl").read_bytes())
    p512 = jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.float32) if a is not None else None, parent_blob["params"])
    b512 = jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.float32) if a is not None else None, parent_blob["buffers"])
    del parent_blob

    cfg_512 = ModelConfig(
        architecture="A2-GALEFORCE", vocab_size=V, d_model=512, d_ff=1536, heads=8,
        loops=4, skills=12, persona_dim=32, entropy_threshold=1.0, attn_mode="dense", remat="full",
    )
    cfg_768 = ModelConfig(
        architecture="A2-GALEFORCE", vocab_size=V, d_model=768, d_ff=2304, heads=12,
        loops=4, skills=12, persona_dim=32, entropy_threshold=1.0, attn_mode="dense", remat="full",
    )
    cfg_1024 = ModelConfig(
        architecture="A2-GALEFORCE", vocab_size=V, d_model=1024, d_ff=3072, heads=16,
        loops=4, skills=12, persona_dim=32, entropy_threshold=1.0, attn_mode="dense", remat="full",
    )

    # Load real validation sequences
    v12_rel = manifest["splits"]["stage12_val"]["shards"][0]["path"].replace("/vol/lf0_data/v1/", "")
    v3_rel = manifest["splits"]["stage3_val"]["shards"][0]["path"].replace("/vol/lf0_data/v1/", "")
    v12_mm = np.memmap(data_dir / v12_rel, dtype=np.uint16, mode="r")
    v3_mm = np.memmap(data_dir / v3_rel, dtype=np.uint16, mode="r")
    x_small = jnp.asarray(np.stack([v12_mm[i * 128 : (i + 1) * 128] for i in range(4)], axis=0), dtype=jnp.int32)
    y_small = jnp.asarray(np.stack([v12_mm[i * 128 + 1 : (i + 1) * 128 + 1] for i in range(4)], axis=0), dtype=jnp.int32)
    y_masked = y_small.at[0, 100:].set(-100).at[3, 120:].set(-100)
    prompt_lens = jnp.asarray([16, 32, 64, 120], dtype=jnp.int32)

    report: dict = {"parent_tag": parent_tag, "parent_tokens": int(parent_meta["global_tokens"])}

    # ------------------------------------------------------------------
    # Exact parameter & Muon counts check
    # ------------------------------------------------------------------
    c512 = count_optimizer_params(p512)
    print(f"\n[COUNTS 512] {c512}", flush=True)
    assert c512["total"] == 52_637_097 and c512["muon"] == 27_262_976, f"512 count mismatch: {c512}"

    p768, b768, mig_1c = grow_width(p512, b512, cfg_512, cfg_768, seed=2026, noise_rel=0.05)
    c768 = count_optimizer_params(p768)
    print(f"[COUNTS 768 1C] {c768}", flush=True)
    assert c768["total"] == 99_402_669 and c768["muon"] == 61_341_696, f"768 count mismatch: {c768}"

    p1024, b1024, mig_1a = grow_width(p512, b512, cfg_512, cfg_1024, seed=2026, noise_rel=0.05)
    c1024 = count_optimizer_params(p1024)
    print(f"[COUNTS 1024 1A] {c1024}", flush=True)
    assert c1024["total"] == 159_799_729 and c1024["muon"] == 109_051_904, f"1024 count mismatch: {c1024}"
    report["counts"] = {"512": c512, "768_1C": c768, "1024_1A": c1024}

    # ------------------------------------------------------------------
    # TEST 1: Forward & .lfbin Parity (FP32 HIGHEST + BF16 drift envelope)
    # ------------------------------------------------------------------
    print("\n=== TEST 1: FORWARD & .LFBIN PARITY ===", flush=True)
    with jax.default_matmul_precision("highest"):
        out_p = forward(p512, b512, x_small, cfg_512, all_exits=True, diagnostics=True)
        out_1c = forward(p768, b768, x_small, cfg_768, all_exits=True, diagnostics=True)
        out_1a = forward(p1024, b1024, x_small, cfg_1024, all_exits=True, diagnostics=True)

        fc_p = forecast(p512, out_p, prompt_lens)
        fc_1c = forecast(p768, out_1c, prompt_lens)
        fc_1a = forecast(p1024, out_1a, prompt_lens)

    def _kl_mean(lp_ref_logits, lp_got_logits):
        lpr = jax.nn.log_softmax(lp_ref_logits.astype(jnp.float32), axis=-1)
        lpg = jax.nn.log_softmax(lp_got_logits.astype(jnp.float32), axis=-1)
        return float(jnp.mean(jnp.maximum(jnp.sum(jnp.exp(lpr) * (lpr - lpg), axis=-1), 0.0)))

    t1_1c_logit = float(jnp.max(jnp.abs(out_p.logits - out_1c.logits)))
    t1_1c_mean = float(jnp.mean(jnp.abs(out_p.logits - out_1c.logits)))
    t1_1c_kl = _kl_mean(out_p.logits, out_1c.logits)
    t1_1a_logit = float(jnp.max(jnp.abs(out_p.logits - out_1a.logits)))
    t1_1a_mean = float(jnp.mean(jnp.abs(out_p.logits - out_1a.logits)))
    t1_1a_kl = _kl_mean(out_p.logits, out_1a.logits)
    t1_1c_fc = float(jnp.max(jnp.abs(fc_p - fc_1c)))
    t1_1a_fc = float(jnp.max(jnp.abs(fc_p - fc_1a)))
    t1_1c_ent = float(jnp.max(jnp.abs(
        jnp.mean(out_p.head_entropy, axis=-1)
        - family_weighted_head_entropy(out_1c.head_entropy, mig_1c["core_fast_parents"], mig_1c["core_lag_parents"])
    )))
    t1_1a_ent = float(jnp.max(jnp.abs(
        jnp.mean(out_p.head_entropy, axis=-1)
        - family_weighted_head_entropy(out_1a.head_entropy, mig_1a["core_fast_parents"], mig_1a["core_lag_parents"])
    )))

    # BF16 drift envelope
    p512_bf = jax.tree.map(lambda a: a.astype(jnp.bfloat16) if a is not None else None, p512)
    b512_bf = jax.tree.map(lambda a: a.astype(jnp.bfloat16) if a is not None else None, b512)
    p768_bf = jax.tree.map(lambda a: a.astype(jnp.bfloat16) if a is not None else None, p768)
    b768_bf = jax.tree.map(lambda a: a.astype(jnp.bfloat16) if a is not None else None, b768)
    out_p_bf = forward(p512_bf, b512_bf, x_small, cfg_512, all_exits=True)
    out_1c_bf = forward(p768_bf, b768_bf, x_small, cfg_768, all_exits=True)
    bf16_parent_drift = float(jnp.max(jnp.abs(out_p.logits - out_p_bf.logits.astype(jnp.float32))))
    bf16_parent_mean = float(jnp.mean(jnp.abs(out_p.logits - out_p_bf.logits.astype(jnp.float32))))
    bf16_parent_kl = _kl_mean(out_p.logits, out_p_bf.logits)
    bf16_1c_drift = float(jnp.max(jnp.abs(out_p_bf.logits.astype(jnp.float32) - out_1c_bf.logits.astype(jnp.float32))))
    bf16_1c_mean = float(jnp.mean(jnp.abs(out_p_bf.logits.astype(jnp.float32) - out_1c_bf.logits.astype(jnp.float32))))
    bf16_1c_kl = _kl_mean(out_p_bf.logits, out_1c_bf.logits)

    # Real .lfbin roundtrip for 1C & 1A
    tmp_dir = Path("/tmp/lf0_verify")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    sd_1c = to_numpy_state_dict(jax.device_get(p768), jax.device_get(b768))
    w1c = write_lfbin(tmp_dir / "g1c.lfbin", sd_1c, cfg_768, quant_mode="f32")
    lcfg_1c, lsd_1c, _ = read_lfbin(tmp_dir / "g1c.lfbin")
    assert set(lsd_1c.keys()) == set(sd_1c.keys()), "1C lfbin key mismatch"
    lfbin_arr_diff = max(float(np.max(np.abs(lsd_1c[k] - sd_1c[k]))) for k in sd_1c)
    p768_rt, b768_rt = from_pytorch_state_dict(lsd_1c, lcfg_1c, dtype=jnp.float32)
    with jax.default_matmul_precision("highest"):
        rt_diff = float(jnp.max(jnp.abs(forward(p768_rt, b768_rt, x_small, lcfg_1c).logits - out_1c.logits)))
    assert lcfg_1c.heads == 12 and lfbin_arr_diff == 0.0 and rt_diff < 5e-4, (
        f"1C lfbin rt failed: arr_diff={lfbin_arr_diff} logit_diff={rt_diff}"
    )

    print(
        f"[TEST 1] 1C FP32 max={t1_1c_logit:.2e} mean={t1_1c_mean:.2e} kl={t1_1c_kl:.2e} fc={t1_1c_fc:.2e} ent={t1_1c_ent:.2e} | "
        f"1A FP32 max={t1_1a_logit:.2e} mean={t1_1a_mean:.2e} kl={t1_1a_kl:.2e} fc={t1_1a_fc:.2e} ent={t1_1a_ent:.2e} | "
        f"BF16 parent(max={bf16_parent_drift:.2f},mean={bf16_parent_mean:.3f},kl={bf16_parent_kl:.4f}) "
        f"1C_vs_p(max={bf16_1c_drift:.2f},mean={bf16_1c_mean:.3f},kl={bf16_1c_kl:.4f}) | "
        f"lfbin_arr={lfbin_arr_diff:.1f} rt={rt_diff:.2e}",
        flush=True,
    )
    assert t1_1c_logit < 5e-4 and t1_1a_logit < 5e-4 and t1_1c_mean < 1e-5 and t1_1a_mean < 1e-5 and t1_1c_kl < 1e-6 and t1_1a_kl < 1e-6, (
        f"FP32 logit parity too high: 1C=(max={t1_1c_logit},mean={t1_1c_mean},kl={t1_1c_kl}) "
        f"1A=(max={t1_1a_logit},mean={t1_1a_mean},kl={t1_1a_kl})"
    )
    report["test1"] = {
        "1C_fp32_logit_max_abs": t1_1c_logit,
        "1C_fp32_logit_mean_abs": t1_1c_mean,
        "1C_fp32_kl": t1_1c_kl,
        "1A_fp32_logit_max_abs": t1_1a_logit,
        "1A_fp32_logit_mean_abs": t1_1a_mean,
        "1A_fp32_kl": t1_1a_kl,
        "1C_fp32_fc_max_abs": t1_1c_fc,
        "1A_fp32_fc_max_abs": t1_1a_fc,
        "1C_ent_max_abs": t1_1c_ent,
        "1A_ent_max_abs": t1_1a_ent,
        "bf16_parent_drift": bf16_parent_drift,
        "bf16_parent_mean": bf16_parent_mean,
        "bf16_parent_kl": bf16_parent_kl,
        "bf16_1c_vs_parent": bf16_1c_drift,
        "bf16_1c_mean": bf16_1c_mean,
        "bf16_1c_kl": bf16_1c_kl,
        "lfbin_arr_diff": lfbin_arr_diff,
        "lfbin_rt_1c_diff": rt_diff,
        "lfbin_1c_f32_bytes": w1c["bytes"],
    }
    del p1024, b1024, out_1a, p768_rt, b768_rt, lsd_1c

    # ------------------------------------------------------------------
    # TEST 2: Muon Packing, NS5 Checks, Zero-Grad Decay & Post-NS Symmetry Breaking
    # ------------------------------------------------------------------
    print("\n=== TEST 2: MUON PACKING & SYMMETRY BREAKING ===", flush=True)
    # NS5 sanity on tall, wide, rank-1, zero, repeated-row
    rng_k = jax.random.split(jax.random.PRNGKey(9), 4)
    for name, mat in [
        ("tall", jax.random.normal(rng_k[0], (256, 64), jnp.float32)),
        ("wide", jax.random.normal(rng_k[1], (64, 256), jnp.float32)),
        ("rank1", jnp.ones((64, 1), jnp.float32) @ jnp.ones((1, 128), jnp.float32)),
        ("zero", jnp.zeros((64, 64), jnp.float32)),
        ("rep_row", jnp.repeat(jax.random.normal(rng_k[2], (1, 64), jnp.float32), 64, axis=0)),
    ]:
        out_ns = newton_schulz5(mat, ns_dtype=jnp.float32)
        assert bool(jnp.all(jnp.isfinite(out_ns))), f"NS non-finite on {name}"
        if name == "zero":
            assert float(jnp.max(jnp.abs(out_ns))) == 0.0
        if name == "rep_row":
            assert float(jnp.max(jnp.abs(out_ns - out_ns[0:1]))) < 1e-6

    # Zero-grad exact decay check with fresh Muon state
    tx_test = build_lf0_optimizer(lambda s: 3e-5, optimizer="muon", laggard_lr_mult=0.25, weight_decay=0.1, ns_dtype=jnp.bfloat16)
    opt_z = tx_test.init(p768)
    zero_g = jax.tree.map(jnp.zeros_like, p768)
    upd_z, _ = tx_test.update(zero_g, opt_z, p768)
    expected_decay = float(jnp.max(jnp.abs(upd_z.core[0].mlp.gate_w + (3e-5 * 0.1) * p768.core[0].mlp.gate_w)))
    assert expected_decay < 1e-10, f"Zero-grad Muon decay mismatch: {expected_decay}"

    # Verify BF16 survival of clone contrasts + live post-NS deltas in 1C appended up_w/down_w/res
    contrast_f_out = float(jnp.max(jnp.abs(p768_bf.core[0].attn.fast_out_w[:, :64] - p768_bf.core[0].attn.fast_out_w[:, 6*64:7*64])))
    assert contrast_f_out > 0.0, "BF16 killed fast_out clone contrast!"

    def _loss_1c(mp):
        cp = jax.tree.map(lambda w: w.astype(jnp.bfloat16) if w is not None else None, mp)
        cb = jax.tree.map(lambda a: a.astype(jnp.bfloat16) if a is not None else None, b768)
        out = forward(cp, cb, x_small, cfg_768, return_hidden=True)
        return chunked_head_trajectory_loss(out.logits, cp.head_w, y_masked, signal="S0-Mono", chunk_size=64)

    loss_1c_val, grad_1c = jax.value_and_grad(_loss_1c)(p768)
    upd_1c, _ = tx_test.update(grad_1c, opt_z, p768)
    up_tail_g = float(jnp.linalg.norm(grad_1c.core[0].mlp.up_w[1536:, :512]))
    up_tail_upd = float(jnp.linalg.norm(upd_1c.core[0].mlp.up_w[1536:, :512]))
    res_tail_upd = float(jnp.linalg.norm(upd_1c.core[0].attn.fast_out_w[512:, :]))
    lag_diff_upd = float(jnp.linalg.norm(upd_1c.core[0].attn.laggard_qkv_w[0] - upd_1c.core[0].attn.laggard_qkv_w[2]))
    print(
        f"[TEST 2] zero_grad_decay_err={expected_decay:.2e} | bf16_contrast={contrast_f_out:.4e} | "
        f"up_tail_grad={up_tail_g:.3e} up_tail_postNS={up_tail_upd:.3e} | "
        f"res_tail_postNS={res_tail_upd:.3e} | lag_clone_diverge={lag_diff_upd:.3e}",
        flush=True,
    )
    assert up_tail_g > 0 and up_tail_upd > 0 and res_tail_upd > 0 and lag_diff_upd > 0
    report["test2"] = {
        "zero_grad_decay_err": expected_decay,
        "bf16_clone_contrast": contrast_f_out,
        "up_tail_grad_norm": up_tail_g,
        "up_tail_postNS_norm": up_tail_upd,
        "res_tail_postNS_norm": res_tail_upd,
        "lag_clone_diverge_norm": lag_diff_upd,
    }

    # ------------------------------------------------------------------
    # TEST 3: Chunked vs Direct 4-exit Parity + 5-step Disposable Muon vs AdamW Stability
    # ------------------------------------------------------------------
    print("\n=== TEST 3: 4-EXIT CHUNKED PARITY & 5-STEP MUON VS ADAMW ===", flush=True)
    with jax.default_matmul_precision("highest"):
        def _direct_l(mp):
            out = forward(mp, b768, x_small, cfg_768, return_hidden=False)
            return trajectory_loss(out.logits, y_masked, signal="S0-Mono", checkpoint_loss=False, compute_movement=False).loss
        def _chunk_l(mp):
            out = forward(mp, b768, x_small, cfg_768, return_hidden=True)
            return chunked_head_trajectory_loss(out.logits, mp.head_w, y_masked, signal="S0-Mono", chunk_size=32)
        ld, gd = jax.value_and_grad(_direct_l)(p768)
        lc, gc_ = jax.value_and_grad(_chunk_l)(p768)
    s0_ldiff = abs(float(ld) - float(lc))
    s0_gdiff = max(
        float(jnp.max(jnp.abs(a - b)) / jnp.maximum(jnp.max(jnp.abs(a)), 1e-8))
        for a, b in zip(jax.tree.leaves(gd), jax.tree.leaves(gc_))
        if a is not None and b is not None
    )
    print(f"[TEST 3a] S0-Mono 4-exit direct vs chunked(masked): loss_diff={s0_ldiff:.2e} grad_rel={s0_gdiff:.2e}", flush=True)
    assert s0_ldiff < 1e-4 and s0_gdiff < 5e-4

    def _run_5steps(opt_kind: str):
        lr_fn = lambda s: 3e-5 * jnp.minimum((s + 1.0) / 200.0, 1.0)
        tx_k = build_lf0_optimizer(lr_fn, optimizer=opt_kind, laggard_lr_mult=0.25, weight_decay=0.1, ns_dtype=jnp.bfloat16)
        pk = p768
        ok = tx_k.init(pk)
        @jax.jit
        def _st(pp, oo, xb, yb):
            def lf(mp):
                cp = jax.tree.map(lambda w: w.astype(jnp.bfloat16) if w is not None else None, mp)
                cb = jax.tree.map(lambda a: a.astype(jnp.bfloat16) if a is not None else None, b768)
                out = forward(cp, cb, xb, cfg_768, return_hidden=True)
                return chunked_head_trajectory_loss(out.logits, cp.head_w, yb, signal="S0-Mono", chunk_size=64)
            lv, gv = jax.value_and_grad(lf)(pp)
            uv, no = tx_k.update(gv, oo, pp)
            return optax.apply_updates(pp, uv), no, lv
        losses = []
        for i in range(5):
            xb_i = jnp.asarray(np.stack([v12_mm[(4 + i*4 + j) * 128 : (4 + i*4 + j + 1) * 128] for j in range(4)], axis=0), jnp.int32)
            yb_i = jnp.asarray(np.stack([v12_mm[(4 + i*4 + j) * 128 + 1 : (4 + i*4 + j + 1) * 128 + 1] for j in range(4)], axis=0), jnp.int32)
            pk, ok, lv = _st(pk, ok, xb_i, yb_i)
            losses.append(round(float(lv), 4))
            assert math.isfinite(float(lv))
        out_after = forward(pk, b768, x_small, cfg_768, all_exits=True)
        lp_p = jax.nn.log_softmax(out_p.logits.astype(jnp.float32), axis=-1)
        lp_c = jax.nn.log_softmax(out_after.logits.astype(jnp.float32), axis=-1)
        kl = float(jnp.mean(jnp.sum(jnp.exp(lp_p) * (lp_p - lp_c), axis=-1)))
        rms = float(jnp.sqrt(jnp.mean(jnp.square(out_after.first_hidden))))
        return {"losses": losses, "parent_child_kl": round(kl, 6), "pass1_hidden_rms": round(rms, 4)}

    st_muon = _run_5steps("muon")
    st_adamw = _run_5steps("adamw")
    print(f"[TEST 3b] Muon  5-step: {st_muon}", flush=True)
    print(f"[TEST 3b] AdamW 5-step: {st_adamw}", flush=True)
    report["test3"] = {"chunked_loss_diff": s0_ldiff, "chunked_grad_rel": s0_gdiff, "muon_5step": st_muon, "adamw_5step": st_adamw}

    # ------------------------------------------------------------------
    # TEST 4: Full Accumulated Training Step + C3 Probe Timing on L4 (T=2048)
    # ------------------------------------------------------------------
    print("\n=== TEST 4: L4 THROUGHPUT & HBM (1C 768, T=2048, Muon) ===", flush=True)
    gc.collect()
    jax.clear_caches()
    seq_len = 2048
    mb = 2
    ga = 131_072 // (mb * seq_len)
    tx_bench = build_lf0_optimizer(lambda s: 3e-5, optimizer="muon", laggard_lr_mult=0.25, weight_decay=0.1, ns_dtype=jnp.bfloat16)
    opt_b = tx_bench.init(p768)

    @jax.jit
    def bench_step(pp, bb, oo, xa, ya):
        def micro(carry, batch):
            gs, ls = carry
            xb, yb = batch
            def lf(mp):
                cp = jax.tree.map(lambda w: w.astype(jnp.bfloat16) if w is not None else None, mp)
                cb = jax.tree.map(lambda a: a.astype(jnp.bfloat16) if a is not None else None, bb)
                out = forward(cp, cb, xb, cfg_768, return_hidden=True)
                return chunked_head_trajectory_loss(out.logits, cp.head_w, yb, signal="S0-Mono", chunk_size=512)
            lv, gv = jax.value_and_grad(lf)(pp)
            return (jax.tree.map(lambda a, b: a + b, gs, gv), ls + lv), None
        zg = jax.tree.map(jnp.zeros_like, pp)
        (gt, lt), _ = jax.lax.scan(micro, (zg, jnp.asarray(0.0, jnp.float32)), (xa, ya))
        inv_g = jnp.asarray(1.0 / xa.shape[0], jnp.float32)
        uv, no = tx_bench.update(jax.tree.map(lambda g: g * inv_g, gt), oo, pp)
        return optax.apply_updates(pp, uv), no, lt * inv_g

    xa_d = jnp.asarray(np.random.randint(0, V, (ga, mb, seq_len), dtype=np.int32))
    ya_d = jnp.asarray(np.random.randint(0, V, (ga, mb, seq_len), dtype=np.int32))
    # Run on disposable copies so p768 stays exact step-0!
    pb_tmp, ob_tmp, lb_tmp = bench_step(p768, b768, opt_b, xa_d, ya_d)
    lb_tmp.block_until_ready()
    t_b0 = time.perf_counter()
    pb_tmp, ob_tmp, lb_tmp = bench_step(pb_tmp, b768, ob_tmp, xa_d, ya_d)
    lb_tmp.block_until_ready()
    dt_step = time.perf_counter() - t_b0
    tps_1c = (ga * mb * seq_len) / dt_step
    print(f"[TEST 4] 1C 768 Muon T=2048 mb={mb} ga={ga}: {dt_step:.2f}s/step | {tps_1c:,.0f} tok/s | loss={float(lb_tmp):.3f}", flush=True)
    del pb_tmp, ob_tmp, lb_tmp, opt_b, xa_d, ya_d

    # Probe HBM check at T=2048, mb=1
    xb_p = jnp.asarray(np.stack([v3_mm[0:2048]], axis=0), jnp.int32)
    yb_p = jnp.asarray(np.stack([v3_mm[1:2049]], axis=0), jnp.int32)
    @jax.jit
    def probe_1c(pp, bb, xb, yb):
        cp = jax.tree.map(lambda w: w.astype(jnp.bfloat16) if w is not None else None, pp)
        cb = jax.tree.map(lambda a: a.astype(jnp.bfloat16) if a is not None else None, bb)
        out = forward(cp, cb, xb, cfg_768, diagnostics=True)
        sig = trajectory_loss(out.logits, yb, signal="S0-Mono", checkpoint_loss=True, compute_movement=False)
        gp = jnp.maximum(sig.gain, 0.0)
        u = jnp.mean(out.activations.astype(jnp.float32) * gp[..., None], axis=(0, 1))
        e = jnp.mean(family_weighted_head_entropy(out.head_entropy, mig_1c["core_fast_parents"], mig_1c["core_lag_parents"]))
        return jnp.mean(gp), e, u

    gp_1c, e_1c, u_1c = probe_1c(p768, b768, xb_p, yb_p)
    gp_1c.block_until_ready()
    print(f"[TEST 4 probe] 1C T=2048 mb=1 C3 probe OK: gain={float(gp_1c):.4f} fam_ent={float(e_1c):.4f} util_norm={float(jnp.linalg.norm(u_1c)):.4f}", flush=True)
    report["test4"] = {"1C_L4_mb": mb, "1C_L4_ga": ga, "1C_L4_s_per_step": round(dt_step, 2), "1C_L4_tok_per_s": round(tps_1c, 0), "probe_ok": True}

    # ------------------------------------------------------------------
    # TEST 5: C3-GALEFORCE Step-0 Parity (Parent 512 vs 1C 768)
    # ------------------------------------------------------------------
    print("\n=== TEST 5: C3-GALEFORCE STEP-0 PARITY ===", flush=True)
    with jax.default_matmul_precision("highest"):
        op_c3 = forward(p512, b512, x_small, cfg_512, diagnostics=True)
        o1_c3 = forward(p768, b768, x_small, cfg_768, diagnostics=True)
        gp_p = jnp.maximum(trajectory_loss(op_c3.logits, y_small, signal="S0-Mono", checkpoint_loss=True, compute_movement=False).gain, 0.0)
        gp_1 = jnp.maximum(trajectory_loss(o1_c3.logits, y_small, signal="S0-Mono", checkpoint_loss=True, compute_movement=False).gain, 0.0)
        u_p = jnp.mean(op_c3.activations.astype(jnp.float32) * gp_p[..., None], axis=(0, 1))
        u_1 = jnp.mean(o1_c3.activations.astype(jnp.float32) * gp_1[..., None], axis=(0, 1))
        ent_p = float(jnp.mean(op_c3.head_entropy))
        ent_1_raw = float(jnp.mean(o1_c3.head_entropy))
        ent_1_fam = float(jnp.mean(family_weighted_head_entropy(o1_c3.head_entropy, mig_1c["core_fast_parents"], mig_1c["core_lag_parents"])))
    u_diff = float(jnp.max(jnp.abs(u_p - u_1[:1536])))
    u_tail_max = float(jnp.max(jnp.abs(u_1[1536:])))
    g_diff = abs(float(jnp.mean(gp_p)) - float(jnp.mean(gp_1)))
    e_fam_diff = abs(ent_p - ent_1_fam)
    print(
        f"[TEST 5] gain_diff={g_diff:.2e} | u_old_diff={u_diff:.2e} u_tail_max={u_tail_max:.2e} | "
        f"ent_p={ent_p:.5f} ent_1c_fam={ent_1_fam:.5f} (diff={e_fam_diff:.2e}) ent_1c_raw={ent_1_raw:.5f}",
        flush=True,
    )
    assert g_diff < 5e-4 and u_diff < 5e-4 and u_tail_max < 1e-4 and e_fam_diff < 1e-4
    report["test5"] = {
        "gain_diff": g_diff,
        "util_old_max_diff": u_diff,
        "util_tail_max": u_tail_max,
        "ent_parent": ent_p,
        "ent_1c_family": ent_1_fam,
        "ent_1c_raw": ent_1_raw,
        "ent_family_diff": e_fam_diff,
    }

    # ------------------------------------------------------------------
    # Materialize Verified Step-0 Checkpoint: anchor_grow1c_768_step0
    # ------------------------------------------------------------------
    out_dir = run_dir / save_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    blob = {
        "params": jax.device_get(p768),
        "buffers": jax.device_get(b768),
        "opt_state": None,
    }
    (out_dir / "state.pkl").write_bytes(pickle.dumps(blob))
    meta_out = {
        "stage": "grow1c_step0",
        "stage_step": 0,
        "global_tokens": int(parent_meta["global_tokens"]),
        "parent_tag": parent_tag,
        "stream": parent_meta.get("stream", {"cursor": 0, "offsets": []}),
        "c3": parent_meta.get("c3"),
        "model_size": "1C",
        "d_model": 768,
        "d_ff": 2304,
        "heads": 12,
        "loops": 4,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    (out_dir / "migration.json").write_text(json.dumps(mig_1c, indent=2), encoding="utf-8")
    (out_dir / "verify_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lfbin_info = write_lfbin(out_dir / "lf0_a2_grow1c_768_step0.lfbin", sd_1c, cfg_768, quant_mode="f16")
    VOLUME.commit()

    report["saved_to"] = str(out_dir)
    report["lfbin_f16_bytes"] = lfbin_info["bytes"]
    report["elapsed_s"] = round(time.perf_counter() - t0, 1)
    print("\n=== ALL 5 ASTRA ACCEPTANCE TESTS PASSED ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return report


@app.local_entrypoint()
def main():
    verify_and_materialize.remote()
