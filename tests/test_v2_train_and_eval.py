# SPDX-License-Identifier: Apache-2.0
"""Tests for v2 HF loader, stratified decay stream, prefetcher, autotune tiers, and 10k reasoning eval."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_stratified_decay_stream_proportional_sampling(tmp_path: Path):
    vt = _load_mod("lf0_vultr_train_t", SCRIPTS / "lf0_vultr_train.py")
    # Mirror real v2/decay shard token proportions (16 shards, ranging 2.16M to 134M).
    token_counts = [
        105_000, 134_000, 111_000, 100_000, 100_000, 100_000, 80_000, 120_000,
        50_000, 25_000, 10_000, 10_000, 5_000, 20_000, 20_000, 2_160,
    ]
    paths = []
    for i, n_tok in enumerate(token_counts):
        p = tmp_path / f"shard_{i:04d}.bin"
        # Encode shard index uniquely in every token value (range 0..15).
        arr = np.full(max(256, n_tok // 50), i, dtype=np.uint16)
        p.write_bytes(arr.tobytes())
        paths.append(p)

    stream = vt.PackedShardStream(paths, seq_len=16, seed=123, shard_tokens=token_counts)
    assert stream.weights is not None
    expected = np.asarray(token_counts, dtype=np.float64) / sum(token_counts)
    assert np.allclose(stream.weights, expected)

    # Draw 40,000 sequences and verify empirical source shares match within +/- 0.5%.
    counts = np.zeros(len(paths), dtype=np.int64)
    for _ in range(1000):
        xb, _ = stream.next_batch(40)
        for row in xb:
            counts[int(row[0])] += 1
    emp = counts / counts.sum()
    max_err = float(np.max(np.abs(emp - expected)))
    assert max_err < 0.006, f"Empirical stratified share drift {max_err:.4f} >= 0.006"
    # Verify tiny research_2026_distill shard is NOT oversampled to 1/16 = 6.25%!
    assert emp[-1] < 0.006, f"Tail shard oversampled: {emp[-1]:.4f}"


def test_async_prefetcher_exact_parity_and_reset(tmp_path: Path):
    vt = _load_mod("lf0_vultr_train_p", SCRIPTS / "lf0_vultr_train.py")
    paths = []
    for i in range(4):
        p = tmp_path / f"s_{i}.bin"
        arr = (np.arange(4096, dtype=np.uint16) + i * 5000)
        p.write_bytes(arr.tobytes())
        paths.append(p)
    toks = [1000, 2000, 3000, 4000]

    sync_s = vt.PackedShardStream(paths, seq_len=32, seed=77, shard_tokens=toks)
    async_s = vt.PackedShardStream(paths, seq_len=32, seed=77, shard_tokens=toks)

    sync_batches = []
    sync_states = []
    for _ in range(5):
        xs, ys = [], []
        for _ in range(3):
            xb, yb = sync_s.next_batch(4)
            xs.append(xb)
            ys.append(yb)
        sync_batches.append((np.stack(xs, axis=0), np.stack(ys, axis=0)))
        sync_states.append(sync_s.state())

    pf = vt.AsyncBatchPrefetcher(async_s, grad_accum=3, micro_batch=4, put_fn=lambda a: a, maxsize=2)
    pf.start()
    try:
        for i in range(3):
            xa, ya, st = pf.next_step_batch()
            assert np.array_equal(xa, sync_batches[i][0])
            assert np.array_equal(ya, sync_batches[i][1])
            assert st["offsets"] == sync_states[i]["offsets"]
            assert st["cursor"] == sync_states[i]["cursor"]
        # Reset back to step 1 state and confirm exact replay from step 2 onward!
        pf.reset_to(sync_states[1])
        pf.start()
        for i in range(2, 5):
            xa, ya, st = pf.next_step_batch()
            assert np.array_equal(xa, sync_batches[i][0])
            assert np.array_equal(ya, sync_batches[i][1])
            assert st["offsets"] == sync_states[i]["offsets"]
    finally:
        pf.stop()


def test_autotune_candidates_all_tiers():
    vt = _load_mod("lf0_vultr_train_a", SCRIPTS / "lf0_vultr_train.py")
    valid_remat = {"full", "core_only", "dots", "none"}
    for vram, backend in (
        (16.0, "gpu"), (16.0, "tpu"), (24.0, "gpu"), (32.0, "tpu"),
        (48.0, "gpu"), (80.0, "gpu"), (96.0, "gpu"), (180.0, "gpu"), (288.0, "gpu"),
    ):
        cands = vt._build_autotune_candidates(vram, backend)
        assert len(cands) >= 6
        names = [c[0] for c in cands]
        assert len(names) == len(set(names)), f"Duplicate candidate names for {vram}/{backend}"
        for name, pd_c, remat_c, use_ch_c, cs_c in cands:
            assert pd_c in {1, 2, 4, 8, 16, 32, 64}
            assert remat_c in valid_remat
            assert isinstance(use_ch_c, bool)
            assert cs_c in {512, 1024}


def test_device_precision_detection():
    vt = _load_mod("lf0_vultr_train_d", SCRIPTS / "lf0_vultr_train.py")

    class _FakeJnp:
        bfloat16 = "bf16"
        float16 = "fp16"
        float32 = "fp32"

    for kind in ("NVIDIA L40S", "NVIDIA A40", "NVIDIA A16", "NVIDIA GH200 480GB", "NVIDIA H100", "NVIDIA B200"):
        res = vt._detect_device_precision("gpu", kind.lower(), _FakeJnp)
        assert res["compute_dtype"] == "bf16"
        assert res["sdpa_hint"] == "cudnn"
        assert res["loss_scale"] == 1.0

    for kind in ("AMD Instinct MI300X", "AMD Instinct MI325X", "AMD Instinct MI355X"):
        res = vt._detect_device_precision("gpu", kind.lower(), _FakeJnp)
        assert res["compute_dtype"] == "bf16"
        assert res["sdpa_hint"] == "xla"
        assert res["is_rocm"] is True

    t4 = vt._detect_device_precision("gpu", "tesla t4", _FakeJnp)
    assert t4["compute_dtype"] == "fp16"
    assert t4["ns_dtype"] == "fp32"
    assert t4["loss_scale"] == 128.0
    assert t4["sdpa_hint"] == "xla"

    tpu = vt._detect_device_precision("tpu", "tpu v5 lite", _FakeJnp)
    assert tpu["compute_dtype"] == "bf16"
    assert tpu["sdpa_hint"] == "tpu_xla"


def test_hf_uri_stripping_and_no_em_dash():
    vt = _load_mod("lf0_vultr_train_h", SCRIPTS / "lf0_vultr_train.py")
    assert vt._strip_hf_uri(
        "hf://ayamarsh/lf0-v2-corpus/v2/plateau/train/shard_0001.bin",
        "ayamarsh/lf0-v2-corpus",
    ) == "v2/plateau/train/shard_0001.bin"
    assert vt._strip_hf_uri(
        "hf://other/repo/v2/decay/train/shard_0000.bin",
        "ayamarsh/lf0-v2-corpus",
    ) == "v2/decay/train/shard_0000.bin"

    for rel in (
        "src/lf0_jax/model.py",
        "scripts/lf0_vultr_train.py",
        "scripts/lf0_reasoning_eval.py",
        "modal_jobs/lf0_base_eval.py",
        "scripts/lf0_standalone_eval.py",
        "scripts/lf0_jax_grow1c_muon.ipynb",
    ):
        fp = ROOT / rel
        if fp.is_file():
            txt = fp.read_text(encoding="utf-8")
            assert "\u2014" not in txt, f"Em-dash found in {rel}"


def test_reasoning_eval_disjoint_and_balanced():
    re_mod = _load_mod("lf0_reasoning_eval_t", SCRIPTS / "lf0_reasoning_eval.py")
    ov = re_mod._verify_disjoint_pools()
    assert all(v == 0 for v in ov.values()), ov
    items = re_mod.generate_reasoning_suite(total_items=160)
    assert len(items) == 160
    # First 8 items must cover all 8 families exactly once.
    assert {it["family"] for it in items[:8]} == set(re_mod.FAMILIES)
    for it in items:
        assert it["gold_text"] == it["choices"][it["gold_idx"]]
        assert len(set(it["choices"])) == len(it["choices"])


def _extract_c3_class(source: str, label: str):
    import ast
    import textwrap

    tree = ast.parse(source, filename=label)
    cls_node = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.ClassDef) and n.name == "C3GaleforceShardController"
    )
    src_lines = source.splitlines()
    cls_src = textwrap.dedent("\n".join(src_lines[cls_node.lineno - 1 : cls_node.end_lineno]))
    ns = {"np": np, "PackedShardStream": object}
    exec(compile(cls_src, f"{label}:C3", "exec"), ns)
    return ns["C3GaleforceShardController"]


def test_c3_state_ema_persistence_and_legacy_compat():
    import json

    nb = json.loads((SCRIPTS / "lf0_jax_grow1c_muon.ipynb").read_text(encoding="utf-8"))
    nb_c3_src = "".join(nb["cells"][5]["source"])
    vt_src = (SCRIPTS / "lf0_vultr_train.py").read_text(encoding="utf-8")

    for label, src in (("lf0_vultr_train.py", vt_src), ("lf0_jax_grow1c_muon.ipynb", nb_c3_src)):
        cls = _extract_c3_class(src, label)
        toks = [100, 200, 300, 400]
        c1 = cls(4, shard_tokens=toks, max_probe_shards=2)
        c1.last_gains = np.array([0.11, 0.22, 0.33, 0.44], dtype=np.float64)
        c1.last_ents = np.array([1.5, 1.6, 1.7, 1.8], dtype=np.float64)
        c1.probe_cursor = 2
        c1.phase = "bridge"
        c1.niche = 3
        st = c1.state()
        assert "last_gains" in st and "last_ents" in st
        assert len(st["last_gains"]) == 4 and len(st["last_ents"]) == 4

        c2 = cls(4, shard_tokens=toks, max_probe_shards=2)
        c2.load_state(st)
        assert np.allclose(c2.last_gains, c1.last_gains), label
        assert np.allclose(c2.last_ents, c1.last_ents), label
        assert c2.probe_cursor == 2 and c2.phase == "bridge" and c2.niche == 3

        # Legacy checkpoint without last_gains/last_ents or wrong-length entries stays safe.
        legacy = {"weights": [0.25, 0.25, 0.25, 0.25], "phase": "deepen", "niche": 1, "probe_cursor": 1}
        c3 = cls(4, shard_tokens=toks, max_probe_shards=2)
        c3.load_state(legacy)
        assert np.allclose(c3.last_gains, 0.0) and np.allclose(c3.last_ents, 0.0)

        mismatched = dict(legacy, last_gains=[1.0, 2.0], last_ents=[3.0])
        c4 = cls(4, shard_tokens=toks, max_probe_shards=2)
        c4.load_state(mismatched)
        assert np.allclose(c4.last_gains, 0.0) and np.allclose(c4.last_ents, 0.0)


def test_autotune_memory_headroom_guard_and_mem_fraction():
    vt = _load_mod("lf0_vultr_train_mem", SCRIPTS / "lf0_vultr_train.py")
    gib = 1024 ** 3

    # 49.6 GiB temp must be rejected on both default 0.75 (59.4 GiB) and 0.88 (69.7 GiB) BFC pools.
    assert not vt._autotune_fits_headroom(int(49.6 * gib), int(51.0 * gib), int(59.4 * gib))
    assert not vt._autotune_fits_headroom(int(49.6 * gib), int(51.0 * gib), int(69.7 * gib))
    # 35.0 GiB temp / 38.0 GiB total on 59.4 GiB and 44.0 GiB temp / 48.0 GiB total on 69.7 GiB must pass.
    assert vt._autotune_fits_headroom(int(35.0 * gib), int(38.0 * gib), int(59.4 * gib))
    assert vt._autotune_fits_headroom(int(44.0 * gib), int(48.0 * gib), int(69.7 * gib))
    # Unavailable memory stats (0/0) fail open so non-reporting backends still run.
    assert vt._autotune_fits_headroom(0, 0, int(59.4 * gib))
    assert vt._autotune_fits_headroom(int(49.6 * gib), int(51.0 * gib), 0)

    class _FakeMem:
        temp_size_in_bytes = 100
        argument_size_in_bytes = 40
        output_size_in_bytes = 20
        alias_size_in_bytes = 10

    class _FakeCompiledOk:
        def memory_analysis(self):
            return _FakeMem()

    class _FakeCompiledNone:
        def memory_analysis(self):
            return None

    class _FakeCompiledErr:
        def memory_analysis(self):
            raise RuntimeError("unsupported")

    assert vt._estimate_compiled_bytes(_FakeCompiledOk()) == (100, 150)
    assert vt._estimate_compiled_bytes(_FakeCompiledNone()) == (0, 0)
    assert vt._estimate_compiled_bytes(_FakeCompiledErr()) == (0, 0)

    for rel in ("scripts/lf0_vultr_train.py", "scripts/lf0_jax_grow1c_muon.ipynb"):
        txt = (ROOT / rel).read_text(encoding="utf-8")
        for token in ("XLA_PYTHON_CLIENT_MEM_FRACTION", "memory_analysis", "chunk_pd16_none", "chunk_pd32_core", "memv3"):
            assert token in txt, f"Missing {token} in {rel}"


def test_standalone_eval_parity_and_cli_parse():
    ev = _load_mod("lf0_standalone_eval_t", SCRIPTS / "lf0_standalone_eval.py")
    assert ev.CANARY_PROMPTS == (
        "What is the color of the sunset?",
        "Question: What is the color of the sunset?\nAnswer:",
    )
    assert ev._exact_mcnemar_p(0, 0) == 1.0
    assert ev._exact_mcnemar_p(6, 0) == 0.03125
    stats = ev._paired_depth_stats([False] * 6 + [True] * 4, [True] * 10, [0.1] * 10, [0.3] * 10, ties_d4=1)
    assert stats["wrong_to_right"] == 6
    assert stats["right_to_wrong"] == 0
    assert stats["net_gain_pp"] == 60.0
    assert stats["mcnemar_p"] == 0.03125
    assert stats["margin_gain_d4_minus_d1"] == 0.2
    assert stats["tie_count_d4"] == 1
    args = ev.parse_args(["--ckpt-dir", "/tmp/c", "--tokenizer", "/tmp/t.json", "--out-json", "/tmp/o.json"])
    assert args.max_items == 500
    assert args.reasoning_items == 2000
    assert args.dtype == "bfloat16"


def test_hf_ckpt_sync_wired_in_trainer_and_notebook():
    import json
    import subprocess

    vt = _load_mod("lf0_vultr_train_hf_ckpt", SCRIPTS / "lf0_vultr_train.py")
    assert vt.DEFAULT_HF_CKPT_REPO == "ayamarsh/lf0-1c-checkpoints"
    assert callable(vt._hf_ckpt_get)
    assert callable(vt._hf_ckpt_commit)

    for rel in ("scripts/lf0_vultr_train.py", "scripts/lf0_jax_grow1c_muon.ipynb"):
        txt = (ROOT / rel).read_text(encoding="utf-8")
        for token in ("ayamarsh/lf0-1c-checkpoints", "CommitOperationAdd", "force_download=True"):
            assert token in txt, f"Missing {token} in {rel}"

    nb_txt = (SCRIPTS / "lf0_jax_grow1c_muon.ipynb").read_text(encoding="utf-8")
    assert "SYNC_MODAL = False" in nb_txt
    assert "SYNC_HF = True" in nb_txt

    res = subprocess.run(
        [sys.executable, str(SCRIPTS / "lf0_vultr_train.py"), "--check-only", "--stage", "grow1c_train"],
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(res.stdout)
    assert summary["hf_ckpt_repo"] == "ayamarsh/lf0-1c-checkpoints"
    assert summary["hf_sync"] is True
    assert summary["modal_sync"] is False
