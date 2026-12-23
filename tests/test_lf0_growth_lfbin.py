# SPDX-License-Identifier: Apache-2.0
"""Host tests for 8/12/16-head .lfbin v1 roundtrips without requiring JAX on host."""

import dataclasses
import importlib.util
from pathlib import Path
import sys
import types

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_export_lfbin_with_heads():
    @dataclasses.dataclass(frozen=True)
    class _Cfg:
        architecture: str = "A2-GALEFORCE"
        vocab_size: int = 24576
        d_model: int = 512
        d_ff: int = 1536
        heads: int = 8
        loops: int = 4
        skills: int = 12
        persona_dim: int = 32
        entropy_threshold: float = 1.0
        n_layers: int | None = None

        def __post_init__(self):
            if self.heads < 1 or self.d_model % self.heads or (self.d_model // self.heads) % 2:
                raise ValueError("invalid heads/d_model")
            if self.architecture == "A2-GALEFORCE" and self.heads % 4 != 0:
                raise ValueError("heads must be divisible by 4")

    pkg = types.ModuleType("lf0_jax")
    model_mod = types.ModuleType("lf0_jax.model")
    model_mod.ModelConfig = _Cfg
    sys.modules["lf0_jax"] = pkg
    sys.modules["lf0_jax.model"] = model_mod
    spec = importlib.util.spec_from_file_location(
        "lf0_jax.export_lfbin", ROOT / "src" / "lf0_jax" / "export_lfbin.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["lf0_jax.export_lfbin"] = mod
    spec.loader.exec_module(mod)
    return _Cfg, mod


def _synthetic_a2_sd(vocab: int, d_model: int, d_ff: int, heads: int, loops: int = 4, skills: int = 12, persona_dim: int = 32):
    rng = np.random.default_rng(7)
    dh = d_model // heads
    n_lag = heads // 4
    n_fast = heads - n_lag
    sd = {
        "embedding.weight": rng.standard_normal((vocab, d_model), dtype=np.float32) * 0.02,
        "head.weight": rng.standard_normal((vocab, d_model), dtype=np.float32) * 0.02,
        "norm.weight": np.ones((d_model,), dtype=np.float32),
        "competence.weight": rng.standard_normal((1, d_model), dtype=np.float32) * 0.02,
        "competence.bias": np.zeros((1,), dtype=np.float32),
        "step_embedding": rng.standard_normal((loops, d_model), dtype=np.float32) * 0.02,
        "persona": rng.standard_normal((persona_dim,), dtype=np.float32) * 0.02,
        "persona_projection.weight": rng.standard_normal((persona_dim, skills), dtype=np.float32) * 0.02,
        "skill_mix": np.full((skills,), 1.0 / skills, dtype=np.float32),
        "utility": np.zeros((d_ff, skills), dtype=np.float32),
    }

    def _add_blk(prefix: str, gale: bool):
        fh = n_fast if gale else heads
        sd[f"{prefix}.attn_norm.weight"] = np.ones((d_model,), dtype=np.float32)
        sd[f"{prefix}.mlp_norm.weight"] = np.ones((d_model,), dtype=np.float32)
        sd[f"{prefix}.attn.fast_qkv.weight"] = rng.standard_normal((3 * fh * dh, d_model), dtype=np.float32) * 0.02
        sd[f"{prefix}.attn.fast_out.weight"] = rng.standard_normal((d_model, fh * dh), dtype=np.float32) * 0.02
        if gale:
            for i in range(n_lag):
                sd[f"{prefix}.attn.laggard_qkv.{i}.weight"] = rng.standard_normal((3 * dh, d_model), dtype=np.float32) * 0.02
            sd[f"{prefix}.attn.laggard_out.weight"] = rng.standard_normal((d_model, n_lag * dh), dtype=np.float32) * 0.02
            sd[f"{prefix}.attn.laggard_gamma"] = np.ones((n_lag,), dtype=np.float32)
            sd[f"{prefix}.mlp.personality.weight"] = np.zeros((d_ff, persona_dim), dtype=np.float32)
        sd[f"{prefix}.mlp.gate.weight"] = rng.standard_normal((d_ff, d_model), dtype=np.float32) * 0.02
        sd[f"{prefix}.mlp.up.weight"] = rng.standard_normal((d_ff, d_model), dtype=np.float32) * 0.02
        sd[f"{prefix}.mlp.down.weight"] = rng.standard_normal((d_model, d_ff), dtype=np.float32) * 0.02

    for i in range(2):
        _add_blk(f"prelude.{i}", False)
    for i in range(4):
        _add_blk(f"core.{i}", True)
    for i in range(2):
        _add_blk(f"coda.{i}", False)
    return sd


@pytest.mark.parametrize(
    "d_model,d_ff,heads",
    [
        (64, 192, 8),   # legacy 8-head (6 fast + 2 lag)
        (96, 288, 12),  # 1C 1.5x (9 fast + 3 lag)
        (128, 384, 16), # 1A 2x (12 fast + 4 lag)
    ],
)
def test_lfbin_v1_roundtrip_multi_head(tmp_path, d_model, d_ff, heads):
    Cfg, exp = _load_export_lfbin_with_heads()
    cfg = Cfg(vocab_size=128, d_model=d_model, d_ff=d_ff, heads=heads, loops=4, skills=12, persona_dim=32)
    sd = _synthetic_a2_sd(128, d_model, d_ff, heads)

    p32 = tmp_path / f"h{heads}_f32.lfbin"
    w32 = exp.write_lfbin(p32, sd, cfg, quant_mode="f32")
    lcfg, lt, meta = exp.read_lfbin(p32)
    assert lcfg.heads == heads
    assert lcfg.d_model == d_model
    assert lcfg.d_ff == d_ff
    assert meta["sha256"] == w32["sha256"]
    assert set(lt.keys()) == set(sd.keys())
    for k, ref in sd.items():
        assert np.array_equal(lt[k], ref), f"f32 mismatch on {k}"

    # Verify byte-for-byte determinism on re-export.
    p32_b = tmp_path / f"h{heads}_f32_b.lfbin"
    exp.write_lfbin(p32_b, lt, lcfg, quant_mode="f32")
    assert p32_b.read_bytes() == p32.read_bytes()

    # Check exact laggard_qkv head keys.
    n_lag = heads // 4
    expected_c0_lag = {f"core.0.attn.laggard_qkv.{i}.weight" for i in range(n_lag)}
    found_c0_lag = {k for k in lt if k.startswith("core.0.attn.laggard_qkv.")}
    assert found_c0_lag == expected_c0_lag

    # Check f16 matches original arrays cast to float16 exactly.
    p16 = tmp_path / f"h{heads}_f16.lfbin"
    exp.write_lfbin(p16, sd, cfg, quant_mode="f16")
    _, lt16, _ = exp.read_lfbin(p16)
    for k, ref in sd.items():
        assert np.array_equal(lt16[k], ref.astype(np.float16)), f"f16 mismatch on {k}"
