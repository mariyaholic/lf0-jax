# SPDX-License-Identifier: Apache-2.0
"""Function-preserving width growth for A2-GALEFORCE (1C 1.5x RMS-preserving & 1A 2x HyperCloning)."""

from dataclasses import asdict
import math

import jax
import jax.numpy as jnp

from .model import (
    AttentionParams,
    BlockParams,
    LF0Buffers,
    LF0Params,
    ModelConfig,
    SwiGLUParams,
    _head_split,
)


def _rms(x: jax.Array) -> jax.Array:
    xf = x.astype(jnp.float32)
    return jnp.sqrt(jnp.mean(jnp.square(xf)) + 1e-12)


def _zero_sum_noise(key: jax.Array, shape: tuple[int, ...], axis: int, scale: jax.Array, dtype) -> jax.Array:
    """Zero-mean noise along `axis` with exact zero sum across that axis (preserves cloned parent sums)."""
    n = jax.random.normal(key, shape, dtype=jnp.float32)
    n = n - jnp.mean(n, axis=axis, keepdims=True)
    n_rms = jnp.sqrt(jnp.mean(jnp.square(n)) + 1e-12)
    return (n * (scale / n_rms)).astype(dtype)


def _zero_mean_noise(key: jax.Array, shape: tuple[int, ...], scale: jax.Array, dtype) -> jax.Array:
    n = jax.random.normal(key, shape, dtype=jnp.float32)
    n_rms = jnp.sqrt(jnp.mean(jnp.square(n)) + 1e-12)
    return (n * (scale / n_rms)).astype(dtype)


def _split_2x_in(w: jax.Array, key: jax.Array, noise_rel: float) -> jax.Array:
    """Split [..., d] -> [..., 2*d] as [W/2 + D, W/2 - D] so sum over halves equals W identically."""
    half = w.astype(jnp.float32) * 0.5
    if noise_rel > 0.0:
        d = _zero_mean_noise(key, half.shape, _rms(half) * noise_rel, jnp.float32)
    else:
        d = jnp.zeros_like(half)
    return jnp.concatenate([half + d, half - d], axis=-1).astype(w.dtype)


def _embed_1c_in(w: jax.Array, new_in: int, scale_in: float, key: jax.Array, noise_rel: float) -> jax.Array:
    """Map [..., d] -> [..., d'] for R(x) = sqrt(d'/d)*[x; 0]: scale [:d] by sqrt(d/d'), fill [d:] with noise."""
    old_in = w.shape[-1]
    extra = new_in - old_in
    scaled = w.astype(jnp.float32) * scale_in
    if extra == 0:
        return scaled.astype(w.dtype)
    if noise_rel > 0.0:
        tail = _zero_mean_noise(key, (*w.shape[:-1], extra), _rms(scaled) * noise_rel, jnp.float32)
    else:
        tail = jnp.zeros((*w.shape[:-1], extra), dtype=jnp.float32)
    return jnp.concatenate([scaled, tail], axis=-1).astype(w.dtype)


def _clone_heads_qkv_fast(w_qkv: jax.Array, old_h: int, parents: list[int], dh: int) -> jax.Array:
    """Clone fast_qkv_w [3*old_h*dh, in] -> [3*new_h*dh, in] preserving logical [QKV, head, dh] order."""
    in_dim = w_qkv.shape[1]
    qkv = w_qkv.reshape(3, old_h, dh, in_dim)
    idx = jnp.asarray(parents, dtype=jnp.int32)
    return qkv[:, idx, :, :].reshape(3 * len(parents) * dh, in_dim)


def _parent_children(old_h: int, parents: list[int]) -> list[list[int]]:
    groups: list[list[int]] = [[] for _ in range(old_h)]
    for child_i, p in enumerate(parents):
        groups[p].append(child_i)
    return groups


def _grow_head_out_2x(w_out: jax.Array, old_h: int, parents: list[int], dh: int, key: jax.Array, noise_rel: float) -> jax.Array:
    """2x HyperCloning head output [d, old_h*dh] -> [2*d, 2*old_h*dh] with independent +/-D per row and head pair."""
    d_old = w_out.shape[0]
    new_h = len(parents)
    assert new_h == 2 * old_h
    groups = _parent_children(old_h, parents)
    w_blocks = w_out.astype(jnp.float32).reshape(d_old, old_h, dh)
    # Duplicate residual output rows [2*d, old_h, dh] before applying independent zero-sum splits per row.
    w_rep = jnp.concatenate([w_blocks, w_blocks], axis=0)
    out = jnp.zeros((2 * d_old, new_h, dh), dtype=jnp.float32)
    keys = jax.random.split(key, old_h)
    for p, children in enumerate(groups):
        c = len(children)
        base = w_rep[:, p, :] / float(c)
        if noise_rel > 0.0 and c > 1:
            d_noise = _zero_sum_noise(keys[p], (2 * d_old, c, dh), axis=1, scale=_rms(base) * noise_rel, dtype=jnp.float32)
            vals = base[:, None, :] + d_noise
        else:
            vals = jnp.broadcast_to(base[:, None, :], (2 * d_old, c, dh))
        for j, ch in enumerate(children):
            out = out.at[:, ch, :].set(vals[:, j, :])
    return out.reshape(2 * d_old, new_h * dh).astype(w_out.dtype)


def _grow_head_out_1c(
    w_out: jax.Array, old_h: int, new_d: int, parents: list[int], dh: int, s_res: float, key: jax.Array, noise_rel: float
) -> jax.Array:
    """1C head output [d, old_h*dh] -> [d', new_h*dh] with exact sum on [:d] and zero-sum +/-D on [d:]."""
    d_old = w_out.shape[0]
    extra_d = new_d - d_old
    new_h = len(parents)
    groups = _parent_children(old_h, parents)
    w_blocks = (w_out.astype(jnp.float32) * s_res).reshape(d_old, old_h, dh)
    out = jnp.zeros((new_d, new_h, dh), dtype=jnp.float32)
    keys = jax.random.split(key, old_h)
    for p, children in enumerate(groups):
        c = len(children)
        base = w_blocks[:, p, :] / float(c)
        if noise_rel > 0.0 and c > 1:
            k_in, k_tail = jax.random.split(keys[p])
            scale = _rms(base) * noise_rel
            d_in = _zero_sum_noise(k_in, (d_old, c, dh), axis=1, scale=scale, dtype=jnp.float32)
            vals_in = base[:, None, :] + d_in
            vals_tail = _zero_sum_noise(k_tail, (extra_d, c, dh), axis=1, scale=scale, dtype=jnp.float32)
        else:
            vals_in = jnp.broadcast_to(base[:, None, :], (d_old, c, dh))
            vals_tail = jnp.zeros((extra_d, c, dh), dtype=jnp.float32)
        for j, ch in enumerate(children):
            out = out.at[:d_old, ch, :].set(vals_in[:, j, :])
            if extra_d > 0:
                out = out.at[d_old:, ch, :].set(vals_tail[:, j, :])
    return out.reshape(new_d, new_h * dh).astype(w_out.dtype)


def _grow_block_2x(
    blk: BlockParams,
    old_cfg: ModelConfig,
    new_cfg: ModelConfig,
    gale: bool,
    key: jax.Array,
    noise_rel: float,
    plain_parents: list[int],
    fast_parents: list[int],
    lag_parents: list[int],
) -> BlockParams:
    keys = jax.random.split(key, 10)
    dh = old_cfg.d_model // old_cfg.heads
    old_hf, old_hl = _head_split(old_cfg, gale)
    f_parents = fast_parents if gale else plain_parents

    fqkv_cloned = _clone_heads_qkv_fast(blk.attn.fast_qkv_w, old_hf, f_parents, dh)
    fast_qkv_w = _split_2x_in(fqkv_cloned, keys[0], noise_rel)
    fast_out_w = _grow_head_out_2x(blk.attn.fast_out_w, old_hf, f_parents, dh, keys[1], noise_rel)

    if gale:
        assert blk.attn.laggard_qkv_w is not None and blk.attn.laggard_out_w is not None and blk.attn.laggard_gamma is not None
        l_keys = jax.random.split(keys[2], len(lag_parents))
        lag_qkv_w = jnp.stack(
            [_split_2x_in(blk.attn.laggard_qkv_w[p], l_keys[i], noise_rel) for i, p in enumerate(lag_parents)],
            axis=0,
        )
        lag_out_w = _grow_head_out_2x(blk.attn.laggard_out_w, old_hl, lag_parents, dh, keys[3], noise_rel)
        lag_gamma = blk.attn.laggard_gamma[jnp.asarray(lag_parents, dtype=jnp.int32)]
    else:
        lag_qkv_w, lag_out_w, lag_gamma = None, None, None

    gate_rep = jnp.concatenate([blk.mlp.gate_w, blk.mlp.gate_w], axis=0)
    up_rep = jnp.concatenate([blk.mlp.up_w, blk.mlp.up_w], axis=0)
    down_rep = jnp.concatenate([blk.mlp.down_w, blk.mlp.down_w], axis=0)
    pers_w = (
        jnp.concatenate([blk.mlp.personality_w, blk.mlp.personality_w], axis=0)
        if blk.mlp.personality_w is not None
        else None
    )

    return BlockParams(
        attn_norm_w=jnp.concatenate([blk.attn_norm_w, blk.attn_norm_w], axis=0),
        mlp_norm_w=jnp.concatenate([blk.mlp_norm_w, blk.mlp_norm_w], axis=0),
        attn=AttentionParams(fast_qkv_w, fast_out_w, lag_qkv_w, lag_out_w, lag_gamma),
        mlp=SwiGLUParams(
            gate_w=_split_2x_in(gate_rep, keys[4], noise_rel),
            up_w=_split_2x_in(up_rep, keys[5], noise_rel),
            down_w=_split_2x_in(down_rep, keys[6], noise_rel),
            personality_w=pers_w,
        ),
    )


def _grow_block_1c(
    blk: BlockParams,
    old_cfg: ModelConfig,
    new_cfg: ModelConfig,
    gale: bool,
    key: jax.Array,
    noise_rel: float,
    plain_parents: list[int],
    fast_parents: list[int],
    lag_parents: list[int],
) -> BlockParams:
    keys = jax.random.split(key, 12)
    d_old, f_old = old_cfg.d_model, old_cfg.d_ff
    d_new, f_new = new_cfg.d_model, new_cfg.d_ff
    dh = d_old // old_cfg.heads
    s_res = math.sqrt(d_new / d_old)
    inv_s = math.sqrt(d_old / d_new)
    extra_d = d_new - d_old
    extra_f = f_new - f_old

    old_hf, old_hl = _head_split(old_cfg, gale)
    f_parents = fast_parents if gale else plain_parents

    fqkv_cloned = _clone_heads_qkv_fast(blk.attn.fast_qkv_w, old_hf, f_parents, dh)
    fast_qkv_w = _embed_1c_in(fqkv_cloned, d_new, inv_s, keys[0], noise_rel)
    fast_out_w = _grow_head_out_1c(blk.attn.fast_out_w, old_hf, d_new, f_parents, dh, s_res, keys[1], noise_rel)

    if gale:
        assert blk.attn.laggard_qkv_w is not None and blk.attn.laggard_out_w is not None and blk.attn.laggard_gamma is not None
        l_keys = jax.random.split(keys[2], len(lag_parents))
        lag_qkv_w = jnp.stack(
            [_embed_1c_in(blk.attn.laggard_qkv_w[p], d_new, inv_s, l_keys[i], noise_rel) for i, p in enumerate(lag_parents)],
            axis=0,
        )
        lag_out_w = _grow_head_out_1c(blk.attn.laggard_out_w, old_hl, d_new, lag_parents, dh, s_res, keys[3], noise_rel)
        lag_gamma = blk.attn.laggard_gamma[jnp.asarray(lag_parents, dtype=jnp.int32)]
    else:
        lag_qkv_w, lag_out_w, lag_gamma = None, None, None

    # SwiGLU 1C (Astra spec):
    # - gate_w[f:]: ordinary nonzero random init (keeps SiLU(gate) live for immediate gradient into up_w[f:]).
    # - up_w[f:]: exact 0 on [:d], independent noise on [d:] (act[f:] == 0 at step 0 on R(x) = s*[x; 0]).
    # - down_w[:, f:]: ordinary nonzero random weights across all d' rows (routes live gradient to up_w[f:]).
    gate_top = _embed_1c_in(blk.mlp.gate_w, d_new, inv_s, keys[4], noise_rel)
    g_lim = 1.0 / math.sqrt(d_new)
    gate_bot = jax.random.uniform(keys[5], (extra_f, d_new), dtype=blk.mlp.gate_w.dtype, minval=-g_lim, maxval=g_lim)
    gate_w = jnp.concatenate([gate_top, gate_bot], axis=0)

    up_top = _embed_1c_in(blk.mlp.up_w, d_new, inv_s, keys[6], noise_rel)
    up_bot_scale = _rms(up_top) * noise_rel if noise_rel > 0.0 else jnp.asarray(0.0, dtype=jnp.float32)
    up_bot_left = jnp.zeros((extra_f, d_old), dtype=blk.mlp.up_w.dtype)
    up_bot_right = (
        _zero_mean_noise(keys[7], (extra_f, extra_d), up_bot_scale, blk.mlp.up_w.dtype)
        if extra_d > 0
        else jnp.zeros((extra_f, 0), dtype=blk.mlp.up_w.dtype)
    )
    up_w = jnp.concatenate([up_top, jnp.concatenate([up_bot_left, up_bot_right], axis=1)], axis=0)

    down_left_top = (blk.mlp.down_w.astype(jnp.float32) * s_res).astype(blk.mlp.down_w.dtype)
    down_left_bot = jnp.zeros((extra_d, f_old), dtype=blk.mlp.down_w.dtype)
    down_left = jnp.concatenate([down_left_top, down_left_bot], axis=0)
    d_lim = 1.0 / math.sqrt(f_new)
    down_right = jax.random.uniform(keys[8], (d_new, extra_f), dtype=blk.mlp.down_w.dtype, minval=-d_lim, maxval=d_lim)
    down_w = jnp.concatenate([down_left, down_right], axis=1)

    pers_w = (
        jnp.concatenate(
            [blk.mlp.personality_w, jnp.zeros((extra_f, blk.mlp.personality_w.shape[1]), dtype=blk.mlp.personality_w.dtype)],
            axis=0,
        )
        if blk.mlp.personality_w is not None
        else None
    )

    ones_tail = jnp.ones((extra_d,), dtype=blk.attn_norm_w.dtype)
    return BlockParams(
        attn_norm_w=jnp.concatenate([blk.attn_norm_w, ones_tail], axis=0),
        mlp_norm_w=jnp.concatenate([blk.mlp_norm_w, ones_tail], axis=0),
        attn=AttentionParams(fast_qkv_w, fast_out_w, lag_qkv_w, lag_out_w, lag_gamma),
        mlp=SwiGLUParams(gate_w=gate_w, up_w=up_w, down_w=down_w, personality_w=pers_w),
    )


def grow_width(
    params: LF0Params,
    buffers: LF0Buffers,
    old_cfg: ModelConfig,
    new_cfg: ModelConfig,
    seed: int = 2026,
    noise_rel: float = 0.05,
) -> tuple[LF0Params, LF0Buffers, dict]:
    """Function-preserving width growth from old_cfg -> new_cfg (supports 1A 2x and 1C 1.5x RMS-preserving)."""
    if old_cfg.architecture != new_cfg.architecture or not old_cfg.recurrent:
        raise ValueError("grow_width supports matching recurrent architectures only")
    if old_cfg.vocab_size != new_cfg.vocab_size or old_cfg.loops != new_cfg.loops:
        raise ValueError("vocab_size and loops must match for width growth")
    if old_cfg.skills != new_cfg.skills or old_cfg.persona_dim != new_cfg.persona_dim:
        raise ValueError("skills and persona_dim must match for width growth")
    old_dh = old_cfg.d_model // old_cfg.heads
    new_dh = new_cfg.d_model // new_cfg.heads
    if old_dh != new_dh:
        raise ValueError(f"head dim must match to preserve RoPE ({old_dh} != {new_dh})")
    if new_cfg.d_model < old_cfg.d_model or new_cfg.d_ff < old_cfg.d_ff or new_cfg.heads < old_cfg.heads:
        raise ValueError("new_cfg must be >= old_cfg in d_model, d_ff, and heads")

    is_2x = (
        new_cfg.d_model == 2 * old_cfg.d_model
        and new_cfg.d_ff == 2 * old_cfg.d_ff
        and new_cfg.heads == 2 * old_cfg.heads
    )
    mode = "1A_2x" if is_2x else "1C_rms_pad"

    old_hp = old_cfg.heads
    new_hp = new_cfg.heads
    old_hf, old_hl = _head_split(old_cfg, old_cfg.gale)
    new_hf, new_hl = _head_split(new_cfg, new_cfg.gale)

    plain_parents = list(range(old_hp)) + [i % old_hp for i in range(new_hp - old_hp)]
    fast_parents = list(range(old_hf)) + [i % old_hf for i in range(new_hf - old_hf)]
    lag_parents = list(range(old_hl)) + [i % old_hl for i in range(new_hl - old_hl)]

    key = jax.random.PRNGKey(seed)
    keys = jax.random.split(key, 16)
    grow_blk = _grow_block_2x if is_2x else _grow_block_1c

    prelude = tuple(
        grow_blk(b, old_cfg, new_cfg, False, keys[i], noise_rel, plain_parents, fast_parents, lag_parents)
        for i, b in enumerate(params.prelude)
    )
    core = tuple(
        grow_blk(b, old_cfg, new_cfg, old_cfg.gale, keys[2 + i], noise_rel, plain_parents, fast_parents, lag_parents)
        for i, b in enumerate(params.core)
    )
    coda = tuple(
        grow_blk(b, old_cfg, new_cfg, False, keys[6 + i], noise_rel, plain_parents, fast_parents, lag_parents)
        for i, b in enumerate(params.coda)
    )

    if is_2x:
        emb = jnp.concatenate([params.embedding_w, params.embedding_w], axis=-1)
        head = _split_2x_in(params.head_w, keys[10], noise_rel)
        norm_w = jnp.concatenate([params.norm_w, params.norm_w], axis=0)
        comp_w = _split_2x_in(params.competence_w, keys[11], noise_rel)
        step_emb = jnp.concatenate([params.step_embedding, params.step_embedding], axis=-1)
        new_utility = (
            jnp.concatenate([buffers.utility, buffers.utility], axis=0) if buffers.utility is not None else None
        )
    else:
        d_old, d_new = old_cfg.d_model, new_cfg.d_model
        f_old, f_new = old_cfg.d_ff, new_cfg.d_ff
        s_res = math.sqrt(d_new / d_old)
        inv_s = math.sqrt(d_old / d_new)
        extra_d = d_new - d_old
        extra_f = f_new - f_old

        emb = jnp.concatenate(
            [(params.embedding_w.astype(jnp.float32) * s_res).astype(params.embedding_w.dtype),
             jnp.zeros((old_cfg.vocab_size, extra_d), dtype=params.embedding_w.dtype)],
            axis=-1,
        )
        head = _embed_1c_in(params.head_w, d_new, inv_s, keys[10], noise_rel)
        norm_w = jnp.concatenate([params.norm_w, jnp.ones((extra_d,), dtype=params.norm_w.dtype)], axis=0)
        comp_w = _embed_1c_in(params.competence_w, d_new, inv_s, keys[11], noise_rel)
        step_emb = jnp.concatenate(
            [(params.step_embedding.astype(jnp.float32) * s_res).astype(params.step_embedding.dtype),
             jnp.zeros((old_cfg.loops, extra_d), dtype=params.step_embedding.dtype)],
            axis=-1,
        )
        new_utility = (
            jnp.concatenate(
                [buffers.utility, jnp.zeros((extra_f, old_cfg.skills), dtype=buffers.utility.dtype)],
                axis=0,
            )
            if buffers.utility is not None
            else None
        )

    new_params = LF0Params(
        embedding_w=emb,
        head_w=head,
        norm_w=norm_w,
        competence_w=comp_w,
        competence_b=params.competence_b,
        prelude=prelude,
        core=core,
        coda=coda,
        layers=(),
        step_embedding=step_emb,
        persona=params.persona,
        persona_projection_w=params.persona_projection_w,
    )
    new_buffers = LF0Buffers(
        skill_mix=buffers.skill_mix,
        utility=new_utility,
    )
    migration = {
        "mode": mode,
        "seed": int(seed),
        "noise_rel": float(noise_rel),
        "old_cfg": asdict(old_cfg),
        "new_cfg": asdict(new_cfg),
        "plain_head_parents": plain_parents,
        "core_fast_parents": fast_parents,
        "core_lag_parents": lag_parents,
    }
    return new_params, new_buffers, migration


def family_weighted_head_entropy(
    head_entropy: jax.Array, fast_parents: list[int], lag_parents: list[int]
) -> jax.Array:
    """Average head entropy within each clone family, then equally across original parent heads.

    Expects head_entropy shape [loops, n_fast_new + n_lag_new] or [n_fast_new + n_lag_new].
    """
    n_fast_old = max(fast_parents) + 1
    n_lag_old = max(lag_parents) + 1
    n_old = n_fast_old + n_lag_old
    fast_counts = [fast_parents.count(p) for p in range(n_fast_old)]
    lag_counts = [lag_parents.count(p) for p in range(n_lag_old)]

    weights = []
    for p in fast_parents:
        weights.append(1.0 / (n_old * fast_counts[p]))
    for p in lag_parents:
        weights.append(1.0 / (n_old * lag_counts[p]))
    w_arr = jnp.asarray(weights, dtype=jnp.float32)
    return jnp.sum(head_entropy.astype(jnp.float32) * w_arr, axis=-1)
