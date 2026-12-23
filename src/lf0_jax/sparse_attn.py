# SPDX-License-Identifier: Apache-2.0
"""Sub-quadratic Quest/MSA2 and NSA hybrid block-sparse causal attention in pure JAX."""

import math

import jax
import jax.numpy as jnp


def _select_quest_fine_blocks(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    block_size: int,
    top_k_blocks: int,
    local_blocks: int,
    sink_blocks: int,
):
    """Pad Q/K/V, select top-k fine K/V blocks via Quest bounds, and compute fine logits."""
    batch, heads, seq_len, dh = q.shape
    b_s = int(block_size)
    if b_s < 1:
        raise ValueError("block_size must be >= 1")
    pad = (b_s - (seq_len % b_s)) % b_s
    if pad > 0:
        q_p = jnp.pad(q, ((0, 0), (0, 0), (0, pad), (0, 0)))
        k_p = jnp.pad(k, ((0, 0), (0, 0), (0, pad), (0, 0)))
        v_p = jnp.pad(v, ((0, 0), (0, 0), (0, pad), (0, 0)))
    else:
        q_p, k_p, v_p = q, k, v

    n_blk = k_p.shape[-2] // b_s
    q_blk = q_p.reshape(batch, heads, n_blk, b_s, dh)
    k_blk = k_p.reshape(batch, heads, n_blk, b_s, dh)
    v_blk = v_p.reshape(batch, heads, n_blk, b_s, dh)

    # Mask tail padding out of key block min/max bounds so padding never skews routing.
    k_stop = jax.lax.stop_gradient(k_blk.astype(jnp.float32))
    q_stop = jax.lax.stop_gradient(q_blk.astype(jnp.float32))
    valid_mask = (
        (jnp.arange(n_blk * b_s) < seq_len).reshape(1, 1, n_blk, b_s, 1)
        if pad > 0
        else None
    )
    if valid_mask is not None:
        k_min = jnp.min(jnp.where(valid_mask, k_stop, jnp.inf), axis=-2)
        k_max = jnp.max(jnp.where(valid_mask, k_stop, -jnp.inf), axis=-2)
        q_stop = jnp.where(valid_mask, q_stop, 0.0)
    else:
        k_min = jnp.min(k_stop, axis=-2)
        k_max = jnp.max(k_stop, axis=-2)

    inv_sqrt_d = 1.0 / math.sqrt(dh)

    # Exact Quest upper bound for every token in q_blk, max-pooled across each query block
    # so even a single needle query inside a block triggers block retrieval without dilution.
    q_flat = q_stop.reshape(batch, heads, n_blk * b_s, dh)
    tok_blk_scores = (
        jnp.matmul(jax.nn.relu(q_flat), jnp.swapaxes(k_max, -2, -1))
        - jnp.matmul(jax.nn.relu(-q_flat), jnp.swapaxes(k_min, -2, -1))
    ) * inv_sqrt_d
    blk_scores = jnp.max(
        tok_blk_scores.reshape(batch, heads, n_blk, b_s, n_blk), axis=-2
    )  # [B, H, n_blk, n_blk]

    blk_idx = jnp.arange(n_blk)
    causal_blk = blk_idx[None, :] <= blk_idx[:, None]
    is_sink = blk_idx[None, :] < sink_blocks
    is_local = causal_blk & ((blk_idx[:, None] - blk_idx[None, :]) < local_blocks)
    mandatory = is_sink | is_local

    masked_scores = jnp.where(
        causal_blk[None, None, :, :],
        jnp.where(mandatory[None, None, :, :], 1e9, blk_scores),
        -1e9,
    )

    k_sel = min(n_blk, max(1, int(sink_blocks) + int(local_blocks) + int(top_k_blocks)))
    _, top_idx = jax.lax.top_k(masked_scores, k_sel)  # [B, H, n_blk, k_sel]

    # Gather [B, H, n_blk, k_sel, b_s, dh] -> [B, H, n_blk, M, dh] once per query block.
    b_ar = jnp.arange(batch)[:, None, None, None]
    h_ar = jnp.arange(heads)[None, :, None, None]
    k_sel_b = k_blk[b_ar, h_ar, top_idx].reshape(batch, heads, n_blk, k_sel * b_s, dh)
    v_sel_b = v_blk[b_ar, h_ar, top_idx].reshape(batch, heads, n_blk, k_sel * b_s, dh)

    fine_logits = (
        jnp.einsum(
            "bhqid,bhqmd->bhqim", q_blk, k_sel_b, preferred_element_type=jnp.float32
        )
        * inv_sqrt_d
    )

    q_positions = (blk_idx[:, None] * b_s + jnp.arange(b_s)[None, :]).reshape(1, 1, n_blk, b_s, 1)
    key_positions = (
        top_idx[..., None] * b_s + jnp.arange(b_s)[None, None, None, None, :]
    ).reshape(batch, heads, n_blk, 1, k_sel * b_s)
    causal_tok = (key_positions <= q_positions) & (key_positions < seq_len)

    return (
        q_blk,
        k_blk,
        v_blk,
        v_sel_b,
        fine_logits,
        causal_tok,
        top_idx,
        blk_idx,
        q_positions,
        b_ar,
        h_ar,
        n_blk,
        b_s,
        k_sel,
        seq_len,
        valid_mask,
        inv_sqrt_d,
    )


def quest_block_sparse_sdpa(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    block_size: int = 16,
    top_k_blocks: int = 6,
    local_blocks: int = 2,
    sink_blocks: int = 1,
    return_entropy: bool = False,
) -> tuple[jax.Array, jax.Array | None]:
    """Compute O(T * k_sel * block_size) causal attention via query-block Quest selection.

    Gathers K/V pages once per query block of size `block_size` (using max-over-block
    Quest upper-bound routing so single needle tokens inside a query block are never diluted),
    giving contiguous Tensor-Core [B_s, dh] @ [dh, M] GEMMs and 16x smaller scatter in backward.

    Args:
        q, k, v: Tensors of shape [B, H, T, dh].
        block_size: Query and key/value page size (default 16).
        top_k_blocks: Number of retrieved non-mandatory blocks per query block.
        local_blocks: Number of trailing causal blocks always attended per query block.
        sink_blocks: Number of initial attention-sink blocks always attended.
        return_entropy: Whether to return stop-gradient Shannon entropy [B, H, T].
    """
    batch, heads, seq_len, dh = q.shape
    (
        _q_blk,
        _k_blk,
        _v_blk,
        v_sel_b,
        fine_logits,
        causal_tok,
        _top_idx,
        _blk_idx,
        _q_positions,
        _b_ar,
        _h_ar,
        n_blk,
        b_s,
        _k_sel,
        _seq_len,
        _valid_mask,
        _inv_sqrt_d,
    ) = _select_quest_fine_blocks(
        q,
        k,
        v,
        block_size=block_size,
        top_k_blocks=top_k_blocks,
        local_blocks=local_blocks,
        sink_blocks=sink_blocks,
    )

    probs = jax.nn.softmax(jnp.where(causal_tok, fine_logits, -jnp.inf), axis=-1)
    out_blk = jnp.einsum(
        "bhqim,bhqmd->bhqid", probs.astype(v.dtype), v_sel_b, preferred_element_type=v.dtype
    )
    out = out_blk.reshape(batch, heads, n_blk * b_s, dh)[:, :, :seq_len, :]

    if not return_entropy:
        return out, None

    ent_blk = jax.lax.stop_gradient(-jnp.sum(probs * jnp.log(jnp.maximum(probs, 1e-30)), axis=-1))
    ent = ent_blk.reshape(batch, heads, n_blk * b_s)[:, :, :seq_len]
    return out, ent


def nsa_hybrid_sparse_sdpa(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    block_size: int = 16,
    top_k_blocks: int = 6,
    local_blocks: int = 2,
    sink_blocks: int = 1,
    compression: str = "salience",
    return_entropy: bool = False,
) -> tuple[jax.Array, jax.Array | None]:
    """Compute NSA-style hybrid fine-block + differentiable coarse-landmark causal attention.

    Attends jointly over selected Quest fine blocks and one differentiable compressed landmark
    per unselected strictly-earlier block, allowing distant gradient flow even before top-k
    block selection locks onto a needle.
    """
    if compression not in {"mean", "salience"}:
        raise ValueError("unknown compression")

    batch, heads, seq_len, dh = q.shape
    (
        q_blk,
        k_blk,
        v_blk,
        v_sel_b,
        fine_logits,
        causal_tok,
        top_idx,
        blk_idx,
        q_positions,
        b_ar,
        h_ar,
        n_blk,
        b_s,
        k_sel,
        _seq_len,
        valid_mask,
        inv_sqrt_d,
    ) = _select_quest_fine_blocks(
        q,
        k,
        v,
        block_size=block_size,
        top_k_blocks=top_k_blocks,
        local_blocks=local_blocks,
        sink_blocks=sink_blocks,
    )

    k_f32 = k_blk.astype(jnp.float32)
    v_f32 = v_blk.astype(jnp.float32)
    if valid_mask is not None:
        count = jnp.maximum(jnp.sum(valid_mask.astype(jnp.float32), axis=-2), 1.0)
        k_mean = jnp.sum(jnp.where(valid_mask, k_f32, 0.0), axis=-2) / count
        v_mean = jnp.sum(jnp.where(valid_mask, v_f32, 0.0), axis=-2) / count
    else:
        k_mean = jnp.mean(k_f32, axis=-2)
        v_mean = jnp.mean(v_f32, axis=-2)

    if compression == "mean":
        k_cmp = k_mean.astype(k.dtype)
        v_cmp = v_mean.astype(v.dtype)
    else:
        diff = k_f32 - k_mean[..., None, :]
        if valid_mask is not None:
            diff = jnp.where(valid_mask, diff, 0.0)
        dev = jnp.sqrt(jnp.sum(jnp.square(diff), axis=-1) + 1e-6)
        if valid_mask is not None:
            v_2d = valid_mask[..., 0]
            count_2d = jnp.maximum(jnp.sum(v_2d.astype(jnp.float32), axis=-1, keepdims=True), 1.0)
            mean_dev = jnp.sum(jnp.where(v_2d, dev, 0.0), axis=-1, keepdims=True) / count_2d
            sal_logits = jnp.where(v_2d, 2.0 * dev / (mean_dev + 1e-6), -1e9)
        else:
            mean_dev = jnp.mean(dev, axis=-1, keepdims=True)
            sal_logits = 2.0 * dev / (mean_dev + 1e-6)
        weights = jax.nn.softmax(sal_logits, axis=-1)[..., None]
        if valid_mask is not None:
            weights = jnp.where(valid_mask, weights, 0.0)
        k_cmp = jnp.sum(weights * k_f32, axis=-2).astype(k.dtype)
        v_cmp = jnp.sum(weights * v_f32, axis=-2).astype(v.dtype)

    coarse_logits = (
        jnp.einsum(
            "bhqid,bhnd->bhqin", q_blk, k_cmp, preferred_element_type=jnp.float32
        )
        * inv_sqrt_d
    )

    q_ar = jnp.arange(n_blk)[None, None, :, None]
    selected_blk_mask = (
        jnp.zeros((batch, heads, n_blk, n_blk), dtype=jnp.bool_)
        .at[b_ar, h_ar, q_ar, top_idx]
        .set(True)
    )
    strict_causal_blk = (blk_idx[None, :] < blk_idx[:, None])[None, None, :, :]
    coarse_valid = (strict_causal_blk & (~selected_blk_mask))[:, :, :, None, :] & (
        q_positions < seq_len
    )

    fine_len = k_sel * b_s
    all_logits = jnp.concatenate(
        [
            jnp.where(causal_tok, fine_logits, -jnp.inf),
            jnp.where(coarse_valid, coarse_logits, -jnp.inf),
        ],
        axis=-1,
    )
    all_probs = jax.nn.softmax(all_logits, axis=-1)
    p_fine = all_probs[..., :fine_len]
    p_coarse = all_probs[..., fine_len:]

    out_blk = jnp.einsum(
        "bhqim,bhqmd->bhqid", p_fine.astype(v.dtype), v_sel_b, preferred_element_type=v.dtype
    ) + jnp.einsum(
        "bhqin,bhnd->bhqid", p_coarse.astype(v.dtype), v_cmp, preferred_element_type=v.dtype
    )
    out = out_blk.reshape(batch, heads, n_blk * b_s, dh)[:, :, :seq_len, :]

    if not return_entropy:
        return out, None

    ent_blk = jax.lax.stop_gradient(
        -jnp.sum(all_probs * jnp.log(jnp.maximum(all_probs, 1e-30)), axis=-1)
    )
    ent = ent_blk.reshape(batch, heads, n_blk * b_s)[:, :, :seq_len]
    return out, ent
