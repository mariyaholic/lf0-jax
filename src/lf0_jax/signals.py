# SPDX-License-Identifier: Apache-2.0
"""JIT-safe JAX port of LF0 signals and trajectory objectives."""

from functools import partial
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp


def geometric_prior(depth: int, lam: float = 0.3) -> jax.Array:
    if depth < 1 or not 0 < lam < 1:
        raise ValueError("invalid geometric prior")
    probs = [lam * (1.0 - lam) ** k for k in range(depth - 1)] + [(1.0 - lam) ** (depth - 1)]
    return jnp.asarray(probs, dtype=jnp.float32)


def deep_prior(depth: int) -> jax.Array:
    """Monotonically increasing exit prior favoring deeper loops (for depth=4: [0.15, 0.20, 0.25, 0.40])."""
    if depth < 1:
        raise ValueError("invalid depth")
    if depth == 4:
        return jnp.asarray([0.15, 0.20, 0.25, 0.40], dtype=jnp.float32)
    raw = jnp.arange(1, depth + 1, dtype=jnp.float32)
    return raw / jnp.sum(raw)


def rank_weights_masked(
    scores: jax.Array, valid: jax.Array, low: float = 0.25, high: float = 2.0
) -> jax.Array:
    """Static-shape average-tied rank projection onto mean=1 over valid positions."""
    if not 0 < low <= 1 <= high:
        raise ValueError("invalid bounds")
    flat = jax.lax.stop_gradient(scores.astype(jnp.float32)).reshape(-1)
    mask = valid.astype(bool).reshape(-1)
    n_valid = jnp.sum(mask).astype(jnp.float32)

    sorted_vals = jnp.sort(jnp.where(mask, flat, jnp.inf))
    first_idx = jnp.searchsorted(sorted_vals, flat, side="left")
    after_idx = jnp.searchsorted(sorted_vals, flat, side="right")
    avg_rank = 0.5 * (first_idx + after_idx - 1).astype(jnp.float32)
    denom = jnp.maximum(n_valid - 1.0, 1.0)
    ranks = avg_rank / denom

    raw = low + (high - low) * ranks
    raw_sum = jnp.sum(jnp.where(mask, raw, 0.0))
    weights = raw / jnp.maximum(raw_sum / jnp.maximum(n_valid, 1.0), 1e-30)

    def _bisect(_, bounds):
        left, right = bounds
        mid = 0.5 * (left + right)
        mean_val = jnp.sum(jnp.where(mask, jnp.clip(weights - mid, low, high), 0.0)) / jnp.maximum(
            n_valid, 1.0
        )
        return jnp.where(mean_val > 1.0, mid, left), jnp.where(mean_val > 1.0, right, mid)

    left_f, right_f = jax.lax.fori_loop(
        0, 48, _bisect, (jnp.asarray(-high, dtype=jnp.float32), jnp.asarray(high, dtype=jnp.float32))
    )
    projected = jnp.clip(weights - 0.5 * (left_f + right_f), low, high)

    v_min = jnp.min(jnp.where(mask, flat, jnp.inf))
    v_max = jnp.max(jnp.where(mask, flat, -jnp.inf))
    degenerate = (n_valid <= 1.0) | (v_max == v_min)
    final = jnp.where(degenerate, 1.0, projected)
    return jnp.where(mask, final, 0.0).reshape(scores.shape)


def token_losses(logits: jax.Array, targets: jax.Array) -> jax.Array:
    valid = targets != -100
    safe_targets = jnp.where(valid, targets, 0)
    log_probs = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
    picked = jnp.take_along_axis(log_probs, safe_targets[..., None], axis=-1)[..., 0]
    return jnp.where(valid, -picked, 0.0)


def kl_divergence(teacher: jax.Array, student: jax.Array) -> jax.Array:
    log_p = jax.nn.log_softmax(teacher.astype(jnp.float32), axis=-1)
    log_q = jax.nn.log_softmax(student.astype(jnp.float32), axis=-1)
    return jnp.maximum(jnp.sum(jnp.exp(log_p) * (log_p - log_q), axis=-1), 0.0)


class SignalResult(NamedTuple):
    loss: jax.Array
    weights: jax.Array
    losses: jax.Array
    gain: jax.Array
    movement: jax.Array
    distillation: jax.Array


def _token_nll_det(exit_logits: jax.Array, safe_targets: jax.Array, valid: jax.Array) -> jax.Array:
    x = jax.lax.stop_gradient(exit_logits.astype(jnp.float32))
    lse = jax.nn.logsumexp(x, axis=-1)
    picked = jnp.take_along_axis(x, safe_targets[..., None], axis=-1)[..., 0]
    return jnp.where(valid, lse - picked, 0.0)


@partial(jax.checkpoint, static_argnums=(11, 12, 13, 14))
def _exit_ce_and_kl(
    exit_logits: jax.Array,
    safe_targets: jax.Array,
    valid: jax.Array,
    weights: jax.Array,
    distill_mask: jax.Array | None,
    last_det: jax.Array | None,
    prev_best_nll: jax.Array | None,
    teacher_lp: jax.Array,
    teacher_p: jax.Array,
    prior_k: jax.Array,
    n_valid: jax.Array,
    do_distill: bool,
    mono_distill: bool,
    beta: float,
    mono_lambda: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    lp = jax.nn.log_softmax(exit_logits.astype(jnp.float32), axis=-1)
    picked = jnp.take_along_axis(lp, safe_targets[..., None], axis=-1)[..., 0]
    nll = jnp.where(valid, -picked, 0.0)
    base_k = jnp.sum(jnp.where(valid, nll * (prior_k * weights), 0.0)) / n_valid
    if mono_lambda > 0.0 and prev_best_nll is not None:
        reg = jnp.maximum(nll - jax.lax.stop_gradient(prev_best_nll), 0.0)
        base_k = base_k + mono_lambda * (jnp.sum(jnp.where(valid, reg, 0.0)) / n_valid)
    if do_distill:
        if mono_distill and last_det is not None:
            d_mask = (jax.lax.stop_gradient(nll) > last_det) & valid
        else:
            d_mask = distill_mask if distill_mask is not None else valid
        div = jnp.maximum(jnp.sum(teacher_p * (teacher_lp - lp), axis=-1), 0.0)
        distill_k = beta * prior_k * (jnp.sum(jnp.where(d_mask, div, 0.0)) / n_valid)
    else:
        distill_k = jnp.asarray(0.0, dtype=jnp.float32)
    return base_k, distill_k, nll


def trajectory_loss(
    logits: jax.Array,
    targets: jax.Array,
    signal: str = "S1+",
    ema_losses: jax.Array | None = None,
    beta: float = 0.1,
    checkpoint_loss: bool = True,
    mono_lambda: float = 0.25,
    compute_movement: bool = True,
    sample_early_exit: jax.Array | None = None,
    full_depth: int = 4,
) -> SignalResult:
    if logits.ndim != 4 or logits.shape[1:3] != targets.shape:
        raise ValueError("expected [depth,batch,time,vocab] and [batch,time]")
    depth = logits.shape[0]
    valid = targets != -100
    safe_targets = jnp.where(valid, targets, 0)
    n_valid = jnp.maximum(jnp.sum(valid).astype(jnp.float32), 1.0)
    is_mono = signal in {"S0-Mono", "S1-Mono"}
    prior = deep_prior(depth) if is_mono else geometric_prior(depth)
    eff_mono = mono_lambda if is_mono else 0.0

    if not checkpoint_loss:
        # Single-pass FP32 log_softmax for high-HBM GPUs / TPU v5e: 4 passes (or 2 for 2-exit) instead of 10.
        all_lp = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
        picked = jnp.take_along_axis(all_lp, safe_targets[None, ..., None], axis=-1)[..., 0]
        losses = jnp.where(valid[None, ...], -picked, 0.0)
        first_det = jax.lax.stop_gradient(losses[0])
        last_det = jax.lax.stop_gradient(losses[-1])
        gain = first_det - last_det

        if (
            sample_early_exit is not None
            and depth == 2
            and full_depth > 1
            and signal in {"S0", "S0-Mono"}
        ):
            full_prior = deep_prior(full_depth) if is_mono else geometric_prior(full_depth)
            p_early = full_prior[sample_early_exit] * float(full_depth - 1)
            p_last = full_prior[-1]
            weights = valid.astype(jnp.float32)
            base = jnp.sum(jnp.where(valid, losses[0] * p_early + losses[1] * p_last, 0.0)) / n_valid
            if eff_mono > 0.0:
                reg = jnp.maximum(losses[1] - first_det, 0.0)
                base = base + eff_mono * (jnp.sum(jnp.where(valid, reg, 0.0)) / n_valid)
            teacher_lp = jax.lax.stop_gradient(all_lp[-1])
            teacher_p = jnp.exp(teacher_lp)
            if is_mono:
                d_mask = (first_det > last_det) & valid
                div = jnp.maximum(jnp.sum(teacher_p * (teacher_lp - all_lp[0]), axis=-1), 0.0)
                distill = beta * p_early * (jnp.sum(jnp.where(d_mask, div, 0.0)) / n_valid)
            else:
                distill = jnp.asarray(0.0, dtype=jnp.float32)
            if compute_movement:
                movement = jnp.maximum(
                    jnp.sum(teacher_p * (teacher_lp - jax.lax.stop_gradient(all_lp[0])), axis=-1), 0.0
                )
            else:
                movement = jnp.zeros_like(gain)
            return SignalResult(
                loss=base + distill,
                weights=jax.lax.stop_gradient(weights),
                losses=losses,
                gain=gain,
                movement=movement,
                distillation=distill,
            )

        if signal in {"S0", "S0-Mono"}:
            weights = valid.astype(jnp.float32)
        else:
            if signal == "S-Loss":
                score = last_det
                weights = rank_weights_masked(score, valid)
            elif signal == "S2":
                if ema_losses is None or ema_losses.shape != targets.shape:
                    raise ValueError("S2 requires same-batch theta_anytime losses")
                score = jnp.maximum(jax.lax.stop_gradient(ema_losses) - last_det, 0.0)
                weights = rank_weights_masked(score, valid)
            elif signal in {"S1", "S1+"}:
                valid_mean = jnp.maximum(jnp.sum(jnp.where(valid, last_det, 0.0)) / n_valid, 1e-8)
                score = jnp.maximum(gain, 0.0) * jnp.tanh(last_det / valid_mean)
                weights = rank_weights_masked(score, valid)
            elif signal == "S1-Mono":
                valid_mean = jnp.maximum(jnp.sum(jnp.where(valid, last_det, 0.0)) / n_valid, 1e-8)
                score = jnp.abs(gain) * jnp.tanh(last_det / valid_mean)
                weights = rank_weights_masked(score, valid, low=0.75, high=1.35)
            else:
                raise ValueError("unknown signal")

        weighted = jnp.sum(losses * prior[:, None, None], axis=0) * weights
        base = jnp.sum(jnp.where(valid, weighted, 0.0)) / n_valid
        if eff_mono > 0.0 and depth > 1:
            prev_best = jax.lax.stop_gradient(losses[0])
            for k in range(1, depth):
                reg_k = jnp.maximum(losses[k] - prev_best, 0.0)
                base = base + eff_mono * (jnp.sum(jnp.where(valid, reg_k, 0.0)) / n_valid)
                prev_best = jnp.minimum(prev_best, jax.lax.stop_gradient(losses[k]))
        teacher_lp = jax.lax.stop_gradient(all_lp[-1])
        teacher_p = jnp.exp(teacher_lp)
        distill = jnp.asarray(0.0, dtype=jnp.float32)
        if signal in {"S1+", "S0-Mono", "S1-Mono"}:
            gain_pos = (gain > 0.0) & valid
            for k in range(depth - 1):
                d_mask = ((jax.lax.stop_gradient(losses[k]) > last_det) & valid) if is_mono else gain_pos
                div = jnp.maximum(jnp.sum(teacher_p * (teacher_lp - all_lp[k]), axis=-1), 0.0)
                distill = distill + beta * prior[k] * (jnp.sum(jnp.where(d_mask, div, 0.0)) / n_valid)
        movement = jnp.maximum(
            jnp.sum(teacher_p * (teacher_lp - jax.lax.stop_gradient(all_lp[0])), axis=-1), 0.0
        )
        return SignalResult(
            loss=base + distill,
            weights=jax.lax.stop_gradient(weights),
            losses=losses,
            gain=gain,
            movement=movement,
            distillation=distill,
        )

    # Teacher distribution (stop-gradient, single exit) computed ONCE; derive last_det from it directly.
    teacher_lp = jax.lax.stop_gradient(jax.nn.log_softmax(logits[-1].astype(jnp.float32), axis=-1))
    teacher_p = jnp.exp(teacher_lp)
    last_det = jnp.where(valid, -jnp.take_along_axis(teacher_lp, safe_targets[..., None], axis=-1)[..., 0], 0.0)

    if signal in {"S0", "S0-Mono"}:
        weights = valid.astype(jnp.float32)
        first_det = None
        gain_pos = None
    else:
        first_det = _token_nll_det(logits[0], safe_targets, valid)
        gain_tmp = first_det - last_det
        gain_pos = (gain_tmp > 0.0) & valid
        if signal == "S-Loss":
            score = last_det
            weights = rank_weights_masked(score, valid)
        elif signal == "S2":
            if ema_losses is None or ema_losses.shape != targets.shape:
                raise ValueError("S2 requires same-batch theta_anytime losses")
            score = jnp.maximum(jax.lax.stop_gradient(ema_losses) - last_det, 0.0)
            weights = rank_weights_masked(score, valid)
        elif signal in {"S1", "S1+"}:
            valid_mean = jnp.maximum(jnp.sum(jnp.where(valid, last_det, 0.0)) / n_valid, 1e-8)
            score = jnp.maximum(gain_tmp, 0.0) * jnp.tanh(last_det / valid_mean)
            weights = rank_weights_masked(score, valid)
        elif signal == "S1-Mono":
            valid_mean = jnp.maximum(jnp.sum(jnp.where(valid, last_det, 0.0)) / n_valid, 1e-8)
            score = jnp.abs(gain_tmp) * jnp.tanh(last_det / valid_mean)
            weights = rank_weights_masked(score, valid, low=0.75, high=1.35)
        else:
            raise ValueError("unknown signal")

    base = jnp.asarray(0.0, dtype=jnp.float32)
    distill = jnp.asarray(0.0, dtype=jnp.float32)
    losses_list = []
    prev_best = None
    for k in range(depth):
        do_distill = signal in {"S1+", "S0-Mono", "S1-Mono"} and k < depth - 1
        bk, dk, nll_k = _exit_ce_and_kl(
            logits[k],
            safe_targets,
            valid,
            weights,
            None if is_mono else gain_pos,
            last_det if is_mono else None,
            prev_best if (eff_mono > 0.0 and k > 0) else None,
            teacher_lp,
            teacher_p,
            prior[k],
            n_valid,
            do_distill,
            is_mono,
            beta,
            eff_mono if k > 0 else 0.0,
        )
        base = base + bk
        distill = distill + dk
        losses_list.append(nll_k)
        if eff_mono > 0.0:
            nll_det = jax.lax.stop_gradient(nll_k)
            prev_best = nll_det if prev_best is None else jnp.minimum(prev_best, nll_det)
    losses = jnp.stack(losses_list, axis=0)
    gain = jax.lax.stop_gradient(losses[0]) - last_det

    if compute_movement:
        first_lp = jax.lax.stop_gradient(jax.nn.log_softmax(logits[0].astype(jnp.float32), axis=-1))
        movement = jnp.maximum(jnp.sum(teacher_p * (teacher_lp - first_lp), axis=-1), 0.0)
    else:
        movement = jnp.zeros_like(gain)
    return SignalResult(
        loss=base + distill,
        weights=jax.lax.stop_gradient(weights),
        losses=losses,
        gain=gain,
        movement=movement,
        distillation=distill,
    )


def chunked_head_trajectory_loss(
    exit_hiddens: jax.Array,
    head_w: jax.Array,
    targets: jax.Array,
    signal: str = "S0-Mono",
    beta: float = 0.1,
    mono_lambda: float = 0.25,
    chunk_size: int = 512,
    sample_early_exit: jax.Array | None = None,
    full_depth: int = 4,
) -> jax.Array:
    """Chunked head_w matmul + FP32 log_softmax + S0/S0-Mono loss (matches trajectory_loss)."""
    if signal not in {"S0", "S0-Mono"}:
        raise ValueError("chunked_head_trajectory_loss supports uniform signals {'S0', 'S0-Mono'} only")
    if exit_hiddens.ndim != 4 or exit_hiddens.shape[1:3] != targets.shape:
        raise ValueError("expected [depth,batch,time,d_model] and [batch,time]")
    depth, batch, seq_len, d_model = exit_hiddens.shape
    cs = math.gcd(seq_len, max(1, chunk_size))
    n_chunks = seq_len // cs
    is_mono = signal == "S0-Mono"
    eff_mono = mono_lambda if is_mono else 0.0

    valid = targets != -100
    safe_t = jnp.where(valid, targets, 0)
    n_valid = jnp.maximum(jnp.sum(valid).astype(jnp.float32), 1.0)

    h_chunks = jnp.transpose(exit_hiddens.reshape(depth, batch, n_chunks, cs, d_model), (2, 0, 1, 3, 4))
    v_chunks = jnp.transpose(valid.reshape(batch, n_chunks, cs), (1, 0, 2))
    t_chunks = jnp.transpose(safe_t.reshape(batch, n_chunks, cs), (1, 0, 2))

    full_prior = deep_prior(full_depth) if is_mono else geometric_prior(full_depth)

    @jax.checkpoint
    def _chunk_loss(c_h: jax.Array, c_valid: jax.Array, c_safe_t: jax.Array) -> jax.Array:
        c_logits = jnp.matmul(c_h, head_w.T).astype(jnp.float32)
        all_lp = jax.nn.log_softmax(c_logits, axis=-1)
        picked = jnp.take_along_axis(all_lp, c_safe_t[None, ..., None], axis=-1)[..., 0]
        losses = jnp.where(c_valid[None, ...], -picked, 0.0)
        last_det = jax.lax.stop_gradient(losses[-1])
        teacher_lp = jax.lax.stop_gradient(all_lp[-1])
        teacher_p = jnp.exp(teacher_lp)

        if sample_early_exit is not None and depth == 2 and full_depth > 1:
            # Unbiased 2-exit estimator: [sampled early k in {0..full_depth-2}, final exit]
            early_scale = float(full_depth - 1)
            p_early = full_prior[sample_early_exit] * early_scale
            p_last = full_prior[-1]
            ce_num = jnp.sum(jnp.where(c_valid, losses[0] * p_early + losses[1] * p_last, 0.0))
            if eff_mono > 0.0:
                reg = jnp.maximum(losses[1] - jax.lax.stop_gradient(losses[0]), 0.0)
                ce_num = ce_num + eff_mono * jnp.sum(jnp.where(c_valid, reg, 0.0))
            if is_mono:
                d_mask = (jax.lax.stop_gradient(losses[0]) > last_det) & c_valid
                div = jnp.maximum(jnp.sum(teacher_p * (teacher_lp - all_lp[0]), axis=-1), 0.0)
                distill_num = beta * p_early * jnp.sum(jnp.where(d_mask, div, 0.0))
            else:
                distill_num = jnp.asarray(0.0, dtype=jnp.float32)
            return ce_num + distill_num

        prior = deep_prior(depth) if is_mono else geometric_prior(depth)
        weighted = jnp.sum(losses * prior[:, None, None], axis=0)
        base_num = jnp.sum(jnp.where(c_valid, weighted, 0.0))
        if eff_mono > 0.0 and depth > 1:
            prev_best = jax.lax.stop_gradient(losses[0])
            for k in range(1, depth):
                reg_k = jnp.maximum(losses[k] - prev_best, 0.0)
                base_num = base_num + eff_mono * jnp.sum(jnp.where(c_valid, reg_k, 0.0))
                prev_best = jnp.minimum(prev_best, jax.lax.stop_gradient(losses[k]))
        distill_num = jnp.asarray(0.0, dtype=jnp.float32)
        if is_mono:
            for k in range(depth - 1):
                d_mask = (jax.lax.stop_gradient(losses[k]) > last_det) & c_valid
                div = jnp.maximum(jnp.sum(teacher_p * (teacher_lp - all_lp[k]), axis=-1), 0.0)
                distill_num = distill_num + beta * prior[k] * jnp.sum(jnp.where(d_mask, div, 0.0))
        return base_num + distill_num

    def _scan_body(acc, item):
        return acc + _chunk_loss(*item), None

    tot_num, _ = jax.lax.scan(_scan_body, jnp.asarray(0.0, dtype=jnp.float32), (h_chunks, v_chunks, t_chunks))
    return tot_num / n_valid


def competence_loss(forecast_logits: jax.Array, passed: jax.Array) -> jax.Array:
    targets = jax.lax.stop_gradient(passed.astype(jnp.float32))
    x = forecast_logits.astype(jnp.float32)
    # Numerically stable BCEWithLogits: max(x, 0) - x * y + log1p(exp(-|x|))
    loss = jnp.maximum(x, 0.0) - x * targets + jnp.log1p(jnp.exp(-jnp.abs(x)))
    return jnp.mean(loss)


def first_error_loss(
    logits: jax.Array, generated_ids: jax.Array, first_errors: jax.Array, alpha: float = 0.05
) -> jax.Array:
    selected = first_errors >= 0
    safe_idx = jnp.maximum(first_errors, 0)
    rows = jnp.arange(logits.shape[0])
    toks = generated_ids[rows, safe_idx]
    probs = jax.nn.softmax(logits[rows, safe_idx].astype(jnp.float32), axis=-1)
    chosen = jnp.take_along_axis(probs, toks[:, None], axis=-1)[:, 0]
    penalties = -alpha * jnp.log1p(-jnp.minimum(chosen, 1.0 - 1e-7))
    count = jnp.sum(selected).astype(jnp.float32)
    return jnp.where(count > 0.0, jnp.sum(jnp.where(selected, penalties, 0.0)) / jnp.maximum(count, 1.0), 0.0)
