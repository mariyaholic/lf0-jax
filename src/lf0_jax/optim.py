# SPDX-License-Identifier: Apache-2.0
"""Explicit Muon + AdamW optimizer for A2-GALEFORCE (Astra spec: per-Q/K/V NS5 + Moonlight RMS)."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

_MUON_FIELD_NAMES = frozenset(
    {"fast_qkv_w", "fast_out_w", "laggard_qkv_w", "laggard_out_w", "gate_w", "up_w", "down_w"}
)


def _path_names(path) -> tuple[str, ...]:
    names = []
    for k in path:
        if hasattr(k, "name"):
            names.append(str(k.name))
        elif hasattr(k, "key"):
            names.append(str(k.key))
        else:
            names.append(str(k))
    return tuple(names)


def label_lf0_params(params) -> object:
    """Explicit named-field router separating Muon hidden projections from AdamW auxiliary leaves.

    Labels:
      - 'muon_normal', 'muon_fast_qkv', 'muon_laggard_qkv' (0.25x laggard_lr_mult on laggard)
      - 'muon_laggard_out'
      - 'adamw_normal_wd', 'adamw_normal_nowd', 'adamw_laggard_nowd'
    """
    def _classify(path, leaf):
        if leaf is None:
            return None
        names = _path_names(path)
        field = names[-1] if names else ""
        is_laggard = field.startswith("laggard_")
        if field in _MUON_FIELD_NAMES:
            if field == "fast_qkv_w":
                return "muon_fast_qkv"
            if field == "laggard_qkv_w":
                return "muon_laggard_qkv"
            if field == "laggard_out_w":
                return "muon_laggard_out"
            return "muon_normal"
        if is_laggard:
            return "adamw_laggard_nowd" if leaf.ndim < 2 else "adamw_laggard_wd"
        return "adamw_normal_wd" if leaf.ndim >= 2 else "adamw_normal_nowd"

    return jax.tree_util.tree_map_with_path(_classify, params)


def count_optimizer_params(params) -> dict[str, int]:
    """Count parameters routed to Muon vs AdamW."""
    labels = label_lf0_params(params)
    muon_n = 0
    adamw_n = 0
    for lbl, leaf in zip(jax.tree.leaves(labels), jax.tree.leaves(params)):
        if leaf is None:
            continue
        if lbl.startswith("muon_"):
            muon_n += int(leaf.size)
        else:
            adamw_n += int(leaf.size)
    total = muon_n + adamw_n
    return {"muon": muon_n, "adamw": adamw_n, "total": total, "muon_pct": round(100.0 * muon_n / max(1, total), 2)}


def newton_schulz5(g: jax.Array, ns_dtype=jnp.bfloat16, eps: float = 1e-7) -> jax.Array:
    """5-step Muon Newton-Schulz orthogonalization on a single 2D matrix [m, n] -> FP32."""
    if g.ndim != 2:
        raise ValueError(f"expected 2D matrix, got {g.shape}")
    a_c, b_c, c_c = 3.4445, -4.7750, 2.0315
    x_f = g.astype(jnp.float32)
    transposed = x_f.shape[0] > x_f.shape[1]
    if transposed:
        x_f = x_f.T
    norm = jnp.sqrt(jnp.sum(jnp.square(x_f))) + eps
    x = (x_f / norm).astype(ns_dtype)

    for _ in range(5):
        a = jnp.matmul(x, x.T, preferred_element_type=jnp.float32).astype(ns_dtype)
        a2 = jnp.matmul(a, a, preferred_element_type=jnp.float32).astype(ns_dtype)
        b = (b_c * a + c_c * a2).astype(ns_dtype)
        x = (a_c * x + jnp.matmul(b, x, preferred_element_type=jnp.float32)).astype(ns_dtype)

    out = x.astype(jnp.float32)
    if transposed:
        out = out.T
    return out


def _moonlight_scale(m: int, n: int) -> float:
    return 0.2 * (max(m, n) ** 0.5)


def _orthogonalize_leaf(g: jax.Array, mode: str, ns_dtype, eps: float) -> jax.Array:
    """Orthogonalize one parameter leaf per logical projection slice and apply Moonlight RMS scale."""
    if mode == "matrix":
        m, n = g.shape
        return newton_schulz5(g, ns_dtype=ns_dtype, eps=eps) * _moonlight_scale(m, n)
    if mode == "fast_qkv":
        # [3 * n_fast * dh, d_model] -> [3, n_fast * dh, d_model]
        rows, cols = g.shape
        slice_rows = rows // 3
        packed = g.reshape(3, slice_rows, cols)
        orth = jax.vmap(lambda m: newton_schulz5(m, ns_dtype=ns_dtype, eps=eps))(packed)
        return (orth * _moonlight_scale(slice_rows, cols)).reshape(rows, cols)
    if mode == "laggard_qkv":
        # [n_lag, 3 * dh, d_model] -> [n_lag, 3, dh, d_model] -> [3, n_lag * dh, d_model]
        n_lag, three_dh, d_model = g.shape
        dh = three_dh // 3
        packed = jnp.transpose(g.reshape(n_lag, 3, dh, d_model), (1, 0, 2, 3)).reshape(3, n_lag * dh, d_model)
        orth = jax.vmap(lambda m: newton_schulz5(m, ns_dtype=ns_dtype, eps=eps))(packed)
        orth = orth * _moonlight_scale(n_lag * dh, d_model)
        return jnp.transpose(orth.reshape(3, n_lag, dh, d_model), (1, 0, 2, 3)).reshape(n_lag, three_dh, d_model)
    raise ValueError(f"unknown muon packing mode: {mode!r}")


class MuonState(NamedTuple):
    momentum: object


class MuonLRState(NamedTuple):
    count: jax.Array
    muon: MuonState


def muon_transform(
    lr_fn,
    mode: str = "matrix",
    beta: float = 0.95,
    weight_decay: float = 0.1,
    ns_dtype=jnp.bfloat16,
    eps: float = 1e-7,
) -> optax.GradientTransformation:
    """Custom packing-aware Muon with FP32 EMA/Nesterov momentum, Moonlight scale, and decoupled decay."""
    def init_fn(params):
        return MuonState(
            momentum=jax.tree.map(lambda p: jnp.zeros_like(p, dtype=jnp.float32) if p is not None else None, params)
        )

    def update_fn(updates, state, params=None):
        if params is None:
            raise ValueError("muon_transform requires params in tx.update(grads, opt_state, params)")
        new_mom = jax.tree.map(
            lambda m, g: None if g is None else (beta * m + (1.0 - beta) * g.astype(jnp.float32)),
            state.momentum,
            updates,
        )
        nesterov = jax.tree.map(
            lambda m, g: None if g is None else ((1.0 - beta) * g.astype(jnp.float32) + beta * m),
            new_mom,
            updates,
        )
        # Note: optax.multi_transform applies this per-group; use step counter inside lr_fn via scale_by_schedule?
        # Here we return raw scaled directions + decay when lr_fn is a scalar/schedule wrapped by optax.
        orth = jax.tree.map(
            lambda y: None if y is None else _orthogonalize_leaf(y, mode, ns_dtype=ns_dtype, eps=eps),
            nesterov,
        )
        return orth, MuonState(momentum=new_mom)

    def _init_with_lr(params):
        return MuonLRState(count=jnp.zeros((), dtype=jnp.int32), muon=init_fn(params))

    def _update_with_lr(updates, state, params=None):
        orth, new_muon = update_fn(updates, state.muon, params)
        lr = lr_fn(state.count) if callable(lr_fn) else lr_fn
        lr_f = jnp.asarray(lr, dtype=jnp.float32)
        out = jax.tree.map(
            lambda p, o: None if o is None else (-lr_f * (o + weight_decay * p.astype(jnp.float32))),
            params,
            orth,
        )
        return out, MuonLRState(count=state.count + jnp.int32(1), muon=new_muon)

    return optax.GradientTransformation(_init_with_lr, _update_with_lr)


def build_lf0_optimizer(
    lr_schedule,
    optimizer: str = "muon",
    laggard_lr_mult: float = 0.25,
    weight_decay: float = 0.1,
    grad_clip: float = 1.0,
    muon_beta: float = 0.95,
    ns_dtype=jnp.bfloat16,
) -> optax.GradientTransformation:
    """Build exact Muon+AdamW (or AdamW control) with shared global clip and explicit field routing."""
    lag_lr = (lambda s: lr_schedule(s) * laggard_lr_mult) if callable(lr_schedule) else (lr_schedule * laggard_lr_mult)

    def _adamw(lr_fn, wd: float):
        return optax.adamw(learning_rate=lr_fn, b1=0.9, b2=0.95, eps=1e-8, weight_decay=wd)

    if optimizer == "adamw":
        tx_inner = optax.multi_transform(
            {
                "muon_normal": _adamw(lr_schedule, weight_decay),
                "muon_fast_qkv": _adamw(lr_schedule, weight_decay),
                "muon_laggard_qkv": _adamw(lag_lr, weight_decay),
                "muon_laggard_out": _adamw(lag_lr, weight_decay),
                "adamw_normal_wd": _adamw(lr_schedule, weight_decay),
                "adamw_normal_nowd": _adamw(lr_schedule, 0.0),
                "adamw_laggard_wd": _adamw(lag_lr, weight_decay),
                "adamw_laggard_nowd": _adamw(lag_lr, 0.0),
            },
            label_lf0_params,
        )
    elif optimizer == "muon":
        tx_inner = optax.multi_transform(
            {
                "muon_normal": muon_transform(lr_schedule, mode="matrix", beta=muon_beta, weight_decay=weight_decay, ns_dtype=ns_dtype),
                "muon_fast_qkv": muon_transform(lr_schedule, mode="fast_qkv", beta=muon_beta, weight_decay=weight_decay, ns_dtype=ns_dtype),
                "muon_laggard_qkv": muon_transform(lag_lr, mode="laggard_qkv", beta=muon_beta, weight_decay=weight_decay, ns_dtype=ns_dtype),
                "muon_laggard_out": muon_transform(lag_lr, mode="matrix", beta=muon_beta, weight_decay=weight_decay, ns_dtype=ns_dtype),
                "adamw_normal_wd": _adamw(lr_schedule, weight_decay),
                "adamw_normal_nowd": _adamw(lr_schedule, 0.0),
                "adamw_laggard_wd": _adamw(lag_lr, weight_decay),
                "adamw_laggard_nowd": _adamw(lag_lr, 0.0),
            },
            label_lf0_params,
        )
    else:
        raise ValueError(f"unknown optimizer {optimizer!r}; expected 'muon' or 'adamw'")

    return optax.chain(optax.clip_by_global_norm(grad_clip), tx_inner)
