# SPDX-License-Identifier: Apache-2.0
"""Pure-JAX port of LF0 (A0-Pm, A0-Flop, A1, A2-GALEFORCE)."""

from dataclasses import dataclass
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .sparse_attn import nsa_hybrid_sparse_sdpa, quest_block_sparse_sdpa


@dataclass(frozen=True)
class ModelConfig:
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
    attn_mode: str = "dense"
    sparse_block_size: int = 16
    sparse_top_k_blocks: int = 6
    sparse_local_blocks: int = 2
    sparse_sink_blocks: int = 1
    remat: bool | str = True

    def __post_init__(self):
        if self.architecture not in {"A0-Pm", "A0-Flop", "A1", "A2-GALEFORCE"}:
            raise ValueError("unknown architecture")
        if self.attn_mode not in {"dense", "quest_sparse", "nsa_sparse", "nsa_salience"}:
            raise ValueError("unknown attn_mode")
        if not isinstance(self.remat, bool) and self.remat not in {"full", "dots", "core_only", "none"}:
            raise ValueError("remat must be bool or one of {'full', 'dots', 'core_only', 'none'}")
        if (
            self.heads < 1
            or self.d_model < 1
            or self.d_model % self.heads
            or (self.d_model // self.heads) % 2
        ):
            raise ValueError("positive heads dividing d_model with even RoPE head width required")
        if self.gale and self.heads % 4 != 0:
            raise ValueError("A2-GALEFORCE requires heads divisible by 4 (3/4 fast + 1/4 laggard)")
        if min(self.vocab_size, self.d_ff, self.loops, self.skills) < 1:
            raise ValueError("invalid model dimensions")
        if self.n_layers is not None and self.n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        if self.n_layers is not None and self.architecture not in {"A0-Pm", "A0-Flop"}:
            raise ValueError("n_layers applies to A0 only")

    @property
    def recurrent(self) -> bool:
        return self.architecture in {"A1", "A2-GALEFORCE"}

    @property
    def gale(self) -> bool:
        return self.architecture == "A2-GALEFORCE"


class AttentionParams(NamedTuple):
    fast_qkv_w: jax.Array
    fast_out_w: jax.Array
    laggard_qkv_w: jax.Array | None  # [2, 3*dh, d_model]
    laggard_out_w: jax.Array | None  # [d_model, 2*dh]
    laggard_gamma: jax.Array | None  # [2]


class SwiGLUParams(NamedTuple):
    gate_w: jax.Array
    up_w: jax.Array
    down_w: jax.Array
    personality_w: jax.Array | None  # [d_ff, persona_dim]


class BlockParams(NamedTuple):
    attn_norm_w: jax.Array
    mlp_norm_w: jax.Array
    attn: AttentionParams
    mlp: SwiGLUParams


class LF0Params(NamedTuple):
    embedding_w: jax.Array
    head_w: jax.Array
    norm_w: jax.Array
    competence_w: jax.Array
    competence_b: jax.Array
    prelude: tuple[BlockParams, ...]
    core: tuple[BlockParams, ...]
    coda: tuple[BlockParams, ...]
    layers: tuple[BlockParams, ...]
    step_embedding: jax.Array | None
    persona: jax.Array | None
    persona_projection_w: jax.Array | None


class LF0Buffers(NamedTuple):
    skill_mix: jax.Array | None
    utility: jax.Array | None


class ModelOutput(NamedTuple):
    logits: jax.Array
    first_hidden: jax.Array
    activations: jax.Array | None
    head_entropy: jax.Array | None


def _linear(x: jax.Array, weight: jax.Array, bias: jax.Array | None = None) -> jax.Array:
    out = x @ weight.T
    if bias is not None:
        out = out + bias
    return out


def rms_norm(x: jax.Array, weight: jax.Array, eps: float = 1e-6) -> jax.Array:
    x_f32 = x.astype(jnp.float32)
    scale = jax.lax.rsqrt(jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True) + eps)
    return (x_f32 * scale).astype(x.dtype) * weight


def rope(x: jax.Array) -> jax.Array:
    width, length = x.shape[-1], x.shape[-2]
    inv = 10000.0 ** (-jnp.arange(0, width, 2, dtype=jnp.float32) / width)
    angle = jnp.arange(length, dtype=jnp.float32)[:, None] * inv[None, :]
    c = jnp.cos(angle).astype(x.dtype)
    s = jnp.sin(angle).astype(x.dtype)
    a = x[..., ::2]
    b = x[..., 1::2]
    return jnp.stack((a * c - b * s, a * s + b * c), axis=-1).reshape(x.shape)


def rope_bthd(x: jax.Array) -> jax.Array:
    """RoPE directly on [B, T, H, dh] with zero head/time transposes."""
    width, length = x.shape[-1], x.shape[-3]
    inv = 10000.0 ** (-jnp.arange(0, width, 2, dtype=jnp.float32) / width)
    angle = jnp.arange(length, dtype=jnp.float32)[:, None] * inv[None, :]
    c = jnp.cos(angle).astype(x.dtype)[None, :, None, :]
    s = jnp.sin(angle).astype(x.dtype)[None, :, None, :]
    a = x[..., ::2]
    b = x[..., 1::2]
    return jnp.stack((a * c - b * s, a * s + b * c), axis=-1).reshape(x.shape)


def _normalize_remat(remat: bool | str) -> str:
    if isinstance(remat, bool):
        return "full" if remat else "none"
    return remat


def attention_entropy(q: jax.Array, k: jax.Array, chunk: int = 256) -> jax.Array:
    """Chunked stop-gradient diagnostic entropy on [B, H, T, dh] -> [B, H, T]."""
    q_f = jax.lax.stop_gradient(q.astype(jnp.float32))
    k_f = jax.lax.stop_gradient(k.astype(jnp.float32))
    n = q.shape[-2]
    scale = 1.0 / math.sqrt(q.shape[-1])
    keys = jnp.arange(n)
    parts = []
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        scores = jnp.matmul(q_f[..., start:end, :], jnp.swapaxes(k_f, -2, -1)) * scale
        causal = keys[None, :] <= jnp.arange(start, end)[:, None]
        probs = jax.nn.softmax(jnp.where(causal, scores, -jnp.inf), axis=-1)
        ent = -jnp.sum(probs * jnp.log(jnp.maximum(probs, 1e-30)), axis=-1)
        parts.append(ent)
    return jax.lax.stop_gradient(jnp.concatenate(parts, axis=-1))


_SDPA_IMPL_CACHE: dict[str, str | None] = {}
_TPU_SPLASH_CACHE: dict[str, object | None] = {}


def _get_tpu_splash_mha(q_len: int, head_dim: int):
    """Lazily resolve TPU Pallas splash_attention when supported, else None."""
    if jax.default_backend() != "tpu" or head_dim % 128 != 0 or q_len < 512 or q_len % 128 != 0:
        return None
    key = f"{q_len}x{head_dim}"
    if key in _TPU_SPLASH_CACHE:
        return _TPU_SPLASH_CACHE[key]
    try:
        from jax.experimental.pallas.ops.tpu.splash_attention import (
            splash_attention_kernel,
            splash_attention_mask,
        )

        mask = splash_attention_mask.CausalMask(shape=(q_len, q_len))
        _TPU_SPLASH_CACHE[key] = (splash_attention_kernel, mask)
    except Exception:
        _TPU_SPLASH_CACHE[key] = None
    return _TPU_SPLASH_CACHE[key]


def _sdpa_impl() -> str | None:
    backend = jax.default_backend()
    if backend != "gpu":
        return None
    if backend not in _SDPA_IMPL_CACHE:
        kind = str(jax.devices()[0].device_kind).lower() if jax.devices() else ""
        is_rocm = any(
            k in kind
            for k in ("mi300", "mi325", "mi355", "amd", "instinct", "gfx9")
        )
        ampere_plus = (not is_rocm) and any(
            k in kind
            for k in (
                "h100", "h200", "gh200", "b200", "gb200", "a100", "a40", "a6000",
                "a30", "a16", "a10", "a2", "l4", "l40", "rtx 30", "rtx 40", "rtx 50",
                "rtx pro", "ada", "hopper", "blackwell",
            )
        )
        _SDPA_IMPL_CACHE[backend] = "cudnn" if ampere_plus else "xla"
    return _SDPA_IMPL_CACHE[backend]


def _causal_sdpa_bthd(q_t: jax.Array, k_t: jax.Array, v_t: jax.Array) -> jax.Array:
    """Fused causal SDPA directly on [B, T, H, dh] -> [B, T, H, dh] (zero transposes)."""
    if q_t.dtype in (jnp.bfloat16, jnp.float16):
        splash = _get_tpu_splash_mha(q_t.shape[1], q_t.shape[3])
        if splash is not None:
            splash_mod, mask = splash
            multi_mask = splash_mod.MultiHeadMask([mask] * q_t.shape[2])
            fn = splash_mod.make_splash_mha(multi_mask, head_shards=1, q_seq_shards=1)
            q_h = jnp.transpose(q_t, (0, 2, 1, 3))
            k_h = jnp.transpose(k_t, (0, 2, 1, 3))
            v_h = jnp.transpose(v_t, (0, 2, 1, 3))
            out_h = jax.vmap(fn)(q_h, k_h, v_h)
            return jnp.transpose(out_h, (0, 2, 1, 3))
        if hasattr(jax.nn, "dot_product_attention"):
            return jax.nn.dot_product_attention(q_t, k_t, v_t, is_causal=True, implementation=_sdpa_impl())
    q = jnp.transpose(q_t, (0, 2, 1, 3))
    k = jnp.transpose(k_t, (0, 2, 1, 3))
    v = jnp.transpose(v_t, (0, 2, 1, 3))
    dh = q.shape[-1]
    scale = 1.0 / math.sqrt(dh)
    scores = jnp.matmul(q, jnp.swapaxes(k, -2, -1)) * jnp.asarray(scale, dtype=q.dtype)
    t = q.shape[-2]
    idx = jnp.arange(t)
    mask = idx[None, :] <= idx[:, None]
    weights = jax.nn.softmax(jnp.where(mask, scores.astype(jnp.float32), -jnp.inf), axis=-1)
    return jnp.transpose(jnp.matmul(weights.astype(v.dtype), v), (0, 2, 1, 3))


def _causal_sdpa_bthd_with_entropy(
    q_t: jax.Array, k_t: jax.Array, v_t: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Single-pass causal SDPA + stop-gradient entropy without jnp.log (uses logsumexp)."""
    q = jnp.transpose(q_t, (0, 2, 1, 3))
    k = jnp.transpose(k_t, (0, 2, 1, 3))
    v = jnp.transpose(v_t, (0, 2, 1, 3))
    dh = q.shape[-1]
    scale = 1.0 / math.sqrt(dh)
    scores = jnp.matmul(q, jnp.swapaxes(k, -2, -1), preferred_element_type=jnp.float32) * scale
    t = q.shape[-2]
    idx = jnp.arange(t)
    mask = idx[None, :] <= idx[:, None]
    masked = jnp.where(mask, scores, -jnp.inf)
    lse = jax.nn.logsumexp(masked, axis=-1, keepdims=True)
    log_w = masked - lse
    weights = jnp.exp(log_w)
    out = jnp.matmul(weights.astype(v.dtype), v)
    safe_log_w = jnp.where(mask, log_w, 0.0)
    ent = jax.lax.stop_gradient(-jnp.sum(weights * safe_log_w, axis=-1))
    return jnp.transpose(out, (0, 2, 1, 3)), ent


def _causal_sdpa(q: jax.Array, k: jax.Array, v: jax.Array) -> jax.Array:
    # Expects [B, H, T, dh], returns [B, H, T, dh].
    if q.dtype in (jnp.bfloat16, jnp.float16) and hasattr(jax.nn, "dot_product_attention"):
        q_t = jnp.transpose(q, (0, 2, 1, 3))
        k_t = jnp.transpose(k, (0, 2, 1, 3))
        v_t = jnp.transpose(v, (0, 2, 1, 3))
        out_t = _causal_sdpa_bthd(q_t, k_t, v_t)
        return jnp.transpose(out_t, (0, 2, 1, 3))
    dh = q.shape[-1]
    scale = 1.0 / math.sqrt(dh)
    scores = jnp.matmul(q, jnp.swapaxes(k, -2, -1)) * jnp.asarray(scale, dtype=q.dtype)
    t = q.shape[-2]
    idx = jnp.arange(t)
    mask = idx[None, :] <= idx[:, None]
    weights = jax.nn.softmax(jnp.where(mask, scores.astype(jnp.float32), -jnp.inf), axis=-1)
    return jnp.matmul(weights.astype(v.dtype), v)


def _causal_sdpa_with_entropy(q: jax.Array, k: jax.Array, v: jax.Array) -> tuple[jax.Array, jax.Array]:
    # Single-pass causal SDPA + stop-gradient Shannon entropy (1x Q@K^T beats 2x Q@K^T on T4/TPU).
    dh = q.shape[-1]
    scale = 1.0 / math.sqrt(dh)
    scores = jnp.matmul(q, jnp.swapaxes(k, -2, -1), preferred_element_type=jnp.float32) * scale
    t = q.shape[-2]
    idx = jnp.arange(t)
    mask = idx[None, :] <= idx[:, None]
    weights = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf), axis=-1)
    out = jnp.matmul(weights.astype(v.dtype), v)
    ent = jax.lax.stop_gradient(-jnp.sum(weights * jnp.log(jnp.maximum(weights, 1e-30)), axis=-1))
    return out, ent


def _run_sdpa(
    q: jax.Array, k: jax.Array, v: jax.Array, cfg: ModelConfig, need_entropy: bool
) -> tuple[jax.Array, jax.Array | None]:
    if cfg.attn_mode == "quest_sparse":
        return quest_block_sparse_sdpa(
            q,
            k,
            v,
            block_size=cfg.sparse_block_size,
            top_k_blocks=cfg.sparse_top_k_blocks,
            local_blocks=cfg.sparse_local_blocks,
            sink_blocks=cfg.sparse_sink_blocks,
            return_entropy=need_entropy,
        )
    if cfg.attn_mode in {"nsa_sparse", "nsa_salience"}:
        return nsa_hybrid_sparse_sdpa(
            q,
            k,
            v,
            block_size=cfg.sparse_block_size,
            top_k_blocks=cfg.sparse_top_k_blocks,
            local_blocks=cfg.sparse_local_blocks,
            sink_blocks=cfg.sparse_sink_blocks,
            compression="mean" if cfg.attn_mode == "nsa_sparse" else "salience",
            return_entropy=need_entropy,
        )
    if need_entropy:
        return _causal_sdpa_with_entropy(q, k, v)
    return _causal_sdpa(q, k, v), None


def _head_split(cfg: ModelConfig, gale: bool) -> tuple[int, int]:
    """Return (fast_heads, laggard_heads) for a block given its gale flag."""
    n_lag = (cfg.heads // 4) if gale else 0
    return cfg.heads - n_lag, n_lag


def attention_forward(
    p: AttentionParams,
    x: jax.Array,
    cfg: ModelConfig,
    gale: bool,
    state: tuple[jax.Array, jax.Array] | None = None,
    diagnostics: bool = False,
    need_lag_entropy: bool = True,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array] | None, jax.Array | None]:
    batch, length, _ = x.shape
    dh = cfg.d_model // cfg.heads
    fast_heads, n_lag = _head_split(cfg, gale)

    qkv = _linear(x, p.fast_qkv_w).reshape(batch, length, 3, fast_heads, dh)
    if cfg.attn_mode == "dense":
        q_t, k_t, v_t = rope_bthd(qkv[:, :, 0]), rope_bthd(qkv[:, :, 1]), qkv[:, :, 2]
        if diagnostics:
            fast_t, entropy = _causal_sdpa_bthd_with_entropy(q_t, k_t, v_t)
        else:
            fast_t = _causal_sdpa_bthd(q_t, k_t, v_t)
            entropy = None
        output = _linear(fast_t.reshape(batch, length, -1), p.fast_out_w)
    else:
        qkv_t = jnp.transpose(qkv, (2, 0, 3, 1, 4))
        q, k, v = rope(qkv_t[0]), rope(qkv_t[1]), qkv_t[2]
        fast_res, entropy = _run_sdpa(q, k, v, cfg, need_entropy=diagnostics)
        output = _linear(jnp.transpose(fast_res, (0, 2, 1, 3)).reshape(batch, length, -1), p.fast_out_w)

    if not gale:
        return output, None, entropy

    assert p.laggard_qkv_w is not None and p.laggard_out_w is not None and p.laggard_gamma is not None
    if state is None:
        traces = jnp.broadcast_to(x[None, ...], (n_lag, batch, length, cfg.d_model))
    else:
        prev_traces, prev_entropy = state
        # prev_entropy: [B, n_lag, T] -> [n_lag, B, T, 1]
        gamma = p.laggard_gamma[:, None, None]
        pe = jnp.transpose(prev_entropy, (1, 0, 2))
        alpha = jax.nn.sigmoid(gamma * (pe - cfg.entropy_threshold)).astype(x.dtype)[..., None]
        one = jnp.asarray(1.0, dtype=x.dtype)
        traces = (one - alpha) * prev_traces.astype(x.dtype) + alpha * x[None, ...]

    # Batched projection and single H=n_lag SDPA across all laggard heads.
    lqkv = jnp.einsum("hbtd,hqd->hbtq", traces, p.laggard_qkv_w).reshape(n_lag, batch, length, 3, dh)
    if cfg.attn_mode == "dense":
        lq_t = rope_bthd(jnp.transpose(lqkv[:, :, :, 0], (1, 2, 0, 3)))
        lk_t = rope_bthd(jnp.transpose(lqkv[:, :, :, 1], (1, 2, 0, 3)))
        lv_t = jnp.transpose(lqkv[:, :, :, 2], (1, 2, 0, 3))
        if need_lag_entropy:
            lag_t, lag_entropy = _causal_sdpa_bthd_with_entropy(lq_t, lk_t, lv_t)
            next_state = (traces, lag_entropy)
        else:
            lag_t = _causal_sdpa_bthd(lq_t, lk_t, lv_t)
            lag_entropy = None
            next_state = None
        output = output + _linear(lag_t.reshape(batch, length, -1), p.laggard_out_w)
    else:
        lqkv_t = jnp.transpose(lqkv, (3, 1, 0, 2, 4))  # [3, B, 2, T, dh]
        lq, lk, lv = rope(lqkv_t[0]), rope(lqkv_t[1]), lqkv_t[2]
        lag_out, lag_entropy = _run_sdpa(lq, lk, lv, cfg, need_entropy=need_lag_entropy)
        lag_res = jnp.transpose(lag_out, (0, 2, 1, 3)).reshape(batch, length, -1)
        output = output + _linear(lag_res, p.laggard_out_w)
        next_state = (traces, lag_entropy) if (need_lag_entropy and lag_entropy is not None) else None

    full_entropy = (
        jnp.concatenate((entropy, lag_entropy), axis=1)
        if (diagnostics and entropy is not None and lag_entropy is not None)
        else None
    )
    return output, next_state, full_entropy


def swiglu_forward(
    p: SwiGLUParams, x: jax.Array, persona: jax.Array | None = None, return_act: bool = False
) -> tuple[jax.Array, jax.Array | None]:
    gu_w = jnp.concatenate((p.gate_w, p.up_w), axis=0)
    gu = _linear(x, gu_w)
    gate, up = jnp.split(gu, 2, axis=-1)
    activation = jax.nn.silu(gate) * up
    if p.personality_w is not None and persona is not None:
        one = jnp.asarray(1.0, dtype=activation.dtype)
        coeff = jnp.asarray(0.2, dtype=activation.dtype)
        activation = activation * (
            one + coeff * jnp.tanh(_linear(persona, p.personality_w)).astype(activation.dtype)
        )
    act_out = jax.lax.stop_gradient(jnp.abs(activation)) if return_act else None
    return _linear(activation, p.down_w), act_out


def block_forward(
    p: BlockParams,
    x: jax.Array,
    cfg: ModelConfig,
    gale: bool,
    state: tuple[jax.Array, jax.Array] | None = None,
    persona: jax.Array | None = None,
    diagnostics: bool = False,
    need_lag_entropy: bool = True,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array] | None, jax.Array | None, jax.Array | None]:
    attn_out, next_state, entropy = attention_forward(
        p.attn,
        rms_norm(x, p.attn_norm_w),
        cfg,
        gale,
        state=state,
        diagnostics=diagnostics,
        need_lag_entropy=need_lag_entropy,
    )
    x = x + attn_out
    mlp_out, activations = swiglu_forward(
        p.mlp, rms_norm(x, p.mlp_norm_w), persona=persona, return_act=(gale and diagnostics)
    )
    return x + mlp_out, next_state, entropy, activations


def _make_block_runner(remat_mode: str):
    if remat_mode == "full":
        return jax.checkpoint(block_forward, static_argnums=(2, 3, 6, 7))
    if remat_mode == "dots":
        pol = jax.checkpoint_policies.dots_with_no_batch_dims_saveable
        return jax.checkpoint(block_forward, policy=pol, static_argnums=(2, 3, 6, 7))
    return block_forward


def forward(
    params: LF0Params,
    buffers: LF0Buffers,
    tokens: jax.Array,
    cfg: ModelConfig,
    max_depth: int | None = None,
    all_exits: bool = True,
    diagnostics: bool = False,
    return_hidden: bool = False,
    sample_early_exit: jax.Array | None = None,
) -> ModelOutput:
    remat_mode = _normalize_remat(cfg.remat)
    if cfg.attn_mode != "dense" and remat_mode == "none":
        remat_mode = "full"
    core_runner = _make_block_runner("full" if remat_mode == "core_only" else remat_mode)
    edge_runner = block_forward if remat_mode in {"core_only", "none"} else core_runner

    x = params.embedding_w[tokens]
    if not cfg.recurrent:
        for layer in params.layers:
            x, _, _, _ = core_runner(layer, x, cfg, False, None, None, diagnostics, False)
        normed = rms_norm(x, params.norm_w)
        out = normed if return_hidden else _linear(normed, params.head_w)
        return ModelOutput(out[None, ...], x, None, None)

    depth = cfg.loops if max_depth is None else max_depth
    if not 1 <= depth <= cfg.loops:
        raise ValueError("invalid loop depth")

    for layer in params.prelude:
        x, _, _, _ = edge_runner(layer, x, cfg, False, None, None, diagnostics, False)

    persona = None
    if cfg.gale:
        assert params.persona is not None and params.persona_projection_w is not None and buffers.skill_mix is not None
        persona = params.persona + _linear(buffers.skill_mix, params.persona_projection_w)

    def _run_pass(x_in, states_in, k_idx, is_last: bool):
        x_cur = x_in + params.step_embedding[k_idx]
        next_states = []
        pass_entropies = []
        pass_act = None
        need_le = diagnostics or (not is_last)
        for j, layer in enumerate(params.core):
            st_j = None if states_in is None else states_in[j]
            x_cur, nxt_j, ent_j, act_j = core_runner(
                layer, x_cur, cfg, cfg.gale, st_j, persona, diagnostics, need_le
            )
            if nxt_j is not None:
                next_states.append(nxt_j)
            if cfg.gale and diagnostics and act_j is not None:
                pass_act = act_j if pass_act is None else pass_act + act_j
            if ent_j is not None:
                pass_entropies.append(jnp.mean(ent_j, axis=(0, 2)))
        states_out = tuple(next_states) if next_states else None
        ent_out = jnp.stack(pass_entropies, axis=0) if pass_entropies else None
        return x_cur, states_out, ent_out, pass_act

    def _decode_coda(h):
        for layer in params.coda:
            h, _, _, _ = edge_runner(layer, h, cfg, False, None, None, diagnostics, False)
        normed = rms_norm(h, params.norm_w)
        return normed if return_hidden else _linear(normed, params.head_w)

    # Unroll depth passes so XLA specializes k=0 (no prev state) and k=depth-1 (no laggard entropy).
    states = None
    core_hiddens = []
    ent_list = []
    act_sum = None
    for k in range(depth):
        x, states, ent_k, act_k = _run_pass(x, states, k, is_last=(k == depth - 1))
        core_hiddens.append(x)
        if ent_k is not None:
            ent_list.append(ent_k)
        if cfg.gale and act_k is not None:
            act_sum = act_k if act_sum is None else act_sum + act_k

    first_hidden = core_hiddens[0]
    if sample_early_exit is not None and depth > 1 and all_exits:
        early_stack = jnp.stack(core_hiddens[:-1], axis=0)
        h_early = early_stack[sample_early_exit]
        logits = jnp.stack([_decode_coda(h_early), _decode_coda(core_hiddens[-1])], axis=0)
    elif all_exits:
        logits = jnp.stack([_decode_coda(h) for h in core_hiddens], axis=0)
    else:
        logits = _decode_coda(core_hiddens[-1])[None, ...]

    head_entropy = jnp.mean(jnp.stack(ent_list, axis=0), axis=1) if ent_list else None
    mean_act = (act_sum / (depth * len(params.core))) if (cfg.gale and act_sum is not None) else None
    return ModelOutput(logits, first_hidden, mean_act, head_entropy)


def forecast(params: LF0Params, output: ModelOutput, prompt_lengths: jax.Array) -> jax.Array:
    rows = jnp.arange(len(prompt_lengths))
    hidden = output.first_hidden[rows, prompt_lengths - 1]
    return jnp.squeeze(_linear(hidden, params.competence_w, params.competence_b), axis=-1)


def _init_linear(key: jax.Array, in_dim: int, out_dim: int, dtype) -> jax.Array:
    limit = 1.0 / math.sqrt(in_dim)
    return jax.random.uniform(key, (out_dim, in_dim), dtype=dtype, minval=-limit, maxval=limit)


def _init_block(key: jax.Array, cfg: ModelConfig, gale: bool, dtype) -> BlockParams:
    keys = jax.random.split(key, 10)
    dh = cfg.d_model // cfg.heads
    fast_heads, n_lag = _head_split(cfg, gale)
    if gale:
        lag_keys = [keys[2], keys[3]]
        if n_lag > 2:
            lag_keys.extend(list(jax.random.split(keys[8], n_lag - 2)))
        lag_qkv = jnp.stack([_init_linear(lag_keys[i], cfg.d_model, 3 * dh, dtype) for i in range(n_lag)], axis=0)
    else:
        lag_qkv = None
    attn = AttentionParams(
        fast_qkv_w=_init_linear(keys[0], cfg.d_model, 3 * fast_heads * dh, dtype),
        fast_out_w=_init_linear(keys[1], fast_heads * dh, cfg.d_model, dtype),
        laggard_qkv_w=lag_qkv,
        laggard_out_w=_init_linear(keys[4], n_lag * dh, cfg.d_model, dtype) if gale else None,
        laggard_gamma=jnp.ones((n_lag,), dtype=dtype) if gale else None,
    )
    mlp = SwiGLUParams(
        gate_w=_init_linear(keys[5], cfg.d_model, cfg.d_ff, dtype),
        up_w=_init_linear(keys[6], cfg.d_model, cfg.d_ff, dtype),
        down_w=_init_linear(keys[7], cfg.d_ff, cfg.d_model, dtype),
        personality_w=jnp.zeros((cfg.d_ff, cfg.persona_dim), dtype=dtype) if gale else None,
    )
    return BlockParams(
        attn_norm_w=jnp.ones((cfg.d_model,), dtype=dtype),
        mlp_norm_w=jnp.ones((cfg.d_model,), dtype=dtype),
        attn=attn,
        mlp=mlp,
    )


def init_params(key: jax.Array, cfg: ModelConfig, dtype=jnp.float32) -> tuple[LF0Params, LF0Buffers]:
    keys = jax.random.split(key, 24)
    emb = jax.random.normal(keys[0], (cfg.vocab_size, cfg.d_model), dtype=dtype)
    head = _init_linear(keys[1], cfg.d_model, cfg.vocab_size, dtype)
    norm_w = jnp.ones((cfg.d_model,), dtype=dtype)
    comp_w = _init_linear(keys[2], cfg.d_model, 1, dtype)
    comp_b = jnp.zeros((1,), dtype=dtype)

    if cfg.recurrent:
        prelude = tuple(_init_block(keys[3 + i], cfg, False, dtype) for i in range(2))
        core = tuple(_init_block(keys[5 + i], cfg, cfg.gale, dtype) for i in range(4))
        coda = tuple(_init_block(keys[9 + i], cfg, False, dtype) for i in range(2))
        layers = ()
        step_emb = jax.random.normal(keys[11], (cfg.loops, cfg.d_model), dtype=dtype) * 0.02
    else:
        depth = cfg.n_layers or (12 if cfg.architecture == "A0-Pm" else 20)
        l_keys = jax.random.split(keys[12], depth)
        prelude, core, coda, step_emb = (), (), (), None
        layers = tuple(_init_block(l_keys[i], cfg, False, dtype) for i in range(depth))

    if cfg.gale:
        persona = jax.random.normal(keys[13], (cfg.persona_dim,), dtype=dtype) * 0.02
        persona_proj = _init_linear(keys[14], cfg.skills, cfg.persona_dim, dtype)
        buffers = LF0Buffers(
            skill_mix=jnp.full((cfg.skills,), 1.0 / cfg.skills, dtype=dtype),
            utility=jnp.zeros((cfg.d_ff, cfg.skills), dtype=dtype),
        )
    else:
        persona, persona_proj = None, None
        buffers = LF0Buffers(skill_mix=None, utility=None)

    params = LF0Params(
        embedding_w=emb,
        head_w=head,
        norm_w=norm_w,
        competence_w=comp_w,
        competence_b=comp_b,
        prelude=prelude,
        core=core,
        coda=coda,
        layers=layers,
        step_embedding=step_emb,
        persona=persona,
        persona_projection_w=persona_proj,
    )
    return params, buffers


def _arr(sd: dict, key: str, dtype) -> jax.Array:
    v = sd[key]
    if hasattr(v, "detach"):
        v = v.detach().cpu().numpy()
    return jnp.asarray(v, dtype=dtype)


def _block_from_sd(sd: dict, prefix: str, gale: bool, dtype, cfg: ModelConfig | None = None) -> BlockParams:
    if cfg is not None:
        fast_heads, n_lag = _head_split(cfg, gale)
        dh = cfg.d_model // cfg.heads
    else:
        fast_heads, n_lag, dh = (6 if gale else 8), (2 if gale else 0), None

    fast_qkv_w = _arr(sd, f"{prefix}.attn.fast_qkv.weight", dtype)
    fast_out_w = _arr(sd, f"{prefix}.attn.fast_out.weight", dtype)
    if cfg is not None and dh is not None:
        if fast_qkv_w.shape != (3 * fast_heads * dh, cfg.d_model):
            raise ValueError(f"{prefix}.attn.fast_qkv.weight shape {fast_qkv_w.shape} != {(3 * fast_heads * dh, cfg.d_model)}")
        if fast_out_w.shape != (cfg.d_model, fast_heads * dh):
            raise ValueError(f"{prefix}.attn.fast_out.weight shape {fast_out_w.shape} != {(cfg.d_model, fast_heads * dh)}")

    if gale:
        expected_lag_keys = {f"{prefix}.attn.laggard_qkv.{i}.weight" for i in range(n_lag)}
        found_lag_keys = {k for k in sd if k.startswith(f"{prefix}.attn.laggard_qkv.") and k.endswith(".weight")}
        if found_lag_keys != expected_lag_keys:
            raise ValueError(f"{prefix} laggard_qkv keys mismatch: found={sorted(found_lag_keys)}, expected={sorted(expected_lag_keys)}")
        lag_qkv_w = jnp.stack([_arr(sd, f"{prefix}.attn.laggard_qkv.{i}.weight", dtype) for i in range(n_lag)], axis=0)
        lag_out_w = _arr(sd, f"{prefix}.attn.laggard_out.weight", dtype)
        lag_gamma = _arr(sd, f"{prefix}.attn.laggard_gamma", dtype)
        if cfg is not None and dh is not None:
            if lag_qkv_w.shape != (n_lag, 3 * dh, cfg.d_model):
                raise ValueError(f"{prefix}.attn.laggard_qkv shape {lag_qkv_w.shape} != {(n_lag, 3 * dh, cfg.d_model)}")
            if lag_out_w.shape != (cfg.d_model, n_lag * dh):
                raise ValueError(f"{prefix}.attn.laggard_out.weight shape {lag_out_w.shape} != {(cfg.d_model, n_lag * dh)}")
            if lag_gamma.shape != (n_lag,):
                raise ValueError(f"{prefix}.attn.laggard_gamma shape {lag_gamma.shape} != {(n_lag,)}")
    else:
        lag_qkv_w = None
        lag_out_w = None
        lag_gamma = None

    attn = AttentionParams(
        fast_qkv_w=fast_qkv_w,
        fast_out_w=fast_out_w,
        laggard_qkv_w=lag_qkv_w,
        laggard_out_w=lag_out_w,
        laggard_gamma=lag_gamma,
    )
    mlp = SwiGLUParams(
        gate_w=_arr(sd, f"{prefix}.mlp.gate.weight", dtype),
        up_w=_arr(sd, f"{prefix}.mlp.up.weight", dtype),
        down_w=_arr(sd, f"{prefix}.mlp.down.weight", dtype),
        personality_w=_arr(sd, f"{prefix}.mlp.personality.weight", dtype) if gale else None,
    )
    return BlockParams(
        attn_norm_w=_arr(sd, f"{prefix}.attn_norm.weight", dtype),
        mlp_norm_w=_arr(sd, f"{prefix}.mlp_norm.weight", dtype),
        attn=attn,
        mlp=mlp,
    )


def from_pytorch_state_dict(
    sd: dict, cfg: ModelConfig, dtype=jnp.float32
) -> tuple[LF0Params, LF0Buffers]:
    prelude = tuple(_block_from_sd(sd, f"prelude.{i}", False, dtype, cfg) for i in range(2)) if cfg.recurrent else ()
    core = tuple(_block_from_sd(sd, f"core.{i}", cfg.gale, dtype, cfg) for i in range(4)) if cfg.recurrent else ()
    coda = tuple(_block_from_sd(sd, f"coda.{i}", False, dtype, cfg) for i in range(2)) if cfg.recurrent else ()
    depth = 0 if cfg.recurrent else (cfg.n_layers or (12 if cfg.architecture == "A0-Pm" else 20))
    layers = tuple(_block_from_sd(sd, f"layers.{i}", False, dtype, cfg) for i in range(depth))

    params = LF0Params(
        embedding_w=_arr(sd, "embedding.weight", dtype),
        head_w=_arr(sd, "head.weight", dtype),
        norm_w=_arr(sd, "norm.weight", dtype),
        competence_w=_arr(sd, "competence.weight", dtype),
        competence_b=_arr(sd, "competence.bias", dtype),
        prelude=prelude,
        core=core,
        coda=coda,
        layers=layers,
        step_embedding=_arr(sd, "step_embedding", dtype) if cfg.recurrent else None,
        persona=_arr(sd, "persona", dtype) if cfg.gale else None,
        persona_projection_w=_arr(sd, "persona_projection.weight", dtype) if cfg.gale else None,
    )
    buffers = LF0Buffers(
        skill_mix=_arr(sd, "skill_mix", dtype) if cfg.gale else None,
        utility=_arr(sd, "utility", dtype) if cfg.gale else None,
    )
    return params, buffers


def _block_to_sd(block: BlockParams, prefix: str, out: dict[str, np.ndarray]):
    out[f"{prefix}.attn_norm.weight"] = np.asarray(block.attn_norm_w)
    out[f"{prefix}.mlp_norm.weight"] = np.asarray(block.mlp_norm_w)
    out[f"{prefix}.attn.fast_qkv.weight"] = np.asarray(block.attn.fast_qkv_w)
    out[f"{prefix}.attn.fast_out.weight"] = np.asarray(block.attn.fast_out_w)
    if block.attn.laggard_qkv_w is not None:
        for i in range(block.attn.laggard_qkv_w.shape[0]):
            out[f"{prefix}.attn.laggard_qkv.{i}.weight"] = np.asarray(block.attn.laggard_qkv_w[i])
        out[f"{prefix}.attn.laggard_out.weight"] = np.asarray(block.attn.laggard_out_w)
        out[f"{prefix}.attn.laggard_gamma"] = np.asarray(block.attn.laggard_gamma)
    out[f"{prefix}.mlp.gate.weight"] = np.asarray(block.mlp.gate_w)
    out[f"{prefix}.mlp.up.weight"] = np.asarray(block.mlp.up_w)
    out[f"{prefix}.mlp.down.weight"] = np.asarray(block.mlp.down_w)
    if block.mlp.personality_w is not None:
        out[f"{prefix}.mlp.personality.weight"] = np.asarray(block.mlp.personality_w)


def to_numpy_state_dict(
    params: LF0Params, buffers: LF0Buffers | None = None
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {
        "embedding.weight": np.asarray(params.embedding_w),
        "head.weight": np.asarray(params.head_w),
        "norm.weight": np.asarray(params.norm_w),
        "competence.weight": np.asarray(params.competence_w),
        "competence.bias": np.asarray(params.competence_b),
    }
    for i, b in enumerate(params.prelude):
        _block_to_sd(b, f"prelude.{i}", out)
    for i, b in enumerate(params.core):
        _block_to_sd(b, f"core.{i}", out)
    for i, b in enumerate(params.coda):
        _block_to_sd(b, f"coda.{i}", out)
    for i, b in enumerate(params.layers):
        _block_to_sd(b, f"layers.{i}", out)
    if params.step_embedding is not None:
        out["step_embedding"] = np.asarray(params.step_embedding)
    if params.persona is not None:
        out["persona"] = np.asarray(params.persona)
    if params.persona_projection_w is not None:
        out["persona_projection.weight"] = np.asarray(params.persona_projection_w)
    if buffers is not None:
        if buffers.skill_mix is not None:
            out["skill_mix"] = np.asarray(buffers.skill_mix)
        if buffers.utility is not None:
            out["utility"] = np.asarray(buffers.utility)
    return out
