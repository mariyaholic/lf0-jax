# SPDX-License-Identifier: Apache-2.0
"""Lightweight pure-JAX LF0 port and .lfbin exporter."""

from .export_lfbin import read_lfbin, write_lfbin
from .growth import family_weighted_head_entropy, grow_width
from .model import (
    LF0Buffers,
    LF0Params,
    ModelConfig,
    ModelOutput,
    forecast,
    forward,
    from_pytorch_state_dict,
    init_params,
    to_numpy_state_dict,
)
from .optim import (
    build_lf0_optimizer,
    count_optimizer_params,
    label_lf0_params,
    muon_transform,
    newton_schulz5,
)
from .signals import (
    SignalResult,
    chunked_head_trajectory_loss,
    competence_loss,
    first_error_loss,
    geometric_prior,
    kl_divergence,
    rank_weights_masked,
    token_losses,
    trajectory_loss,
)
from .sparse_attn import nsa_hybrid_sparse_sdpa, quest_block_sparse_sdpa

__all__ = [
    "LF0Buffers",
    "LF0Params",
    "ModelConfig",
    "ModelOutput",
    "SignalResult",
    "build_lf0_optimizer",
    "chunked_head_trajectory_loss",
    "competence_loss",
    "count_optimizer_params",
    "family_weighted_head_entropy",
    "first_error_loss",
    "forecast",
    "forward",
    "from_pytorch_state_dict",
    "geometric_prior",
    "grow_width",
    "init_params",
    "kl_divergence",
    "label_lf0_params",
    "muon_transform",
    "newton_schulz5",
    "nsa_hybrid_sparse_sdpa",
    "quest_block_sparse_sdpa",
    "rank_weights_masked",
    "read_lfbin",
    "to_numpy_state_dict",
    "token_losses",
    "trajectory_loss",
    "write_lfbin",
]
