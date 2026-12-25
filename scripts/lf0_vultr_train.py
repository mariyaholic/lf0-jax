# SPDX-License-Identifier: Apache-2.0
"""Headless multi-GPU/TPU JAX trainer for lf0 A2-GALEFORCE (1C 99.4M / 1A 159.8M).

Supports NVIDIA (T4, A16, L4, A40, L40S, A100, H100, GH200, H200, B200), AMD Instinct
(MI300X, MI325X, MI355X via XLA ROCm backend), and Google TPUs (v5e-1, v5e-8, v6e-1).

Features:
- Direct private Hugging Face v2 corpus loading (hf:// paths, parallel download, size + optional SHA-256 verification)
- Stratified token-proportional v2/decay sampling (zero C3 drift on final WSD decay)
- Hardware-aware VRAM-tiered AUTO_TUNE sweep (full, core_only, dots, none; chunk_size 512/1024; pd up to 64)
- Persistent XLA compilation cache, pre-import NVIDIA XLA flags, cast-once-per-step bf16/fp16 grads, ga=1 fast path
- 2-deep background AsyncBatchPrefetcher with deterministic stop/reset around C3 updates
- Budget/hour hard stops, SIGTERM/SIGINT graceful checkpointing, and periodic Modal volume sync
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

DEFAULT_HF_REPO = "ayamarsh/lf0-v2-corpus"
DEFAULT_HF_CKPT_REPO = "ayamarsh/lf0-1c-checkpoints"

MODEL_SPECS = {
    "1C": {"d_model": 768, "d_ff": 2304, "heads": 12, "default_seed": "anchor_grow1c_768_step0"},
    "1A": {"d_model": 1024, "d_ff": 3072, "heads": 16, "default_seed": "anchor_grow1a_1024_step0"},
}

STAGE_PRESETS = {
    "grow1c_pilot": {
        "model_size": "1C",
        "corpus": "v1",
        "seq_len": 2048,
        "lr_start": 3e-5,
        "lr_end": 3e-5,
        "warmup_steps": 200,
        "target_tokens": 131_072_000,
        "laggard_lr_mult": 0.25,
        "weight_decay": 0.1,
        "use_c3": True,
        "stratified_decay": False,
        "stochastic_2exit": False,
        "signal": "S0-Mono",
    },
    "grow1c_train": {
        "model_size": "1C",
        "corpus": "v2_plateau",
        "seq_len": 2048,
        "lr_start": 1.5e-4,
        "lr_end": 1.5e-4,
        "warmup_steps": 150,
        "target_tokens": 4_000_000_000,
        "laggard_lr_mult": 0.25,
        "weight_decay": 0.1,
        "use_c3": True,
        "stratified_decay": False,
        "stochastic_2exit": True,
        "signal": "S0-Mono",
    },
    "grow1c_decay": {
        "model_size": "1C",
        "corpus": "v2_decay",
        "seq_len": 2048,
        "lr_start": 1.5e-4,
        "lr_end": 1.5e-5,
        "warmup_steps": 50,
        "target_tokens": 500_000_000,
        "laggard_lr_mult": 0.25,
        "weight_decay": 0.1,
        "use_c3": False,
        "stratified_decay": True,
        "stochastic_2exit": True,
        "signal": "S0-Mono",
    },
    "grow1a_train": {
        "model_size": "1A",
        "corpus": "v2_plateau",
        "seq_len": 2048,
        "lr_start": 1e-4,
        "lr_end": 1e-4,
        "warmup_steps": 200,
        "target_tokens": 8_000_000_000,
        "laggard_lr_mult": 0.25,
        "weight_decay": 0.1,
        "use_c3": True,
        "stratified_decay": False,
        "stochastic_2exit": True,
        "signal": "S0-Mono",
    },
    "grow1a_decay": {
        "model_size": "1A",
        "corpus": "v2_decay",
        "seq_len": 2048,
        "lr_start": 1e-4,
        "lr_end": 1e-5,
        "warmup_steps": 50,
        "target_tokens": 1_000_000_000,
        "laggard_lr_mult": 0.25,
        "weight_decay": 0.1,
        "use_c3": False,
        "stratified_decay": True,
        "stochastic_2exit": True,
        "signal": "S0-Mono",
    },
}

_NVIDIA_XLA_FLAGS = (
    "--xla_gpu_enable_latency_hiding_scheduler=true",
    "--xla_gpu_triton_gemm_any=true",
    "--xla_gpu_enable_pipelined_all_gather=true",
    "--xla_gpu_enable_pipelined_reduce_scatter=true",
    "--xla_gpu_enable_pipelined_all_reduce=true",
)

_ROCM_KEYS = ("mi300", "mi325", "mi355", "amd", "instinct", "gfx9")
_AMPERE_PLUS_KEYS = (
    "h100", "h200", "gh200", "b200", "gb200", "a100", "a40", "a6000",
    "a30", "a16", "a10", "a2", "l4", "l40", "rtx 30", "rtx 40", "rtx 50",
    "rtx pro", "ada", "hopper", "blackwell",
)


def _clean_net_env() -> dict[str, str]:
    env = dict(os.environ)
    for k in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "http_proxy",
        "https_proxy",
        "SSL_CERT_FILE",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
    ):
        env.pop(k, None)
    return env


def _configure_xla_env(work_dir: Path) -> None:
    """Apply NVIDIA XLA performance flags before importing JAX."""
    if os.environ.get("TPU_NAME") or os.environ.get("COLAB_TPU_ADDR"):
        return
    if not shutil.which("nvidia-smi"):
        return
    try:
        res = subprocess.run(
            ["nvidia-smi"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        if res.returncode != 0:
            return
    except Exception:
        return
    existing = os.environ.get("XLA_FLAGS", "").split()
    existing_keys = {tok.split("=", 1)[0] for tok in existing}
    added = [flag for flag in _NVIDIA_XLA_FLAGS if flag.split("=", 1)[0] not in existing_keys]
    if added:
        os.environ["XLA_FLAGS"] = " ".join(existing + added).strip()
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.88")
    cache_dir = work_dir / "jax_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)


def _enable_jax_cache(jax_mod, work_dir: Path) -> None:
    try:
        cache_dir = (work_dir / "jax_cache").resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        jax_mod.config.update("jax_compilation_cache_dir", str(cache_dir))
        jax_mod.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
        jax_mod.config.update("jax_persistent_cache_min_compile_time_secs", 2)
    except Exception as exc:
        print(f"[WARN] Could not enable persistent JAX cache: {exc}", flush=True)


def _detect_device_precision(backend: str, kind_l: str, jnp_mod):
    is_rocm = backend == "gpu" and any(k in kind_l for k in _ROCM_KEYS)
    ampere_plus = backend == "gpu" and (not is_rocm) and any(k in kind_l for k in _AMPERE_PLUS_KEYS)
    supports_bf16 = (backend == "tpu") or ampere_plus or is_rocm
    compute_dtype = jnp_mod.bfloat16 if supports_bf16 else jnp_mod.float16
    ns_dtype = jnp_mod.float32 if compute_dtype == jnp_mod.float16 else jnp_mod.bfloat16
    loss_scale = 128.0 if compute_dtype == jnp_mod.float16 else 1.0
    sdpa_hint = "tpu_xla" if backend == "tpu" else ("xla" if (is_rocm or not ampere_plus) else "cudnn")
    return {
        "is_rocm": is_rocm,
        "ampere_plus": ampere_plus,
        "supports_bf16": supports_bf16,
        "compute_dtype": compute_dtype,
        "ns_dtype": ns_dtype,
        "loss_scale": loss_scale,
        "sdpa_hint": sdpa_hint,
    }


def _detect_device_vram_gb(device, backend: str, kind_l: str) -> float:
    """Query device HBM bytes directly when exposed, else infer from device_kind string."""
    if device is not None:
        try:
            stats = device.memory_stats()
            if isinstance(stats, dict):
                limit = stats.get("bytes_limit")
                if limit and limit > 0:
                    return float(limit) / (1024.0 ** 3)
        except Exception:
            pass
    heuristics = (
        (("mi355",), 288.0),
        (("mi325",), 256.0),
        (("mi300",), 192.0),
        (("b200", "gb200"), 180.0),
        (("h200",), 141.0),
        (("gh200",), 96.0),
        (("h100", "a100-sxm4-80", "80gb"), 80.0),
        (("l40", "a40", "a6000"), 48.0),
        (("a100",), 40.0),
        (("v6e",), 32.0),
        (("rtx 5090",), 32.0),
        (("l4", "3090", "4090", "a10"), 24.0),
        (("v5", "t4", "a16"), 16.0),
    )
    for keys, gb in heuristics:
        if any(k in kind_l for k in keys):
            return gb
    return 16.0 if backend == "tpu" else 24.0


def _build_autotune_candidates(vram_gb: float, backend: str) -> list[tuple[str, int, str, bool, int]]:
    """Return VRAM-tiered AUTO_TUNE candidates: (name, pd, remat, use_chunked, chunk_size)."""
    if vram_gb <= 18.0:
        return [
            ("chunk_pd1_full", 1, "full", True, 512),
            ("chunk_pd2_full", 2, "full", True, 512),
            ("chunk_pd2_c1024", 2, "full", True, 1024),
            ("chunk_pd2_core", 2, "core_only", True, 512),
            ("chunk_pd4_full", 4, "full", True, 512),
            ("chunk_pd2_none", 2, "none", True, 512),
            ("direct_pd2_full", 2, "full", False, 512),
            ("direct_pd4_full", 4, "full", False, 512),
        ]
    if vram_gb <= 36.0:
        cands = [
            ("direct_pd4_full", 4, "full", False, 512),
            ("direct_pd4_core", 4, "core_only", False, 512),
            ("direct_pd4_dots", 4, "dots", False, 512),
            ("direct_pd8_full", 8, "full", False, 512),
            ("chunk_pd4_core", 4, "core_only", True, 512),
            ("chunk_pd4_c1024", 4, "core_only", True, 1024),
            ("chunk_pd4_none", 4, "none", True, 512),
            ("direct_pd2_none", 2, "none", False, 512),
            ("chunk_pd2_full", 2, "full", True, 512),
        ]
        if backend == "tpu":
            cands.append(("direct_pd8_core", 8, "core_only", False, 512))
        return cands
    if vram_gb <= 56.0:
        return [
            ("direct_pd4_core", 4, "core_only", False, 512),
            ("direct_pd4_none", 4, "none", False, 512),
            ("direct_pd8_full", 8, "full", False, 512),
            ("direct_pd8_core", 8, "core_only", False, 512),
            ("direct_pd8_dots", 8, "dots", False, 512),
            ("direct_pd16_full", 16, "full", False, 512),
            ("direct_pd16_core", 16, "core_only", False, 512),
            ("chunk_pd8_core", 8, "core_only", True, 512),
            ("chunk_pd8_c1024", 8, "core_only", True, 1024),
            ("direct_pd4_full", 4, "full", False, 512),
        ]
    return [
        ("direct_pd8_core", 8, "core_only", False, 512),
        ("direct_pd8_none", 8, "none", False, 512),
        ("direct_pd16_full", 16, "full", False, 512),
        ("direct_pd16_core", 16, "core_only", False, 512),
        ("direct_pd16_dots", 16, "dots", False, 512),
        ("direct_pd16_none", 16, "none", False, 512),
        ("direct_pd32_full", 32, "full", False, 512),
        ("direct_pd32_core", 32, "core_only", False, 512),
        ("direct_pd64_full", 64, "full", False, 512),
        ("direct_pd4_none", 4, "none", False, 512),
        ("chunk_pd16_core", 16, "core_only", True, 1024),
        ("chunk_pd16_none", 16, "none", True, 1024),
        ("chunk_pd32_core", 32, "core_only", True, 1024),
    ]


def _estimate_compiled_bytes(compiled_fn) -> tuple[int, int]:
    """Return (temp_bytes, total_bytes) from XLA memory_analysis, or (0, 0) if unavailable."""
    try:
        ma = compiled_fn.memory_analysis()
    except Exception:
        return 0, 0
    if ma is None:
        return 0, 0
    temp_b = int(getattr(ma, "temp_size_in_bytes", 0) or 0)
    arg_b = int(getattr(ma, "argument_size_in_bytes", 0) or 0)
    out_b = int(getattr(ma, "output_size_in_bytes", 0) or 0)
    alias_b = int(getattr(ma, "alias_size_in_bytes", 0) or 0)
    total_b = max(temp_b, temp_b + arg_b + out_b - alias_b)
    return temp_b, total_b


def _autotune_fits_headroom(
    temp_bytes: int,
    total_bytes: int,
    limit_bytes: int,
    max_temp_frac: float = 0.65,
    max_total_frac: float = 0.72,
) -> bool:
    """Reject candidates whose XLA peak risks BFC fragmentation or OOM during training."""
    if limit_bytes <= 0 or (temp_bytes <= 0 and total_bytes <= 0):
        return True
    return (temp_bytes <= limit_bytes * max_temp_frac) and (total_bytes <= limit_bytes * max_total_frac)


def _modal_get(volume: str, remote_path: str, local_dir: Path, check: bool = True) -> bool:
    local_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "modal", "volume", "get", "--force", volume, remote_path, str(local_dir)]
    res = subprocess.run(cmd, env=_clean_net_env(), capture_output=not check, text=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"modal volume get failed for {remote_path}")
    return res.returncode == 0


def _modal_put(volume: str, local_path: Path, remote_path: str) -> None:
    cmd = [sys.executable, "-m", "modal", "volume", "put", "--force", volume, str(local_path), remote_path]
    for attempt in range(1, 4):
        res = subprocess.run(cmd, env=_clean_net_env(), capture_output=True, text=True)
        if res.returncode == 0:
            return
        print(f"[WARN] modal put attempt {attempt} failed for {remote_path}: {res.stderr.strip()[:240]}", flush=True)
        time.sleep(3 * attempt)
    raise RuntimeError(f"modal volume put failed after 3 attempts: {remote_path}")


def _hf_ckpt_get(repo_id: str, repo_rel: str, dst: Path, hf_token: str | None, check: bool = True) -> bool:
    if not hf_token:
        if check:
            raise RuntimeError(f"HF_TOKEN required to pull {repo_id}:{repo_rel}")
        return False
    from huggingface_hub import hf_hub_download

    dst.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 4):
        try:
            got = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    repo_type="model",
                    filename=repo_rel,
                    token=hf_token,
                    force_download=True,
                )
            )
            if got.resolve() != dst.resolve():
                shutil.copy2(got, dst)
            return True
        except Exception as exc:
            low = f"{type(exc).__name__} {exc}".lower()
            if not check and attempt == 1 and any(s in low for s in ("entrynotfound", "404", "not found")):
                return False
            if attempt == 3:
                if check:
                    raise
                print(f"[HF WARN] get failed for {repo_rel}: {exc}", flush=True)
                return False
            time.sleep(2 * attempt)
    return False


def _hf_ckpt_commit(
    repo_id: str,
    file_pairs: list[tuple[Path, str]],
    commit_message: str,
    hf_token: str | None,
) -> None:
    if not hf_token:
        return
    from huggingface_hub import CommitOperationAdd, HfApi

    valid_pairs = [(lp, rp) for lp, rp in file_pairs if lp.is_file()]
    if not valid_pairs:
        return
    api = HfApi(token=hf_token)
    ops = [CommitOperationAdd(path_in_repo=rp, path_or_fileobj=str(lp)) for lp, rp in valid_pairs]
    for attempt in range(1, 4):
        try:
            api.create_commit(repo_id=repo_id, repo_type="model", operations=ops, commit_message=commit_message)
            return
        except Exception as exc:
            print(f"[HF WARN] commit attempt {attempt} failed: {str(exc)[:240]}", flush=True)
            if attempt == 3:
                raise
            time.sleep(4 * attempt)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _compute_max_hours(args: argparse.Namespace) -> float | None:
    limit = args.max_hours
    if args.budget_usd is not None:
        if args.hourly_rate is None or args.hourly_rate <= 0:
            raise ValueError("--hourly-rate (> 0) is required when --budget-usd is set")
        budget_hours = max(0.0, (float(args.budget_usd) - 5.0) / float(args.hourly_rate))
        limit = budget_hours if limit is None else min(limit, budget_hours)
    return limit


def _resolve_stage_cfg(args: argparse.Namespace) -> dict:
    preset = dict(STAGE_PRESETS[args.stage])
    if args.corpus is not None:
        preset["corpus"] = args.corpus
    if args.target_tokens is not None:
        preset["target_tokens"] = int(args.target_tokens)
    if args.lr_start is not None:
        preset["lr_start"] = float(args.lr_start)
    if args.lr_end is not None:
        preset["lr_end"] = float(args.lr_end)
    if args.warmup_steps is not None:
        preset["warmup_steps"] = int(args.warmup_steps)
    if args.stochastic_2exit is not None:
        preset["stochastic_2exit"] = bool(args.stochastic_2exit)
    if args.stratified_decay is not None:
        strat = bool(args.stratified_decay)
    else:
        strat = (preset["corpus"] == "v2_decay") or (args.stage in {"grow1c_decay", "grow1a_decay"})
    preset["stratified_decay"] = strat
    if strat:
        preset["use_c3"] = False
    preset["seq_len"] = int(args.seq_len)
    return preset


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Headless multi-GPU/TPU Vultr trainer for lf0 A2-GALEFORCE.")
    p.add_argument("--run-id", type=str, default="lf0_a2_v1_wsd")
    p.add_argument("--model-size", choices=("1C", "1A"), default="1C")
    p.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    p.add_argument("--stage", choices=tuple(STAGE_PRESETS.keys()), default="grow1c_pilot")
    p.add_argument("--corpus", choices=("v1", "v2_plateau", "v2_decay", "v2", "v1+v2"), default=None)
    p.add_argument("--hf-repo", type=str, default=DEFAULT_HF_REPO)
    p.add_argument("--hf-ckpt-repo", type=str, default=DEFAULT_HF_CKPT_REPO)
    p.add_argument("--no-hf-sync", action="store_true")
    p.add_argument("--corpus-source", choices=("auto", "hf", "modal", "local"), default="auto")
    p.add_argument("--verify-sha256", action="store_true")
    p.add_argument("--hf-workers", type=int, default=6)
    p.add_argument("--stratified-decay", dest="stratified_decay", action="store_true", default=None)
    p.add_argument("--no-stratified-decay", dest="stratified_decay", action="store_false", default=None)
    p.add_argument("--c3-probe-shards", type=int, default=24)
    p.add_argument("--force-auto-tune", action="store_true")
    p.add_argument("--no-prefetch", action="store_true")
    p.add_argument("--seed-tag", type=str, default=None)
    p.add_argument("--grow-from-tag", type=str, default=None)
    p.add_argument("--modal-volume", type=str, default="loopforge-vol")
    p.add_argument("--work-dir", type=Path, default=Path("/workspace/lf0_work"))
    p.add_argument("--ram-cache", action="store_true")
    p.add_argument("--target-tokens", type=int, default=None)
    p.add_argument("--lr-start", type=float, default=None)
    p.add_argument("--lr-end", type=float, default=None)
    p.add_argument("--warmup-steps", type=int, default=None)
    p.add_argument("--stochastic-2exit", type=lambda s: s.lower() in {"1", "true", "yes"}, default=None)
    p.add_argument("--global-tokens-per-step", type=int, default=131_072)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--auto-tune", dest="auto_tune", action="store_true", default=True)
    p.add_argument("--no-auto-tune", dest="auto_tune", action="store_false")
    p.add_argument("--ckpt-every", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--lfbin-every", type=int, default=500)
    p.add_argument("--sync-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--max-hours", type=float, default=None)
    p.add_argument("--budget-usd", type=float, default=None)
    p.add_argument("--hourly-rate", type=float, default=None)
    p.add_argument("--modal-sync", dest="no_modal_sync", action="store_false", default=True)
    p.add_argument("--no-modal-sync", dest="no_modal_sync", action="store_true")
    p.add_argument("--check-only", action="store_true")
    return p.parse_args()


def _run_check_only(args: argparse.Namespace) -> int:
    scfg = _resolve_stage_cfg(args)
    mspec = MODEL_SPECS[args.model_size]
    max_hours = _compute_max_hours(args)
    total_steps = max(1, math.ceil(scfg["target_tokens"] / args.global_tokens_per_step))
    exp_name = f"grow_{args.model_size.lower()}_{args.optimizer}_{args.stage}"
    seed_tag = args.seed_tag or mspec["default_seed"]
    summary = {
        "check_only": True,
        "run_id": args.run_id,
        "exp_name": exp_name,
        "model_size": args.model_size,
        "d_model": mspec["d_model"],
        "d_ff": mspec["d_ff"],
        "heads": mspec["heads"],
        "optimizer": args.optimizer,
        "stage": args.stage,
        "corpus": scfg["corpus"],
        "hf_repo": args.hf_repo,
        "hf_ckpt_repo": args.hf_ckpt_repo,
        "hf_sync": not args.no_hf_sync,
        "corpus_source": args.corpus_source,
        "stratified_decay": scfg["stratified_decay"],
        "use_c3": scfg["use_c3"],
        "c3_probe_shards": args.c3_probe_shards,
        "prefetch": not args.no_prefetch,
        "seed_tag": seed_tag,
        "grow_from_tag": args.grow_from_tag,
        "seq_len": scfg["seq_len"],
        "global_tokens_per_step": args.global_tokens_per_step,
        "target_tokens": scfg["target_tokens"],
        "stage_total_steps": total_steps,
        "lr_start": scfg["lr_start"],
        "lr_end": scfg["lr_end"],
        "warmup_steps": scfg["warmup_steps"],
        "stochastic_2exit": scfg["stochastic_2exit"],
        "max_hours": round(max_hours, 3) if max_hours is not None else None,
        "budget_usd": args.budget_usd,
        "hourly_rate": args.hourly_rate,
        "modal_sync": not args.no_modal_sync,
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


class PackedShardStream:
    """Memory-mapped packed uint16 shard stream with token-proportional stratified sampling."""

    def __init__(
        self,
        shard_paths: list[Path],
        seq_len: int,
        seed: int = 2026,
        shard_tokens: list[int] | None = None,
    ):
        self.paths = shard_paths
        self.seq_len = seq_len
        n = len(shard_paths)
        self.offsets = [0] * n
        self.cursor = 0
        self._mmaps: dict[int, np.memmap] = {}
        self.weights: np.ndarray | None = None
        self._rng = np.random.default_rng(seed)
        if shard_tokens is not None and len(shard_tokens) == n:
            w = np.maximum(np.asarray(shard_tokens, dtype=np.float64), 0.0)
            s = float(np.sum(w))
            if s > 0.0:
                self.weights = w / s

    def set_weights(self, weights: list[float] | None) -> None:
        if weights is None or len(weights) != len(self.paths):
            self.weights = None
            return
        w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
        s = float(np.sum(w))
        self.weights = (w / s) if s > 0 else None

    def _get_mmap(self, idx: int) -> np.memmap:
        arr = self._mmaps.get(idx)
        if arr is None:
            arr = np.memmap(self.paths[idx], dtype=np.uint16, mode="r")
            self._mmaps[idx] = arr
        return arr

    def _read_one(self, idx: int) -> np.ndarray:
        arr = self._get_mmap(idx)
        need = self.seq_len + 1
        off = self.offsets[idx]
        chunks = []
        rem = need
        while rem > 0:
            avail = arr.size - off
            if avail <= 0:
                off = 0
                avail = arr.size
            take = min(rem, avail)
            chunks.append(np.asarray(arr[off : off + take], dtype=np.int32))
            off += take
            rem -= take
        self.offsets[idx] = off
        return np.concatenate(chunks) if len(chunks) > 1 else chunks[0]

    def next_batch(self, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
        n = len(self.paths)
        rows = []
        if self.weights is not None:
            for idx in self._rng.choice(n, size=batch_size, p=self.weights):
                rows.append(self._read_one(int(idx)))
        else:
            for _ in range(batch_size):
                rows.append(self._read_one(self.cursor))
                self.cursor = (self.cursor + 1) % n
        seqs = np.stack(rows, axis=0)
        return seqs[:, :-1], seqs[:, 1:]

    def state(self) -> dict:
        return {
            "cursor": int(self.cursor),
            "offsets": [int(o) for o in self.offsets],
            "rng_state": self._rng.bit_generator.state,
        }

    def load_state(self, st: dict | None) -> None:
        if not isinstance(st, dict):
            return
        self.cursor = int(st.get("cursor", 0)) % len(self.paths)
        offs = st.get("offsets", [])
        if len(offs) == len(self.paths):
            self.offsets = [int(o) for o in offs]
        rng_st = st.get("rng_state")
        if isinstance(rng_st, dict):
            try:
                self._rng.bit_generator.state = rng_st
            except Exception:
                pass


class AsyncBatchPrefetcher:
    """Bounded background prefetcher overlapping CPU sampling + H2D transfer with step compute.

    Guarantees deterministic sequence parity by exposing reset_to(stream_state), which
    stops the worker, drains queued batches, restores stream state, and restarts cleanly.
    """

    def __init__(
        self,
        stream: PackedShardStream,
        grad_accum: int,
        micro_batch: int,
        put_fn=None,
        maxsize: int = 2,
    ):
        self.stream = stream
        self.grad_accum = int(grad_accum)
        self.micro_batch = int(micro_batch)
        self.put_fn = put_fn if put_fn is not None else (lambda a: a)
        self.maxsize = max(1, int(maxsize))
        self._q: queue.Queue = queue.Queue(maxsize=self.maxsize)
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_ev.clear()
        self._error = None
        self._thread = threading.Thread(target=self._run, name="lf0-prefetch", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_ev.set()
        if self._thread is not None:
            while self._thread.is_alive():
                try:
                    self._q.get(timeout=0.05)
                except queue.Empty:
                    pass
                self._thread.join(timeout=0.05)
            self._thread = None
        self._drain()

    def _drain(self) -> None:
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break

    def _run(self) -> None:
        try:
            while not self._stop_ev.is_set():
                xs, ys = [], []
                for _ in range(self.grad_accum):
                    xb, yb = self.stream.next_batch(self.micro_batch)
                    xs.append(xb)
                    ys.append(yb)
                x_dev = self.put_fn(np.stack(xs, axis=0))
                y_dev = self.put_fn(np.stack(ys, axis=0))
                st_after = self.stream.state()
                while not self._stop_ev.is_set():
                    try:
                        self._q.put((x_dev, y_dev, st_after), timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            self._error = exc
            while not self._stop_ev.is_set():
                try:
                    self._q.put(None, timeout=0.1)
                    break
                except queue.Full:
                    continue

    def next_step_batch(self):
        item = self._q.get()
        if item is None:
            if self._error is not None:
                raise self._error
            raise RuntimeError("AsyncBatchPrefetcher terminated unexpectedly")
        return item

    def reset_to(self, stream_state: dict) -> None:
        self.stop()
        self.stream.load_state(stream_state)

    def __enter__(self) -> "AsyncBatchPrefetcher":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


def _niche_lock_index(utility_np: np.ndarray) -> float:
    col_sums = np.sum(np.abs(utility_np), axis=0)
    tot = float(np.sum(col_sums))
    if tot <= 1e-12:
        return 0.0
    p = col_sums / tot
    h = -float(np.sum(p * np.log(np.maximum(p, 1e-30))))
    return max(0.0, min(1.0, 1.0 - h / math.log(max(2, utility_np.shape[1]))))


def _maybe_select_data_root(base_data_dir: Path, use_ram_cache: bool) -> Path:
    if not use_ram_cache:
        return base_data_dir
    shm = Path("/dev/shm")
    if not shm.is_dir():
        return base_data_dir
    usage = shutil.disk_usage(shm)
    need_bytes = 24 * 1024 * 1024 * 1024
    if usage.free > need_bytes:
        target = shm / "lf0_data"
        target.mkdir(parents=True, exist_ok=True)
        print(f"Using /dev/shm RAM cache ({usage.free / (1024**3):.1f} GiB free)", flush=True)
        return target
    print(f"[WARN] /dev/shm free={usage.free / (1024**3):.1f} GiB too small for --ram-cache; using disk.", flush=True)
    return base_data_dir


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _strip_hf_uri(raw_path: str, hf_repo: str) -> str:
    if raw_path.startswith(f"hf://{hf_repo}/"):
        return raw_path[len(f"hf://{hf_repo}/") :]
    return re.sub(r"^hf://[^/]+/[^/]+/", "", raw_path)


def _get_hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if tok:
        return tok.strip()
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
                val, _ = winreg.QueryValueEx(key, "HF_TOKEN")
                if val:
                    return str(val).strip()
        except Exception:
            pass
    return None


def _hf_download_one(
    hf_repo: str,
    repo_rel: str,
    dst: Path,
    expected_tokens: int | None,
    expected_sha256: str | None,
    verify_sha256: bool,
    hf_token: str | None,
) -> Path:
    from huggingface_hub import hf_hub_download

    expected_bytes = (int(expected_tokens) * 2) if expected_tokens is not None else None
    if dst.is_file() and (expected_bytes is None or dst.stat().st_size == expected_bytes):
        return dst

    dst.parent.mkdir(parents=True, exist_ok=True)
    cached = hf_hub_download(
        repo_id=hf_repo,
        repo_type="dataset",
        filename=repo_rel,
        token=hf_token,
        local_dir=str(dst.parents[len(Path(repo_rel).parts) - 1]),
    )
    resolved = Path(cached)
    if resolved.resolve() != dst.resolve():
        shutil.copy2(resolved, dst)
    if expected_bytes is not None and dst.stat().st_size != expected_bytes:
        raise RuntimeError(f"Size mismatch for {repo_rel}: got {dst.stat().st_size}, expected {expected_bytes}")
    if verify_sha256 and expected_sha256:
        got = _sha256_file(dst)
        if got != expected_sha256:
            dst.unlink(missing_ok=True)
            raise RuntimeError(f"SHA-256 mismatch for {repo_rel}: got {got[:16]}, expected {expected_sha256[:16]}")
    return dst


def _has_modal_creds() -> bool:
    if os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET"):
        return True
    return (Path.home() / ".modal.toml").is_file()


def _pull_corpus(
    corpus_mode: str,
    data_root: Path,
    volume: str,
    no_sync: bool,
    hf_repo: str = DEFAULT_HF_REPO,
    hf_ckpt_repo: str = DEFAULT_HF_CKPT_REPO,
    corpus_source: str = "auto",
    verify_sha256: bool = False,
    hf_workers: int = 6,
) -> tuple[int, list[Path], list[int], list[str], list[Path]]:
    v1_dir = data_root / "v1"
    vocab_size: int | None = None
    val_paths: list[Path] = []
    hf_tok = _get_hf_token() if corpus_source in {"auto", "hf"} else None

    # Try canonical v1 val shards from HF checkpoint repo first, then Modal fallback.
    v1_man_path = v1_dir / "manifest.json"
    can_try_modal = (not no_sync) and corpus_source != "local" and _has_modal_creds()
    if corpus_mode in {"v1", "v1+v2"} or v1_man_path.is_file() or hf_tok or can_try_modal:
        if not v1_man_path.is_file() and hf_tok:
            _hf_ckpt_get(hf_ckpt_repo, "assets/v1/manifest.json", v1_man_path, hf_tok, check=False)
        if not v1_man_path.is_file() and can_try_modal:
            _modal_get(volume, "/lf0_data/v1/manifest.json", v1_dir, check=(corpus_mode in {"v1", "v1+v2"}))
        if v1_man_path.is_file():
            v1_man = json.loads(v1_man_path.read_text(encoding="utf-8"))
            vocab_size = int(v1_man["vocab_size"])
            val_rels = [
                v1_man["splits"]["stage12_val"]["shards"][0]["path"].replace("/vol/lf0_data/v1/", ""),
                v1_man["splits"]["stage3_val"]["shards"][0]["path"].replace("/vol/lf0_data/v1/", ""),
            ]
            for rel in val_rels:
                dst = v1_dir / rel
                if not dst.is_file() and hf_tok:
                    _hf_ckpt_get(hf_ckpt_repo, f"assets/v1/{rel}", dst, hf_tok, check=False)
                if not dst.is_file() and can_try_modal:
                    print(f"Pulling v1 val shard {rel}...", flush=True)
                    _modal_get(volume, f"/lf0_data/v1/{rel}", dst.parent, check=True)
                if dst.is_file():
                    val_paths.append(dst)

    train_paths: list[Path] = []
    train_tokens: list[int] = []
    train_sources: list[str] = []
    seen_sha: set[str] = set()

    if corpus_mode in {"v1", "v1+v2"}:
        if not v1_man_path.is_file():
            raise FileNotFoundError(f"Missing {v1_man_path} required for corpus={corpus_mode}")
        v1_man = json.loads(v1_man_path.read_text(encoding="utf-8"))
        vocab_size = int(v1_man["vocab_size"])
        for split_key in ("stage12_train", "stage3_train"):
            for sh in v1_man["splits"][split_key]["shards"]:
                sha = sh.get("sha256", sh["path"])
                if sha in seen_sha:
                    continue
                seen_sha.add(sha)
                rel = sh["path"].replace("/vol/lf0_data/v1/", "")
                dst = v1_dir / rel
                if not dst.is_file():
                    if not can_try_modal:
                        raise FileNotFoundError(f"Missing v1 shard {dst}")
                    print(f"Pulling v1 train shard {rel}...", flush=True)
                    _modal_get(volume, f"/lf0_data/v1/{rel}", dst.parent, check=True)
                train_paths.append(dst)
                train_tokens.append(int(sh["tokens"]))
                train_sources.append(str(sh.get("source", split_key)))

    if corpus_mode in {"v2", "v2_plateau", "v2_decay", "v1+v2"}:
        sub_prefix = "v2/decay" if corpus_mode == "v2_decay" else "v2/plateau"
        use_hf = corpus_source in {"auto", "hf"}
        hf_token = _get_hf_token() if use_hf else None

        v2_man_path = data_root / sub_prefix / "manifest.json"
        source_used = "local"
        if v2_man_path.is_file() and corpus_source in {"auto", "local"}:
            source_used = "local"
        elif use_hf:
            from huggingface_hub import hf_hub_download

            print(f"Pulling HF manifest {hf_repo}:{sub_prefix}/manifest.json...", flush=True)
            v2_man_path.parent.mkdir(parents=True, exist_ok=True)
            dl_man = hf_hub_download(
                repo_id=hf_repo,
                repo_type="dataset",
                filename=f"{sub_prefix}/manifest.json",
                token=hf_token,
                local_dir=str(data_root),
            )
            if Path(dl_man).resolve() != v2_man_path.resolve():
                shutil.copy2(dl_man, v2_man_path)
            source_used = "hf"
        elif corpus_source == "modal":
            r_root = f"/lf0_data/{sub_prefix}"
            if not _modal_get(volume, f"{r_root}/manifest.json", v2_man_path.parent, check=False):
                raise FileNotFoundError(f"Could not find Modal manifest {r_root}/manifest.json")
            source_used = "modal"
        else:
            raise FileNotFoundError(f"Missing local manifest {v2_man_path}")

        v2_man = json.loads(v2_man_path.read_text(encoding="utf-8"))
        if vocab_size is None:
            vocab_size = int(v2_man["vocab_size"])
        splits_map = v2_man.get("splits", {})
        split_key = next(
            (k for k in ("v2_plateau_train", "v2_decay_train", "v2_train") if k in splits_map),
            None,
        )
        if split_key is None:
            raise KeyError(f"No recognized v2 train split in {v2_man_path}: {list(splits_map.keys())}")

        entries = []
        for sh in splits_map[split_key]["shards"]:
            sha = sh.get("sha256", sh["path"])
            if sha in seen_sha:
                continue
            seen_sha.add(sha)
            raw_p = str(sh["path"])
            if raw_p.startswith("hf://"):
                repo_rel = _strip_hf_uri(raw_p, hf_repo)
                dst = data_root / repo_rel
            else:
                rel = raw_p.replace(f"/vol/lf0_data/{sub_prefix}/", "").replace("/vol/lf0_data/v2/", "").lstrip("/")
                repo_rel = f"{sub_prefix}/{rel}"
                dst = data_root / repo_rel
            src_name = str(sh.get("source") or sh.get("dominant_source") or Path(repo_rel).stem)
            entries.append((repo_rel, dst, int(sh["tokens"]), sh.get("sha256"), src_name))

        if source_used == "hf":
            missing = [e for e in entries if not (e[1].is_file() and e[1].stat().st_size == e[2] * 2)]
            if missing:
                print(
                    f"Downloading {len(missing)}/{len(entries)} {sub_prefix} shards from HF ({hf_workers} workers)...",
                    flush=True,
                )
                with ThreadPoolExecutor(max_workers=max(1, hf_workers)) as pool:
                    futs = {
                        pool.submit(
                            _hf_download_one,
                            hf_repo,
                            e[0],
                            e[1],
                            e[2],
                            e[3],
                            verify_sha256,
                            hf_token,
                        ): e[0]
                        for e in missing
                    }
                    done_n = 0
                    for fut in as_completed(futs):
                        fut.result()
                        done_n += 1
                        if done_n % 8 == 0 or done_n == len(missing):
                            print(f"  [HF {done_n}/{len(missing)}] ready", flush=True)
        elif source_used == "modal":
            for repo_rel, dst, tok_n, _, _ in entries:
                if not (dst.is_file() and dst.stat().st_size == tok_n * 2):
                    print(f"Pulling Modal shard /lf0_data/{repo_rel}...", flush=True)
                    _modal_get(volume, f"/lf0_data/{repo_rel}", dst.parent, check=True)
        else:
            for repo_rel, dst, tok_n, _, _ in entries:
                if not dst.is_file():
                    raise FileNotFoundError(f"Missing local shard {dst}")
                if dst.stat().st_size != tok_n * 2:
                    raise RuntimeError(f"Size mismatch for {dst}: {dst.stat().st_size} != {tok_n * 2}")

        for _, dst, tok_n, _, src_name in entries:
            train_paths.append(dst)
            train_tokens.append(tok_n)
            train_sources.append(src_name)

    if vocab_size is None:
        raise RuntimeError("Could not determine vocab_size from corpus manifests")
    assert train_paths, f"No train shards loaded for corpus={corpus_mode}"

    if len(val_paths) < 2:
        if len(train_paths) >= 2:
            print(
                "[WARN] v1 val shards unavailable (no Modal creds / local v1); "
                "falling back to last 2 train shards for periodic monitor eval.",
                flush=True,
            )
            val_paths = [train_paths[-2], train_paths[-1]]
        else:
            val_paths = [train_paths[0], train_paths[0]]

    print(
        f"Corpus ready ({corpus_mode}): {len(train_paths)} shards, {sum(train_tokens):,} tokens, "
        f"{len(val_paths)} val shards",
        flush=True,
    )
    return vocab_size, train_paths, train_tokens, train_sources, val_paths


def main() -> int:
    args = _parse_args()
    if args.check_only:
        return _run_check_only(args)

    work_dir = args.work_dir.resolve()
    _configure_xla_env(work_dir)

    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import optax

    from lf0_jax.export_lfbin import write_lfbin
    from lf0_jax.growth import family_weighted_head_entropy, grow_width
    from lf0_jax.model import ModelConfig, forward, to_numpy_state_dict
    from lf0_jax.optim import build_lf0_optimizer, count_optimizer_params
    from lf0_jax.signals import chunked_head_trajectory_loss, trajectory_loss

    _enable_jax_cache(jax, work_dir)

    scfg = _resolve_stage_cfg(args)
    mspec = MODEL_SPECS[args.model_size]
    max_hours = _compute_max_hours(args)
    exp_name = f"grow_{args.model_size.lower()}_{args.optimizer}_{args.stage}"
    opt_schema = f"{args.model_size}_{args.optimizer}"
    seed_tag = args.seed_tag or mspec["default_seed"]
    remote_run_dir = f"/lf0_runs/{args.run_id}"
    remote_exp_dir = f"{remote_run_dir}/{exp_name}"

    out_dir = work_dir / "runs" / args.run_id / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = _maybe_select_data_root(work_dir / "data", args.ram_cache)

    stop_requested = {"flag": False, "reason": ""}

    def _handle_signal(signum, _frame):
        stop_requested["flag"] = True
        stop_requested["reason"] = f"signal_{signum}"
        print(f"\n[SIGNAL {signum}] Will finish current step, checkpoint, sync, and exit cleanly.", flush=True)

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    backend = jax.default_backend()
    devices = jax.devices()
    n_devices = len(devices)
    device_kind = str(devices[0].device_kind) if devices else "unknown"
    kind_l = device_kind.lower()
    prec = _detect_device_precision(backend, kind_l, jnp)
    compute_dtype = prec["compute_dtype"]
    ns_dtype = prec["ns_dtype"]
    loss_scale = float(prec["loss_scale"])
    vram_gb = _detect_device_vram_gb(devices[0] if devices else None, backend, kind_l)

    print(
        f"JAX {jax.__version__} | {backend} | {n_devices}x {device_kind} (~{vram_gb:.1f} GiB/dev) | "
        f"dtype={compute_dtype} ns={ns_dtype} sdpa={prec['sdpa_hint']} | "
        f"exp={exp_name} | stratified_decay={scfg['stratified_decay']} | max_hours={max_hours}",
        flush=True,
    )

    mesh = Mesh(np.array(devices), ("data",))
    replicated = NamedSharding(mesh, P())
    batch_shard = NamedSharding(mesh, P("data", None))
    accum_shard = NamedSharding(mesh, P(None, "data", None))

    def _replicate(tree):
        return jax.tree.map(lambda a: jax.device_put(a, replicated) if hasattr(a, "dtype") else a, tree)

    vocab_size, train_paths, train_tokens, train_sources, val_paths = _pull_corpus(
        scfg["corpus"],
        data_root,
        args.modal_volume,
        args.no_modal_sync,
        hf_repo=args.hf_repo,
        hf_ckpt_repo=args.hf_ckpt_repo,
        corpus_source=args.corpus_source,
        verify_sha256=args.verify_sha256,
        hf_workers=args.hf_workers,
    )
    hf_token_ckpt = _get_hf_token()
    hf_sync_enabled = (not args.no_hf_sync) and bool(hf_token_ckpt)
    hf_exp_prefix = f"{args.run_id}/{exp_name}"

    def make_model_cfg(remat_mode: str | bool, spec: dict = mspec) -> ModelConfig:
        return ModelConfig(
            architecture="A2-GALEFORCE",
            vocab_size=vocab_size,
            d_model=int(spec["d_model"]),
            d_ff=int(spec["d_ff"]),
            heads=int(spec["heads"]),
            loops=4,
            skills=12,
            persona_dim=32,
            entropy_threshold=1.0,
            attn_mode="dense",
            remat=remat_mode,
        )

    def _sync_dir_to_modal(local_dir: Path, remote_dir: str) -> None:
        if args.no_modal_sync:
            return
        for fname in ("meta.json", "state.pkl", "migration.json"):
            fp = local_dir / fname
            if fp.is_file():
                _modal_put(args.modal_volume, fp, f"{remote_dir}/{fname}")

    def _sync_file_to_modal(local_file: Path, remote_file: str) -> None:
        if args.no_modal_sync or not local_file.is_file():
            return
        _modal_put(args.modal_volume, local_file, remote_file)

    def save_checkpoint(tag: str, params, buffers, opt_state, meta_d: dict, sync: bool = False) -> Path:
        cdir = out_dir / tag
        cdir.mkdir(parents=True, exist_ok=True)
        blob = {
            "params": jax.device_get(params),
            "buffers": jax.device_get(buffers),
            "opt_state": jax.device_get(opt_state),
        }
        _atomic_write_bytes(cdir / "state.pkl", pickle.dumps(blob))
        _atomic_write_bytes(cdir / "meta.json", json.dumps(meta_d, indent=2).encode("utf-8"))
        print(f"[CKPT saved] {cdir} (step={meta_d['stage_step']}, tok={meta_d['global_tokens']:,})", flush=True)
        if sync and hf_sync_enabled:
            pairs = [(cdir / fn, f"{hf_exp_prefix}/{tag}/{fn}") for fn in ("meta.json", "state.pkl", "migration.json") if (cdir / fn).is_file()]
            tl = out_dir / "train_log.jsonl"
            if tl.is_file():
                pairs.append((tl, f"{hf_exp_prefix}/train_log.jsonl"))
            _hf_ckpt_commit(args.hf_ckpt_repo, pairs, f"{args.stage} {opt_schema} {tag} step={meta_d['stage_step']}", hf_token_ckpt)
            print(f"[HF SYNC] Pushed {tag} -> {args.hf_ckpt_repo}:{hf_exp_prefix}/{tag}", flush=True)
        if sync and not args.no_modal_sync:
            try:
                _sync_dir_to_modal(cdir, f"{remote_exp_dir}/{tag}")
                _sync_file_to_modal(out_dir / "train_log.jsonl", f"{remote_exp_dir}/train_log.jsonl")
            except Exception as exc:
                print(f"[MODAL SYNC WARN] Non-fatal modal push failure for {tag}: {str(exc)[:200]}", flush=True)
        return cdir

    def export_lfbin_snapshot(name: str, params, buffers, sync: bool = False) -> Path:
        out_path = out_dir / f"{name}.lfbin"
        tmp_path = out_dir / f"{name}.lfbin.tmp"
        sd = to_numpy_state_dict(jax.device_get(params), jax.device_get(buffers))
        write_lfbin(tmp_path, sd, make_model_cfg("full"), quant_mode="f16")
        os.replace(tmp_path, out_path)
        print(f"[LFBIN exported] {out_path.name} ({out_path.stat().st_size / (1024*1024):.1f} MiB)", flush=True)
        if sync and hf_sync_enabled:
            _hf_ckpt_commit(args.hf_ckpt_repo, [(out_path, f"{hf_exp_prefix}/{out_path.name}")], f"lfbin {out_path.name}", hf_token_ckpt)
            print(f"[HF SYNC] Pushed {out_path.name} -> {args.hf_ckpt_repo}:{hf_exp_prefix}/{out_path.name}", flush=True)
        if sync and not args.no_modal_sync:
            try:
                _sync_file_to_modal(out_path, f"{remote_exp_dir}/{out_path.name}")
            except Exception as exc:
                print(f"[MODAL SYNC WARN] Non-fatal modal push failure for {out_path.name}: {str(exc)[:200]}", flush=True)
        return out_path

    # --- Load checkpoint or seed (two-way HF Hub handoff + optional Modal fallback) ---
    latest_dir = out_dir / "ckpt_latest"
    local_step = -1
    if (latest_dir / "state.pkl").is_file() and (latest_dir / "meta.json").is_file():
        try:
            lm = json.loads((latest_dir / "meta.json").read_text(encoding="utf-8"))
            if lm.get("stage") == args.stage and lm.get("opt_schema") == opt_schema:
                local_step = int(lm.get("stage_step", -1))
        except Exception:
            local_step = -1
    if hf_sync_enabled:
        hf_probe = out_dir / "_hf_probe"
        if hf_probe.exists():
            shutil.rmtree(hf_probe)
        if _hf_ckpt_get(args.hf_ckpt_repo, f"{hf_exp_prefix}/ckpt_latest/meta.json", hf_probe / "meta.json", hf_token_ckpt, check=False):
            try:
                rm = json.loads((hf_probe / "meta.json").read_text(encoding="utf-8"))
                remote_step = int(rm.get("stage_step", -1))
                if rm.get("stage") == args.stage and rm.get("opt_schema") == opt_schema and remote_step > local_step:
                    print(f"[HF HANDOFF] Remote step={remote_step} > local step={local_step}; pulling ckpt_latest...", flush=True)
                    _hf_ckpt_get(args.hf_ckpt_repo, f"{hf_exp_prefix}/ckpt_latest/state.pkl", latest_dir / "state.pkl", hf_token_ckpt, check=True)
                    _hf_ckpt_get(args.hf_ckpt_repo, f"{hf_exp_prefix}/ckpt_latest/meta.json", latest_dir / "meta.json", hf_token_ckpt, check=True)
                    _hf_ckpt_get(args.hf_ckpt_repo, f"{hf_exp_prefix}/train_log.jsonl", out_dir / "train_log.jsonl", hf_token_ckpt, check=False)
                    local_step = remote_step
            except Exception as exc:
                print(f"[HF WARN] Could not parse HF probe meta.json: {exc}", flush=True)
        if hf_probe.exists():
            shutil.rmtree(hf_probe)
    if not (latest_dir / "state.pkl").is_file() and not args.no_modal_sync and _has_modal_creds():
        found = _modal_get(args.modal_volume, f"{remote_exp_dir}/ckpt_latest/state.pkl", latest_dir, check=False)
        if found:
            _modal_get(args.modal_volume, f"{remote_exp_dir}/ckpt_latest/meta.json", latest_dir, check=False)
            print(f"[MODAL RESUME] Pulled ckpt_latest from {remote_exp_dir}/ckpt_latest", flush=True)

    seq_len = scfg["seq_len"]
    total_seqs = args.global_tokens_per_step // seq_len
    assert total_seqs % n_devices == 0, f"total_seqs={total_seqs} must divide n_devices={n_devices}"

    migration = None
    seed_dir = out_dir / "seed_step0"
    if (latest_dir / "state.pkl").is_file() and (latest_dir / "meta.json").is_file():
        meta = json.loads((latest_dir / "meta.json").read_text(encoding="utf-8"))
        blob = pickle.loads((latest_dir / "state.pkl").read_bytes())
        params = _replicate(jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.float32) if a is not None else None, blob["params"]))
        buffers = _replicate(jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.float32) if a is not None else None, blob["buffers"]))
        saved_opt = blob.get("opt_state")
        del blob
        if (seed_dir / "migration.json").is_file():
            migration = json.loads((seed_dir / "migration.json").read_text(encoding="utf-8"))
    elif args.grow_from_tag:
        src_dir = out_dir / "grow_src"
        if not (src_dir / "state.pkl").is_file():
            if args.no_modal_sync:
                raise FileNotFoundError(f"Missing grow source checkpoint {src_dir}")
            print(f"Pulling grow source {args.grow_from_tag} from Modal...", flush=True)
            for fname in ("meta.json", "state.pkl"):
                _modal_get(args.modal_volume, f"{remote_run_dir}/{args.grow_from_tag}/{fname}", src_dir, check=True)
        src_meta = json.loads((src_dir / "meta.json").read_text(encoding="utf-8"))
        src_blob = pickle.loads((src_dir / "state.pkl").read_bytes())
        p_old = jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.float32) if a is not None else None, src_blob["params"])
        b_old = jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.float32) if a is not None else None, src_blob["buffers"])
        del src_blob
        d_old = int(p_old.embedding_w.shape[1])
        f_old = int(p_old.core[0].mlp.gate_w.shape[0])
        h_old = 4 * int(p_old.core[0].attn.laggard_gamma.shape[0])
        old_cfg = make_model_cfg("full", {"d_model": d_old, "d_ff": f_old, "heads": h_old})
        new_cfg = make_model_cfg("full", mspec)
        print(f"Running grow_width: {d_old}/{f_old}/{h_old}H -> {new_cfg.d_model}/{new_cfg.d_ff}/{new_cfg.heads}H", flush=True)
        p_new, b_new, migration = grow_width(p_old, b_old, old_cfg, new_cfg, seed=2026, noise_rel=0.05)

        test_toks = jnp.asarray(np.random.default_rng(0).integers(0, vocab_size, (1, 128), dtype=np.int32))
        with jax.default_matmul_precision("highest"):
            lo_old = forward(p_old, b_old, test_toks, old_cfg).logits[-1].astype(jnp.float32)
            lo_new = forward(p_new, b_new, test_toks, new_cfg).logits[-1].astype(jnp.float32)
            lp_old = jax.nn.log_softmax(lo_old, axis=-1)
            lp_new = jax.nn.log_softmax(lo_new, axis=-1)
            kl = float(jnp.mean(jnp.maximum(jnp.sum(jnp.exp(lp_old) * (lp_old - lp_new), axis=-1), 0.0)))
        print(f"[GROW PARITY CHECK] step-0 FP32 KL={kl:.3e}", flush=True)
        assert kl < 1e-4, f"Growth parity check failed: KL={kl:.3e} >= 1e-4"

        seed_dir.mkdir(parents=True, exist_ok=True)
        grow_blob = {"params": jax.device_get(p_new), "buffers": jax.device_get(b_new), "opt_state": None}
        grow_meta = {
            "stage": args.stage,
            "opt_schema": opt_schema,
            "stage_step": 0,
            "global_tokens": int(src_meta.get("global_tokens", 0)),
            "stream": src_meta.get("stream", {"cursor": 0, "offsets": []}),
            "c3": src_meta.get("c3"),
        }
        _atomic_write_bytes(seed_dir / "state.pkl", pickle.dumps(grow_blob))
        _atomic_write_bytes(seed_dir / "meta.json", json.dumps(grow_meta, indent=2).encode("utf-8"))
        _atomic_write_bytes(seed_dir / "migration.json", json.dumps(migration, indent=2).encode("utf-8"))
        if not args.no_modal_sync:
            anchor_tag = f"anchor_grow{args.model_size.lower()}_from_1c_step0"
            _sync_dir_to_modal(seed_dir, f"{remote_run_dir}/{anchor_tag}")
            print(f"[MODAL PUSH] Saved grown seed to {remote_run_dir}/{anchor_tag}", flush=True)
        params = _replicate(p_new)
        buffers = _replicate(b_new)
        meta = grow_meta
        saved_opt = None
        del p_old, b_old, p_new, b_new, grow_blob
    else:
        if not (seed_dir / "state.pkl").is_file():
            if args.no_modal_sync:
                raise FileNotFoundError(f"Missing seed checkpoint {seed_dir}")
            print(f"Pulling seed {seed_tag} from Modal...", flush=True)
            for fname in ("meta.json", "state.pkl", "migration.json"):
                _modal_get(args.modal_volume, f"{remote_run_dir}/{seed_tag}/{fname}", seed_dir, check=(fname != "migration.json"))
        seed_meta = json.loads((seed_dir / "meta.json").read_text(encoding="utf-8"))
        seed_blob = pickle.loads((seed_dir / "state.pkl").read_bytes())
        params = _replicate(jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.float32) if a is not None else None, seed_blob["params"]))
        buffers = _replicate(jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.float32) if a is not None else None, seed_blob["buffers"]))
        del seed_blob
        if (seed_dir / "migration.json").is_file():
            migration = json.loads((seed_dir / "migration.json").read_text(encoding="utf-8"))
        meta = {
            "stage": args.stage,
            "opt_schema": opt_schema,
            "stage_step": 0,
            "global_tokens": int(seed_meta.get("global_tokens", 0)),
            "stream": seed_meta.get("stream", {"cursor": 0, "offsets": []}),
            "c3": seed_meta.get("c3"),
        }
        saved_opt = None

    tokens_per_step = total_seqs * seq_len
    stage_total_steps = max(1, math.ceil(scfg["target_tokens"] / tokens_per_step))
    warm = min(int(scfg["warmup_steps"]), max(1, stage_total_steps // 2))
    decay_steps = max(1, stage_total_steps - warm)
    if scfg["lr_end"] == scfg["lr_start"]:
        lr_schedule = optax.join_schedules(
            [optax.linear_schedule(0.0, scfg["lr_start"], warm), optax.constant_schedule(scfg["lr_start"])],
            boundaries=[warm],
        )
    else:
        lr_schedule = optax.join_schedules(
            [
                optax.linear_schedule(0.0, scfg["lr_start"], warm),
                optax.cosine_decay_schedule(scfg["lr_start"], decay_steps, alpha=scfg["lr_end"] / scfg["lr_start"]),
            ],
            boundaries=[warm],
        )

    tx = build_lf0_optimizer(
        lr_schedule=lr_schedule,
        optimizer=args.optimizer,
        laggard_lr_mult=float(scfg["laggard_lr_mult"]),
        weight_decay=float(scfg["weight_decay"]),
        grad_clip=1.0,
        muon_beta=0.95,
        ns_dtype=ns_dtype,
    )

    if meta.get("stage") == args.stage and meta.get("opt_schema") == opt_schema and saved_opt is not None:
        opt_state = _replicate(jax.tree.map(lambda a: jnp.asarray(a) if hasattr(a, "dtype") else a, saved_opt))
        print(f"[EXACT RESUME] {args.stage} ({opt_schema}) step={meta['stage_step']}/{stage_total_steps} tok={meta['global_tokens']:,}", flush=True)
    else:
        opt_state = _replicate(tx.init(params))
        meta = {
            "stage": args.stage,
            "opt_schema": opt_schema,
            "stage_step": 0,
            "global_tokens": int(meta.get("global_tokens", 0)),
            "stream": meta.get("stream", {"cursor": 0, "offsets": []}),
            "c3": meta.get("c3"),
        }
        print(f"[FRESH OPT] {args.stage} ({opt_schema}) tok={meta['global_tokens']:,}", flush=True)

    print("Optimizer parameter split:", count_optimizer_params(params), flush=True)

    train_stream = PackedShardStream(train_paths, seq_len, seed=2026, shard_tokens=train_tokens)
    train_stream.load_state(meta.get("stream", {}))
    if scfg["stratified_decay"] and train_stream.weights is not None:
        pairs = sorted(
            zip(train_sources, train_tokens, train_stream.weights.tolist()),
            key=lambda x: x[2],
            reverse=True,
        )
        top_s = ", ".join(f"{n}:{w*100:.2f}%" for n, _, w in pairs[:5])
        bot_s = ", ".join(f"{n}:{w*100:.2f}%" for n, _, w in pairs[-3:])
        print(f"[STRATIFIED DECAY LOCKED] {len(pairs)} shards | top=[{top_s}] | tail=[{bot_s}]", flush=True)

    def make_train_step(cfg_i: ModelConfig, use_chunked_i: bool, chunk_size_i: int = 512):
        @partial(
            jax.jit,
            donate_argnums=(0, 2),
            in_shardings=(replicated, replicated, replicated, accum_shard, accum_shard, replicated),
            out_shardings=(replicated, replicated, replicated),
        )
        def _step(params_i, buffers_i, opt_state_i, x_acc, y_acc, step_idx):
            # Cast master params and buffers to compute_dtype ONCE per optimizer step.
            cp_step = jax.tree.map(lambda w: w.astype(compute_dtype) if w is not None else None, params_i)
            cb_step = jax.tree.map(lambda a: a.astype(compute_dtype) if a is not None else None, buffers_i)
            ls_f = jnp.asarray(loss_scale, dtype=jnp.float32)

            def _single_loss(cp, xb, yb, micro_i):
                se = ((step_idx + micro_i) % (cfg_i.loops - 1)) if scfg["stochastic_2exit"] else None
                if use_chunked_i:
                    out = forward(cp, cb_step, xb, cfg_i, return_hidden=True, sample_early_exit=se)
                    base_loss = chunked_head_trajectory_loss(
                        out.logits, cp.head_w, yb, signal=scfg["signal"],
                        chunk_size=chunk_size_i, sample_early_exit=se, full_depth=cfg_i.loops,
                    )
                else:
                    out = forward(cp, cb_step, xb, cfg_i, return_hidden=False, sample_early_exit=se)
                    base_loss = trajectory_loss(
                        out.logits, yb, signal=scfg["signal"], checkpoint_loss=False,
                        compute_movement=False, sample_early_exit=se, full_depth=cfg_i.loops,
                    ).loss
                return base_loss * ls_f

            ga = x_acc.shape[0]
            if ga == 1:
                scaled_loss, grads_c = jax.value_and_grad(
                    lambda cp: _single_loss(cp, x_acc[0], y_acc[0], jnp.int32(0))
                )(cp_step)
                inv_g = jnp.asarray(1.0 / loss_scale, dtype=jnp.float32)
                grads = jax.tree.map(
                    lambda g: None if g is None else g.astype(jnp.float32) * inv_g,
                    grads_c,
                )
                l_mean = scaled_loss / ls_f
            else:
                def micro_grad(carry, item):
                    g_sum, l_sum = carry
                    xb, yb, micro_i = item
                    scaled_loss, grads_c = jax.value_and_grad(
                        lambda cp: _single_loss(cp, xb, yb, micro_i)
                    )(cp_step)
                    g_next = jax.tree.map(
                        lambda a, b: None if a is None else (a + b.astype(jnp.float32)),
                        g_sum,
                        grads_c,
                    )
                    return (g_next, l_sum + scaled_loss / ls_f), None

                zero_g = jax.tree.map(lambda w: None if w is None else jnp.zeros_like(w, dtype=jnp.float32), params_i)
                micro_idxs = jnp.arange(ga, dtype=jnp.int32)
                (g_tot, l_tot), _ = jax.lax.scan(
                    micro_grad, (zero_g, jnp.asarray(0.0, dtype=jnp.float32)), (x_acc, y_acc, micro_idxs)
                )
                inv_g = jnp.asarray(1.0 / (ga * loss_scale), dtype=jnp.float32)
                grads = jax.tree.map(lambda g: None if g is None else g * inv_g, g_tot)
                l_mean = l_tot / jnp.asarray(ga, dtype=jnp.float32)

            updates, new_opt = tx.update(grads, opt_state_i, params_i)
            return optax.apply_updates(params_i, updates), new_opt, l_mean

        return _step

    # Safe hardware defaults before auto-tune
    if vram_gb <= 18.0:
        per_dev, remat, use_chunked, chunk_size = (1 if args.model_size == "1A" else 2), "full", True, 512
    elif vram_gb <= 36.0:
        per_dev, remat, use_chunked, chunk_size = 4, "full", False, 512
    else:
        per_dev, remat, use_chunked, chunk_size = 4, "core_only", False, 512
    cap = min(total_seqs, per_dev * n_devices)
    global_mb = n_devices
    cand = cap - (cap % n_devices)
    while cand >= n_devices:
        if total_seqs % cand == 0:
            global_mb = cand
            break
        cand -= n_devices
    micro_batch = global_mb
    grad_accum = max(1, total_seqs // micro_batch)

    if args.auto_tune:
        at_cache_path = out_dir / "autotune_cache.json"
        at_key = (
            f"{device_kind}|n={n_devices}|{args.model_size}|{args.optimizer}|T={seq_len}|"
            f"g={args.global_tokens_per_step}|2e={scfg['stochastic_2exit']}|dt={compute_dtype}|"
            f"memv3|mf={os.environ.get('XLA_PYTHON_CLIENT_MEM_FRACTION', 'def')}"
        )
        loaded_cache = None
        if not args.force_auto_tune and at_cache_path.is_file():
            try:
                raw_c = json.loads(at_cache_path.read_text(encoding="utf-8"))
                if raw_c.get("key") == at_key and isinstance(raw_c.get("winner"), dict):
                    loaded_cache = raw_c["winner"]
            except Exception:
                loaded_cache = None

        if loaded_cache is not None:
            per_dev = int(loaded_cache["pd"])
            micro_batch = int(loaded_cache["mb"])
            grad_accum = int(loaded_cache["ga"])
            remat = str(loaded_cache["remat"])
            use_chunked = bool(loaded_cache["use_chunked"])
            chunk_size = int(loaded_cache.get("chunk_size", 512))
            print(
                f"[AUTOTUNE CACHE HIT] {loaded_cache['name']} | pd={per_dev} ga={grad_accum} "
                f"remat={remat} chunked={use_chunked} cs={chunk_size} ({loaded_cache['tok_per_s']:,.0f} tok/s)",
                flush=True,
            )
        else:
            candidates = _build_autotune_candidates(vram_gb, backend)
            print(
                f"\n=== AUTO-TUNE ({args.model_size} {args.optimizer}, {n_devices}x {device_kind} "
                f"~{vram_gb:.0f}GB, {len(candidates)} cands, 2exit={scfg['stochastic_2exit']}) ===",
                flush=True,
            )
            best_at = None
            sweep_rows = []
            step_idx_d = jax.device_put(np.int32(0), replicated)
            bfc_limit_bytes = int(vram_gb * (1024 ** 3))
            if devices:
                try:
                    _st = devices[0].memory_stats()
                    if isinstance(_st, dict) and _st.get("bytes_limit", 0) > 0:
                        bfc_limit_bytes = int(_st["bytes_limit"])
                except Exception:
                    pass
            for name, pd_c, remat_c, use_ch_c, cs_c in candidates:
                mb_c = pd_c * n_devices
                if mb_c > total_seqs or total_seqs % mb_c != 0:
                    continue
                ga_c = total_seqs // mb_c
                compiled_c = None
                try:
                    cfg_c = make_model_cfg(remat_c)
                    step_c = make_train_step(cfg_c, use_ch_c, cs_c)
                    d_params = jax.tree.map(lambda a: jax.device_put(np.array(jax.device_get(a)), replicated) if a is not None else None, params)
                    d_buffers = jax.tree.map(lambda a: jax.device_put(np.array(jax.device_get(a)), replicated) if a is not None else None, buffers)
                    d_opt = _replicate(tx.init(d_params))
                    d_xa = jax.device_put(np.random.randint(0, vocab_size, (ga_c, mb_c, seq_len), dtype=np.int32), accum_shard)
                    d_ya = jax.device_put(np.random.randint(0, vocab_size, (ga_c, mb_c, seq_len), dtype=np.int32), accum_shard)
                    compiled_c = step_c.lower(d_params, d_buffers, d_opt, d_xa, d_ya, step_idx_d).compile()
                    temp_b, total_b = _estimate_compiled_bytes(compiled_c)
                    if not _autotune_fits_headroom(temp_b, total_b, bfc_limit_bytes):
                        print(
                            f"[AUTOTUNE] {name:16s} | SKIP: XLA peak {temp_b/(1024**3):.1f}GiB temp / "
                            f"{total_b/(1024**3):.1f}GiB tot > safe cap of {bfc_limit_bytes/(1024**3):.1f}GiB BFC",
                            flush=True,
                        )
                        del d_params, d_buffers, d_opt, d_xa, d_ya, step_c, compiled_c
                        gc.collect()
                        jax.clear_caches()
                        continue
                    d_params, d_opt, d_loss = compiled_c(d_params, d_buffers, d_opt, d_xa, d_ya, step_idx_d)
                    d_loss.block_until_ready()
                    t0_a = time.perf_counter()
                    d_params, d_opt, d_loss = compiled_c(d_params, d_buffers, d_opt, d_xa, d_ya, step_idx_d)
                    d_loss.block_until_ready()
                    dt = time.perf_counter() - t0_a
                    tps = (ga_c * mb_c * seq_len) / max(1e-6, dt)
                    lv = float(d_loss)
                    print(
                        f"[AUTOTUNE] {name:16s} | pd={pd_c:2d} ga={ga_c:2d} cs={cs_c:4d} | "
                        f"mem={temp_b/(1024**3):.1f}GiB | {dt:5.2f}s | {tps:8.0f} tok/s | loss={lv:.3f}",
                        flush=True,
                    )
                    sweep_rows.append({"name": name, "pd": pd_c, "ga": ga_c, "remat": remat_c, "chunked": use_ch_c, "cs": cs_c, "temp_gib": round(temp_b / (1024 ** 3), 2), "dt": round(dt, 4), "tok_per_s": round(tps, 1), "loss": round(lv, 4)})
                    if math.isfinite(lv) and (best_at is None or tps > best_at[0]):
                        best_at = (tps, name, pd_c, mb_c, ga_c, remat_c, use_ch_c, cs_c)
                    del d_params, d_buffers, d_opt, d_xa, d_ya, d_loss, step_c, compiled_c
                except Exception as exc:
                    print(f"[AUTOTUNE] {name:16s} | SKIP: {str(exc).splitlines()[0][:100]}", flush=True)
                    if compiled_c is not None:
                        del compiled_c
                gc.collect()
                jax.clear_caches()
            if best_at is not None:
                tps_w, name_w, pd_w, mb_w, ga_w, remat_w, use_ch_w, cs_w = best_at
                per_dev, micro_batch, grad_accum, remat, use_chunked, chunk_size = (
                    pd_w, mb_w, ga_w, remat_w, use_ch_w, cs_w
                )
                print(
                    f"[AUTOTUNE WINNER] {name_w} | pd={pd_w} ga={ga_w} remat={remat_w} "
                    f"chunked={use_ch_w} cs={cs_w} -> {tps_w:,.0f} tok/s\n",
                    flush=True,
                )
                _atomic_write_bytes(
                    at_cache_path,
                    json.dumps(
                        {
                            "key": at_key,
                            "winner": {
                                "name": name_w,
                                "pd": pd_w,
                                "mb": mb_w,
                                "ga": ga_w,
                                "remat": remat_w,
                                "use_chunked": use_ch_w,
                                "chunk_size": cs_w,
                                "tok_per_s": round(tps_w, 1),
                            },
                            "sweep": sweep_rows,
                        },
                        indent=2,
                    ).encode("utf-8"),
                )

    cfg = make_model_cfg(remat)
    train_step = make_train_step(cfg, use_chunked, chunk_size)

    @partial(
        jax.jit,
        in_shardings=(replicated, replicated, batch_shard, batch_shard),
        out_shardings=(replicated, replicated, replicated),
    )
    def eval_step(params_i, buffers_i, xb, yb):
        cp = jax.tree.map(lambda w: w.astype(compute_dtype) if w is not None else None, params_i)
        cb = jax.tree.map(lambda a: a.astype(compute_dtype) if a is not None else None, buffers_i)
        out = forward(cp, cb, xb, cfg)
        lps = [jax.nn.log_softmax(out.logits[k].astype(jnp.float32), axis=-1) for k in range(cfg.loops)]
        nlls = jnp.stack([-jnp.take_along_axis(lp, yb[..., None], axis=-1)[..., 0] for lp in lps], axis=0)
        return (
            jnp.mean(nlls, axis=(1, 2)),
            jnp.mean((nlls[-1] < nlls[0]).astype(jnp.float32)),
            jnp.mean(-jnp.log(jnp.maximum(jnp.mean(jnp.exp(-nlls), axis=0), 1e-30))),
        )

    def run_validation(params_i, buffers_i, n_batches: int = 4) -> dict:
        val_bs = max(n_devices, min(4, micro_batch))
        out = {}
        for name, vpath in (("stage12_val", val_paths[0]), ("stage3_val", val_paths[1])):
            vs = PackedShardStream([vpath], seq_len)
            ce_s = np.zeros(cfg.loops, dtype=np.float64)
            fr_s, mx_s = 0.0, 0.0
            for _ in range(n_batches):
                vx, vy = vs.next_batch(val_bs)
                ec, fr, mx = eval_step(params_i, buffers_i, jax.device_put(vx, batch_shard), jax.device_put(vy, batch_shard))
                ce_s += np.asarray(ec, dtype=np.float64)
                fr_s += float(fr)
                mx_s += float(mx)
            ces = (ce_s / n_batches).tolist()
            out[name] = {
                "exit_ppl": [round(math.exp(min(20.0, x)), 2) for x in ces],
                "d4_minus_d1": round(ces[-1] - ces[0], 4),
                "pct_d4_lt_d1": round((fr_s / n_batches) * 100.0, 1),
                "mix_ppl": round(math.exp(min(20.0, mx_s / n_batches)), 2),
            }
        return out

    @partial(
        jax.jit,
        in_shardings=(replicated, replicated, batch_shard, batch_shard),
        out_shardings=(replicated, replicated, replicated),
    )
    def _c3_probe_step(params_i, buffers_i, xb, yb):
        cp = jax.tree.map(lambda w: w.astype(compute_dtype) if w is not None else None, params_i)
        cb = jax.tree.map(lambda a: a.astype(compute_dtype) if a is not None else None, buffers_i)
        out = forward(cp, cb, xb, cfg, diagnostics=True)
        sig = trajectory_loss(out.logits, yb, signal=scfg["signal"], checkpoint_loss=True, compute_movement=False)
        gp = jnp.maximum(sig.gain, 0.0)
        util_vec = (
            jnp.mean(out.activations.astype(jnp.float32) * gp[..., None], axis=(0, 1))
            if out.activations is not None
            else jnp.zeros((cfg.d_ff,), dtype=jnp.float32)
        )
        if out.head_entropy is None:
            ent = jnp.asarray(0.0, dtype=jnp.float32)
        elif migration is not None and "core_fast_parents" in migration:
            ent = jnp.mean(
                family_weighted_head_entropy(out.head_entropy, migration["core_fast_parents"], migration["core_lag_parents"])
            )
        else:
            ent = jnp.mean(out.head_entropy)
        return jnp.mean(gp), ent, util_vec

    class C3GaleforceShardController:
        def __init__(
            self,
            n_shards: int,
            shard_tokens: list[int],
            eta: float = 0.35,
            max_probe_shards: int = 24,
        ):
            self.n_shards = n_shards
            self.eta = eta
            self.max_probe_shards = int(max_probe_shards)
            base = np.asarray(shard_tokens, dtype=np.float64)
            self.base_prior = base / np.sum(base) if np.sum(base) > 0 else np.full(n_shards, 1.0 / n_shards)
            self.min_w = 0.5 * self.base_prior
            self.max_w = np.minimum(0.30, 2.0 * self.base_prior)
            self.weights = self.base_prior.copy()
            self.last_gains = np.zeros(n_shards, dtype=np.float64)
            self.last_ents = np.zeros(n_shards, dtype=np.float64)
            self.probe_cursor = 0
            self.phase = "deepen"
            self.niche = 0

        def _project_bounds(self, w: np.ndarray) -> np.ndarray:
            w = np.maximum(w, 0.0)
            s = float(np.sum(w))
            w = (w / s) if s > 0 else self.base_prior.copy()
            for _ in range(12):
                w = np.clip(w, self.min_w, self.max_w)
                w /= np.sum(w)
            return w

        def state(self) -> dict:
            return {
                "weights": [float(x) for x in self.weights],
                "phase": self.phase,
                "niche": int(self.niche),
                "probe_cursor": int(self.probe_cursor),
                "last_gains": [float(x) for x in self.last_gains],
                "last_ents": [float(x) for x in self.last_ents],
            }

        def load_state(self, st: dict | None) -> None:
            if not isinstance(st, dict):
                return
            w = st.get("weights")
            if w is not None and len(w) == self.n_shards:
                self.weights = self._project_bounds(np.asarray(w, dtype=np.float64))
            self.phase = str(st.get("phase", "deepen"))
            self.niche = int(st.get("niche", 0))
            self.probe_cursor = int(st.get("probe_cursor", 0)) % max(1, self.n_shards)
            lg = st.get("last_gains")
            if lg is not None and len(lg) == self.n_shards:
                self.last_gains = np.asarray(lg, dtype=np.float64)
            le = st.get("last_ents")
            if le is not None and len(le) == self.n_shards:
                self.last_ents = np.asarray(le, dtype=np.float64)

        def update(self, params_i, buffers_i, stream: PackedShardStream, probe_bs: int):
            if 0 < self.max_probe_shards < self.n_shards:
                idxs = [(self.probe_cursor + j) % self.n_shards for j in range(self.max_probe_shards)]
                self.probe_cursor = (self.probe_cursor + self.max_probe_shards) % self.n_shards
            else:
                idxs = list(range(self.n_shards))
            util_np = (
                np.asarray(jax.device_get(buffers_i.utility), dtype=np.float32).copy()
                if buffers_i.utility is not None
                else np.zeros((cfg.d_ff, cfg.skills), dtype=np.float32)
            )
            for i in idxs:
                seqs = np.stack([stream._read_one(i) for _ in range(probe_bs)], axis=0)
                g, e, uvec = _c3_probe_step(
                    params_i, buffers_i,
                    jax.device_put(seqs[:, :-1], batch_shard),
                    jax.device_put(seqs[:, 1:], batch_shard),
                )
                g_v = max(0.0, float(g))
                e_v = max(0.0, float(e))
                self.last_gains[i] = 0.5 * self.last_gains[i] + 0.5 * g_v if self.last_gains[i] > 0 else g_v
                self.last_ents[i] = 0.5 * self.last_ents[i] + 0.5 * e_v if self.last_ents[i] > 0 else e_v
                sk = i % cfg.skills
                util_np[:, sk] = 0.9 * util_np[:, sk] + 0.1 * np.asarray(uvec, dtype=np.float32)
            gains = self.last_gains
            ents = self.last_ents
            nli = _niche_lock_index(util_np)
            z_g = (gains - float(np.mean(gains))) / (float(np.std(gains)) + 1e-6)
            z_e = (ents - float(np.mean(ents))) / (float(np.std(ents)) + 1e-6)
            score = 0.7 * z_g + 0.3 * z_e
            logits = np.log(np.maximum(self.weights, 1e-30)) + self.eta * score
            logits -= np.max(logits)
            w = np.exp(logits)
            w /= np.sum(w)
            if self.phase == "deepen" and nli >= 0.10:
                self.niche = int(np.argmax(w))
                anchor = util_np[:, self.niche % cfg.skills]
                sims = (util_np * anchor[:, None]).sum(axis=0) / np.maximum(
                    np.linalg.norm(util_np, axis=0) * np.linalg.norm(anchor), 1e-30
                )
                sims[self.niche % cfg.skills] = 0.0
                w_b = np.maximum(sims, 0.0)
                if float(np.sum(w_b)) <= 0.0:
                    w_b = np.ones_like(w_b)
                    w_b[self.niche % cfg.skills] = 0.0
                w = np.resize(w_b / np.sum(w_b), self.n_shards)
                self.phase = "bridge"
            elif self.phase == "bridge":
                self.phase = "deepen"
                self.niche = int(np.argmax(score))
            w = self._project_bounds(0.85 * (w / np.sum(w)) + 0.15 * self.base_prior)
            self.weights = w
            stream.set_weights(w.tolist())
            new_mix = (
                np.asarray(jax.device_get(buffers_i.skill_mix), dtype=np.float32).copy()
                if buffers_i.skill_mix is not None
                else np.full((cfg.skills,), 1.0 / cfg.skills, dtype=np.float32)
            )
            target_mix = np.zeros((cfg.skills,), dtype=np.float32)
            for i in range(self.n_shards):
                target_mix[i % cfg.skills] += float(w[i])
            target_mix /= max(float(np.sum(target_mix)), 1e-8)
            new_mix = 0.8 * new_mix + 0.2 * target_mix
            new_buffers = buffers_i._replace(
                utility=jax.device_put(jnp.asarray(util_np, dtype=jnp.float32), replicated),
                skill_mix=jax.device_put(jnp.asarray(new_mix, dtype=jnp.float32), replicated),
            )
            return new_buffers, {
                "phase": self.phase,
                "probed": len(idxs),
                "nli": round(nli, 4),
                "min_w": round(float(w.min()), 4),
                "max_w": round(float(w.max()), 4),
            }

    c3_controller = (
        C3GaleforceShardController(
            len(train_paths),
            train_tokens,
            max_probe_shards=args.c3_probe_shards,
        )
        if scfg["use_c3"]
        else None
    )
    if c3_controller is not None:
        c3_controller.load_state(meta.get("c3"))
        train_stream.set_weights(c3_controller.weights.tolist())

    log_path = out_dir / "train_log.jsonl"
    start_step = int(meta["stage_step"])
    global_tokens = int(meta["global_tokens"])

    if start_step == 0:
        ev0 = run_validation(params, buffers)
        print(f"[STEP-0 EVAL {args.stage} ({opt_schema})] {ev0}", flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"event": "step0_eval", "stage": args.stage, "opt_schema": opt_schema, "step": 0, "global_tokens": global_tokens, **ev0}) + "\n")

    if start_step >= stage_total_steps:
        print(f"Stage {args.stage} ({opt_schema}) already COMPLETE at {start_step}/{stage_total_steps}.", flush=True)
        return 0

    t_start = time.perf_counter()
    t_win = t_start
    win_tokens = 0
    last_step = start_step
    last_stream_state = train_stream.state()
    if max_hours is not None:
        deadline_str = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(time.time() + max_hours * 3600.0))
        print(f"[COST GUARD] max_hours={max_hours:.2f} | hard stop deadline={deadline_str}", flush=True)

    prefetcher = None
    if not args.no_prefetch:
        prefetcher = AsyncBatchPrefetcher(
            train_stream,
            grad_accum=grad_accum,
            micro_batch=micro_batch,
            put_fn=lambda arr: jax.device_put(arr, accum_shard),
            maxsize=2,
        )
        prefetcher.start()

    try:
        for step in range(start_step + 1, stage_total_steps + 1):
            if prefetcher is not None:
                x_acc, y_acc, last_stream_state = prefetcher.next_step_batch()
            else:
                xs, ys = [], []
                for _ in range(grad_accum):
                    xb, yb = train_stream.next_batch(micro_batch)
                    xs.append(xb)
                    ys.append(yb)
                x_acc = jax.device_put(np.stack(xs, axis=0), accum_shard)
                y_acc = jax.device_put(np.stack(ys, axis=0), accum_shard)
                last_stream_state = train_stream.state()

            step_idx_arr = jax.device_put(np.int32(step), replicated)
            params, opt_state, loss = train_step(params, buffers, opt_state, x_acc, y_acc, step_idx_arr)
            global_tokens += tokens_per_step
            win_tokens += tokens_per_step
            last_step = step
            elapsed_hr = (time.perf_counter() - t_start) / 3600.0

            if step == start_step + 1 or step % args.log_every == 0 or step == stage_total_steps:
                lv = float(loss)
                assert math.isfinite(lv), f"Non-finite loss at step {step}: {lv}"
                now = time.perf_counter()
                tps = win_tokens / max(1e-6, now - t_win)
                lr_val = float(lr_schedule(step - 1))
                rec = {
                    "stage": args.stage,
                    "opt_schema": opt_schema,
                    "step": step,
                    "global_tokens": global_tokens,
                    "loss": round(lv, 4),
                    "lr": round(lr_val, 7),
                    "tok_per_s": round(tps, 1),
                    "elapsed_hr": round(elapsed_hr, 3),
                }
                print(
                    f"[{args.stage}/{opt_schema}] step={step:6d}/{stage_total_steps} tok={global_tokens/1e9:6.3f}B "
                    f"loss={rec['loss']:.4f} lr={lr_val:.2e} tok/s={rec['tok_per_s']:7.0f} hr={elapsed_hr:5.2f}",
                    flush=True,
                )
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                t_win = now
                win_tokens = 0

            if step % args.eval_every == 0 or step == stage_total_steps:
                ev = run_validation(params, buffers)
                print(f"[EVAL {args.stage} step={step}] {ev}", flush=True)
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"event": "eval", "stage": args.stage, "opt_schema": opt_schema, "step": step, "global_tokens": global_tokens, **ev}) + "\n")
                if c3_controller is not None and step < stage_total_steps:
                    if prefetcher is not None:
                        prefetcher.reset_to(last_stream_state)
                    probe_bs = max(n_devices, min(2, micro_batch))
                    buffers, c3_info = c3_controller.update(params, buffers, train_stream, probe_bs)
                    last_stream_state = train_stream.state()
                    print(f"[C3-GALEFORCE step={step}] {c3_info}", flush=True)
                    with log_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"event": "c3", "stage": args.stage, "step": step, **c3_info}) + "\n")
                    if prefetcher is not None:
                        prefetcher.start()

            do_sync = (step % args.sync_every == 0)
            if step % args.ckpt_every == 0 or do_sync:
                meta = {
                    "stage": args.stage,
                    "opt_schema": opt_schema,
                    "stage_step": step,
                    "global_tokens": global_tokens,
                    "stream": last_stream_state,
                    "c3": c3_controller.state() if c3_controller is not None else None,
                }
                save_checkpoint("ckpt_latest", params, buffers, opt_state, meta, sync=do_sync)

            if step % args.lfbin_every == 0:
                export_lfbin_snapshot(f"{args.run_id}_{args.stage}_{opt_schema}_step{step}", params, buffers, sync=do_sync)

            hit_budget = max_hours is not None and elapsed_hr >= max_hours
            if (stop_requested["flag"] or hit_budget) and step < stage_total_steps:
                reason = stop_requested["reason"] or f"max_hours_{max_hours:.2f}"
                print(f"\n[GRACEFUL STOP] reason={reason} step={step}/{stage_total_steps}", flush=True)
                meta = {
                    "stage": args.stage,
                    "opt_schema": opt_schema,
                    "stage_step": step,
                    "global_tokens": global_tokens,
                    "stream": last_stream_state,
                    "c3": c3_controller.state() if c3_controller is not None else None,
                }
                save_checkpoint("ckpt_latest", params, buffers, opt_state, meta, sync=True)
                export_lfbin_snapshot(f"{args.run_id}_{args.stage}_{opt_schema}_stop{step}", params, buffers, sync=True)
                return 0
        else:
            meta = {
                "stage": args.stage,
                "opt_schema": opt_schema,
                "stage_step": last_step,
                "global_tokens": global_tokens,
                "stream": last_stream_state,
                "c3": c3_controller.state() if c3_controller is not None else None,
            }
            anchor_tag = f"anchor_{args.stage}_{opt_schema}"
            save_checkpoint("ckpt_latest", params, buffers, opt_state, meta, sync=True)
            save_checkpoint(anchor_tag, params, buffers, opt_state, meta, sync=True)
            export_lfbin_snapshot(f"{args.run_id}_{args.stage}_{opt_schema}_final", params, buffers, sync=True)
            print(f"\n[STAGE {args.stage} ({opt_schema}) COMPLETE] global_tokens={global_tokens:,} anchor={anchor_tag}", flush=True)
    finally:
        if prefetcher is not None:
            prefetcher.stop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
