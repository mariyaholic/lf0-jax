# SPDX-License-Identifier: Apache-2.0
"""Headless multi-GPU Vultr JAX trainer for lf0 A2-GALEFORCE (1C 99.4M / 1A 159.8M).

Supports 1x L40S, 1x A40, 1x A100, 1x GH200, and 2x/4x/8x multi-GPU data parallelism
with Muon+AdamW (or AdamW control), optional 1C->1A in-place width growth, /dev/shm
RAM shard caching, hardware auto-tuning, C3-GALEFORCE with family-weighted head
entropy, budget/hour hard stops, SIGTERM/SIGINT graceful checkpointing, and periodic
Modal volume sync.
"""

from __future__ import annotations

import argparse
from functools import partial
import gc
import json
import math
import os
from pathlib import Path
import pickle
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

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
        "use_c3": True,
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
        "use_c3": True,
        "stochastic_2exit": True,
        "signal": "S0-Mono",
    },
}


def _clean_modal_env() -> dict[str, str]:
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


def _modal_get(volume: str, remote_path: str, local_dir: Path, check: bool = True) -> bool:
    local_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "modal", "volume", "get", "--force", volume, remote_path, str(local_dir)]
    res = subprocess.run(cmd, env=_clean_modal_env(), capture_output=not check, text=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"modal volume get failed for {remote_path}")
    return res.returncode == 0


def _modal_put(volume: str, local_path: Path, remote_path: str) -> None:
    cmd = [sys.executable, "-m", "modal", "volume", "put", "--force", volume, str(local_path), remote_path]
    for attempt in range(1, 4):
        res = subprocess.run(cmd, env=_clean_modal_env(), capture_output=True, text=True)
        if res.returncode == 0:
            return
        print(f"[WARN] modal put attempt {attempt} failed for {remote_path}: {res.stderr.strip()[:240]}", flush=True)
        time.sleep(3 * attempt)
    raise RuntimeError(f"modal volume put failed after 3 attempts: {remote_path}")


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
    preset["seq_len"] = int(args.seq_len)
    return preset


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Headless multi-GPU Vultr trainer for lf0 A2-GALEFORCE.")
    p.add_argument("--run-id", type=str, default="lf0_a2_v1_wsd")
    p.add_argument("--model-size", choices=("1C", "1A"), default="1C")
    p.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    p.add_argument("--stage", choices=tuple(STAGE_PRESETS.keys()), default="grow1c_pilot")
    p.add_argument("--corpus", choices=("v1", "v2_plateau", "v2_decay", "v2", "v1+v2"), default=None)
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
    p.add_argument("--no-modal-sync", action="store_true")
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
    def __init__(self, shard_paths: list[Path], seq_len: int, seed: int = 2026):
        self.paths = shard_paths
        self.seq_len = seq_len
        n = len(shard_paths)
        self.offsets = [0] * n
        self.cursor = 0
        self._mmaps: dict[int, np.memmap] = {}
        self.weights: np.ndarray | None = None
        self._rng = np.random.default_rng(seed)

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
        return {"cursor": int(self.cursor), "offsets": [int(o) for o in self.offsets]}

    def load_state(self, st: dict | None) -> None:
        if not isinstance(st, dict):
            return
        self.cursor = int(st.get("cursor", 0)) % len(self.paths)
        offs = st.get("offsets", [])
        if len(offs) == len(self.paths):
            self.offsets = [int(o) for o in offs]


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
    need_bytes = 20 * 1024 * 1024 * 1024  # reserve headroom for v1+v2 + 8 GB free
    if usage.free > need_bytes:
        target = shm / "lf0_data"
        target.mkdir(parents=True, exist_ok=True)
        print(f"Using /dev/shm RAM cache ({usage.free / (1024**3):.1f} GiB free)", flush=True)
        return target
    print(f"[WARN] /dev/shm free={usage.free / (1024**3):.1f} GiB too small for --ram-cache; using disk.", flush=True)
    return base_data_dir


def _pull_corpus(
    corpus_mode: str,
    data_root: Path,
    volume: str,
    no_sync: bool,
) -> tuple[int, list[Path], list[int], list[Path]]:
    v1_dir = data_root / "v1"
    v2_dir = data_root / "v2"
    v1_man_path = v1_dir / "manifest.json"
    if not v1_man_path.is_file():
        if no_sync:
            raise FileNotFoundError(f"Missing {v1_man_path}")
        _modal_get(volume, "/lf0_data/v1/manifest.json", v1_dir, check=True)
    v1_man = json.loads(v1_man_path.read_text(encoding="utf-8"))
    vocab_size = int(v1_man["vocab_size"])

    val_rels = [
        v1_man["splits"]["stage12_val"]["shards"][0]["path"].replace("/vol/lf0_data/v1/", ""),
        v1_man["splits"]["stage3_val"]["shards"][0]["path"].replace("/vol/lf0_data/v1/", ""),
    ]
    val_paths: list[Path] = []
    for rel in val_rels:
        dst = v1_dir / rel
        if not dst.is_file():
            if no_sync:
                raise FileNotFoundError(f"Missing val shard {dst}")
            print(f"Pulling v1 val shard {rel}...", flush=True)
            _modal_get(volume, f"/lf0_data/v1/{rel}", dst.parent, check=True)
        val_paths.append(dst)

    train_paths: list[Path] = []
    train_tokens: list[int] = []
    seen_sha: set[str] = set()

    if corpus_mode in {"v1", "v1+v2"}:
        for split_key in ("stage12_train", "stage3_train"):
            for sh in v1_man["splits"][split_key]["shards"]:
                sha = sh.get("sha256", sh["path"])
                if sha in seen_sha:
                    continue
                seen_sha.add(sha)
                rel = sh["path"].replace("/vol/lf0_data/v1/", "")
                dst = v1_dir / rel
                if not dst.is_file():
                    if no_sync:
                        raise FileNotFoundError(f"Missing v1 shard {dst}")
                    print(f"Pulling v1 train shard {rel}...", flush=True)
                    _modal_get(volume, f"/lf0_data/v1/{rel}", dst.parent, check=True)
                train_paths.append(dst)
                train_tokens.append(int(sh["tokens"]))

    if corpus_mode in {"v2", "v2_plateau", "v2_decay", "v1+v2"}:
        if corpus_mode == "v2_decay":
            remote_cands = [("/lf0_data/v2/decay", v2_dir / "decay")]
        elif corpus_mode == "v2_plateau":
            remote_cands = [("/lf0_data/v2/plateau", v2_dir / "plateau"), ("/lf0_data/v2", v2_dir)]
        else:
            remote_cands = [("/lf0_data/v2/plateau", v2_dir / "plateau"), ("/lf0_data/v2", v2_dir)]

        v2_remote_root = None
        v2_local_root = None
        for r_root, l_root in remote_cands:
            mp = l_root / "manifest.json"
            if mp.is_file():
                v2_remote_root, v2_local_root = r_root, l_root
                break
            if not no_sync and _modal_get(volume, f"{r_root}/manifest.json", l_root, check=False):
                v2_remote_root, v2_local_root = r_root, l_root
                break
        if v2_remote_root is None or v2_local_root is None:
            raise FileNotFoundError(f"Could not find v2 manifest for corpus={corpus_mode}")

        v2_man = json.loads((v2_local_root / "manifest.json").read_text(encoding="utf-8"))
        splits_map = v2_man.get("splits", {})
        split_key = next(
            (k for k in ("v2_plateau_train", "v2_decay_train", "v2_train") if k in splits_map),
            None,
        )
        if split_key is None:
            raise KeyError(f"No recognized v2 train split in {v2_local_root / 'manifest.json'}: {list(splits_map.keys())}")
        prefix = f"/vol{v2_remote_root}/"
        for sh in splits_map[split_key]["shards"]:
            sha = sh.get("sha256", sh["path"])
            if sha in seen_sha:
                continue
            seen_sha.add(sha)
            rel = sh["path"].replace(prefix, "").replace("/vol/lf0_data/v2/", "")
            dst = v2_local_root / rel
            if not dst.is_file():
                if no_sync:
                    raise FileNotFoundError(f"Missing v2 shard {dst}")
                print(f"Pulling v2 train shard {v2_remote_root}/{rel}...", flush=True)
                _modal_get(volume, f"{v2_remote_root}/{rel}", dst.parent, check=True)
            train_paths.append(dst)
            train_tokens.append(int(sh["tokens"]))

    assert train_paths, f"No train shards loaded for corpus={corpus_mode}"
    print(f"Corpus ready ({corpus_mode}): {len(train_paths)} shards, {sum(train_tokens):,} tokens, 2 v1 val shards", flush=True)
    return vocab_size, train_paths, train_tokens, val_paths


def main() -> int:
    args = _parse_args()
    if args.check_only:
        return _run_check_only(args)

    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import optax

    from lf0_jax.export_lfbin import write_lfbin
    from lf0_jax.growth import family_weighted_head_entropy, grow_width
    from lf0_jax.model import ModelConfig, forward, to_numpy_state_dict
    from lf0_jax.optim import build_lf0_optimizer, count_optimizer_params
    from lf0_jax.signals import chunked_head_trajectory_loss, trajectory_loss

    scfg = _resolve_stage_cfg(args)
    mspec = MODEL_SPECS[args.model_size]
    max_hours = _compute_max_hours(args)
    exp_name = f"grow_{args.model_size.lower()}_{args.optimizer}_{args.stage}"
    opt_schema = f"{args.model_size}_{args.optimizer}"
    seed_tag = args.seed_tag or mspec["default_seed"]
    remote_run_dir = f"/lf0_runs/{args.run_id}"
    remote_exp_dir = f"{remote_run_dir}/{exp_name}"

    work_dir = args.work_dir.resolve()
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
    ampere_plus = backend == "gpu" and any(
        k in kind_l
        for k in (
            "h100", "h200", "b200", "a100", "a40", "a6000", "a10",
            "l4", "l40", "rtx 30", "rtx 40", "rtx 50", "ada", "hopper", "blackwell",
        )
    )
    compute_dtype = jnp.float16 if (backend == "gpu" and not ampere_plus) else jnp.bfloat16
    ns_dtype = jnp.float32 if compute_dtype == jnp.float16 else jnp.bfloat16
    loss_scale = 128.0 if compute_dtype == jnp.float16 else 1.0

    print(
        f"JAX {jax.__version__} | {backend} | {n_devices}x {device_kind} | "
        f"dtype={compute_dtype} ns={ns_dtype} | exp={exp_name} | max_hours={max_hours}",
        flush=True,
    )

    mesh = Mesh(np.array(devices), ("data",))
    replicated = NamedSharding(mesh, P())
    batch_shard = NamedSharding(mesh, P("data", None))
    accum_shard = NamedSharding(mesh, P(None, "data", None))

    def _replicate(tree):
        return jax.tree.map(lambda a: jax.device_put(a, replicated) if hasattr(a, "dtype") else a, tree)

    vocab_size, train_paths, train_tokens, val_paths = _pull_corpus(
        scfg["corpus"], data_root, args.modal_volume, args.no_modal_sync
    )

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
        if sync:
            _sync_dir_to_modal(cdir, f"{remote_exp_dir}/{tag}")
            _sync_file_to_modal(out_dir / "train_log.jsonl", f"{remote_exp_dir}/train_log.jsonl")
        return cdir

    def export_lfbin_snapshot(name: str, params, buffers, sync: bool = False) -> Path:
        out_path = out_dir / f"{name}.lfbin"
        tmp_path = out_dir / f"{name}.lfbin.tmp"
        sd = to_numpy_state_dict(jax.device_get(params), jax.device_get(buffers))
        write_lfbin(tmp_path, sd, make_model_cfg("full"), quant_mode="f16")
        os.replace(tmp_path, out_path)
        print(f"[LFBIN exported] {out_path.name} ({out_path.stat().st_size / (1024*1024):.1f} MiB)", flush=True)
        if sync:
            _sync_file_to_modal(out_path, f"{remote_exp_dir}/{out_path.name}")
        return out_path

    # --- Load checkpoint or seed (or run in-place 1C -> 1A growth) ---
    latest_dir = out_dir / "ckpt_latest"
    if not (latest_dir / "state.pkl").is_file() and not args.no_modal_sync:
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

        # Verify step-0 FP32 logit KL parity (< 1e-4).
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

    train_stream = PackedShardStream(train_paths, seq_len, seed=2026)
    train_stream.load_state(meta.get("stream", {}))

    def make_train_step(cfg_i: ModelConfig, use_chunked_i: bool):
        @partial(
            jax.jit,
            donate_argnums=(0, 2),
            in_shardings=(replicated, replicated, replicated, accum_shard, accum_shard, replicated),
            out_shardings=(replicated, replicated, replicated),
        )
        def _step(params_i, buffers_i, opt_state_i, x_acc, y_acc, step_idx):
            def micro_grad(carry, item):
                g_sum, l_sum = carry
                xb, yb, micro_i = item
                se = ((step_idx + micro_i) % (cfg_i.loops - 1)) if scfg["stochastic_2exit"] else None

                def loss_fn(mp):
                    cp = jax.tree.map(lambda w: w.astype(compute_dtype) if w is not None else None, mp)
                    cb = jax.tree.map(lambda a: a.astype(compute_dtype) if a is not None else None, buffers_i)
                    if use_chunked_i:
                        out = forward(cp, cb, xb, cfg_i, return_hidden=True, sample_early_exit=se)
                        base_loss = chunked_head_trajectory_loss(
                            out.logits, cp.head_w, yb, signal=scfg["signal"],
                            chunk_size=512, sample_early_exit=se, full_depth=cfg_i.loops,
                        )
                    else:
                        out = forward(cp, cb, xb, cfg_i, return_hidden=False, sample_early_exit=se)
                        base_loss = trajectory_loss(
                            out.logits, yb, signal=scfg["signal"], checkpoint_loss=False,
                            compute_movement=False, sample_early_exit=se, full_depth=cfg_i.loops,
                        ).loss
                    return base_loss * jnp.asarray(loss_scale, dtype=jnp.float32)

                scaled_loss, grads = jax.value_and_grad(loss_fn)(params_i)
                return (
                    jax.tree.map(lambda a, b: a + b, g_sum, grads),
                    l_sum + scaled_loss / jnp.asarray(loss_scale, dtype=jnp.float32),
                ), None

            zero_g = jax.tree.map(jnp.zeros_like, params_i)
            micro_idxs = jnp.arange(x_acc.shape[0], dtype=jnp.int32)
            (g_tot, l_tot), _ = jax.lax.scan(
                micro_grad, (zero_g, jnp.asarray(0.0, dtype=jnp.float32)), (x_acc, y_acc, micro_idxs)
            )
            inv_g = jnp.asarray(1.0 / (x_acc.shape[0] * loss_scale), dtype=jnp.float32)
            grads = jax.tree.map(lambda g: g * inv_g, g_tot)
            updates, new_opt = tx.update(grads, opt_state_i, params_i)
            return optax.apply_updates(params_i, updates), new_opt, l_tot / jnp.asarray(x_acc.shape[0], dtype=jnp.float32)

        return _step

    # Defaults for 48-80GB GPUs before auto-tune
    per_dev, remat, use_chunked = 4, "core_only", False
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
        print(f"\n=== AUTO-TUNE ({args.model_size} {args.optimizer}, {n_devices}x {device_kind}, 2exit={scfg['stochastic_2exit']}) ===", flush=True)
        candidates = [
            ("direct_pd4_full", 4, "full", False),
            ("direct_pd4_core", 4, "core_only", False),
            ("direct_pd8_full", 8, "full", False),
            ("direct_pd8_core", 8, "core_only", False),
            ("direct_pd16_full", 16, "full", False),
            ("direct_pd4_none", 4, "none", False),
            ("chunk_pd2_full", 2, "full", True),
            ("chunk_pd4_full", 4, "full", True),
            ("chunk_pd1_full", 1, "full", True),
        ]
        best_at = None
        step_idx_d = jax.device_put(np.int32(0), replicated)
        for name, pd_c, remat_c, use_ch_c in candidates:
            mb_c = pd_c * n_devices
            if mb_c > total_seqs or total_seqs % mb_c != 0:
                continue
            ga_c = total_seqs // mb_c
            try:
                cfg_c = make_model_cfg(remat_c)
                step_c = make_train_step(cfg_c, use_ch_c)
                d_params = jax.tree.map(lambda a: jax.device_put(np.array(jax.device_get(a)), replicated) if a is not None else None, params)
                d_buffers = jax.tree.map(lambda a: jax.device_put(np.array(jax.device_get(a)), replicated) if a is not None else None, buffers)
                d_opt = _replicate(tx.init(d_params))
                d_xa = jax.device_put(np.random.randint(0, vocab_size, (ga_c, mb_c, seq_len), dtype=np.int32), accum_shard)
                d_ya = jax.device_put(np.random.randint(0, vocab_size, (ga_c, mb_c, seq_len), dtype=np.int32), accum_shard)
                d_params, d_opt, d_loss = step_c(d_params, d_buffers, d_opt, d_xa, d_ya, step_idx_d)
                d_loss.block_until_ready()
                t0_a = time.perf_counter()
                d_params, d_opt, d_loss = step_c(d_params, d_buffers, d_opt, d_xa, d_ya, step_idx_d)
                d_loss.block_until_ready()
                dt = time.perf_counter() - t0_a
                tps = (ga_c * mb_c * seq_len) / max(1e-6, dt)
                lv = float(d_loss)
                print(f"[AUTOTUNE] {name:16s} | pd={pd_c:2d} ga={ga_c:2d} | {dt:5.2f}s | {tps:8.0f} tok/s | loss={lv:.3f}", flush=True)
                if math.isfinite(lv) and (best_at is None or tps > best_at[0]):
                    best_at = (tps, name, pd_c, mb_c, ga_c, remat_c, use_ch_c)
                del d_params, d_buffers, d_opt, d_xa, d_ya, d_loss, step_c
            except Exception as exc:
                print(f"[AUTOTUNE] {name:16s} | SKIP: {str(exc).splitlines()[0][:100]}", flush=True)
            gc.collect()
            jax.clear_caches()
        if best_at is not None:
            tps_w, name_w, pd_w, mb_w, ga_w, remat_w, use_ch_w = best_at
            per_dev, micro_batch, grad_accum, remat, use_chunked = pd_w, mb_w, ga_w, remat_w, use_ch_w
            print(f"[AUTOTUNE WINNER] {name_w} | pd={pd_w} ga={ga_w} remat={remat_w} chunked={use_ch_w} -> {tps_w:,.0f} tok/s\n", flush=True)

    cfg = make_model_cfg(remat)
    train_step = make_train_step(cfg, use_chunked)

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
        def __init__(self, n_shards: int, shard_tokens: list[int], eta: float = 0.35):
            self.n_shards = n_shards
            self.eta = eta
            base = np.asarray(shard_tokens, dtype=np.float64)
            self.base_prior = base / np.sum(base) if np.sum(base) > 0 else np.full(n_shards, 1.0 / n_shards)
            self.min_w = 0.5 * self.base_prior
            self.max_w = np.minimum(0.15, 2.0 * self.base_prior)
            self.weights = self.base_prior.copy()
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
            return {"weights": [float(x) for x in self.weights], "phase": self.phase, "niche": int(self.niche)}

        def load_state(self, st: dict | None) -> None:
            if not isinstance(st, dict):
                return
            w = st.get("weights")
            if w is not None and len(w) == self.n_shards:
                self.weights = self._project_bounds(np.asarray(w, dtype=np.float64))
            self.phase = str(st.get("phase", "deepen"))
            self.niche = int(st.get("niche", 0))

        def update(self, params_i, buffers_i, stream: PackedShardStream, probe_bs: int):
            gains = np.zeros(self.n_shards, dtype=np.float64)
            ents = np.zeros(self.n_shards, dtype=np.float64)
            util_np = (
                np.asarray(jax.device_get(buffers_i.utility), dtype=np.float32).copy()
                if buffers_i.utility is not None
                else np.zeros((cfg.d_ff, cfg.skills), dtype=np.float32)
            )
            for i in range(self.n_shards):
                seqs = np.stack([stream._read_one(i) for _ in range(probe_bs)], axis=0)
                g, e, uvec = _c3_probe_step(
                    params_i, buffers_i,
                    jax.device_put(seqs[:, :-1], batch_shard),
                    jax.device_put(seqs[:, 1:], batch_shard),
                )
                gains[i] = max(0.0, float(g))
                ents[i] = max(0.0, float(e))
                sk = i % cfg.skills
                util_np[:, sk] = 0.9 * util_np[:, sk] + 0.1 * np.asarray(uvec, dtype=np.float32)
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
                "nli": round(nli, 4),
                "min_w": round(float(w.min()), 4),
                "max_w": round(float(w.max()), 4),
            }

    c3_controller = C3GaleforceShardController(len(train_paths), train_tokens) if scfg["use_c3"] else None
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
    if max_hours is not None:
        deadline_str = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(time.time() + max_hours * 3600.0))
        print(f"[COST GUARD] max_hours={max_hours:.2f} | hard stop deadline={deadline_str}", flush=True)

    for step in range(start_step + 1, stage_total_steps + 1):
        xs, ys = [], []
        for _ in range(grad_accum):
            xb, yb = train_stream.next_batch(micro_batch)
            xs.append(xb)
            ys.append(yb)
        x_acc = jax.device_put(np.stack(xs, axis=0), accum_shard)
        y_acc = jax.device_put(np.stack(ys, axis=0), accum_shard)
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
                probe_bs = max(n_devices, min(2, micro_batch))
                buffers, c3_info = c3_controller.update(params, buffers, train_stream, probe_bs)
                print(f"[C3-GALEFORCE step={step}] {c3_info}", flush=True)
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"event": "c3", "stage": args.stage, "step": step, **c3_info}) + "\n")

        do_sync = (step % args.sync_every == 0)
        if step % args.ckpt_every == 0 or do_sync:
            meta = {
                "stage": args.stage,
                "opt_schema": opt_schema,
                "stage_step": step,
                "global_tokens": global_tokens,
                "stream": train_stream.state(),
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
                "stream": train_stream.state(),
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
            "stream": train_stream.state(),
            "c3": c3_controller.state() if c3_controller is not None else None,
        }
        anchor_tag = f"anchor_{args.stage}_{opt_schema}"
        save_checkpoint("ckpt_latest", params, buffers, opt_state, meta, sync=True)
        save_checkpoint(anchor_tag, params, buffers, opt_state, meta, sync=True)
        export_lfbin_snapshot(f"{args.run_id}_{args.stage}_{opt_schema}_final", params, buffers, sync=True)
        print(f"\n[STAGE {args.stage} ({opt_schema}) COMPLETE] global_tokens={global_tokens:,} anchor={anchor_tag}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
