# SPDX-License-Identifier: Apache-2.0
"""Deterministic 64-byte-aligned .lfbin exporter and verified reader."""

import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from .model import ModelConfig

MAGIC = b"LFBIN001"
FORMAT_VERSION = 1
# Keep exact 64-byte header: <8s + 10x uint32 (40B) + 16s reserved = 64 bytes.
HEADER_STRUCT = struct.Struct("<8sIIIIIIIIII16s")
assert HEADER_STRUCT.size == 64

ARCH_IDS = {
    "A0-Pm": 0,
    "A0-Flop": 1,
    "A1": 2,
    "A2-GALEFORCE": 3,
}
ID_TO_ARCH = {v: k for k, v in ARCH_IDS.items()}

QUANT_MODES = {
    "f16": (0, np.float16),
    "f32": (1, np.float32),
}
ID_TO_QUANT = {0: ("f16", np.float16), 1: ("f32", np.float32)}


def _align64(n: int) -> int:
    return (n + 63) & ~63


def write_lfbin(
    path: str | Path,
    tensors: dict[str, np.ndarray],
    cfg: ModelConfig,
    quant_mode: str = "f16",
) -> dict:
    """Serialize tensors + ModelConfig to 64-byte-aligned .lfbin with trailing SHA-256."""
    if quant_mode not in QUANT_MODES:
        raise ValueError(f"unsupported quant_mode {quant_mode!r}; expected 'f16' or 'f32'")
    q_id, target_dtype = QUANT_MODES[quant_mode]
    arch_id = ARCH_IDS[cfg.architecture]

    ordered_names = sorted(tensors.keys())
    entries = []
    payload_parts = []
    cursor = 0
    for name in ordered_names:
        arr = np.ascontiguousarray(np.asarray(tensors[name]), dtype=target_dtype)
        raw = arr.tobytes(order="C")
        padded_len = _align64(len(raw))
        entries.append({
            "name": name,
            "dtype": quant_mode,
            "shape": list(arr.shape),
            "offset": cursor,
            "nbytes": len(raw),
        })
        payload_parts.append(raw)
        if padded_len > len(raw):
            payload_parts.append(b"\x00" * (padded_len - len(raw)))
        cursor += padded_len

    dir_bytes = json.dumps(entries, separators=(",", ":"), sort_keys=True).encode("utf-8")
    dir_padded_len = _align64(len(dir_bytes))
    dir_padded = dir_bytes + b"\x00" * (dir_padded_len - len(dir_bytes))

    n_layers_u32 = int(cfg.n_layers or 0)
    header = HEADER_STRUCT.pack(
        MAGIC,
        FORMAT_VERSION,
        arch_id,
        int(cfg.vocab_size),
        int(cfg.d_model),
        int(cfg.d_ff),
        int(cfg.heads),
        int(cfg.loops),
        int(cfg.skills),
        int(cfg.persona_dim),
        q_id,
        # Pack len(entries), n_layers, and actual dir_bytes len into reserved trailer.
        struct.pack("<IIII", len(entries), len(dir_bytes), n_layers_u32, 0),
    )

    body = bytearray(header)
    body.extend(dir_padded)
    for part in payload_parts:
        body.extend(part)

    digest = hashlib.sha256(body).digest()
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_path.open("wb") as handle:
        handle.write(body)
        handle.write(digest)
    tmp_path.replace(out_path)

    return {
        "path": str(out_path),
        "bytes": len(body) + len(digest),
        "n_tensors": len(entries),
        "quant_mode": quant_mode,
        "sha256": digest.hex(),
    }


def read_lfbin(path: str | Path) -> tuple[ModelConfig, dict[str, np.ndarray], dict]:
    """Read and SHA-256 verify an .lfbin archive."""
    raw_file = Path(path).read_bytes()
    if len(raw_file) < HEADER_STRUCT.size + 32:
        raise ValueError("file too small to be valid .lfbin")

    body = raw_file[:-32]
    expected_digest = raw_file[-32:]
    actual_digest = hashlib.sha256(body).digest()
    if actual_digest != expected_digest:
        raise ValueError("SHA-256 integrity check failed for .lfbin")

    (
        magic,
        version,
        arch_id,
        vocab_size,
        d_model,
        d_ff,
        heads,
        loops,
        skills,
        persona_dim,
        q_id,
        reserved,
    ) = HEADER_STRUCT.unpack(body[: HEADER_STRUCT.size])
    if magic != MAGIC or version != FORMAT_VERSION:
        raise ValueError(f"bad header magic={magic!r} version={version}")
    if arch_id not in ID_TO_ARCH:
        raise ValueError(f"unknown arch_id {arch_id}")
    if q_id not in ID_TO_QUANT:
        raise ValueError(f"unknown quant_id {q_id}")

    n_tensors, dir_len, n_layers_u32, _ = struct.unpack("<IIII", reserved)
    dir_start = HEADER_STRUCT.size
    dir_end = dir_start + dir_len
    dir_padded_end = dir_start + _align64(dir_len)
    if dir_padded_end > len(body):
        raise ValueError("truncated tensor directory")

    entries = json.loads(body[dir_start:dir_end].decode("utf-8"))
    if len(entries) != n_tensors:
        raise ValueError(f"tensor count mismatch: header={n_tensors}, dir={len(entries)}")

    quant_mode, np_dtype = ID_TO_QUANT[q_id]
    payload = memoryview(body)[dir_padded_end:]
    tensors: dict[str, np.ndarray] = {}
    for entry in entries:
        offset = int(entry["offset"])
        nbytes = int(entry["nbytes"])
        if offset % 64 != 0 or offset + nbytes > len(payload):
            raise ValueError(f"invalid offset/size for tensor {entry['name']}")
        arr = np.frombuffer(payload[offset : offset + nbytes], dtype=np_dtype).reshape(entry["shape"])
        tensors[entry["name"]] = arr.copy()

    cfg = ModelConfig(
        architecture=ID_TO_ARCH[arch_id],
        vocab_size=vocab_size,
        d_model=d_model,
        d_ff=d_ff,
        heads=heads,
        loops=loops,
        skills=skills,
        persona_dim=persona_dim,
        n_layers=n_layers_u32 if n_layers_u32 > 0 else None,
    )
    meta = {
        "bytes": len(raw_file),
        "n_tensors": n_tensors,
        "quant_mode": quant_mode,
        "sha256": actual_digest.hex(),
    }
    return cfg, tensors, meta
