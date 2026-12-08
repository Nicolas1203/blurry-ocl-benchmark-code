"""Deterministic runtime controls and raw provenance for paper experiments."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
TRACE_VERSION = 1


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json_default(value: Any):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, torch.device):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    raise TypeError("cannot serialize {}".format(type(value).__name__))


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        default=_json_default,
        sort_keys=True,
        separators=(",", ":"),
    )


def digest_value(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def configure_deterministic_runtime(args: dict) -> None:
    """Enable strict deterministic kernels for audited runs.

    ``CUBLAS_WORKSPACE_CONFIG`` must be set by the parent process before CUDA is
    initialized.  The pilot launcher does so; this check makes a manually
    started audited run fail loudly instead of silently weakening the claim.
    """
    if not bool(args.get("deterministic_algorithms", False)):
        return
    expected_cublas = str(args.get("cublas_workspace_config", ":4096:8"))
    actual_cublas = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if actual_cublas != expected_cublas:
        raise RuntimeError(
            "deterministic_algorithms requires CUBLAS_WORKSPACE_CONFIG={} "
            "before Python starts; got {!r}".format(expected_cublas, actual_cublas)
        )
    # The hash seed only needs to be fixed; it does not have to equal the
    # experiment seed.  Keeping the old seed-matched behavior as the default
    # preserves existing audited launchers, while manifest sweeps can use one
    # process-level hash seed across a multi-seed grid.
    expected_python_seed = str(int(args.get("pythonhashseed", args["seed"])))
    actual_python_seed = os.environ.get("PYTHONHASHSEED")
    if actual_python_seed != expected_python_seed:
        raise RuntimeError(
            "audited run requires PYTHONHASHSEED={} before Python starts; got "
            "{!r}".format(expected_python_seed, actual_python_seed)
        )
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = False


def _hash_bytes(parts) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part)
    return digest.hexdigest()


def rng_digest() -> str:
    """Hash RNG states without advancing any generator."""
    parts = [repr(random.getstate()).encode("utf-8")]
    np_state = np.random.get_state()
    parts.extend(
        [
            str(np_state[0]).encode("utf-8"),
            np.asarray(np_state[1]).tobytes(),
            repr(np_state[2:]).encode("utf-8"),
            torch.random.get_rng_state().cpu().numpy().tobytes(),
        ]
    )
    if torch.cuda.is_available():
        for state in torch.cuda.get_rng_state_all():
            parts.append(state.cpu().numpy().tobytes())
    return _hash_bytes(parts)


def _even_sample_indexes(count: int, limit: int, device=None) -> torch.Tensor:
    if limit < 2:
        raise ValueError("tensor sample limit must be at least two")
    return (
        torch.arange(limit, device=device, dtype=torch.long)
        * (int(count) - 1)
        // (limit - 1)
    )


def _tensor_sample(tensor: torch.Tensor, limit: int = 256) -> dict:
    value = tensor.detach().reshape(-1)
    count = int(value.numel())
    if count == 0:
        sampled = value.cpu()
    elif count <= limit:
        sampled = value.cpu()
    else:
        indexes = _even_sample_indexes(count, limit, value.device)
        sampled = value[indexes].cpu()
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "sample_sha256": hashlib.sha256(sampled.numpy().tobytes()).hexdigest(),
    }


def _tensor_collection_digest(items) -> str:
    """Hash every byte in a named tensor collection without retaining copies."""
    digest = hashlib.sha256()
    for name, tensor in sorted(items):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(value.dtype).encode("utf-8"))
        digest.update(canonical_json(list(value.shape)).encode("utf-8"))
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _buffer_payload(buffer: Any) -> Any:
    if buffer is None:
        return None
    if isinstance(buffer, (list, tuple)) or buffer.__class__.__name__ == "deque":
        rows = []
        for item in list(buffer):
            if isinstance(item, dict):
                label = item.get("trgt", item.get("label"))
                image = item.get("state", item.get("image"))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                image, label = item[0], item[1]
            else:
                rows.append(repr(item))
                continue
            if isinstance(label, torch.Tensor):
                label_payload = (
                    int(label.item())
                    if label.numel() == 1
                    else _tensor_sample(label, limit=64)
                )
            else:
                label_payload = label
            rows.append(
                {
                    "label": label_payload,
                    "image": _tensor_sample(image, limit=32)
                    if isinstance(image, torch.Tensor)
                    else repr(type(image)),
                }
            )
        return {"type": type(buffer).__name__, "rows": rows}
    if hasattr(buffer, "data") and isinstance(buffer.data, dict):
        rows = {}
        for label in sorted(buffer.data, key=lambda value: int(value)):
            item = buffer.data[label]
            rows[str(label)] = {
                key: _tensor_sample(value)
                for key, value in sorted(item.items())
                if isinstance(value, torch.Tensor)
            }
        return {
            "type": type(buffer).__name__,
            "step_count": getattr(buffer, "step_count", None),
            "rows": rows,
        }
    payload = {
        "type": type(buffer).__name__,
        "n_added_so_far": getattr(buffer, "n_added_so_far", None),
        "n_seen_so_far": getattr(buffer, "n_seen_so_far", None),
    }
    for name in ("buffer_labels", "buffer_imgs", "buffer_logits", "class_counts"):
        value = getattr(buffer, name, None)
        if isinstance(value, torch.Tensor):
            payload[name] = _tensor_sample(value)
    return payload


def learner_state_digests(model: Any) -> dict:
    buffers = {}
    for name in ("buffer", "hard_buffer", "recent_buffer"):
        if hasattr(model, name):
            buffers[name] = _buffer_payload(getattr(model, name))
    network = getattr(model, "_network", None)
    network_sha256 = digest_value(None)
    if network is not None:
        network_sha256 = _tensor_collection_digest(network.state_dict().items())
    return {
        "buffer_sha256": digest_value(buffers),
        "network_sha256": network_sha256,
    }


def stream_payload(data_manager: Any, model: Any) -> dict:
    payload = {
        "class_order": list(getattr(data_manager, "_class_order", [])),
        "increments": list(getattr(data_manager, "_increments", [])),
        "train_targets_sha256": hashlib.sha256(
            np.asarray(getattr(data_manager, "_train_targets", [])).tobytes()
        ).hexdigest(),
    }
    sampler = getattr(model, "train_sampler", None)
    if sampler is not None:
        sampler_payload = {}
        for key, value in sorted(vars(sampler).items()):
            if key in {"data_source", "dataset"}:
                continue
            if isinstance(value, np.ndarray):
                sampler_payload[key] = {
                    "shape": list(value.shape),
                    "sha256": hashlib.sha256(value.tobytes()).hexdigest(),
                }
            elif isinstance(value, torch.Tensor):
                sampler_payload[key] = _tensor_sample(value)
            elif isinstance(value, (str, int, float, bool, type(None), list, tuple)):
                try:
                    canonical_json(value)
                except TypeError:
                    continue
                sampler_payload[key] = value
        payload["sampler"] = sampler_payload
    return payload


def source_tree_digest() -> str:
    roots = ["main.py", "trainer.py", "models", "buffer", "backbone", "utils", "exps"]
    paths = []
    for relative in roots:
        path = REPO_ROOT / relative
        if path.is_file():
            paths.append(path)
        elif path.is_dir():
            paths.extend(
                candidate
                for candidate in path.rglob("*")
                if candidate.is_file()
                and candidate.suffix in {".py", ".json", ".yaml", ".yml"}
                and "__pycache__" not in candidate.parts
            )
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(REPO_ROOT)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _git_metadata() -> dict:
    result = {"commit": None, "dirty": None}
    try:
        result["commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=REPO_ROOT,
            text=True,
        )
        result["dirty"] = bool(status.strip())
    except (OSError, subprocess.CalledProcessError):
        pass
    return result


class ReproducibilityRecorder:
    """Write a self-contained manifest plus one JSON record per checkpoint."""

    def __init__(self, args: dict, data_manager: Any, model: Any):
        self.enabled = bool(args.get("reproducibility_audit", False))
        self.path = None
        if not self.enabled:
            return
        raw_path = args.get("reproducibility_artifact_path")
        if not raw_path:
            raise ValueError(
                "reproducibility_audit requires reproducibility_artifact_path"
            )
        self.path = Path(raw_path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self.path.unlink()
        git = _git_metadata()
        stream = stream_payload(data_manager, model)
        self.append(
            {
                "event": "manifest",
                "trace_version": TRACE_VERSION,
                "time": utc_now(),
                "config": args,
                "config_sha256": digest_value(args),
                "source_tree_sha256": source_tree_digest(),
                "git": git,
                "runtime": {
                    "python": sys.version,
                    "platform": platform.platform(),
                    "numpy": np.__version__,
                    "torch": torch.__version__,
                    "cuda": torch.version.cuda,
                    "cudnn": torch.backends.cudnn.version(),
                    "gpu": torch.cuda.get_device_name(0)
                    if torch.cuda.is_available()
                    else None,
                    "cublas_workspace_config": os.environ.get(
                        "CUBLAS_WORKSPACE_CONFIG"
                    ),
                    "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
                    "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                },
                "stream": stream,
                "stream_sha256": digest_value(stream),
                "initial_rng_sha256": rng_digest(),
            }
        )

    def append(self, payload: dict) -> None:
        if not self.enabled:
            return
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(canonical_json(payload) + "\n")

    def checkpoint(self, data_manager: Any, model: Any, payload: dict) -> None:
        if not self.enabled:
            return
        current_stream = stream_payload(data_manager, model)
        self.append(
            {
                "event": "checkpoint",
                "time": utc_now(),
                **payload,
                "stream_window_sha256": digest_value(current_stream),
                **learner_state_digests(model),
                "rng_sha256": rng_digest(),
            }
        )

    def finish(self, payload: dict) -> None:
        if not self.enabled:
            return
        self.append({"event": "finished", "time": utc_now(), **payload})
