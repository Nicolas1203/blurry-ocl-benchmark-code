#!/usr/bin/env python3
"""Validate, materialize, and run one archived headline configuration."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "reproducibility" / "headline_configs_20260813.jsonl"
DEGREE_TO_SCENARIO = {
    "D0": "incremental",
    "D1": "blurry-cil",
    "D2": "i-blurry",
    "D4a": "si-blurry",
    "D4b": "gsched",
    "D5": "tvd-blurry",
    "D6": "online",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--job-index", type=int)
    parser.add_argument("--method")
    parser.add_argument("--dataset")
    parser.add_argument("--degree")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument(
        "--wandb-mode",
        choices=("disabled", "offline", "online"),
        default="disabled",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts" / "frozen_reproduction",
    )
    parser.add_argument(
        "--allow-code-drift",
        action="store_true",
        help=(
            "run even when the checkout differs from the historical source commit; "
            "results must then be labeled as a release-code rerun"
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def canonical(payload: object) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def validate_row(row: dict) -> None:
    required = {
        "job_index",
        "method",
        "dataset",
        "degree",
        "seed",
        "source_commit",
        "config_sha256",
        "config",
    }
    missing = sorted(required - row.keys())
    if missing:
        raise ValueError(f"manifest row is missing keys: {missing}")
    digest = hashlib.sha256(canonical(row["config"]).encode()).hexdigest()
    if digest != row["config_sha256"]:
        raise ValueError(
            f"config hash mismatch for job {row['job_index']}: "
            f"expected {row['config_sha256']}, computed {digest}"
        )
    config = row["config"]
    config_seed = config.get("seed")
    config_seed = config_seed[0] if isinstance(config_seed, list) else config_seed
    identity = (
        config.get("model_name"),
        config.get("dataset"),
        int(config_seed),
    )
    expected = (row["method"], row["dataset"], int(row["seed"]))
    if identity != expected:
        raise ValueError(
            f"manifest identity mismatch for job {row['job_index']}: "
            f"config={identity}, row={expected}"
        )
    expected_scenario = DEGREE_TO_SCENARIO.get(row["degree"])
    if expected_scenario is None:
        raise ValueError(
            f"manifest row has unsupported degree for job {row['job_index']}: "
            f"{row['degree']!r}"
        )
    if config.get("scenario") != expected_scenario:
        raise ValueError(
            f"manifest degree/scenario mismatch for job {row['job_index']}: "
            f"degree={row['degree']!r}, scenario={config.get('scenario')!r}, "
            f"expected={expected_scenario!r}"
        )


def load_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for row in rows:
        validate_row(row)
    job_indices = [int(row["job_index"]) for row in rows]
    if len(job_indices) != len(set(job_indices)):
        raise ValueError("manifest contains duplicate job indices")
    return rows


def repository_state() -> tuple[str | None, bool | None]:
    try:
        commit = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(ROOT), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None, None
    return commit, bool(status.strip())


def execution_provenance(
    archived_commit: str, current_commit: str | None, dirty: bool | None
) -> str:
    if current_commit == archived_commit and dirty is False:
        return "historical_source_replay"
    return "release_code_rerun"


def select(rows: list[dict], args: argparse.Namespace) -> dict:
    if args.job_index is not None:
        matches = [row for row in rows if int(row["job_index"]) == args.job_index]
    else:
        required = (args.method, args.dataset, args.degree, args.seed)
        if any(value is None for value in required):
            raise ValueError(
                "provide --job-index or all of --method, --dataset, --degree, and --seed"
            )
        matches = [
            row
            for row in rows
            if row["method"] == args.method
            and row["dataset"] == args.dataset
            and row["degree"] == args.degree
            and int(row["seed"]) == args.seed
        ]
    if len(matches) != 1:
        raise ValueError(f"expected one matching configuration, found {len(matches)}")
    return matches[0]


def main() -> int:
    args = parse_args()
    row = select(load_rows(args.manifest), args)
    if not args.dry_run and row["method"] in {"olora", "mvp"}:
        raise SystemExit(f"{row['method']} is represented in the archived configurations only.")
    seed = int(row["seed"])
    slug = (
        f"{int(row['job_index']):04d}__{row['method']}__{row['dataset']}__"
        f"{row['degree']}__s{seed}"
    )
    output_dir = args.output_dir.resolve()
    (output_dir / "configs").mkdir(parents=True, exist_ok=True)
    (output_dir / "reproducibility_traces").mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "configs" / f"{slug}.json"
    current_commit, dirty = repository_state()
    provenance = execution_provenance(row["source_commit"], current_commit, dirty)
    config = dict(row["config"])
    config.update(
        {
            "seed": [seed],
            "device": [args.device],
            "prefix": f"{provenance}__{slug}",
            "wandb_mode": args.wandb_mode,
            "execution_provenance": provenance,
            "archived_source_commit": row["source_commit"],
            "archived_config_sha256": row["config_sha256"],
            "execution_source_commit": current_commit or "uncommitted_repository",
            "execution_source_dirty": dirty,
            "reproducibility_audit": True,
            "reproducibility_artifact_path": str(
                output_dir / "reproducibility_traces" / f"{slug}.jsonl"
            ),
            "deterministic_algorithms": True,
            "cublas_workspace_config": ":4096:8",
        }
    )
    if args.data_root is not None:
        config["data_root"] = str(args.data_root.expanduser().resolve())
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    print(f"selected {slug}")
    print(f"execution provenance: {provenance}")
    print(f"source commit: {row['source_commit']}")
    print(f"current commit: {current_commit or 'uncommitted repository'}")
    print(f"dirty tree: {dirty if dirty is not None else 'unknown'}")
    print(f"verified config sha256: {row['config_sha256']}")
    print(f"config: {config_path}")
    if args.dry_run:
        return 0

    if provenance != "historical_source_replay" and not args.allow_code_drift:
        raise RuntimeError(
            "this checkout does not exactly match the archived source state; "
            "use the historical source checkout or pass --allow-code-drift and "
            "label the result as a release-code rerun"
        )

    env = os.environ.copy()
    env["PYTHONHASHSEED"] = str(seed)
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["WANDB_MODE"] = args.wandb_mode
    return subprocess.run(
        [sys.executable, str(ROOT / "main.py"), "--config", str(config_path)],
        cwd=ROOT,
        env=env,
        check=False,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
