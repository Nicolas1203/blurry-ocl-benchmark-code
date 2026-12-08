#!/usr/bin/env python3
"""Run dependency-light structural checks for the public release tree."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_METHODS = {
    "tfcl",
    "olora",
    "wptp",
    "rainbow",
    "gdumb",
    "mvp",
    "mkd",
    "derpp",
    "er",
    "pdfk",
}
EXPECTED_DATASETS = {"cifar100", "cub", "imageneta", "imagenetr", "vtab"}
EXPECTED_DEGREES = {"D0", "D1", "D2", "D4a", "D4b", "D5", "D6"}
EXPECTED_SEEDS = {0, 1, 2}
FORBIDDEN_TEXT = {
    "/home/" + "m_" + "nicolas": "private Aoba path",
    "coucou" + "/Survey": "personal W&B example",
    "paper_" + "reproducibility_source_run": "private run identifier",
    "sol_" + "ultra_work.md": "internal work journal reference",
}


def canonical(payload: object) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def check_python() -> int:
    count = 0
    for path in sorted(ROOT.rglob("*.py")):
        if any(part.startswith(".") for part in path.relative_to(ROOT).parts):
            continue
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        count += 1
    return count


def check_configs() -> int:
    count = 0
    for path in sorted((ROOT / "exps").glob("*.json")):
        config = json.loads(path.read_text(encoding="utf-8"))
        seeds = config.get("seed")
        if not isinstance(seeds, list) or len(seeds) != 1:
            raise ValueError(f"{path}: seed must be a one-element list")
        devices = config.get("device")
        if not isinstance(devices, list) or not devices:
            raise ValueError(f"{path}: device must be a non-empty list")
        count += 1
    return count


def check_manifest() -> int:
    path = ROOT / "reproducibility" / "headline_configs_20260813.jsonl"
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    expected = {
        (method, dataset, degree, seed)
        for method in EXPECTED_METHODS
        for dataset in EXPECTED_DATASETS
        for degree in EXPECTED_DEGREES
        for seed in EXPECTED_SEEDS
    }
    observed = set()
    indices = []
    for row in rows:
        digest = hashlib.sha256(canonical(row["config"]).encode()).hexdigest()
        if digest != row["config_sha256"]:
            raise ValueError(f"job {row['job_index']}: invalid config SHA-256")
        identity = (
            row["method"],
            row["dataset"],
            row["degree"],
            int(row["seed"]),
        )
        if identity in observed:
            raise ValueError(f"duplicate manifest identity: {identity}")
        observed.add(identity)
        indices.append(int(row["job_index"]))
    if observed != expected:
        raise ValueError(
            f"manifest coverage mismatch: missing={expected - observed}, "
            f"extra={observed - expected}"
        )
    if sorted(indices) != list(range(len(rows))):
        raise ValueError("manifest job indices must be unique and contiguous")
    return len(rows)


def check_release_hygiene() -> None:
    for path in sorted(candidate for candidate in ROOT.rglob("*") if candidate.is_file()):
        if path.resolve() == Path(__file__).resolve():
            continue
        if ".git" in path.parts or path.name == "uv.lock":
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for needle, description in FORBIDDEN_TEXT.items():
            if needle in text:
                raise ValueError(f"{path}: found {description}: {needle!r}")


def main() -> int:
    python_count = check_python()
    config_count = check_configs()
    manifest_count = check_manifest()
    check_release_hygiene()
    print(
        f"release validation passed: {python_count} Python files, "
        f"{config_count} configs, {manifest_count} frozen jobs"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
