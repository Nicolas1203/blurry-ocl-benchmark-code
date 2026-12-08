#!/usr/bin/env python3
"""Create or verify a deterministic SHA-256 manifest for a dataset tree."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="prepared dataset directory to hash")
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--output", type=Path, help="write a new manifest")
    destination.add_argument(
        "--verify",
        type=Path,
        metavar="MANIFEST",
        help="compare the dataset with an existing manifest",
    )
    parser.add_argument(
        "--dataset-id",
        help="stable public identifier to record, for example imagenet-r",
    )
    parser.add_argument(
        "--include-prefix",
        action="append",
        default=[],
        metavar="PATH",
        help=(
            "hash only this relative file or directory; repeat for multiple "
            "identity-defining dataset paths"
        ),
    )
    parser.add_argument(
        "--split",
        action="append",
        default=[],
        metavar="NAME",
        help="validate an ImageFolder-style split; repeat for train/test",
    )
    parser.add_argument(
        "--expected-classes",
        type=int,
        help="require this many class directories in every declared split",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="omit per-file rows; suitable for a small committed reference record",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(payload: object) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def normalize_relative(value: str, option: str) -> str:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{option} must be a path inside the dataset root: {value!r}")
    normalized = path.as_posix().strip("/")
    if not normalized or normalized == ".":
        raise ValueError(f"{option} cannot select the dataset root itself")
    return normalized


def selected(relative_path: str, prefixes: Iterable[str]) -> bool:
    return not prefixes or any(
        relative_path == prefix or relative_path.startswith(prefix + "/")
        for prefix in prefixes
    )


def inspect_splits(
    root: Path, split_names: Iterable[str], expected_classes: int | None
) -> dict[str, dict]:
    summaries = {}
    reference_classes = None
    for split_name in split_names:
        split_dir = root / split_name
        if not split_dir.is_dir():
            raise ValueError(f"declared split directory does not exist: {split_dir}")
        classes = sorted(path.name for path in split_dir.iterdir() if path.is_dir())
        if not classes:
            raise ValueError(f"declared split has no class directories: {split_dir}")
        if expected_classes is not None and len(classes) != expected_classes:
            raise ValueError(
                f"split {split_name!r} has {len(classes)} classes; "
                f"expected {expected_classes}"
            )
        if reference_classes is None:
            reference_classes = classes
        elif classes != reference_classes:
            raise ValueError(
                f"class-directory names differ between declared splits: {split_name!r}"
            )
        file_count = sum(1 for path in split_dir.rglob("*") if path.is_file())
        summaries[split_name] = {
            "class_count": len(classes),
            "classes": classes,
            "file_count": file_count,
        }
    return summaries


def build_manifest(
    root: Path,
    *,
    dataset_id: str | None = None,
    include_prefixes: Iterable[str] = (),
    split_names: Iterable[str] = (),
    expected_classes: int | None = None,
) -> dict:
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"dataset directory does not exist: {root}")
    if expected_classes is not None and expected_classes < 1:
        raise ValueError("--expected-classes must be at least 1")

    prefixes = sorted(
        {normalize_relative(value, "--include-prefix") for value in include_prefixes}
    )
    splits = [normalize_relative(value, "--split") for value in split_names]
    if len(splits) != len(set(splits)):
        raise ValueError("--split values must be unique")
    if expected_classes is not None and not splits:
        raise ValueError("--expected-classes requires at least one --split")

    # Dataset manifests must not silently follow links outside the declared root.
    all_entries = sorted(root.rglob("*"))
    links = [path.relative_to(root).as_posix() for path in all_entries if path.is_symlink()]
    if links:
        raise ValueError(f"dataset tree contains symbolic links: {links[0]}")

    files = []
    for path in all_entries:
        if not path.is_file():
            continue
        relative_path = path.relative_to(root).as_posix()
        if not selected(relative_path, prefixes):
            continue
        files.append(
            {
                "path": relative_path,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )

    if not files:
        suffix = f" for prefixes {prefixes}" if prefixes else ""
        raise ValueError(f"dataset directory contains no selected files{suffix}: {root}")

    manifest_digest = hashlib.sha256(canonical(files).encode("utf-8")).hexdigest()
    return {
        "format_version": 2,
        "hash_algorithm": "sha256",
        "manifest_definition": "sha256(canonical_json(files))",
        "dataset_id": dataset_id,
        "dataset_directory_name": root.name,
        "included_prefixes": prefixes,
        "validated_splits": splits,
        "expected_classes": expected_classes,
        "file_count": len(files),
        "total_bytes": sum(item["bytes"] for item in files),
        "manifest_sha256": manifest_digest,
        "splits": inspect_splits(root, splits, expected_classes),
        "files": files,
    }


def write_manifest(payload: dict, output: Path, root: Path) -> None:
    output = output.expanduser().resolve()
    root = root.expanduser().resolve()
    if output.is_relative_to(root):
        raise ValueError("manifest output must be outside the dataset directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=output.parent, delete=False
        ) as handle:
            temporary_name = handle.name
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary_name, output)
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def compact_manifest(payload: dict) -> dict:
    """Return the identity fields needed to verify a full dataset tree."""
    compact = {key: value for key, value in payload.items() if key != "files"}
    compact["manifest_kind"] = "compact-reference"
    compact["splits"] = {
        name: {
            "class_count": summary["class_count"],
            "file_count": summary["file_count"],
        }
        for name, summary in payload["splits"].items()
    }
    return compact


def verify_manifest(actual: dict, reference_path: Path) -> None:
    reference_path = reference_path.expanduser().resolve()
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    required = {"manifest_sha256", "file_count", "included_prefixes"}
    missing = required.difference(reference)
    if missing:
        raise ValueError(
            f"reference manifest is missing required fields: {sorted(missing)}"
        )
    if actual["manifest_sha256"] != reference["manifest_sha256"]:
        raise ValueError(
            "dataset manifest mismatch: expected {} but computed {}".format(
                reference["manifest_sha256"], actual["manifest_sha256"]
            )
        )
    if actual["file_count"] != reference["file_count"]:
        raise ValueError(
            "dataset file-count mismatch: expected {} but computed {}".format(
                reference["file_count"], actual["file_count"]
            )
        )


def main() -> int:
    args = parse_args()
    if args.compact and args.verify:
        raise ValueError("--compact is only valid when writing --output")
    root = args.dataset.expanduser().resolve()
    if args.verify:
        reference = json.loads(args.verify.expanduser().read_text(encoding="utf-8"))
        # Verification defaults to the identity-defining options recorded by the
        # reference. Explicit CLI values override these fields.
        include_prefixes = args.include_prefix or reference.get("included_prefixes", [])
        dataset_id = args.dataset_id or reference.get("dataset_id")
        split_names = args.split or reference.get("validated_splits", [])
        expected_classes = (
            args.expected_classes
            if args.expected_classes is not None
            else reference.get("expected_classes")
        )
    else:
        include_prefixes = args.include_prefix
        dataset_id = args.dataset_id
        split_names = args.split
        expected_classes = args.expected_classes

    payload = build_manifest(
        root,
        dataset_id=dataset_id,
        include_prefixes=include_prefixes,
        split_names=split_names,
        expected_classes=expected_classes,
    )
    if args.output:
        output_payload = compact_manifest(payload) if args.compact else payload
        write_manifest(output_payload, args.output, root)
        print(f"hashed {payload['file_count']} files: {payload['manifest_sha256']}")
        print(f"wrote {args.output.expanduser().resolve()}")
    else:
        verify_manifest(payload, args.verify)
        print(
            f"verified {payload['file_count']} files: {payload['manifest_sha256']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
