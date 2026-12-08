import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "hash_dataset", ROOT / "scripts" / "hash_dataset.py"
)
hash_dataset = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(hash_dataset)


class DatasetManifestTests(unittest.TestCase):
    def make_imagefolder(self, root: Path) -> None:
        for split, contents in {
            "train": {"a": b"train-a", "b": b"train-b"},
            "test": {"a": b"test-a", "b": b"test-b"},
        }.items():
            for class_name, content in contents.items():
                directory = root / split / class_name
                directory.mkdir(parents=True)
                (directory / "image.jpg").write_bytes(content)

    def test_manifest_filters_loader_paths_and_validates_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "dataset"
            self.make_imagefolder(root)
            (root / "ignored-metadata.txt").write_text("not consumed")

            payload = hash_dataset.build_manifest(
                root,
                dataset_id="example",
                include_prefixes=["train", "test"],
                split_names=["train", "test"],
                expected_classes=2,
            )

            self.assertEqual(payload["file_count"], 4)
            self.assertEqual(payload["included_prefixes"], ["test", "train"])
            self.assertEqual(payload["splits"]["train"]["class_count"], 2)
            self.assertNotIn(
                "ignored-metadata.txt", {row["path"] for row in payload["files"]}
            )

    def test_compact_reference_verifies_and_detects_content_change(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "dataset"
            self.make_imagefolder(root)
            payload = hash_dataset.build_manifest(
                root,
                include_prefixes=["train", "test"],
                split_names=["train", "test"],
                expected_classes=2,
            )
            reference = base / "reference.json"
            hash_dataset.write_manifest(
                hash_dataset.compact_manifest(payload), reference, root
            )

            hash_dataset.verify_manifest(payload, reference)
            (root / "train" / "a" / "image.jpg").write_bytes(b"changed")
            changed = hash_dataset.build_manifest(
                root,
                include_prefixes=["train", "test"],
                split_names=["train", "test"],
                expected_classes=2,
            )
            with self.assertRaisesRegex(ValueError, "manifest mismatch"):
                hash_dataset.verify_manifest(changed, reference)

    def test_mismatched_class_names_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "train" / "a").mkdir(parents=True)
            (root / "test" / "b").mkdir(parents=True)
            (root / "train" / "a" / "x.jpg").write_bytes(b"x")
            (root / "test" / "b" / "x.jpg").write_bytes(b"x")
            with self.assertRaisesRegex(ValueError, "differ between"):
                hash_dataset.build_manifest(
                    root,
                    split_names=["train", "test"],
                    expected_classes=1,
                )

    def test_manifest_cannot_be_written_inside_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "file.bin").write_bytes(b"content")
            payload = hash_dataset.build_manifest(root)
            with self.assertRaisesRegex(ValueError, "outside the dataset"):
                hash_dataset.write_manifest(payload, root / "manifest.json", root)

    def test_documentation_names_each_unresolved_protocol(self):
        documentation = (ROOT / "DATASETS.md").read_text(encoding="utf-8")
        for phrase in (
            "ImageNet-A",
            "ImageNet-R",
            "CUB-200-2011",
            "Custom `vtab` aggregate",
            "Recovered prepared-tree references",
            "paper-identical dataset",
        ):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, documentation)

    def test_five_compact_reference_records_are_well_formed(self):
        expected = {
            "cifar100": (3, "6cb5b25b3c0211e922d7e0a5dc7dc103294eb0e51b335a4583be7bdfcd3ceee9"),
            "imageneta": (7500, "d61396cf8e67c2cdd239dbf275a4ff18481cf6495b356b13a137cf8c2c6fc5b3"),
            "imagenetr": (30000, "b30b272e264c050399a4779624086c489470f317cf0a2bb178a06a74625f5d77"),
            "cub": (11788, "f509e78307c82e7d6e1eff649e5eac1d338b96554dae670c82273f5f14c29e1e"),
            "vtab": (10415, "2f81ec4d066516ba261099bb554831d523ffe2d9c442bfc16dd021f366d7f136"),
        }
        reference_root = ROOT / "reproducibility" / "datasets"
        self.assertEqual(
            {path.stem.removesuffix(".sha256") for path in reference_root.glob("*.json")},
            set(expected),
        )
        for dataset_id, (file_count, digest) in expected.items():
            with self.subTest(dataset_id=dataset_id):
                payload = json.loads(
                    (reference_root / f"{dataset_id}.sha256.json").read_text(
                        encoding="utf-8"
                    )
                )
                self.assertEqual(payload["dataset_id"], dataset_id)
                self.assertEqual(payload["manifest_kind"], "compact-reference")
                self.assertEqual(payload["file_count"], file_count)
                self.assertEqual(payload["manifest_sha256"], digest)


if __name__ == "__main__":
    unittest.main()
