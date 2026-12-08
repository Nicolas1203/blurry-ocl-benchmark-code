import copy
import importlib.util
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "run_frozen_config", ROOT / "scripts" / "run_frozen_config.py"
)
run_frozen_config = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(run_frozen_config)


class FrozenConfigRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        manifest = ROOT / "reproducibility" / "headline_configs_20260813.jsonl"
        cls.row = json.loads(manifest.read_text(encoding="utf-8").splitlines()[0])

    def test_degree_must_match_embedded_scenario(self):
        corrupted = copy.deepcopy(self.row)
        corrupted["degree"] = "D6"
        with self.assertRaisesRegex(ValueError, "degree/scenario mismatch"):
            run_frozen_config.validate_row(corrupted)

    def test_provenance_label_is_explicit(self):
        archived = self.row["source_commit"]
        self.assertEqual(
            run_frozen_config.execution_provenance(archived, archived, False),
            "historical_source_replay",
        )
        for current, dirty in ((archived, True), ("different", False), (None, None)):
            with self.subTest(current=current, dirty=dirty):
                self.assertEqual(
                    run_frozen_config.execution_provenance(archived, current, dirty),
                    "release_code_rerun",
                )


if __name__ == "__main__":
    unittest.main()
