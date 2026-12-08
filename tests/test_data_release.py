import tempfile
import unittest
from pathlib import Path

import numpy as np

from utils.data import _data_root, _load_imagefolder_pair, iSynthetic


class PublicDatasetTests(unittest.TestCase):
    def test_configured_data_root_is_used(self):
        self.assertEqual(_data_root({"data_root": "/datasets/release"}), Path("/datasets/release"))

    def test_missing_imagefolder_layout_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "Set 'data_root'"):
                _load_imagefolder_pair(Path(directory), "cub")

    def test_synthetic_smoke_data_is_small_and_deterministic(self):
        args = {
            "synthetic_num_classes": 3,
            "synthetic_train_samples_per_class": 2,
            "synthetic_test_samples_per_class": 1,
            "synthetic_seed": 7,
        }
        first = iSynthetic(args)
        second = iSynthetic(args)
        first.download_data()
        second.download_data()

        self.assertEqual(first.train_data.shape, (6, 32, 32, 3))
        self.assertEqual(first.test_data.shape, (3, 32, 32, 3))
        np.testing.assert_array_equal(first.train_targets, [0, 0, 1, 1, 2, 2])
        np.testing.assert_array_equal(first.train_data, second.train_data)
        np.testing.assert_array_equal(first.test_data, second.test_data)


if __name__ == "__main__":
    unittest.main()
