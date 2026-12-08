import os
import unittest
from unittest import mock

import torch

from utils.reproducibility import (
    _buffer_payload,
    configure_deterministic_runtime,
    _even_sample_indexes,
    _tensor_collection_digest,
)


class ReproducibilityFingerprintTests(unittest.TestCase):
    def test_hash_seed_can_be_fixed_across_experiment_seeds(self):
        args = {
            "seed": 2,
            "pythonhashseed": 0,
            "deterministic_algorithms": True,
            "cublas_workspace_config": ":4096:8",
        }
        with mock.patch.dict(
            os.environ,
            {"PYTHONHASHSEED": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
            clear=False,
        ):
            configure_deterministic_runtime(args)
        self.assertTrue(torch.are_deterministic_algorithms_enabled())

    def test_large_tensor_sample_indexes_stay_in_bounds(self):
        count = 150_528_000
        indexes = _even_sample_indexes(count, 256)
        self.assertEqual(indexes[0].item(), 0)
        self.assertEqual(indexes[-1].item(), count - 1)
        self.assertTrue(torch.all(indexes[1:] >= indexes[:-1]))

    def test_batched_labels_are_supported(self):
        payload = _buffer_payload(
            [{"state": torch.arange(20).reshape(2, 10), "trgt": torch.arange(10)}]
        )
        self.assertEqual(payload["rows"][0]["label"]["shape"], [10])

    def test_full_state_digest_supports_scalar_tensors(self):
        first = _tensor_collection_digest(
            [("weight", torch.arange(4)), ("counter", torch.tensor(2))]
        )
        second = _tensor_collection_digest(
            [("weight", torch.arange(4)), ("counter", torch.tensor(3))]
        )
        self.assertNotEqual(first, second)


if __name__ == "__main__":
    unittest.main()
