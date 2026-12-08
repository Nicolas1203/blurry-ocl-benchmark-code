import unittest

from utils.continual_metrics import (
    final_accuracy,
    final_forgetting,
    weighted_anytime_accuracy,
)


class ContinualMetricTests(unittest.TestCase):
    def test_wai_uses_stream_batch_counts(self):
        self.assertAlmostEqual(
            weighted_anytime_accuracy([10.0, 40.0, 70.0], [1, 2, 3]),
            50.0,
        )

    def test_wai_rejects_invalid_weights(self):
        with self.assertRaises(ValueError):
            weighted_anytime_accuracy([10.0, 20.0], [1, 0])
        with self.assertRaises(ValueError):
            weighted_anytime_accuracy([10.0], [1, 2])

    def test_final_accuracy_is_last_checkpoint(self):
        self.assertEqual(final_accuracy([10.0, 30.0, 25.0]), 25.0)

    def test_final_forgetting_is_classwise_and_excludes_unseen_classes(self):
        checkpoint_by_class = [
            [80.0, 0.0, 0.0],
            [60.0, 70.0, 0.0],
        ]
        # Class 0 forgets 20 points and class 1 forgets 0; class 2 is unseen.
        self.assertEqual(final_forgetting(checkpoint_by_class, 2), 10.0)


if __name__ == "__main__":
    unittest.main()
