import unittest
from collections import deque

import torch

from models.tfcl import TFCLLearner


class _ScalarLossNetwork(torch.nn.Module):
    """Give label zero a loss that increases with the scalar input."""

    def forward(self, x):
        score = x.reshape(x.shape[0], -1)[:, 0].float()
        logits = torch.stack((torch.zeros_like(score), score), dim=1)
        return {"logits": logits}


class TFCLHardBufferTest(unittest.TestCase):
    def test_full_union_keeps_hardest_unique_candidates(self):
        learner = TFCLLearner.__new__(TFCLLearner)
        learner._network = _ScalarLossNetwork()
        learner._device = torch.device("cpu")
        learner.mask = torch.ones(2)
        learner.hard_buffer_size = 4
        learner.hard_buffer_forward_batch_size = 2
        learner.hard_buffer = [
            (torch.tensor([value], dtype=torch.float32), torch.tensor(0))
            for value in (0, 1, 2, 3)
        ]

        new_x = torch.tensor([[4.0], [5.0]])
        new_y = torch.zeros(2, dtype=torch.long)
        learner._update_hard_buffer(new_x, new_y)

        retained = sorted(int(sample.item()) for sample, _ in learner.hard_buffer)
        self.assertEqual(retained, [2, 3, 4, 5])
        self.assertEqual(len(retained), len(set(retained)))


class TFCLPlateauDetectionTest(unittest.TestCase):
    def _learner(self):
        learner = TFCLLearner.__new__(TFCLLearner)
        learner.loss_window = deque(maxlen=5)
        learner.loss_window_mean_threshold = 0.2
        learner.loss_window_std_threshold = 0.1
        learner.check_plateau = False
        learner.plateau_mean = 0.0
        learner.plateau_std = 0.0
        learner.consolidations = 0
        learner._consolidate = lambda: setattr(
            learner, "consolidations", learner.consolidations + 1
        )
        return learner

    def test_stable_high_loss_is_not_a_plateau(self):
        learner = self._learner()
        for _ in range(20):
            learner._update_loss_window(10.0)
        self.assertEqual(learner.consolidations, 0)

    def test_requires_peak_before_reconsolidating(self):
        learner = self._learner()
        for _ in range(6):
            learner._update_loss_window(0.1)
        self.assertEqual(learner.consolidations, 1)
        self.assertFalse(learner.check_plateau)
        self.assertEqual(len(learner.loss_window), 0)

        for _ in range(6):
            learner._update_loss_window(0.1)
        self.assertEqual(learner.consolidations, 1)

        for _ in range(5):
            learner._update_loss_window(1.0)
        self.assertTrue(learner.check_plateau)
        for _ in range(5):
            learner._update_loss_window(0.1)
        self.assertEqual(learner.consolidations, 2)


if __name__ == "__main__":
    unittest.main()
