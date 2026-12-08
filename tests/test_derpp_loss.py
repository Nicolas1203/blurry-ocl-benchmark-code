import unittest

import torch
from torch.nn import functional as F

from models.derpp import DerLearner


class DERPPLossTest(unittest.TestCase):
    def test_matches_official_three_term_objective(self):
        stream_logits = torch.tensor([[2.0, -1.0], [-0.5, 0.5]])
        stream_targets = torch.tensor([0, 1])
        memory_current = torch.tensor([[0.5, 1.5], [2.0, -2.0]])
        memory_stored = torch.tensor([[1.0, 1.0], [1.0, -1.0]])
        replay_logits = torch.tensor([[1.5, -0.5], [-1.0, 2.0]])
        replay_targets = torch.tensor([0, 1])
        alpha = 0.4
        beta = 0.7

        actual = DerLearner._compute_derpp_loss(
            stream_logits,
            stream_targets,
            alpha,
            beta,
            memory_current,
            memory_stored,
            replay_logits,
            replay_targets,
        )
        expected = (
            F.cross_entropy(stream_logits, stream_targets)
            + alpha * F.mse_loss(memory_current, memory_stored)
            + beta * F.cross_entropy(replay_logits, replay_targets)
        )
        self.assertTrue(torch.equal(actual, expected))

    def test_empty_memory_uses_stream_cross_entropy_only(self):
        logits = torch.tensor([[0.0, 1.0]])
        targets = torch.tensor([1])
        actual = DerLearner._compute_derpp_loss(logits, targets, 0.5, 0.5)
        self.assertTrue(torch.equal(actual, F.cross_entropy(logits, targets)))


if __name__ == "__main__":
    unittest.main()
