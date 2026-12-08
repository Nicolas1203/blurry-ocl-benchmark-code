import math
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch.nn import functional as F

import models.rainbow as rainbow_module
from models.gdumb import _gdumb_lr_multiplier
from models.rainbow import RainbowLearner


class _TinyClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, inputs):
        score = inputs.reshape(len(inputs), -1)[:, 0] * self.scale
        logits = torch.stack((score, -score), dim=1)
        return {"logits": logits, "features": score.unsqueeze(1)}


class _EmptyRainbowBuffer:
    def random_retrieve(self, n_imgs):
        return torch.empty((0, 1)), torch.empty(0, dtype=torch.long)

    def update(self, **kwargs):
        return None


class GDumbLearningRateTest(unittest.TestCase):
    def test_single_epoch_uses_configured_learning_rate(self):
        self.assertEqual(_gdumb_lr_multiplier(0, 1, 1), 1.0)
        self.assertEqual(_gdumb_lr_multiplier(1, 1, 1), 1.0)

    def test_multi_epoch_cosine_schedule_is_preserved(self):
        actual = _gdumb_lr_multiplier(5, 10, 1)
        expected = 0.5 * (1.0 + math.cos(math.pi * 4 / 9))
        self.assertAlmostEqual(actual, expected)

    def test_non_positive_epoch_count_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least 1"):
            _gdumb_lr_multiplier(0, 0, 1)


class RainbowReportedLossTest(unittest.TestCase):
    def test_task_log_reports_mean_optimization_loss(self):
        learner = RainbowLearner.__new__(RainbowLearner)
        learner._device = torch.device("cpu")
        learner._network = _TinyClassifier()
        learner.optim = torch.optim.SGD(learner._network.parameters(), lr=0.0)
        learner.args = {
            "batch_size": 2,
            "memory_batch_size": 0,
            "log_legacy_batch_anytime": False,
            "log_verbose_training_metrics": False,
        }
        learner.data_manager = SimpleNamespace(nb_classes=2)
        learner._cur_task = 0
        learner.step = 0
        learner.seen_classes = []
        learner.mask = torch.zeros(2)
        learner.buffer = _EmptyRainbowBuffer()
        learner.test_dataset = object()
        learner.test_loader = []
        learner._compute_uncertainty = lambda inputs: torch.zeros(len(inputs))
        learner._compute_accuracy = lambda network, loader: 50.0

        batches = [
            (
                torch.arange(2),
                torch.tensor([[1.0], [-1.0]]),
                torch.tensor([0, 1]),
            ),
            (
                torch.arange(2),
                torch.tensor([[0.0], [0.0]]),
                torch.tensor([0, 1]),
            ),
        ]
        expected_losses = [
            F.cross_entropy(
                learner._network(inputs)["logits"], targets
            ).item()
            for _, inputs, targets in batches
        ]
        expected_mean = sum(expected_losses) / len(expected_losses)

        with (
            mock.patch.object(rainbow_module, "tqdm", side_effect=lambda rows: rows),
            mock.patch.object(rainbow_module, "OnlineTestSampler", return_value=[]),
            mock.patch.object(rainbow_module, "DataLoader", return_value=[]),
            mock.patch.object(rainbow_module, "get_diagnostic_state", return_value={}),
            mock.patch.object(rainbow_module, "log_feature_drift_diagnostics"),
            mock.patch.object(rainbow_module, "log_gradient_drift_diagnostics"),
            mock.patch.object(rainbow_module, "log_memory_diagnostics"),
            mock.patch.object(rainbow_module.logging, "info") as log_info,
        ):
            learner._init_train(batches, [])

        message = log_info.call_args.args[0]
        self.assertIn(f"Loss {expected_mean:.3f}", message)
