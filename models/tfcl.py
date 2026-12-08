"""Task-free learner reported as MAS in the accompanying benchmark paper.

The ``tfcl`` module/config key is retained for compatibility with the frozen
experiment manifest. It must not be read as the name of a separate benchmark
method: the paper calls this Memory-Aware Synapses (MAS).

Method and official-code reference (local implementation):
https://github.com/kkelchte/task_free_continual_learning
Upstream license: MIT.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import wandb
from collections import deque
from tqdm import tqdm
from models.base import BaseLearner
from utils.toolkit import tensor2numpy
from torch.utils.data import DataLoader
from utils.inc_net import IncrementalNetOnline
from utils.si_blurry import IndexedDataset, OnlineSampler, OnlineTestSampler
from utils.diagnostics import (
    diagnostics_enabled,
    diagnostic_interval,
    get_diagnostic_state,
    log_feature_drift_diagnostics,
    log_gradient_drift_diagnostics,
    log_memory_diagnostics,
)

num_workers = 8

class TFCLLearner(BaseLearner):
    def __init__(self, args):
        super().__init__(args)

        self._network = IncrementalNetOnline(args, pretrained=True)
        self._network.fc = self._network.generate_fc(
            self._network.feature_dim, args['nb_classes']
        )

        self.seen_classes = []
        self.mask = torch.zeros(args["nb_classes"]).to(self._device)
        self.batch_size = args["batch_size"]

        self.recent_buffer = deque(maxlen=self.args.get("recent_buffer_size", 30))
        self.hard_buffer_size = self.args.get("hard_buffer_size", 30)
        self.hard_buffer = []

        self.loss_window = deque(maxlen=self.args.get("loss_window_length", 5))
        self.loss_window_mean_threshold = self.args.get(
            "loss_window_mean_threshold", 0.2
        )
        self.loss_window_std_threshold = self.args.get(
            "loss_window_std_threshold",
            self.args.get("loss_window_variance_threshold", 0.1),
        )
        self.check_plateau = False
        self.plateau_mean = 0.0
        self.plateau_std = 0.0

        self.mas_lambda = self.args.get("MAS_weight", 0.5)
        self.omegas = None
        self.theta_star = None
        self.memory_batch_size = args.get("memory_batch_size", 64)
        self.hard_buffer_forward_batch_size = max(
            1,
            int(args.get("hard_buffer_forward_batch_size", self.memory_batch_size)),
        )

        self.gradient_steps = self.args.get("gradient_steps", 5)
        self.consolidation_count = 0
        self.step = 0

        # Set optimizer
        self.optim = torch.optim.Adam(
            self._network.parameters(),
            lr=self.args.get("learning_rate", 1e-3)
        )

    def _mask_logits(self, logits):
        mask = self.mask.to(logits.device, non_blocking=True)
        return logits.masked_fill(mask.unsqueeze(0) == 0, float("-inf"))

    def _seen_logits(self, logits):
        mask = self.mask.to(logits.device, non_blocking=True).bool()
        if mask.any():
            return logits[:, mask]
        return logits

    def incremental_train(self, data_manager, **kwargs):
        self._cur_task += 1
        n_tasks = kwargs.get("n_tasks", 10)
        self.prepare_datasets_for_task(data_manager, n_tasks=n_tasks)

        self._network.to(self._device)
        if len(self._multiple_gpus) > 1:
            self._network = nn.DataParallel(self._network, self._multiple_gpus)
        self._init_train(self.train_loader, self.test_loader)
        # Need to do this after training for saving/loading/printing purposes
        if len(self._multiple_gpus) > 1:
            self._network = self._network.module

    def observe(self, x, y):
        self.step += 1
        # Update seen classes
        self._update_seen_classes(y)

        if diagnostics_enabled(self.args):
            self._network.eval()
            with torch.no_grad():
                out = self._network(x)
            log_feature_drift_diagnostics(
                self.args,
                method="tfcl",
                features=out.get("features", None),
                labels=y,
                state=get_diagnostic_state(self),
                task=self._cur_task,
                batch=self.step,
                step=self.step,
            )
            self._network.train()

        for i in range(x.size(0)):
            self.recent_buffer.append((
                x[i].detach().clone().cpu(),
                y[i].detach().clone().cpu()
            ))

        if len(self.recent_buffer) >= self.recent_buffer.maxlen:
            self._train_on_buffers()
            self.recent_buffer.clear()

    def _init_train(self, train_loader, test_loader):
        self._network.train()

        for _, (_, x, y) in enumerate(tqdm(train_loader)):
            x = x.to(self._device, non_blocking=True)
            y = y.to(self._device, non_blocking=True)
            self.observe(x, y)

        # Modify the test loader with only encountered classes
        test_sampler = OnlineTestSampler(self.test_dataset, self.seen_classes)
        test_loader = DataLoader(
            self.test_dataset,
            batch_size=self._get_eval_batch_size(),
            sampler=test_sampler,
            num_workers=self._get_num_workers(),
            pin_memory=self._get_pin_memory(),
        )
        self.test_loader = test_loader

        acc = self.evaluate(test_loader)
        print(f"Test accuracy: {acc:.4f}")

    def _train_on_buffers(self):
        self._network.to(self._device)
        self._network.train()

        # 1. Prepare current batch
        batch = list(self.recent_buffer)
        x_curr = torch.stack([b[0] for b in batch])
        y_curr = torch.stack([b[1] for b in batch])

        # 2. Sample from hard buffer (Faithful to TFCL sampling)
        if len(self.hard_buffer) > 0:
            # We sample a number of "hard" examples to match our current batch size
            # This keeps the gradient scale consistent
            idx = np.random.choice(len(self.hard_buffer), min(len(self.hard_buffer), len(batch)), replace=False)
            hx = torch.stack([self.hard_buffer[i][0] for i in idx])
            hy = torch.stack([self.hard_buffer[i][1] for i in idx])

            x_batch = torch.cat([x_curr, hx]).to(self._device)
            y_batch = torch.cat([y_curr, hy]).to(self._device)
        else:
            x_batch = x_curr.to(self._device)
            y_batch = y_curr.to(self._device)

        x_curr_device = x_curr.to(self._device)
        feature_snapshot = self.capture_update_feature_snapshot(
            x_curr_device,
            self.step,
        )
        first_loss = None
        optimizer_steps = 0

        for i in range(0, x_batch.size(0), self.memory_batch_size):
            x_sub = x_batch[i:i+self.memory_batch_size]
            y_sub = y_batch[i:i+self.memory_batch_size]

            for step in range(self.gradient_steps):
                logits = self._mask_logits(self._network(x_sub)["logits"])
                loss = F.cross_entropy(logits, y_sub.long(), reduction='none')

                # MAS Regularization
                if self.omegas is not None:
                    mas_loss = 0.0
                    for p, p_star, omega in zip(
                        self._network.parameters(),
                        self.theta_star,
                        self.omegas
                    ):
                        mas_loss += torch.sum(omega * (p - p_star) ** 2)
                    loss = loss + self.mas_lambda * mas_loss / x_sub.size(0)  # average per sample

                if step == 0 and i == 0:
                    first_loss = loss.mean().item()

                # Since reduction='none', loss is (bs,)
                total_loss = loss.mean()

                self.optim.zero_grad()
                total_loss.backward()
                log_gradient_drift_diagnostics(
                    self.args,
                    method="tfcl",
                    model=self._network,
                    state=get_diagnostic_state(self),
                    task=self._cur_task,
                    batch=0,
                    step=self.step,
                )
                self.optim.step()
                optimizer_steps += 1

        self.log_update_feature_drift(
            method="tfcl",
            inputs=x_curr_device,
            features_before=feature_snapshot,
            task=self._cur_task,
            batch=self.step,
            step=self.step,
            optimizer_steps=optimizer_steps,
        )

        # Update from the union of the complete existing buffer and genuinely
        # new stream samples.  Replayed samples from ``x_batch`` must not be
        # appended again: doing so duplicates them and turns the hard buffer
        # into a self-replicating FIFO store rather than prioritized keeping.
        self._update_hard_buffer(x_curr, y_curr)

        self._update_loss_window(first_loss)
        self._log_diagnostics(first_loss)

    # LOSS PLATEAU DETECTION
    def _update_loss_window(self, loss):
        if loss is None:
            return

        self.loss_window.append(loss)

        if len(self.loss_window) < self.loss_window.maxlen:
            return

        mean = float(np.mean(self.loss_window))
        std = float(np.std(self.loss_window))

        # Algorithm 1 of Task-Free Continual Learning only consolidates at a
        # low-loss, low-variance plateau.  After consolidation, plateau checks
        # stay disabled until the loss rises beyond the previous plateau.
        if (
            self.check_plateau
            and mean < self.loss_window_mean_threshold
            and std < self.loss_window_std_threshold
        ):
            self._consolidate()
            self.plateau_mean = mean
            self.plateau_std = std
            self.loss_window.clear()
            self.check_plateau = False
            return

        if mean > self.plateau_mean + self.plateau_std:
            self.check_plateau = True

    def _log_diagnostics(self, first_loss):
        if not diagnostics_enabled(self.args):
            return
        if self.step % diagnostic_interval(self.args) != 0:
            return

        hard_labels = [int(y.item() if hasattr(y, "item") else y) for _, y in self.hard_buffer]
        seen = sorted(set(int(c) for c in self.seen_classes))
        present = sorted(set(hard_labels))
        seen_count = len(seen)
        hard_size = len(hard_labels)
        present_seen_count = len(set(present).intersection(seen))
        coverage = present_seen_count / seen_count if seen_count else 0.0
        if hard_size > 0 and seen_count > 0:
            counts = torch.bincount(torch.tensor(hard_labels, dtype=torch.long), minlength=self.args["nb_classes"]).float()
            selected = counts[seen]
            props = selected / hard_size
            uniform = torch.full_like(props, 1.0 / seen_count)
            l1_to_uniform = 0.5 * torch.sum(torch.abs(props - uniform)).item()
        else:
            l1_to_uniform = 0.0

        loss_values = [float(v) for v in self.loss_window if v is not None]
        log_memory_diagnostics(
            self.args,
            method="tfcl",
            buffer=self.hard_buffer,
            seen_classes=self.seen_classes,
            nb_classes=self.args["nb_classes"],
            task=self._cur_task,
            batch=0,
            step=self.step,
            force=True,
        )
        wandb.log(
            {
                "diagnostics/tfcl_hard_buffer_size": hard_size,
                "diagnostics/tfcl_recent_buffer_size": len(self.recent_buffer),
                "diagnostics/tfcl_consolidation_count": self.consolidation_count,
                "diagnostics/tfcl_loss_window_len": len(loss_values),
                "diagnostics/tfcl_loss_window_mean": float(np.mean(loss_values)) if loss_values else 0.0,
                "diagnostics/tfcl_first_loss": float(first_loss) if first_loss is not None else 0.0,
                "diagnostics/tfcl_exposed_classes": seen_count,
                "diagnostics/tfcl_hard_buffer_classes_present": len(present),
                "diagnostics/tfcl_hard_buffer_seen_class_coverage": coverage,
                "diagnostics/tfcl_hard_buffer_l1_to_uniform": l1_to_uniform,
                "diagnostics/task_window": self._cur_task,
                "diagnostics/step": self.step,
            }
        )

    def _update_hard_buffer(self, x, y):
        """Keep the highest-loss samples from old memory plus new stream data.

        TFCL's prioritized-keeping rule compares all current hard-buffer
        samples with the newly received samples.  Candidates are evaluated in
        chunks so a 1,000-slot survey buffer does not require one oversized
        ViT forward pass.
        """
        was_training = self._network.training
        self._network.eval()

        # Existing entries are already detached CPU tensors and are never
        # mutated, so retain their references rather than cloning the complete
        # buffer at every stream update.
        candidates = list(self.hard_buffer)
        candidates.extend(
            (
                x[i].detach().clone().cpu(),
                y[i].detach().clone().cpu(),
            )
            for i in range(x.size(0))
        )

        losses = []
        with torch.no_grad():
            for start in range(0, len(candidates), self.hard_buffer_forward_batch_size):
                chunk = candidates[start:start + self.hard_buffer_forward_batch_size]
                chunk_x = torch.stack([sample for sample, _ in chunk]).to(self._device)
                chunk_y = torch.stack([target for _, target in chunk]).to(self._device)
                logits = self._mask_logits(self._network(chunk_x)["logits"])
                chunk_losses = F.cross_entropy(logits, chunk_y.long(), reduction="none")
                losses.extend(chunk_losses.detach().cpu().tolist())

        ranked_indices = sorted(
            range(len(candidates)),
            key=lambda index: losses[index],
            reverse=True,
        )
        self.hard_buffer = [
            candidates[index]
            for index in ranked_indices[:self.hard_buffer_size]
        ]

        self._network.train(was_training)

    def _consolidate(self):
        if len(self.hard_buffer) == 0:
            return

        self.consolidation_count += 1
        if diagnostics_enabled(self.args):
            wandb.log(
                {
                    "diagnostics/tfcl_consolidation_event": 1,
                    "diagnostics/tfcl_consolidation_count": self.consolidation_count,
                    "diagnostics/tfcl_hard_buffer_size": len(self.hard_buffer),
                    "diagnostics/task_window": self._cur_task,
                    "diagnostics/step": self.step,
                }
            )
        omegas = [torch.zeros_like(p) for p in self._network.parameters()]

        for x, _ in self.hard_buffer:
            self._network.zero_grad()
            x = x.unsqueeze(0).to(self._device)

            logits = self._network(x)["logits"]
            torch.norm(self._seen_logits(logits), p=2).backward()

            for i, p in enumerate(self._network.parameters()):
                if p.grad is not None:
                    omegas[i] += p.grad.abs()

        omegas = [o / len(self.hard_buffer) for o in omegas]

        if self.omegas is None:
            self.omegas = omegas
        else:
            self.omegas = [
                (old * (self.consolidation_count - 1) + new)
                / self.consolidation_count
                for old, new in zip(self.omegas, omegas)
            ]

        self.theta_star = [p.detach().clone() for p in self._network.parameters()]

        print(f"[TFCL] Consolidation #{self.consolidation_count}")

    def evaluate(self, loader):
        self._network.to(self._device)
        self._network.eval()
        correct = torch.zeros((), dtype=torch.long, device=self._device)
        total = 0

        with torch.inference_mode():
            for _, x, y in loader:
                x = x.to(self._device, non_blocking=True)
                y = y.to(self._device, non_blocking=True)
                preds = self._mask_logits(self._network(x)["logits"]).argmax(dim=1)
                correct += (preds == y).sum()
                total += y.size(0)

        self._network.train()
        return correct.item() / total

    def _compute_accuracy(self, model, loader):
        return self.evaluate(loader)
