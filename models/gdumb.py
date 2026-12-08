"""Greedy sampler and dumb learner (GDumb).

Method and official-code reference (local implementation):
https://github.com/drimpossible/GDumb
Upstream license: GPL-3.0.
"""

import logging
import numpy as np
import torch
import wandb
import math
from torch import nn
from torch.serialization import load
from torchvision import transforms
from tqdm import tqdm
from torch import optim
from torch.nn import functional as F
from torch.utils.data import DataLoader
from utils.inc_net import IncrementalNetOnline
from models.base import BaseLearner
from utils.toolkit import target2onehot, tensor2numpy
from buffer.gdumb_buffer import GdumbBuffer
from utils.diagnostics import (
    diagnostics_enabled,
    get_diagnostic_state,
    log_feature_drift_diagnostics,
    log_gradient_drift_diagnostics,
    log_memory_diagnostics,
)
from utils.si_blurry import IndexedDataset, OnlineSampler, OnlineTestSampler

num_workers = 8


def _gdumb_lr_multiplier(epoch, total_epochs, warmup_epochs):
    """Return the GDumb warmup/cosine learning-rate multiplier.

    A one-epoch memory-tuning run has no room for a separate warmup phase.  In
    that case the optimizer must use its configured learning rate rather than
    starting at zero and then evaluating a zero-width cosine interval.
    """
    if total_epochs < 1:
        raise ValueError("memory_tuned_epochs must be at least 1")
    if total_epochs == 1:
        return 1.0
    if epoch < warmup_epochs:
        return float(epoch) / float(max(1, warmup_epochs))
    cosine_epochs = total_epochs - warmup_epochs
    return 0.5 * (
        1.0
        + math.cos(
            math.pi * (epoch - warmup_epochs) / cosine_epochs
        )
    )


class GdumbLearner(BaseLearner):
    def __init__(self, args):
        super().__init__(args)
        self._network = IncrementalNetOnline(args, True)
        # Initialize FC with all classes at first and filter during training with only seen classes
        self._network.fc = self._network.generate_fc(
            self._network.feature_dim, args['nb_classes']
        )
        self.seen_classes = []
        self.mask = torch.zeros(self.args['nb_classes'])
        self.batch_size = args["batch_size"]
        self.init_lr = args["init_lr"]
        self.weight_decay = args["weight_decay"] if args["weight_decay"] is not None else 0.0005
        self.args = args
        self.memory_batch_size = args.get("memory_batch_size", self.batch_size) or self.batch_size

        self.buffer = GdumbBuffer(
            max_size=args['memory_size'],
            n_classes=args['nb_classes'],
            img_size=224,
            device=self._device
        )

        for p in self._network.parameters():
            if self.args['freeze']:
                p.requires_grad = False
            else:
                p.requires_grad = True
        for p in self._network.fc.parameters():
            p.requires_grad = True

        self.anytime_acc = []
        self.step = 0

    def _move_optimizer_state(self, device):
        if not hasattr(self, "optim"):
            return

        for state in self.optim.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(device, non_blocking=True)

    def _offload_gpu_state(self):
        # GDumb has long CPU-only phases while it updates the replay buffer.
        # Move the model and optimizer state off GPU so nvidia-smi reflects that.
        self._network.to("cpu")
        self.transform_train = self.transform_train.cpu()
        self._move_optimizer_state("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _train_on_buffer(self):
        if self.buffer.n_data() == 0:
            return

        self._network.to(self._device)
        self.transform_train = self.transform_train.to(self._device)
        self._move_optimizer_state(self._device)

        # Optimizer setup
        if self._cur_task == 0 or not hasattr(self, 'optim'):
            if self.args["optimizer"] == "sgd":
                self.optim = optim.SGD(
                    self._network.parameters(),
                    momentum=0.9,
                    lr=self.args["init_lr"],
                    weight_decay=self.args.get("weight_decay", 0),
                )
            elif self.args["optimizer"] == "adam":
                self.optim = optim.Adam(self._network.parameters(), lr=self.args["init_lr"])

        # Scheduler with Warmup
        total_epochs = int(self.args["memory_tuned_epochs"])
        if total_epochs < 1:
            raise ValueError("memory_tuned_epochs must be at least 1")
        warmup_epochs = max(1, total_epochs // 10)

        # Cosine Annealing with Warmup
        def lr_lambda(epoch):
            return _gdumb_lr_multiplier(epoch, total_epochs, warmup_epochs)

        scheduler = optim.lr_scheduler.LambdaLR(self.optim, lr_lambda)

        # Buffer Data Preparation
        buffer_imgs, buffer_labels = self.buffer.get_all()
        # seen_mask = torch.isin(buffer_labels, torch.tensor(self.seen_classes, device=buffer_labels.device))
        # buffer_imgs, buffer_labels = buffer_imgs, buffer_labels

        if len(buffer_imgs) == 0:
            return

        # Vectorized Transform (if possible) or List Comp
        # buffer_imgs = self.transform_train(buffer_imgs)

        from torch.utils.data import TensorDataset, DataLoader
        buffer_loader = DataLoader(TensorDataset(buffer_imgs, buffer_labels),
                                   batch_size=self.memory_batch_size, shuffle=True)

        self._network.train()
        for epoch in range(total_epochs):
            for batch_idx, (inputs, targets) in enumerate(buffer_loader):
                inputs, targets = inputs.to(self._device), targets.to(self._device)

                if self.args.get("gdumb_memory_augment", False):
                    inputs = self.transform_train(inputs)

                logits = self._network(inputs)["logits"]
                # Apply mask to focus only on seen classes for GDumb
                mask = self.mask.to(logits.device, non_blocking=True)
                logits = logits.masked_fill(mask.unsqueeze(0) == 0, float("-inf"))

                loss = F.cross_entropy(logits, targets)

                self.optim.zero_grad()
                loss.backward()
                self.step += 1
                log_gradient_drift_diagnostics(
                    self.args,
                    method="gdumb",
                    model=self._network,
                    state=get_diagnostic_state(self),
                    task=self._cur_task,
                    batch=batch_idx,
                    step=self.step,
                )
                self.optim.step()

            scheduler.step()

    def eval_task(self):
        # For GDumb, train on buffer before evaluating
        self._train_on_buffer()
        self._network.to(self._device)
        self.transform_train = self.transform_train.to(self._device)
        try:
            return super().eval_task()
        finally:
            self._offload_gpu_state()

    def incremental_train(self, data_manager, **kwargs):
        self._cur_task += 1
        n_tasks = kwargs.get("n_tasks", 10)

        self.prepare_datasets_for_task(data_manager, n_tasks=n_tasks)
        self.data_manager = data_manager

        # For GDumb, only update buffer with new data, no training
        for i, (_, inputs, targets) in enumerate(self.train_loader):
            diag_step = self.step + 1
            inputs_device = inputs.to(self._device, non_blocking=True)
            if diagnostics_enabled(self.args):
                self._network.to(self._device)
            feature_snapshot = self.capture_update_feature_snapshot(
                inputs_device,
                diag_step,
            )
            if diagnostics_enabled(self.args):
                self._network.eval()
                with torch.no_grad():
                    features = self._network(inputs_device)["features"]
                log_feature_drift_diagnostics(
                    self.args,
                    method="gdumb",
                    features=features,
                    labels=targets,
                    state=get_diagnostic_state(self),
                    task=self._cur_task,
                    batch=i,
                    step=diag_step,
                )
                self._network.train()
            self.log_update_feature_drift(
                method="gdumb",
                inputs=inputs_device,
                features_before=feature_snapshot,
                task=self._cur_task,
                batch=i,
                step=diag_step,
                optimizer_steps=0,
            )
            # Update seen classes
            seen_classes = torch.as_tensor(self.seen_classes, dtype=targets.dtype) if self.seen_classes else targets.new_empty(0)
            self.seen_classes = torch.unique(torch.cat((seen_classes, targets.cpu()))).tolist()
            self.mask[self.seen_classes] = 1
            # Update buffer samples per class
            self.buffer.update_samples_per_class(len(self.seen_classes))
            # Update buffer
            self.buffer.update(imgs=inputs, labels=targets)
            self.step = diag_step
            log_memory_diagnostics(
                self.args,
                method="gdumb",
                buffer=self.buffer,
                seen_classes=self.seen_classes,
                nb_classes=self.args["nb_classes"],
                task=self._cur_task,
                batch=i,
                step=self.step,
            )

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
