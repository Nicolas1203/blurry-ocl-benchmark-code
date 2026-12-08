"""Rainbow Memory learner.

Method and official-code reference (local implementation):
https://github.com/clovaai/rainbow-memory
Upstream license: GPL-3.0-or-later.
"""

import logging
import numpy as np
import torch
import wandb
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
from buffer.rainbow_buffer import RainbowBuffer
from utils.diagnostics import (
    get_diagnostic_state,
    log_feature_drift_diagnostics,
    log_gradient_drift_diagnostics,
    log_memory_diagnostics,
)
from utils.si_blurry import IndexedDataset, OnlineSampler, OnlineTestSampler

num_workers = 8

class RainbowLearner(BaseLearner):
    def __init__(self, args):
        super().__init__(args)
        self._network = IncrementalNetOnline(args, True)
        # Initialize FC with all classes at first and filter during training with only seen classes
        self._network.fc = self._network.generate_fc(
            self._network.feature_dim, args['nb_classes']
        )
        self.seen_classes = []
        self.mask = torch.zeros(self.args['nb_classes']).to(self._device)
        self.batch_size = args["batch_size"]
        self.init_lr = args["init_lr"]
        self.weight_decay = args["weight_decay"] if args["weight_decay"] is not None else 0.0005
        self.args = args

        self.buffer = RainbowBuffer(
            max_size=args['memory_size'],
            prune_every=args.get('prune_every', 100),
            # img_shape=(3, 224, 224),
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

    def incremental_train(self, data_manager, **kwargs):
        self._cur_task += 1
        n_tasks = kwargs.get("n_tasks", 10)

        self.prepare_datasets_for_task(data_manager, n_tasks=n_tasks)
        self.data_manager = data_manager

        if len(self._multiple_gpus) > 1:
            self._network = nn.DataParallel(self._network, self._multiple_gpus)
        self._train(self.train_loader, self.test_loader)
        # Need to do this after training for saving/loading/printing purposes
        if len(self._multiple_gpus) > 1:
            self._network = self._network.module

    def _train(self, train_loader, test_loader):
        self._network.to(self._device)
        if self._cur_task == 0:
            if self.args["optimizer"] == "sgd":
                self.optim = optim.SGD(
                    self._network.parameters(),
                    momentum=0.9,
                    lr=self.args["init_lr"],
                    weight_decay=self.args["weight_decay"],
                )
            elif self.args["optimizer"] == "adam":
                self.optim = optim.Adam(
                    self._network.parameters(),
                    lr=self.args["init_lr"],
                )
        self._init_train(train_loader, test_loader)

    def _init_train(self, train_loader, test_loader):
        self.anytime_acc = []
        losses = 0.0
        correct = torch.zeros((), dtype=torch.long, device=self._device)
        total = 0
        self._network.train()
        for i, (indices, inputs, targets) in enumerate(tqdm(train_loader)):
            if self._verbose_training_metrics_enabled():
                counts = torch.bincount(
                    targets,
                    minlength=self.data_manager.nb_classes,
                ).float()
                proportions = counts / counts.sum()
                wandb.log(
                    {
                        f"class_prop/{class_idx}": proportions[class_idx].item()
                        for class_idx in range(self.data_manager.nb_classes)
                    }
                )

            if self._legacy_batch_anytime_enabled() and i % 10 == 0:
                acc = self._compute_accuracy(self._network, self.test_loader)
                self.anytime_acc.append(acc)
                wandb.log({"anytime_acc": acc, "batch": i})
            elif not self._legacy_batch_anytime_enabled() and i == 0:
                # Preserve the mode left by the historical evaluation.
                self._network.eval()

            # Update seen classes and corresponding mask
            self._update_seen_classes(targets)

            inputs = inputs.to(self._device, non_blocking=True)
            targets = targets.to(self._device, non_blocking=True)
            # 1. Update Mask (Include all classes encountered so far)
            for c in torch.unique(targets).tolist():
                if c not in self.seen_classes:
                    self.seen_classes.append(c)
                    self.mask[c] = 1

            # 2. Retrieve and Augment Memory
            mem_x, mem_y = self.buffer.random_retrieve(n_imgs=self.args["memory_batch_size"])

            if mem_x.size(0) > 0:
                mem_x = mem_x.to(self._device)
                mem_y = mem_y.to(self._device)
                combined_x = torch.cat([inputs, mem_x])
                combined_y = torch.cat([targets, mem_y])
            else:
                combined_x, combined_y = inputs, targets

            # 3. Masked Inference & Loss
            diag_step = self.step + 1
            feature_snapshot = self.capture_update_feature_snapshot(
                inputs,
                diag_step,
            )
            out = self._network(combined_x)
            logits = out["logits"]
            log_feature_drift_diagnostics(
                self.args,
                method="rainbow",
                features=out.get("features", None)[: len(inputs)] if out.get("features", None) is not None else None,
                labels=targets,
                state=get_diagnostic_state(self),
                task=self._cur_task,
                batch=i,
                step=diag_step,
            )
            logits = logits.masked_fill(self.mask.unsqueeze(0) == 0, float("-inf"))
            loss = F.cross_entropy(logits, combined_y.long())
            losses += float(loss.detach().item())

            self.optim.zero_grad()
            loss.backward()
            log_gradient_drift_diagnostics(
                self.args,
                method="rainbow",
                model=self._network,
                state=get_diagnostic_state(self),
                task=self._cur_task,
                batch=i,
                step=diag_step,
            )
            self.optim.step()
            self.log_update_feature_drift(
                method="rainbow",
                inputs=inputs,
                features_before=feature_snapshot,
                task=self._cur_task,
                batch=i,
                step=diag_step,
            )

            # 4. Rainbow Metrics (Compute on stream only)
            # self._network.eval()
            stream_uncertainty = self._compute_uncertainty(inputs)
            with torch.no_grad():
                stream_logits = self._network(inputs)["logits"]
                stream_logits = stream_logits.masked_fill(self.mask.unsqueeze(0) == 0, float("-inf"))
                stream_loss = F.cross_entropy(stream_logits, targets, reduction='none')
            # self._network.train()

            # 5. Safe Buffer Update
            self.buffer.update(
                imgs=inputs.detach(),
                labels=targets.detach(),
                uncertainties=stream_uncertainty.detach(),
                losses=stream_loss.detach()
            )
            self.step = diag_step
            log_memory_diagnostics(
                self.args,
                method="rainbow",
                buffer=self.buffer,
                seen_classes=self.seen_classes,
                nb_classes=self.data_manager.nb_classes,
                task=self._cur_task,
                batch=i,
                step=self.step,
            )

            # Training accuracy on stream images only
            logits_stream = logits[:len(inputs),:]
            _, preds = torch.max(logits_stream, dim=1)
            correct += preds.eq(targets.expand_as(preds)).sum()
            total += len(targets)

        train_acc = np.around(tensor2numpy(correct) * 100 / total, decimals=2)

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

        test_acc = self._compute_accuracy(self._network, test_loader)
        info = "Task {} => Loss {:.3f}, Train_accy {:.2f}, Test_accy {:.2f}".format(
            self._cur_task,
            losses / len(train_loader),
            train_acc,
            test_acc,
        )

        logging.info(info)

        if self.anytime_acc:
            auc = sum(self.anytime_acc) / len(self.anytime_acc)
            wandb.log({"anytime_auc": auc, "task": self._cur_task})

    def _compute_uncertainty(self, inputs):
        """Variance of outputs across perturbations (RM style)"""
        self._network.eval()
        all_outputs = []

        # Define specific RM-style perturbations
        aug_list = [
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.RandomAffine(degrees=0, shear=10),
            transforms.GaussianBlur(kernel_size=3)
        ]

        with torch.no_grad():
            # Original
            all_outputs.append(self._network(inputs)["logits"])
            # Perturbed
            for aug in aug_list:
                perturbed = torch.stack([
                    transforms.ToTensor()(aug(transforms.ToPILImage()(img.cpu())))
                    for img in inputs
                ]).to(self._device)
                all_outputs.append(self._network(perturbed)["logits"])

        # Compute variance across augmentations
        all_outputs = torch.stack(all_outputs)
        uncertainty = torch.var(all_outputs, dim=0).mean(dim=1)

        self._network.train()
        return uncertainty
