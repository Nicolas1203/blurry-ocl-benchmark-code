"""Experience Replay (ER).

Method and official-code reference (local implementation):
https://github.com/facebookresearch/agem
Upstream license: MIT.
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
from buffer.buffer import Reservoir
from utils.diagnostics import (
    get_diagnostic_state,
    log_feature_drift_diagnostics,
    log_gradient_drift_diagnostics,
    log_memory_diagnostics,
)
from utils.si_blurry import IndexedDataset, OnlineSampler, OnlineTestSampler

num_workers = 8

class Learner(BaseLearner):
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

        self.buffer = Reservoir(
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
                # The historical metric evaluation left the network in eval
                # mode. Preserve that training state without its full-test pass.
                self._network.eval()

            # Update seen classes and corresponding mask
            self._update_seen_classes(targets)

            inputs = inputs.to(self._device, non_blocking=True)
            targets = targets.to(self._device, non_blocking=True)
            mem_x, mem_y = self.buffer.random_retrieve(n_imgs=self.args["memory_batch_size"])

            loss = torch.tensor(0).to(self._device)

            if mem_x.size(0) > 0:
                # Combined batch
                combined_x, combined_y = self.combine(inputs, targets, mem_x, mem_y)  # (batch_size, nb_channel, img_size, img_size)
            else:
                combined_x, combined_y = inputs, targets

            # Inference
            diag_step = self.step + 1
            feature_snapshot = self.capture_update_feature_snapshot(
                inputs,
                diag_step,
            )
            out = self._network(combined_x)
            logits = out["logits"]
            log_feature_drift_diagnostics(
                self.args,
                method="er",
                features=out.get("features", None)[: len(inputs)] if out.get("features", None) is not None else None,
                labels=targets,
                state=get_diagnostic_state(self),
                task=self._cur_task,
                batch=i,
                step=diag_step,
            )

            # Considering only seen classes: set logits for unseen classes to -inf
            # so softmax gives zero probability to them (they are ignored).
            logits = logits.masked_fill(self.mask.unsqueeze(0) == 0, float("-inf"))

            # Loss
            loss = F.cross_entropy(logits, combined_y.long()).mean()

            # Optimization
            self.optim.zero_grad()
            loss.backward()
            log_gradient_drift_diagnostics(
                self.args,
                method="er",
                model=self._network,
                state=get_diagnostic_state(self),
                task=self._cur_task,
                batch=i,
                step=diag_step,
            )
            self.optim.step()
            self.log_update_feature_drift(
                method="er",
                inputs=inputs,
                features_before=feature_snapshot,
                task=self._cur_task,
                batch=i,
                step=diag_step,
            )

            # Logs
            losses += loss.item()

            self.buffer.update(imgs=inputs.detach(), labels=targets)
            self.step = diag_step
            log_memory_diagnostics(
                self.args,
                method="er",
                buffer=self.buffer,
                seen_classes=self.seen_classes,
                nb_classes=self.data_manager.nb_classes,
                task=self._cur_task,
                batch=i,
                step=self.step,
            )

            # Training accuracy on stream images only
            logits = logits[:len(inputs),:]
            _, preds = torch.max(logits, dim=1)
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
        info = "Task {}, => Loss {:.3f}, Train_accy {:.2f}, Test_accy {:.2f}".format(
            self._cur_task,
            losses / len(train_loader),
            train_acc,
            test_acc,
        )

        logging.info(info)

        if self.anytime_acc:
            auc = sum(self.anytime_acc) / len(self.anytime_acc)
            wandb.log({"anytime_auc": auc, "task": self._cur_task})
