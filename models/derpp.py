"""Dark Experience Replay++ (DER++).

Method and official-code reference (local implementation):
https://github.com/aimagelab/mammoth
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
from buffer.der_buffer import DerBuffer
from utils.diagnostics import (
    get_diagnostic_state,
    log_feature_drift_diagnostics,
    log_gradient_drift_diagnostics,
    log_memory_diagnostics,
)
from utils.si_blurry import IndexedDataset, OnlineSampler, OnlineTestSampler

num_workers = 8

class DerLearner(BaseLearner):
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
        self.der_alpha = args.get("der_alpha", 0.5)
        self.der_beta = args.get("der_beta", 0.5)
        self.args = args

        self.buffer = DerBuffer(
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

    @staticmethod
    def _compute_derpp_loss(
        stream_logits,
        stream_targets,
        alpha,
        beta,
        memory_logits_current=None,
        memory_logits_stored=None,
        replay_logits=None,
        replay_targets=None,
    ):
        loss = F.cross_entropy(stream_logits, stream_targets.long())
        if memory_logits_current is not None:
            loss = loss + alpha * F.mse_loss(
                memory_logits_current, memory_logits_stored
            )
            loss = loss + beta * F.cross_entropy(
                replay_logits, replay_targets.long()
            )
        return loss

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
        prog_bar = tqdm(range(self.args["init_epoch"]))
        for _, epoch in enumerate(prog_bar):
            losses = 0.0
            correct = torch.zeros((), dtype=torch.long, device=self._device)
            total = 0
            self._network.train()
            for i, (indices, inputs, targets) in enumerate(train_loader):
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
                # DER++ starts with cross-entropy on the current stream batch.
                # Replay losses are added below from independent memory draws.
                diag_step = self.step + 1
                feature_snapshot = self.capture_update_feature_snapshot(
                    inputs,
                    diag_step,
                )
                out = self._network(inputs)
                logits = out["logits"]
                log_feature_drift_diagnostics(
                    self.args,
                    method="derpp",
                    features=out.get("features", None)[: len(inputs)] if out.get("features", None) is not None else None,
                    labels=targets,
                    state=get_diagnostic_state(self),
                    task=self._cur_task,
                    batch=i,
                    step=diag_step,
                )

                # Loss
                # Dark replay matches the raw logits stored when each example
                # entered memory.  DER++ then uses a second replay draw for its
                # supervised memory term, following the official formulation.
                mem_logits_current = None
                mem_logits = None
                replay_logits = None
                replay_y = None
                mem_x, _, mem_logits = self.buffer.random_retrieve(
                    n_imgs=self.args["memory_batch_size"]
                )
                if mem_x.size(0) > 0:
                    mem_x = mem_x.to(self._device)
                    mem_logits = mem_logits.to(self._device)
                    mem_logits_current = self._network(mem_x)["logits"]

                    replay_x, replay_y, _ = self.buffer.random_retrieve(
                        n_imgs=self.args["memory_batch_size"]
                    )
                    replay_x = replay_x.to(self._device)
                    replay_y = replay_y.to(self._device)
                    replay_logits = self._network(replay_x)["logits"]

                loss = self._compute_derpp_loss(
                    stream_logits=logits,
                    stream_targets=targets,
                    alpha=self.der_alpha,
                    beta=self.der_beta,
                    memory_logits_current=mem_logits_current,
                    memory_logits_stored=mem_logits,
                    replay_logits=replay_logits,
                    replay_targets=replay_y,
                )

                # Optimization
                self.optim.zero_grad()
                loss.backward()
                log_gradient_drift_diagnostics(
                    self.args,
                    method="derpp",
                    model=self._network,
                    state=get_diagnostic_state(self),
                    task=self._cur_task,
                    batch=i,
                    step=diag_step,
                )
                self.optim.step()
                self.log_update_feature_drift(
                    method="derpp",
                    inputs=inputs,
                    features_before=feature_snapshot,
                    task=self._cur_task,
                    batch=i,
                    step=diag_step,
                )

                # Logs
                losses += loss.item()

                stream_logits = logits

                self.buffer.update(
                    imgs=inputs.detach().cpu(),   # store augmented tensor
                    labels=targets.detach().cpu(),
                    logits=stream_logits.detach().cpu()
                )
                self.step = diag_step
                log_memory_diagnostics(
                    self.args,
                    method="derpp",
                    buffer=self.buffer,
                    seen_classes=self.seen_classes,
                    nb_classes=self.data_manager.nb_classes,
                    task=self._cur_task,
                    batch=i,
                    step=self.step,
                )

                # Training accuracy on stream images only
                logits_stream = logits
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
            prog_bar.set_description(info)

        logging.info(info)

        if self.anytime_acc:
            auc = sum(self.anytime_acc) / len(self.anytime_acc)
            wandb.log({"anytime_auc": auc, "task": self._cur_task})
