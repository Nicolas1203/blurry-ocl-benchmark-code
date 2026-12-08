"""Momentum Knowledge Distillation (MKD).

Adapted from the official implementation:
https://github.com/Nicolas1203/mkd_ocl
https://github.com/Nicolas1203/mkd_ocl/blob/main/src/learners/ema/base_ema.py
https://github.com/Nicolas1203/mkd_ocl/blob/main/src/learners/ema/er_ema.py
The upstream repository has no LICENSE file.
"""

import logging
import numpy as np
import torch
import wandb
from torch import nn
from torch.serialization import load
from torchvision import transforms
from tqdm import tqdm
from copy import deepcopy
from torch import optim
from torch.nn import functional as F
from torch.utils.data import DataLoader
from utils.inc_net import IncrementalNetOnline
from scipy.spatial.distance import cdist
from models.er import Learner
from utils.toolkit import target2onehot, tensor2numpy
from buffer.buffer import Reservoir
from utils.diagnostics import (
    get_diagnostic_state,
    log_feature_drift_diagnostics,
    log_gradient_drift_diagnostics,
    log_memory_diagnostics,
)
from utils.si_blurry import IndexedDataset, OnlineSampler, OnlineTestSampler

EPSILON = 1e-8
num_workers = 8

class MKDLearner(Learner):
    def __init__(self, args):
        super().__init__(args)

        self.ema_models = {}
        self.ema_alphas = {}
        # Manually set 1 teacher
        self.ema_models[0] = deepcopy(self._network)
        self.ema_alphas[0] = self.args["mkd_alpha"]

        self.stream_idx = 0
        self.update_ema(init=True)
        self.temperature = 4
        self.kdloss = self.KDLoss

    def _train(self, train_loader, test_loader):
        self._network.to(self._device)
        self.ema_models[0].to(self._device)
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
            # Need raw stream for this method
            mem_x, mem_y = self.buffer.random_retrieve(n_imgs=self.args["memory_batch_size"])

            loss = torch.tensor(0).to(self._device)

            if mem_x.size(0) > 0:
                mem_x = mem_x.to(self._device)
                mem_y = mem_y.to(self._device)

                combined_x, combined_y = self.combine(inputs, targets, mem_x, mem_y)  # (batch_size, nb_channel, img_size, img_size)
            else:
                combined_x = inputs
                combined_y = targets

            # combined_x_aug = self.transform_train(combined_x)

            # Inference
            diag_step = getattr(self, "step", 0) + 1
            feature_snapshot = self.capture_update_feature_snapshot(
                inputs,
                diag_step,
            )
            with torch.no_grad():
                logits_tea = self.ema_models[0](combined_x)["logits"]
            # logits_stu_aug = self._network(combined_x_aug)["logits"]
            out_stu_raw = self._network(combined_x)
            logits_stu_raw = out_stu_raw["logits"]
            log_feature_drift_diagnostics(
                self.args,
                method="mkd",
                features=out_stu_raw.get("features", None)[: len(inputs)] if out_stu_raw.get("features", None) is not None else None,
                labels=targets,
                state=get_diagnostic_state(self),
                task=self._cur_task,
                batch=i,
                step=diag_step,
            )

            # Considering only seen classes: set logits for unseen classes to -inf
            # so softmax gives zero probability to them (they are ignored).
            # for t in [logits_stu_aug, logits_stu_raw, logits_tea]:
                # t.masked_fill_(self.mask.unsqueeze(0) == 0, float("-inf"))

            # for t in [logits_stu_aug, logits_tea]:
                # t.masked_fill_(self.mask.unsqueeze(0) == 0, float("-inf"))

            # Loss
            # loss_dist = (self.kdloss(logits_tea.detach(), logits_stu_aug) + self.kdloss(logits_tea.detach(), logits_stu_raw))/2
            loss_dist = (self.kdloss(logits_tea.detach(), logits_stu_raw))
            loss_ce = F.cross_entropy(logits_stu_raw, combined_y.long())
            loss = loss_ce + self.args["kd_lambda"] * loss_dist
            # loss = loss_ce
            loss = loss.mean()

            self.optim.zero_grad()
            loss.backward()
            log_gradient_drift_diagnostics(
                self.args,
                method="mkd",
                model=self._network,
                state=get_diagnostic_state(self),
                task=self._cur_task,
                batch=i,
                step=diag_step,
            )
            self.optim.step()
            self.log_update_feature_drift(
                method="mkd",
                inputs=inputs,
                features_before=feature_snapshot,
                task=self._cur_task,
                batch=i,
                step=diag_step,
            )

            # Update teacher with momentum
            self.stream_idx += 1
            self.update_ema()

            # Logs
            losses += loss.item()

            self.buffer.update(
                imgs=inputs.detach(),
                labels=targets.detach()
            )
            self.step = diag_step
            log_memory_diagnostics(
                self.args,
                method="mkd",
                buffer=self.buffer,
                seen_classes=self.seen_classes,
                nb_classes=self.data_manager.nb_classes,
                task=self._cur_task,
                batch=i,
                step=self.step,
            )

            # Training accuracy on stream images only
            logits_stream = logits_stu_raw[:len(inputs),:]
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

    def init_agg_model(self):
        self.model_agg = deepcopy(self._network)
        # infer with model_agg as average of all the ema models
        with torch.no_grad():
            for teacher in self.ema_models.values():
                for param_agg, teacher_param in zip(self.model_agg.parameters(), teacher.parameters()):
                    param_agg.add_(teacher_param.detach())
            for param_agg in self.model_agg.parameters():
                param_agg.mul_(1/(len(self.ema_models) + 1))
        self.model_agg.eval()

    def _eval_cnn(self, loader):
        self.init_agg_model()
        y_pred, y_true = [], []
        with torch.inference_mode():
            for _, inputs, targets in loader:
                inputs = inputs.to(self._device, non_blocking=True)
                outputs = self.model_agg(inputs)["logits"]
                # Apply mask if present so unseen classes are ignored during evaluation
                mask = getattr(self, "mask", None)
                if mask is not None:
                    outputs = outputs.masked_fill(
                        mask.to(outputs.device).unsqueeze(0) == 0,
                        float("-inf"),
                    )
                predicts = torch.topk(
                    outputs,
                    k=self.topk,
                    dim=1,
                    largest=True,
                    sorted=True,
                )[1]
                y_pred.append(predicts)
                y_true.append(targets)

        return (
            torch.cat(y_pred).cpu().numpy(),
            torch.cat(y_true).numpy(),
        )

    def KDLoss(self, student_logits, teacher_logits):
        y_tea_inter = F.softmax(
                teacher_logits / self.temperature, dim=1
            )
        y_stu_inter= F.softmax(
                student_logits / self.temperature, dim=1
            )
        return (F.kl_div(
                torch.log(y_stu_inter),
                y_tea_inter,
                reduction='none'
            ).sum(1) * (self.temperature ** 2)).mean()

    def combine(self, batch_x, batch_y, mem_x, mem_y):
        """
        Combine current batch and memory batch
        """
        mem_x, mem_y = mem_x.to(self._device), mem_y.to(self._device)
        batch_x, batch_y = batch_x.to(self._device), batch_y.to(self._device)
        combined_x = torch.cat([batch_x, mem_x])
        combined_y = torch.cat([batch_y, mem_y])
        return combined_x, combined_y

    def update_ema(self, init=False):
        """
        Update the Exponential Moving Average (EMA) of the group of pytorch models
        """
        for i, ema_model in enumerate(self.ema_models.values()):
            alpha = self.ema_alphas[i]
            for param, ema_param in zip(self._network.parameters(), ema_model.parameters()):
                p = param.data.detach()

                if init:
                    ema_param.data.mul_(0).add_(p * alpha / (1 - alpha ** max(1, self.stream_idx // (self.args["batch_size"] * self.args["ema_correction_step"]))))
                else:
                    ema_param.data.mul_(1 - alpha).add_(p * alpha / (1 - alpha ** max(1, self.stream_idx // (self.args["batch_size"] * self.args["ema_correction_step"]))))
