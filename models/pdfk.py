"""Perturbing to Defend Fragile Knowledge (PDFK).

Method and official-code reference (local implementation):
https://github.com/colaudiolab/PDFK
The upstream repository has no LICENSE file.
"""

import copy
import logging
import math

import numpy as np
import torch
import wandb
from torch import nn, optim
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from buffer.buffer import Reservoir
from models.base import BaseLearner
from utils.inc_net import IncrementalNetOnline
from utils.diagnostics import (
    get_diagnostic_state,
    log_feature_drift_diagnostics,
    log_gradient_drift_diagnostics,
    log_memory_diagnostics,
)
from utils.si_blurry import OnlineTestSampler
from utils.toolkit import tensor2numpy


class PDFKLearner(BaseLearner):
    """Perturbing to Preserve / Defending Fragile Knowledge for online CL.

    This is an ER-style implementation with the two PDFK components:
    EMA teacher consistency on replay samples and perturbation consistency on
    correctly classified replay samples.
    """

    def __init__(self, args):
        super().__init__(args)
        self.args = args
        self._network = IncrementalNetOnline(args, True)
        self._network.fc = self._network.generate_fc(
            self._network.feature_dim, args["nb_classes"]
        )

        self.ema_network = copy.deepcopy(self._network)
        self.ema_network.eval()
        for param in self.ema_network.parameters():
            param.requires_grad = False

        self.seen_classes = []
        self.mask = torch.zeros(args["nb_classes"], device=self._device)
        self.batch_size = args["batch_size"]
        self.init_lr = args["init_lr"]
        self.weight_decay = args["weight_decay"] if args["weight_decay"] is not None else 0.0005
        self.memory_batch_size = args.get("memory_batch_size", 64)

        self.lambda_temporal = args.get("pdfk_lambda_c", 1.0)
        self.lambda_spatial = args.get("pdfk_lambda_p", 0.1)
        self.ema_alpha = args.get("pdfk_ema_alpha", 0.01)
        self.perturb_radius = args.get("pdfk_perturb_radius", 1e-4)
        self.perturb_noise = args.get("pdfk_perturb_noise", 1e-4)
        self.max_perturb_samples = args.get("pdfk_max_perturb_samples", 32)
        self.grad_clip = args.get("pdfk_grad_clip", None)

        self.buffer = Reservoir(
            max_size=args["memory_size"],
            n_classes=args["nb_classes"],
            img_size=224,
            device=self._device,
        )

        for param in self._network.parameters():
            param.requires_grad = not self.args["freeze"]
        for param in self._network.fc.parameters():
            param.requires_grad = True

        self.optim = None
        self.anytime_acc = []
        self.step = 0

    def incremental_train(self, data_manager, **kwargs):
        self._cur_task += 1
        n_tasks = kwargs.get("n_tasks", 10)
        self.prepare_datasets_for_task(data_manager, n_tasks=n_tasks)
        self.data_manager = data_manager

        wrapped_for_task = False
        if len(self._multiple_gpus) > 1 and not isinstance(self._network, nn.DataParallel):
            self._network = nn.DataParallel(self._network, self._multiple_gpus)
            wrapped_for_task = True

        self._train(self.train_loader, self.test_loader)

        if wrapped_for_task:
            self._network = self._network.module

    def _train(self, train_loader, test_loader):
        self._network.to(self._device)
        self.ema_network.to(self._device)

        if self._cur_task == 0:
            if self.args["optimizer"] == "sgd":
                self.optim = optim.SGD(
                    self._network.parameters(),
                    momentum=0.9,
                    lr=self.init_lr,
                    weight_decay=self.weight_decay,
                )
            elif self.args["optimizer"] == "adam":
                self.optim = optim.Adam(
                    self._network.parameters(),
                    lr=self.init_lr,
                    weight_decay=self.weight_decay,
                )
            else:
                raise ValueError("Unsupported optimizer: {}".format(self.args["optimizer"]))
            self._copy_student_to_ema()

        self._init_train(train_loader, test_loader)

    def _init_train(self, train_loader, test_loader):
        self.anytime_acc = []
        losses = 0.0
        temporal_losses = 0.0
        spatial_losses = 0.0
        correct = torch.zeros((), dtype=torch.long, device=self._device)
        total = 0
        self._network.train()

        for batch_idx, (_, inputs, targets) in enumerate(tqdm(train_loader)):
            self._log_class_proportions(batch_idx, targets)

            if self._legacy_batch_anytime_enabled() and batch_idx % 10 == 0:
                acc = self._compute_accuracy(self._network, self.test_loader)
                self.anytime_acc.append(acc)
                wandb.log({"anytime_acc": acc, "batch": batch_idx})
            elif (
                not self._legacy_batch_anytime_enabled()
                and batch_idx == 0
            ):
                # Preserve the mode left by the historical evaluation.
                self._network.eval()

            self._add_seen_classes(targets)

            inputs = inputs.to(self._device, non_blocking=True)
            targets = targets.to(self._device, non_blocking=True)
            mem_x, mem_y = self.buffer.random_retrieve(n_imgs=self.memory_batch_size)
            mem_x = mem_x.to(self._device)
            mem_y = mem_y.to(self._device)

            if mem_x.size(0) > 0:
                combined_x = torch.cat([inputs, mem_x], dim=0)
                combined_y = torch.cat([targets, mem_y], dim=0)
            else:
                combined_x, combined_y = inputs, targets

            self.optim.zero_grad()

            diag_step = self.step + 1
            feature_snapshot = self.capture_update_feature_snapshot(
                inputs,
                diag_step,
            )
            out = self._network(combined_x)
            logits = out["logits"]
            log_feature_drift_diagnostics(
                self.args,
                method="pdfk",
                features=out.get("features", None)[: len(inputs)] if out.get("features", None) is not None else None,
                labels=targets,
                state=get_diagnostic_state(self),
                task=self._cur_task,
                batch=batch_idx,
                step=diag_step,
            )
            masked_logits = self._masked_logits(logits)
            ce_loss = F.cross_entropy(masked_logits, combined_y.long())
            temporal_loss = self._temporal_loss(logits, len(inputs), mem_x)
            loss = ce_loss + self.lambda_temporal * temporal_loss
            loss.backward()

            spatial_loss = self._backward_spatial_loss(mem_x, mem_y)

            if self.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(self._network.parameters(), self.grad_clip)

            log_gradient_drift_diagnostics(
                self.args,
                method="pdfk",
                model=self._network,
                state=get_diagnostic_state(self),
                task=self._cur_task,
                batch=batch_idx,
                step=diag_step,
            )
            self.optim.step()
            self.log_update_feature_drift(
                method="pdfk",
                inputs=inputs,
                features_before=feature_snapshot,
                task=self._cur_task,
                batch=batch_idx,
                step=diag_step,
            )
            self._update_ema()
            self.step = diag_step

            losses += loss.item()
            temporal_losses += float(temporal_loss.detach().cpu())
            spatial_losses += spatial_loss

            self.buffer.update(
                imgs=inputs.detach().cpu(),
                labels=targets.detach().cpu(),
            )
            log_memory_diagnostics(
                self.args,
                method="pdfk",
                buffer=self.buffer,
                seen_classes=self.seen_classes,
                nb_classes=self.data_manager.nb_classes,
                task=self._cur_task,
                batch=batch_idx,
                step=self.step,
            )

            stream_logits = masked_logits[: len(inputs)]
            _, preds = torch.max(stream_logits, dim=1)
            correct += preds.eq(targets.expand_as(preds)).sum()
            total += len(targets)

            if self._verbose_training_metrics_enabled():
                wandb.log(
                    {
                        "loss": loss.item(),
                        "pdfk_ce_loss": ce_loss.item(),
                        "pdfk_temporal_loss": float(temporal_loss.detach().cpu()),
                        "pdfk_spatial_loss": spatial_loss,
                        "step": self.step,
                    }
                )

        train_acc = np.around(tensor2numpy(correct) * 100 / total, decimals=2)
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
        info = (
            "Task {} => Loss {:.3f}, Temporal {:.3f}, Spatial {:.3f}, "
            "Train_accy {:.2f}, Test_accy {:.2f}"
        ).format(
            self._cur_task,
            losses / max(1, len(train_loader)),
            temporal_losses / max(1, len(train_loader)),
            spatial_losses / max(1, len(train_loader)),
            train_acc,
            test_acc,
        )
        logging.info(info)

        if self.anytime_acc:
            auc = sum(self.anytime_acc) / len(self.anytime_acc)
            wandb.log({"anytime_auc": auc, "task": self._cur_task})

    def _log_class_proportions(self, _batch_idx, targets):
        if (
            not self._verbose_training_metrics_enabled()
            or not hasattr(self, "data_manager")
        ):
            return
        counts = torch.bincount(targets, minlength=self.data_manager.nb_classes).float()
        if counts.sum() == 0:
            return
        proportions = counts / counts.sum()
        wandb.log(
            {
                "class_prop/{}".format(class_idx): proportions[class_idx].item()
                for class_idx in range(self.data_manager.nb_classes)
            }
        )

    def _add_seen_classes(self, targets):
        for label in targets.detach().cpu().tolist():
            if label not in self.seen_classes:
                self.seen_classes.append(label)
        self.mask[self.seen_classes] = 1

    def _masked_logits(self, logits, finite=False):
        mask = self.mask.to(logits.device, non_blocking=True).bool()
        if not mask.any():
            return logits
        fill_value = -1e9 if finite else float("-inf")
        return logits.masked_fill(mask.unsqueeze(0) == 0, fill_value)

    def _seen_logits(self, logits):
        mask = self.mask.to(logits.device, non_blocking=True).bool()
        if mask.any():
            return logits[:, mask]
        return logits

    def _temporal_loss(self, logits, stream_size, mem_x):
        if mem_x.size(0) == 0 or self.lambda_temporal == 0:
            return torch.zeros((), device=self._device)

        student_logits = logits[stream_size:]
        with torch.no_grad():
            teacher_logits = self.ema_network(mem_x)["logits"]

        return F.mse_loss(
            self._seen_logits(student_logits),
            self._seen_logits(teacher_logits.detach()),
        )

    def _backward_spatial_loss(self, mem_x, mem_y):
        if mem_x.size(0) == 0 or self.lambda_spatial == 0:
            return 0.0

        with torch.no_grad():
            clean_logits = self._masked_logits(self._network(mem_x)["logits"], finite=True)
            correct_mask = clean_logits.argmax(dim=1).eq(mem_y.long())

        if not correct_mask.any():
            return 0.0

        cand_x = mem_x[correct_mask]
        if cand_x.size(0) > self.max_perturb_samples:
            cand_x = cand_x[: self.max_perturb_samples]

        params = self._trainable_float_params()
        if len(params) == 0:
            return 0.0

        with torch.no_grad():
            clean_logits = self._masked_logits(self._network(cand_x)["logits"], finite=True)
            clean_probs = F.softmax(clean_logits, dim=1).detach()

        initial_delta = self._initial_perturbation(params)
        self._add_perturbation(params, initial_delta)
        try:
            perturbed_logits = self._masked_logits(self._network(cand_x)["logits"], finite=True)
            kl_seed = F.kl_div(
                F.log_softmax(perturbed_logits, dim=1),
                clean_probs,
                reduction="batchmean",
            )
            grads = torch.autograd.grad(kl_seed, params, allow_unused=True)
        finally:
            self._add_perturbation(params, initial_delta, alpha=-1.0)

        final_delta = self._final_perturbation(params, initial_delta, grads)
        self._add_perturbation(params, final_delta)
        try:
            final_logits = self._masked_logits(self._network(cand_x)["logits"], finite=True)
            spatial_loss = F.kl_div(
                F.log_softmax(final_logits, dim=1),
                clean_probs,
                reduction="batchmean",
            )
            (self.lambda_spatial * spatial_loss).backward()
        finally:
            self._add_perturbation(params, final_delta, alpha=-1.0)

        return float(spatial_loss.detach().cpu())

    def _trainable_float_params(self):
        return [
            param
            for param in self._network.parameters()
            if param.requires_grad and torch.is_floating_point(param)
        ]

    def _initial_perturbation(self, params):
        deltas = []
        for param in params:
            scale = self.perturb_noise * param.detach().norm() / math.sqrt(max(1, param.numel()))
            deltas.append(torch.randn_like(param) * scale)
        return deltas

    def _final_perturbation(self, params, initial_delta, grads):
        theta_norm_sq = torch.zeros((), device=self._device)
        grad_norm_sq = torch.zeros((), device=self._device)

        for param in params:
            theta_norm_sq = theta_norm_sq + param.detach().pow(2).sum()
        for grad in grads:
            if grad is not None:
                grad_norm_sq = grad_norm_sq + grad.detach().pow(2).sum()

        theta_norm = torch.sqrt(theta_norm_sq)
        grad_norm = torch.sqrt(grad_norm_sq)
        scale = self.perturb_radius * theta_norm / (grad_norm + 1e-12)

        final_delta = []
        for noise, grad in zip(initial_delta, grads):
            if grad is None:
                final_delta.append(noise)
            else:
                final_delta.append(noise + scale * grad.detach())
        return final_delta

    @staticmethod
    def _add_perturbation(params, deltas, alpha=1.0):
        with torch.no_grad():
            for param, delta in zip(params, deltas):
                param.add_(delta, alpha=alpha)

    def _copy_student_to_ema(self):
        student = self._student_module()
        with torch.no_grad():
            for ema_param, param in zip(self.ema_network.parameters(), student.parameters()):
                ema_param.copy_(param.detach())
            for ema_buffer, buffer in zip(self.ema_network.buffers(), student.buffers()):
                ema_buffer.copy_(buffer.detach())

    def _update_ema(self):
        student = self._student_module()
        with torch.no_grad():
            for ema_param, param in zip(self.ema_network.parameters(), student.parameters()):
                ema_param.mul_(1.0 - self.ema_alpha).add_(param.detach(), alpha=self.ema_alpha)
            for ema_buffer, buffer in zip(self.ema_network.buffers(), student.buffers()):
                ema_buffer.copy_(buffer.detach())

    def _student_module(self):
        if isinstance(self._network, nn.DataParallel):
            return self._network.module
        return self._network
