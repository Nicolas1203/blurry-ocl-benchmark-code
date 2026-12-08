"""WPTP learner.

Method and official-code reference (local implementation):
https://github.com/k-gyuhak/WPTP
The upstream repository has no LICENSE file.
"""

import numpy as np
import torch
from torch import nn, optim
from torch.nn import functional as F
from torch.utils.data import DataLoader
from models.base import BaseLearner
from utils.inc_net import IncrementalNetOnline
from buffer.buffer import Reservoir
from torchvision import transforms
from tqdm import tqdm
from utils.diagnostics import (
    get_diagnostic_state,
    log_feature_drift_diagnostics,
    log_confusion_recency_diagnostics,
    log_gradient_drift_diagnostics,
    log_memory_diagnostics,
    log_wptp_task_inference_diagnostics,
)
from utils.si_blurry import OnlineTestSampler

class WPTPLearner(BaseLearner):
    def __init__(self, args):
        super().__init__(args)
        self.args = args
        self.num_tasks = args["num_tasks"]
        self.nb_classes = args["nb_classes"]
        self.seen_classes = []
        self.mask = torch.zeros(self.args['nb_classes']).to(self._device)
        self._network = IncrementalNetOnline(args, True)

        for p in self._network.parameters():
            if self.args['freeze']:
                p.requires_grad = False
            else:
                p.requires_grad = True

        # WPTP uses one head per task. The number of pre-defined task is an HP
        self.task_fcs = nn.ModuleList([
            nn.Linear(self._network.feature_dim, self.nb_classes)
            for _ in range(self.num_tasks)
        ])

        self.buffer = Reservoir(
            max_size=args["memory_size"],
            img_size=224,
            nb_ch=3,
            n_classes=self.nb_classes,
            device=self._device
        )

        self.init_lr = args["init_lr"]
        self.weight_decay = args.get("weight_decay", 5e-4)
        self.tp_weight = args.get("tp_weight", 0.1) # Weight for the OOD suppression
        self.step = 0

    def energy(self, logits):
        # Faithful to Energy-based OOD: log(sum(exp(logits)))
        return -torch.logsumexp(logits, dim=1)

    def infer_task(self, feats):
        energies = []
        for t in range(len(self.task_fcs)):
            logits = self.task_fcs[t](feats)
            energies.append(self.energy(logits))
        # The head with the minimum energy is the predicted task
        return torch.argmin(torch.stack(energies, dim=1), dim=1)

    def incremental_train(self, data_manager, **kwargs):
        self._cur_task += 1
        self.data_manager = data_manager
        self.prepare_datasets_for_task(data_manager, **kwargs)

        if self._cur_task == 0:
            params = list(self._network.parameters()) + list(self.task_fcs.parameters())
            self.optim = optim.Adam(params, lr=self.init_lr, weight_decay=self.weight_decay)

        self._train()
        self._restrict_test_loader_to_seen_classes()

    def _restrict_test_loader_to_seen_classes(self):
        """Evaluate only examples whose labels have appeared in the stream."""
        test_sampler = OnlineTestSampler(self.test_dataset, self.seen_classes)
        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=self._get_eval_batch_size(),
            sampler=test_sampler,
            num_workers=self._get_num_workers(),
            pin_memory=self._get_pin_memory(),
        )

    def _train(self):
        self._network.to(self._device)
        self.task_fcs.to(self._device)
        self._network.train()
        self.task_fcs.train()

        for batch_idx, batch in enumerate(tqdm(self.train_loader)):
            _, inputs, targets = batch

            # Update seen classes and corresponding mask
            self._update_seen_classes(targets)

            inputs = inputs.to(self._device, non_blocking=True)
            targets = targets.to(self._device, non_blocking=True)

            # 1. Inference for ALL data (Task-Free)
            diag_step = self.step + 1
            feature_snapshot = self.capture_update_feature_snapshot(
                inputs,
                diag_step,
            )
            feats = self._network.extract_vector(inputs) # Stream only for now

            # Infer which head is the "best fit" for the current stream
            with torch.no_grad():
                inferred_task_ids = self.infer_task(feats)
            log_feature_drift_diagnostics(
                self.args,
                method="wptp",
                features=feats,
                labels=targets,
                state=get_diagnostic_state(self),
                task=self._cur_task,
                batch=batch_idx,
                step=diag_step,
            )
            log_wptp_task_inference_diagnostics(
                self.args,
                inferred_task_ids=inferred_task_ids,
                state=get_diagnostic_state(self),
                task=self._cur_task,
                batch=batch_idx,
                step=diag_step,
            )

            # 2. Experience Replay
            mem_x, mem_y = self.buffer.random_retrieve(
                n_imgs=int(self.args.get("memory_batch_size", 100))
            )
            if mem_x.size(0) > 0:
                # print("WPTP does not have memory originally")
                mem_x = mem_x.to(self._device)
                all_x = torch.cat([inputs, mem_x])
                all_y = torch.cat([targets, mem_y.to(self._device)])
                all_feats = self._network.extract_vector(all_x)

                # Infer task for everything combined
                with torch.no_grad():
                    task_labels = self.infer_task(all_feats)
            else:
                all_feats = feats
                all_y = targets
                task_labels = inferred_task_ids

            # 3. Loss Calculation
            loss_wtp = 0.0
            loss_tp = 0.0

            unique_tasks = task_labels.unique()
            for t in unique_tasks:
                mask_t = (task_labels == t)
                logits = self.task_fcs[t](all_feats[mask_t])
                logits = logits.masked_fill(self.mask.unsqueeze(0) == 0, float("-inf"))
                loss_wtp += F.cross_entropy(logits, all_y[mask_t])

            # 4. Task Prediction (TP) / OOD Suppression
            # Instead of comparing to "past", we compare the best head vs others
            # This pushes the "winning" head's energy down and others up
            best_logits = torch.stack([self.task_fcs[tid](all_feats[i]) for i, tid in enumerate(task_labels)])
            current_energy = self.energy(best_logits)

            for t in range(self.num_tasks):
                # Penalty for all heads that were NOT the winners for specific samples
                other_mask = (task_labels != t)
                if other_mask.any():
                    other_energy = self.energy(self.task_fcs[t](all_feats[other_mask]))
                    # Margin: Winner energy should be lower than others
                    loss_tp += torch.clamp(self.args.get("margin", 1.0) - (other_energy - current_energy[other_mask]), min=0).mean()

            loss = loss_wtp + (self.tp_weight * loss_tp)

            self.optim.zero_grad()
            loss.backward()
            log_gradient_drift_diagnostics(
                self.args,
                method="wptp",
                modules=self.task_fcs,
                state=get_diagnostic_state(self),
                task=self._cur_task,
                batch=batch_idx,
                step=diag_step,
            )
            self.optim.step()
            self.log_update_feature_drift(
                method="wptp",
                inputs=inputs,
                features_before=feature_snapshot,
                task=self._cur_task,
                batch=batch_idx,
                step=diag_step,
            )

            # 6. Buffer Update
            # Get raw images for the buffer if needed, or use inputs
            self.buffer.update(imgs=inputs.detach(), labels=targets.detach())
            self.step = diag_step
            log_memory_diagnostics(
                self.args,
                method="wptp",
                buffer=self.buffer,
                seen_classes=self.seen_classes,
                nb_classes=self.nb_classes,
                task=self._cur_task,
                batch=batch_idx,
                step=self.step,
            )

    def eval_task(self):
        self._network.eval()
        self.task_fcs.eval()
        y_pred, y_true = [], []

        # Ensure mask is on device
        mask = self.mask.to(self._device)

        with torch.inference_mode():
            for batch in self.test_loader:
                # Handle batch unpacking
                inputs = (
                    batch[1].to(self._device, non_blocking=True)
                    if len(batch) == 3
                    else batch[0].to(self._device, non_blocking=True)
                )
                targets = batch[2] if len(batch) == 3 else batch[1]

                feats = self._network.extract_vector(inputs)

                # 1. Task Inference: Get energies for ALL heads at once
                # shape: [batch_size, num_tasks]
                all_energies = []
                all_logits = []
                for t in range(self.num_tasks):
                    out = self.task_fcs[t](feats)
                    all_logits.append(out)
                    all_energies.append(self.energy(out))

                all_energies = torch.stack(all_energies, dim=1)
                # Pick the head index with the minimum energy
                best_head_indices = torch.argmin(all_energies, dim=1)

                # 2. Within-Task Prediction: Gather logits from the "winning" heads
                # Initialize with -inf so unseen/non-winning classes don't look "better" than seen ones
                final_logits = torch.full((inputs.size(0), self.nb_classes), float("-inf"), device=self._device)

                for t in best_head_indices.unique():
                    mask_t = (best_head_indices == t)
                    # Fill final_logits only for samples where head 't' won
                    final_logits[mask_t] = all_logits[t][mask_t]

                # 3. Apply global seen-class mask
                final_logits.masked_fill_(mask.unsqueeze(0) == 0, float("-inf"))

                # 4. Accuracy calculation
                preds = torch.topk(final_logits, k=self.topk, dim=1, largest=True, sorted=True)[1]
                y_pred.append(preds)
                y_true.append(targets)

        y_pred = torch.cat(y_pred).cpu().numpy()
        y_true = torch.cat(y_true).numpy()
        log_confusion_recency_diagnostics(
            self.args,
            y_true=y_true,
            y_pred=y_pred,
            task=self._cur_task,
            step=int(getattr(self, "step", self._cur_task)),
            force=True,
        )
        return self._evaluate(y_pred, y_true), None
