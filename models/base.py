import copy
import logging
import numpy as np
import torch
import wandb
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from utils.toolkit import tensor2numpy, accuracy
from utils.diagnostics import (
    fixed_probe_representation_drift_metrics,
    log_confusion_recency_diagnostics,
)
from scipy.spatial.distance import cdist
from torchvision import transforms
from kornia.augmentation import RandomResizedCrop, RandomHorizontalFlip, ColorJitter, RandomGrayscale
import importlib
# torch.set_default_device('cuda')

EPSILON = 1e-8
batch_size = 64

class BaseLearner(object):
    def __init__(self, args):
        self._cur_task = -1
        self._known_classes = 0
        self._total_classes = 0
        self._network = None
        self._old_network = None
        self._data_memory, self._targets_memory = np.array([]), np.array([])
        self.topk = 5

        self._memory_size = args["memory_size"]
        self._memory_per_class = args.get("memory_per_class", None)
        self._fixed_memory = args.get("fixed_memory", False)
        self._device = args["device"][0]
        self._multiple_gpus = args["device"]
        self.args = args
        # normalize = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)) if self.params.dataset == 'tiny' else nn.Identity()
        normalize = nn.Identity()
        self.transform_train = nn.Sequential(
            RandomResizedCrop(size=(224, 224), scale=(0.4, 1.)),
            RandomHorizontalFlip(),
            ColorJitter(0.4, 0.4, 0.4, 0.1, p=0.8),
            RandomGrayscale(p=0.2),
            normalize
        ).to(self._device)

    def _get_num_workers(self):
        return max(0, int(self.args.get("num_workers", 2)))

    def _get_pin_memory(self):
        return bool(self.args.get("pin_memory", self._device.type != "cpu"))

    def _get_eval_batch_size(self):
        return max(
            1,
            int(
                self.args.get(
                    "eval_batch_size",
                    self.args.get("batch_size", 64),
                )
            ),
        )

    def _verbose_training_metrics_enabled(self):
        return bool(self.args.get("log_verbose_training_metrics", True))

    def _legacy_batch_anytime_enabled(self):
        return bool(self.args.get("log_legacy_batch_anytime", True))

    def _update_seen_classes(self, targets):
        """Update a sorted seen-class list without synchronizing through CUDA."""
        previous = torch.as_tensor(self.seen_classes, dtype=torch.long)
        current = targets.detach().cpu().long().view(-1)
        self.seen_classes = torch.unique(
            torch.cat((previous, current)),
            sorted=True,
        ).tolist()
        mask = getattr(self, "mask", None)
        if mask is not None and self.seen_classes:
            mask[self.seen_classes] = 1

    @staticmethod
    def _unwrap_network(network):
        return network.module if isinstance(network, nn.DataParallel) else network

    def _extract_penultimate_probe_features(self, inputs):
        """Return the representation immediately before classification."""
        network = self._network
        base = self._unwrap_network(network)

        # O-LoRA's public ``pre_logits`` field currently aliases the timm
        # classifier output.  Bypass it and explicitly stop before the head so
        # this diagnostic measures the same intermediate representation as the
        # other methods.
        if (
            hasattr(base, "backbone")
            and hasattr(base.backbone, "lora_vit")
            and hasattr(base.backbone.lora_vit, "forward_features")
        ):
            vit = base.backbone.lora_vit
            features = vit.forward_features(inputs)
            if hasattr(vit, "forward_head"):
                features = vit.forward_head(features, pre_logits=True)
        elif hasattr(base, "extract_vector"):
            features = base.extract_vector(inputs)
        elif hasattr(base, "forward_features"):
            features = base.forward_features(inputs)
            if isinstance(features, (tuple, list)):
                features = features[0]
            elif isinstance(features, dict):
                features = features.get(
                    "pre_logits", features.get("features", features.get("x"))
                )
        else:
            output = network(inputs)
            if isinstance(output, dict):
                features = output.get("pre_logits", output.get("features"))
            elif isinstance(output, (tuple, list)) and len(output) > 1:
                features = output[-1]
            else:
                raise RuntimeError(
                    "cannot locate penultimate features for {}".format(
                        type(base).__name__
                    )
                )

        if features is None:
            raise RuntimeError(
                "penultimate feature extractor returned None for {}".format(
                    type(base).__name__
                )
            )
        if features.dim() > 2:
            features = features.flatten(start_dim=1)
        return features

    def _update_feature_drift_due(self, step):
        if not bool(self.args.get("diagnostic_update_feature_drift", False)):
            return False
        if not bool(self.args.get("diagnostics", False)):
            return False
        interval = max(
            1,
            int(
                self.args.get(
                    "diagnostic_update_feature_drift_interval",
                    self.args.get("diagnostic_interval", 1),
                )
            ),
        )
        return int(step) % interval == 0

    def capture_update_feature_snapshot(self, inputs, step):
        """Capture deterministic pre-update features for the current stream batch."""
        if not self._update_feature_drift_due(step):
            return None

        network = self._network
        was_training = network.training
        network.eval()
        try:
            with torch.inference_mode():
                features = self._extract_penultimate_probe_features(inputs)
        finally:
            network.train(was_training)
        return features.detach().float().cpu()

    def log_update_feature_drift(
        self,
        *,
        method,
        inputs,
        features_before,
        task,
        batch,
        step,
        optimizer_steps=1,
        update_source="stream",
    ):
        """Log same-batch penultimate drift caused by one training update episode."""
        if features_before is None:
            return

        network = self._network
        was_training = network.training
        network.eval()
        try:
            with torch.inference_mode():
                features_after = self._extract_penultimate_probe_features(inputs)
        finally:
            network.train(was_training)

        before = features_before.detach().float().cpu()
        after = features_after.detach().float().cpu()
        if before.shape != after.shape:
            raise ValueError(
                "update feature shape changed: {} != {}".format(
                    tuple(before.shape),
                    tuple(after.shape),
                )
            )

        difference = after - before
        sample_l2 = torch.linalg.vector_norm(difference, dim=1)
        before_norm = torch.linalg.vector_norm(before, dim=1).clamp_min(1e-12)
        cosine = 1.0 - F.cosine_similarity(after, before, dim=1)
        optimizer_steps = max(0, int(optimizer_steps))
        normalization_steps = max(1, optimizer_steps)
        wandb.log(
            {
                "diagnostics/update_feature_drift_event": 1,
                "diagnostics/update_feature_mean_sample_l2": float(
                    sample_l2.mean().item()
                ),
                "diagnostics/update_feature_relative_l2": float(
                    (sample_l2 / before_norm).mean().item()
                ),
                "diagnostics/update_feature_cosine_distance": float(
                    cosine.mean().item()
                ),
                "diagnostics/update_feature_before_norm": float(
                    before_norm.mean().item()
                ),
                "diagnostics/update_feature_after_norm": float(
                    torch.linalg.vector_norm(after, dim=1).mean().item()
                ),
                "diagnostics/update_feature_batch_size": int(before.shape[0]),
                "diagnostics/update_feature_dim": int(before.shape[1]),
                "diagnostics/update_feature_optimizer_steps": optimizer_steps,
                "diagnostics/update_feature_update_applied": int(
                    optimizer_steps > 0
                ),
                "diagnostics/update_feature_relative_l2_per_optimizer_step": float(
                    (sample_l2 / before_norm).mean().item() / normalization_steps
                ),
                "diagnostics/update_feature_source_stream": int(
                    update_source == "stream"
                ),
                "diagnostics/task_window": int(task),
                "diagnostics/batch_in_window": int(batch),
                "diagnostics/step": int(step),
                "diagnostics/method": str(method),
            }
        )

    def _fixed_probe_loader(self, data_manager):
        if hasattr(self, "_fixed_probe_cached_loader"):
            return self._fixed_probe_cached_loader

        per_class = max(
            1, int(self.args.get("diagnostic_fixed_probe_per_class", 2))
        )
        dataset = data_manager.get_dataset(
            np.arange(data_manager.nb_classes), source="test", mode="test"
        )
        labels = np.asarray(dataset.labels)
        selected = []
        for class_id in range(data_manager.nb_classes):
            class_indices = np.flatnonzero(labels == class_id)
            if len(class_indices) < per_class:
                raise ValueError(
                    "class {} has only {} probe candidates, requested {}".format(
                        class_id, len(class_indices), per_class
                    )
                )
            selected.extend(class_indices[:per_class].tolist())

        loader = DataLoader(
            Subset(dataset, selected),
            batch_size=max(
                1, int(self.args.get("diagnostic_fixed_probe_batch_size", 50))
            ),
            shuffle=False,
            drop_last=False,
            num_workers=self._get_num_workers(),
            pin_memory=self._get_pin_memory(),
        )
        self._fixed_probe_cached_loader = loader
        return loader

    def log_fixed_probe_representation_drift(self, data_manager):
        """Evaluate MKD-style feature drift on a deterministic held-out probe."""
        if not bool(self.args.get("diagnostic_fixed_probe_feature_drift", False)):
            return

        loader = self._fixed_probe_loader(data_manager)
        network = self._network
        base = self._unwrap_network(network)
        parameters = list(base.parameters())
        original_device = parameters[0].device if parameters else self._device
        was_training = network.training

        network.to(self._device)
        network.eval()
        probe_ids, probe_labels, probe_features = [], [], []
        try:
            with torch.no_grad():
                for indices, inputs, labels in loader:
                    inputs = inputs.to(self._device, non_blocking=True)
                    features = self._extract_penultimate_probe_features(inputs)
                    probe_ids.append(indices.detach().cpu().long())
                    probe_labels.append(labels.detach().cpu().long())
                    probe_features.append(features.detach().float().cpu())
        finally:
            if was_training:
                network.train()
            if original_device.type == "cpu":
                network.to("cpu")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        ids = torch.cat(probe_ids)
        labels = torch.cat(probe_labels)
        features = torch.cat(probe_features)
        order = torch.argsort(ids)
        ids, labels, features = ids[order], labels[order], features[order]

        previous = getattr(self, "_fixed_probe_previous_features", None)
        previous_ids = getattr(self, "_fixed_probe_ids", None)
        initial = getattr(self, "_fixed_probe_initial_features", None)
        if previous_ids is not None and not torch.equal(ids, previous_ids):
            raise RuntimeError("fixed-probe image identities changed between windows")

        task = int(self._cur_task)
        old_class_count = min(
            data_manager.nb_classes,
            max(0, task * int(self.args.get("increment", 1))),
        )
        log_values = {
            "diagnostics/fixed_probe_feature_drift_event": int(previous is not None),
            "diagnostics/fixed_probe_task_window": task,
            "diagnostics/fixed_probe_old_class_count": old_class_count,
            "diagnostics/fixed_probe_per_class": int(
                self.args.get("diagnostic_fixed_probe_per_class", 2)
            ),
        }
        if previous is not None:
            log_values.update(
                fixed_probe_representation_drift_metrics(
                    features,
                    previous,
                    labels,
                    old_class_count=old_class_count,
                    initial=initial,
                )
            )

        wandb.log(log_values)
        self._fixed_probe_ids = ids
        self._fixed_probe_previous_features = features
        if initial is None:
            self._fixed_probe_initial_features = features.clone()

    @property
    def exemplar_size(self):
        assert len(self._data_memory) == len(
            self._targets_memory
        ), "Exemplar size error."
        return len(self._targets_memory)

    @property
    def samples_per_class(self):
        if self._fixed_memory:
            return self._memory_per_class
        else:
            assert self._total_classes != 0, "Total classes is 0"
            return self._memory_size // self._total_classes

    @property
    def feature_dim(self):
        if isinstance(self._network, nn.DataParallel):
            return self._network.module.feature_dim
        else:
            return self._network.feature_dim


    def _prepare_incremental(self, data_manager):
        self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)
        logging.info("Learning on {}-{}".format(self._known_classes, self._total_classes))
        train_dataset = data_manager.get_dataset(np.arange(self._known_classes, self._total_classes), source="train", mode="train")
        test_dataset = data_manager.get_dataset(np.arange(0, self._total_classes), source="test", mode="test")
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.args.get("batch_size", 64),
            shuffle=True,
            drop_last=False,
            num_workers=self._get_num_workers(),
            pin_memory=self._get_pin_memory(),
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=self._get_eval_batch_size(),
            shuffle=False,
            drop_last=False,
            num_workers=self._get_num_workers(),
            pin_memory=self._get_pin_memory(),
        )
        return train_dataset, test_dataset, train_loader, test_loader

    def get_raw_images(self, indices):
        if isinstance(indices, torch.Tensor):
            indices = indices.tolist()
        # Still need to apply some simple transformations before saving images in memory
        raw_tf = [transforms.ToTensor(), transforms.Resize((224,224))]
        raw_stream = torch.stack([raw_tf[1](raw_tf[0](self.train_dataset.__getitem__(idx, tf=False)[1])) for idx in indices], 0)
        return raw_stream

    def save_checkpoint(self, filename):
        self._network.cpu()
        save_dict = {
            "tasks": self._cur_task,
            "model_state_dict": self._network.state_dict(),
        }
        torch.save(save_dict, "{}_{}.pkl".format(filename, self._cur_task))

    def after_task(self):
        self._known_classes = self._total_classes

    def _evaluate(self, y_pred, y_true):
        ret = {}
        # grouped = accuracy(y_pred.T[0], y_true, self._known_classes, self.args["init_cls"], self.args["increment"])
        grouped = accuracy(y_pred.T[0], y_true, self.args["nb_classes"], self.args["init_cls"], self.args["increment"])
        ret["grouped"] = grouped
        ret["top1"] = grouped["total"]
        ret["top{}".format(self.topk)] = np.around(
            (y_pred.T == np.tile(y_true, (self.topk, 1))).sum() * 100 / len(y_true),
            decimals=2,
        )

        per_class = {}
        for c in range(self._total_classes):
            idxes = np.where(y_true == c)[0]
            if len(idxes) > 0:
                per_class[str(c)] = np.around((y_pred[idxes, 0] == y_true[idxes]).sum() * 100 / len(idxes), decimals=2)
        ret["per_class"] = per_class

        return ret

    def eval_task(self):
        y_pred, y_true = self._eval_cnn(self.test_loader)
        self._last_eval_y_pred = y_pred
        self._last_eval_y_true = y_true
        log_confusion_recency_diagnostics(
            self.args,
            y_true=y_true,
            y_pred=y_pred,
            task=self._cur_task,
            step=int(getattr(self, "step", self._cur_task)),
            force=True,
        )
        cnn_accy = self._evaluate(y_pred, y_true)
        nme_accy = None
        return cnn_accy, nme_accy


    def incremental_train(self):
        pass

    def _train(self):
        pass

    def prepare_datasets_for_task(self, data_manager, n_tasks=10):
        """Prepare train/test datasets, sampler and loaders for the current task.

        This function is scenario-aware. It looks for `self.args['scenario']` and
        routes to a handler for the selected scenario. Supported scenario
        names include: 'incremental', 'blurry-cil', 'i-blurry', 'tvd-blurry',
        'gsched', 'pgsched', 'repetition', 'si-blurry', 'online'.
        For now these blurry-like scenarios reuse the same handler (IndexedDataset + OnlineSampler).

        Returns a dict with keys: train_dataset, test_dataset, train_loader, test_loader
        """
        if getattr(self, "_cur_task", -1) < 0:
            raise RuntimeError("_cur_task must be set before preparing datasets")

        scenario = self.args.get("scenario", None)
        allowed = {
            "incremental",
            "si-blurry",
            "blurry-cil",
            "i-blurry",
            "tvd-blurry",
            "gsched",
            "pgsched",
            "repetition",
            "online",
        }
        if scenario is None:
            raise ValueError("args['scenario'] must be set to one of: {}".format(sorted(list(allowed))))
        if scenario not in allowed:
            raise ValueError("Unknown scenario '{}'. Allowed: {}".format(scenario, sorted(list(allowed))))

        scenario_modules = {
            "blurry-cil": "blurry_cil",
            "i-blurry": "i_blurry",
            "repetition": "cil_w_repetition",
            "si-blurry": "si_blurry",
            "gsched": "gsched",
            "tvd-blurry": "tvd_blurry",
            "pgsched": "pgsched",
            "online": "online",
        }

        scenario_params = {
            "blurry-cil": {"m": self.args['m']},
            "i-blurry": {"m": self.args['m'], "n": self.args['n']},
            "repetition": {"p_replay": self.args["p_replay"]},
            "si-blurry": {"m": self.args['m'], "n": self.args['n'], "varing_NM": True},
            "gsched": {
                "sigma": self.args.get("sigma", 5),
                "init_cls": self.args["init_cls"],
                "increment": self.args["increment"],
            },
            "tvd-blurry": {"sigma_min": self.args['sigma_min'], "sigma_max": self.args['sigma_max']},
            "pgsched": {},
            "online": {},
        }

        if scenario == "incremental":
            self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)
            logging.info("Learning on {}-{}".format(self._known_classes, self._total_classes))
            train_dataset = data_manager.get_dataset(np.arange(self._known_classes, self._total_classes), source="train", mode="train")
            test_dataset = data_manager.get_dataset(np.arange(0, self._total_classes), source="test", mode="test")
            self.train_dataset = train_dataset
            self.test_dataset = test_dataset
            self.train_loader = DataLoader(
                self.train_dataset,
                batch_size=self.args.get("batch_size", 64),
                shuffle=True,
                num_workers=self._get_num_workers(),
                pin_memory=self._get_pin_memory(),
            )
            self.test_loader = DataLoader(
                self.test_dataset,
                batch_size=self._get_eval_batch_size(),
                shuffle=False,
                num_workers=self._get_num_workers(),
                pin_memory=self._get_pin_memory(),
            )
        elif scenario == "pgsched":
            raise NotImplementedError("prepare_datasets_for_task: 'pgsched' handler not implemented yet")
        else:
            if not hasattr(self, 'train_dataset'):
                module_name = scenario_modules[scenario]
                module = importlib.import_module(f"utils.{module_name}")
                IndexedDataset = module.IndexedDataset
                OnlineSampler = module.OnlineSampler
                params = scenario_params[scenario]
                self._total_classes = self.args["nb_classes"]
                train_dataset = data_manager.get_dataset(np.arange(0, self._total_classes), source="train", mode="train")
                test_dataset = data_manager.get_dataset(np.arange(0, self._total_classes), source="test", mode="test")
                train_dataset_idx = IndexedDataset(train_dataset)
                train_sampler = OnlineSampler(train_dataset_idx, n_tasks, rnd_seed=self.args["seed"], **params)
                test_loader = DataLoader(
                    test_dataset,
                    batch_size=self._get_eval_batch_size(),
                    shuffle=False,
                    num_workers=self._get_num_workers(),
                    pin_memory=self._get_pin_memory(),
                )
                self.train_dataset = train_dataset
                self.test_dataset = test_dataset
                self.train_dataset_idx = train_dataset_idx
                self.train_sampler = train_sampler
                self.test_loader = test_loader
            else:
                self.train_sampler.set_task(self._cur_task)
            self.train_loader = DataLoader(
                self.train_dataset_idx,
                batch_size=self.args.get("batch_size", 64),
                sampler=self.train_sampler,
                num_workers=self._get_num_workers(),
                pin_memory=self._get_pin_memory(),
            )

    def _compute_accuracy(self, model, loader):
        model.eval()
        correct = torch.zeros((), dtype=torch.long, device=self._device)
        total = 0
        with torch.inference_mode():
            for _, inputs, targets in loader:
                inputs = inputs.to(self._device, non_blocking=True)
                targets = targets.to(self._device, non_blocking=True)
                outputs = model(inputs)["logits"]
                # Apply mask if present on learner so unseen classes are ignored
                mask = getattr(self, "mask", None)
                if mask is not None:
                    outputs = outputs.masked_fill(
                        mask.to(outputs.device).unsqueeze(0) == 0,
                        float("-inf"),
                    )
                predicts = torch.max(outputs, dim=1)[1]
                correct += (predicts == targets).sum()
                total += len(targets)

        return np.around(correct.item() * 100 / total, decimals=2)

    def _eval_cnn(self, loader):
        self._network.eval()
        y_pred, y_true = [], []
        with torch.inference_mode():
            for _, inputs, targets in loader:
                inputs = inputs.to(self._device, non_blocking=True)
                outputs = self._network(inputs)["logits"]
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

        predictions = torch.cat(y_pred).cpu().numpy()
        labels = torch.cat(y_true).numpy()
        return predictions, labels  # [N, topk]

    def _eval_nme(self, loader, class_means):
        self._network.eval()
        vectors, y_true = self._extract_vectors(loader)
        vectors = (vectors.T / (np.linalg.norm(vectors.T, axis=0) + EPSILON)).T

        dists = cdist(class_means, vectors, "sqeuclidean")  # [nb_classes, N]
        scores = dists.T  # [N, nb_classes], choose the one with the smallest distance

        return np.argsort(scores, axis=1)[:, : self.topk], y_true  # [N, topk]


    def combine(self, batch_x, batch_y, mem_x, mem_y):
        """
        Combine current batch and memory batch
        """
        mem_x, mem_y = mem_x.to(self._device), mem_y.to(self._device)
        batch_x, batch_y = batch_x.to(self._device), batch_y.to(self._device)
        combined_x = torch.cat([batch_x, mem_x])
        combined_y = torch.cat([batch_y, mem_y])
        return combined_x, combined_y
