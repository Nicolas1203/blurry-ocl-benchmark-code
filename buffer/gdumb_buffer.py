import torch
import numpy as np
import random as r
from buffer.buffer import Buffer


class GdumbBuffer(Buffer):
    def __init__(self, max_size=200, img_size=32, nb_ch=3, n_classes=10, **kwargs):
        super().__init__(max_size, shape=(nb_ch, img_size, img_size), n_classes=n_classes, device=kwargs.get('device', 'cuda'))
        self.samples_per_class = max_size  # Initially, until classes are known
        self.current_n_classes = 0
        self.class_counts = torch.zeros(n_classes, dtype=torch.long, device=kwargs.get('device', 'cuda'))

    def update_samples_per_class(self, n_seen_classes):
        self.current_n_classes = n_seen_classes
        self.samples_per_class = (
            max(1, self.max_size // max(1, n_seen_classes))
            if self.max_size > 0
            else 0
        )
        self._prune_overfull_classes()

    def _storage_size(self):
        return min(self.n_added_so_far, self.max_size)

    def _recompute_class_counts(self):
        self.class_counts.zero_()
        n_stored = self._storage_size()
        if n_stored == 0:
            return

        labels = self.buffer_labels[:n_stored]
        labels = labels[labels >= 0].to(self.class_counts.device, non_blocking=True)
        if labels.numel() == 0:
            return

        counts = torch.bincount(labels, minlength=self.n_classes)
        self.class_counts[:len(counts)] = counts[:len(self.class_counts)]

    def _compact_to_indices(self, keep_indices):
        keep_indices = torch.as_tensor(keep_indices, dtype=torch.long, device=self.buffer_labels.device)
        n_keep = int(keep_indices.numel())

        if n_keep > 0:
            kept_imgs = self.buffer_imgs[keep_indices].clone()
            kept_labels = self.buffer_labels[keep_indices].clone()
        else:
            kept_imgs = None
            kept_labels = None

        self.buffer_imgs.zero_()
        self.buffer_labels.fill_(-1)
        if n_keep > 0:
            self.buffer_imgs[:n_keep] = kept_imgs
            self.buffer_labels[:n_keep] = kept_labels
        self.n_added_so_far = n_keep
        self._recompute_class_counts()

    def _prune_overfull_classes(self):
        n_stored = self._storage_size()
        if n_stored == 0:
            self._recompute_class_counts()
            return

        keep_indices = []
        labels = self.buffer_labels[:n_stored]
        for label in range(self.n_classes):
            class_indices = torch.nonzero(labels == label, as_tuple=False).view(-1).tolist()
            if len(class_indices) > self.samples_per_class:
                class_indices = r.sample(class_indices, self.samples_per_class)
            keep_indices.extend(class_indices)

        if len(keep_indices) < n_stored:
            self._compact_to_indices(sorted(keep_indices))
        else:
            self._recompute_class_counts()

    def _replacement_index_for_new_class_sample(self, label):
        n_stored = self._storage_size()
        labels = self.buffer_labels[:n_stored]

        overfull_labels = torch.nonzero(
            self.class_counts > self.samples_per_class,
            as_tuple=False,
        ).view(-1).detach().cpu().tolist()
        overfull_labels = [cls for cls in overfull_labels if cls != label]
        if overfull_labels:
            victim_label = r.choice(overfull_labels)
            victim_indices = torch.nonzero(labels == victim_label, as_tuple=False).view(-1)
            return victim_indices[r.randint(0, len(victim_indices) - 1)].item()

        non_label_indices = torch.nonzero(labels != label, as_tuple=False).view(-1)
        if len(non_label_indices) > 0:
            return non_label_indices[r.randint(0, len(non_label_indices) - 1)].item()
        return r.randint(0, n_stored - 1)

    def update(self, imgs, labels, **kwargs):
        for img, label in zip(imgs, labels):
            label = label.item()
            if self.class_counts[label] < self.samples_per_class:
                # Add if not full for this class
                if self.n_added_so_far < self.max_size:
                    self.stack_data(img, label)
                    self.class_counts[label] += 1
                else:
                    replace_idx = self._replacement_index_for_new_class_sample(label)
                    old_label = self.buffer_labels[replace_idx].item()
                    self.replace_data(replace_idx, img, label)
                    if old_label >= 0:
                        self.class_counts[old_label] -= 1
                    self.class_counts[label] += 1
            else:
                # Class full, replace within class
                class_indexes = self.get_indexes_of_class(label)
                if len(class_indexes) > 0:
                    replace_idx = class_indexes[r.randint(0, len(class_indexes)-1)].item()
                    self.replace_data(replace_idx, img, label)
            self.n_seen_so_far += 1
        self._recompute_class_counts()
