# SPDX-License-Identifier: MIT
"""Samplers for the sharp, imbalanced Si-Blurry (D4a) stream."""

from __future__ import annotations

import math
import numbers
import operator
from typing import Iterable, List, Optional, Sequence, Sized

import numpy as np
from torch.utils.data import Dataset
from torch.utils.data.sampler import Sampler


_UNSET = object()


def _integer(name: str, value: object, minimum: int) -> int:
    """Return an integer-like value after rejecting ambiguous booleans."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, not a boolean")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be an integer") from exc
    if result < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return result


def _percentage(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 100.0:
        raise ValueError(f"{name} must be between 0 and 100")
    return result


def _labels_from(data_source: Sized, names: Sequence[str]) -> np.ndarray:
    raw_labels = _UNSET
    for name in names:
        if hasattr(data_source, name):
            raw_labels = getattr(data_source, name)
            break
    if raw_labels is _UNSET:
        joined = " or ".join(repr(name) for name in names)
        raise AttributeError(f"data_source must expose {joined}")

    # CPU torch tensors implement these methods; ordinary arrays/lists do not.
    if hasattr(raw_labels, "detach") and hasattr(raw_labels, "cpu"):
        raw_labels = raw_labels.detach().cpu().numpy()
    labels = np.asarray(raw_labels)
    if labels.ndim != 1:
        raise ValueError("labels must be one-dimensional")
    if len(data_source) != len(labels):
        raise ValueError("data_source length and label count must match")
    return labels.copy()


def _partition_evenly(values: Sequence[object], parts: int) -> List[List[object]]:
    quotient, remainder = divmod(len(values), parts)
    result: List[List[object]] = []
    start = 0
    for part_id in range(parts):
        width = quotient + int(part_id < remainder)
        result.append(list(values[start : start + width]))
        start += width
    return result


def _shuffled(values: Sequence[int], rng: np.random.Generator) -> List[int]:
    if not values:
        return []
    order = rng.permutation(len(values))
    return [values[int(position)] for position in order]


class IndexedDataset(Dataset):
    """Expose dataset labels in the form expected by stream samplers."""

    def __init__(self, dataset: Dataset) -> None:
        super().__init__()
        self.dataset = dataset
        self.targets = _labels_from(dataset, ("labels",))
        self.classes = np.unique(self.targets)

    def __getitem__(self, index, tf=True):
        return self.dataset.__getitem__(index, tf=tf)

    def __len__(self) -> int:
        return len(self.dataset)


class OnlineSampler(Sampler):
    """Create one exact, seed-reproducible D4a pass over a dataset.

    Parameter n selects the percentage of classes that are disjoint. Those
    classes belong to one nominal task. The other classes are split into
    nominal blurry groups; a seed-local activation mask decides which groups
    occur in each task, and a random composition assigns every example in an
    active group to exactly one task.

    When varing_NM is true, each task draws its own blurry-group presence rate
    around the requested m percentage. This can produce a task with no blurry
    group at all. With the flag false, every group uses a fixed number of active
    tasks derived from m.
    """

    def __init__(
        self,
        data_source: Optional[Sized],
        num_tasks: int,
        m: int,
        n: int,
        rnd_seed: int,
        varing_NM: bool = True,
    ) -> None:
        if data_source is None:
            raise TypeError("data_source must not be None")

        self.num_tasks = _integer("num_tasks", num_tasks, 1)
        self.m = _percentage("m", m)
        self.n = _percentage("n", n)
        self.rnd_seed = _integer("rnd_seed", rnd_seed, 0)
        if not isinstance(varing_NM, (bool, np.bool_)):
            raise TypeError("varing_NM must be a boolean")
        self.varing_NM = bool(varing_NM)

        self.data_source = data_source
        self.targets = _labels_from(data_source, ("targets", "labels"))
        self.classes = np.unique(self.targets)
        self.generator = np.random.default_rng(self.rnd_seed)
        self.task = 0

        class_order = self.classes.tolist()
        if class_order:
            class_order = [
                class_order[int(position)]
                for position in self.generator.permutation(len(class_order))
            ]

        self.disjoint_num = int(len(class_order) * self.n // 100)
        self.blurry_num = len(class_order) - self.disjoint_num
        self.disjoint_classes = _partition_evenly(
            class_order[: self.disjoint_num], self.num_tasks
        )
        self.blurry_classes = _partition_evenly(
            class_order[self.disjoint_num :], self.num_tasks
        )

        self.disjoint_indices: List[List[int]] = [
            [] for _ in range(self.num_tasks)
        ]
        self.blurry_indices: List[List[int]] = [
            [] for _ in range(self.num_tasks)
        ]

        for task_id, task_classes in enumerate(self.disjoint_classes):
            for label in task_classes:
                label_indices = np.flatnonzero(self.targets == label).tolist()
                self.disjoint_indices[task_id].extend(
                    _shuffled(label_indices, self.generator)
                )

        presence = self._blurry_presence()
        self.blurry_group_presence = [
            [False for _ in range(len(self.blurry_classes))]
            for _ in range(self.num_tasks)
        ]
        for group_id, group_classes in enumerate(self.blurry_classes):
            if not group_classes:
                continue
            active_tasks = np.flatnonzero(presence[:, group_id]).tolist()
            if not active_tasks:
                raise RuntimeError("an internal blurry group has no active task")

            for label in group_classes:
                label_indices = np.flatnonzero(self.targets == label).tolist()
                self._allocate_class(label_indices, active_tasks, group_id)

        self.indices: List[List[int]] = []
        for task_id in range(self.num_tasks):
            combined = (
                self.disjoint_indices[task_id] + self.blurry_indices[task_id]
            )
            self.indices.append(_shuffled(combined, self.generator))

        flattened = [index for window in self.indices for index in window]
        counts = np.bincount(flattened, minlength=len(self.targets))
        if len(counts) != len(self.targets) or np.any(counts != 1):
            raise RuntimeError("sampler construction did not preserve exact coverage")

        self._update_size()

    def _blurry_presence(self) -> np.ndarray:
        """Sample which nominal blurry groups may contribute to each task."""
        group_count = len(self.blurry_classes)
        presence = np.zeros((self.num_tasks, group_count), dtype=bool)
        nonempty_groups = [
            group_id
            for group_id, group in enumerate(self.blurry_classes)
            if group
        ]
        if not nonempty_groups:
            return presence

        rate = self.m / 100.0
        if self.varing_NM:
            if rate == 0.0:
                for group_id in nonempty_groups:
                    presence[group_id % self.num_tasks, group_id] = True
            elif rate == 1.0:
                presence[:, nonempty_groups] = True
            else:
                # A broad beta distribution keeps the expected task rate at m.
                concentration = 4.0
                task_rates = self.generator.beta(
                    concentration * rate,
                    concentration * (1.0 - rate),
                    size=self.num_tasks,
                )
                draws = self.generator.random(
                    (self.num_tasks, len(nonempty_groups))
                )
                presence[:, nonempty_groups] = draws < task_rates[:, None]

                # Repair only group-level omissions. Prefer an already non-empty
                # task so a sampled zero-presence task can remain zero.
                for group_id in nonempty_groups:
                    if presence[:, group_id].any():
                        continue
                    occupied = np.flatnonzero(presence.any(axis=1))
                    if len(occupied):
                        task_id = int(self.generator.choice(occupied))
                    else:
                        task_id = int(self.generator.integers(self.num_tasks))
                    presence[task_id, group_id] = True
        else:
            active_count = max(
                1, min(self.num_tasks, int(round(rate * self.num_tasks)))
            )
            for group_id in nonempty_groups:
                home = group_id % self.num_tasks
                candidates = [
                    task_id
                    for task_id in range(self.num_tasks)
                    if task_id != home
                ]
                candidates = _shuffled(candidates, self.generator)
                active = [home] + candidates[: active_count - 1]
                presence[active, group_id] = True

        # If blurring was requested and data permits it, a group is allowed to
        # disappear and later reappear rather than being tied to one task.
        if rate > 0.0 and self.num_tasks > 1:
            for group_id in nonempty_groups:
                group_size = sum(
                    int(np.count_nonzero(self.targets == label))
                    for label in self.blurry_classes[group_id]
                )
                if group_size < 2 or np.count_nonzero(presence[:, group_id]) >= 2:
                    continue
                inactive = np.flatnonzero(~presence[:, group_id])
                task_id = int(self.generator.choice(inactive))
                presence[task_id, group_id] = True

        return presence

    def _allocate_class(
        self,
        label_indices: Sequence[int],
        active_tasks: Sequence[int],
        group_id: int,
    ) -> None:
        """Randomly compose one class across active tasks without replacement."""
        shuffled_indices = _shuffled(label_indices, self.generator)
        if not shuffled_indices:
            return

        task_order = _shuffled(list(active_tasks), self.generator)
        task_order = task_order[: min(len(task_order), len(shuffled_indices))]
        counts = np.ones(len(task_order), dtype=np.int64)
        remaining = len(shuffled_indices) - len(task_order)
        if remaining:
            weights = self.generator.dirichlet(np.ones(len(task_order)))
            counts += self.generator.multinomial(remaining, weights)

        start = 0
        for task_id, count in zip(task_order, counts.tolist()):
            stop = start + count
            self.blurry_indices[task_id].extend(shuffled_indices[start:stop])
            self.blurry_group_presence[task_id][group_id] = True
            start = stop

    def _update_size(self) -> None:
        current_size = len(self.indices[self.task])
        self.num_samples = current_size
        self.total_size = current_size
        self.num_selected_samples = current_size

    def __iter__(self) -> Iterable[int]:
        return iter(self.indices[self.task])

    def __len__(self) -> int:
        return self.num_selected_samples

    def set_task(self, cur_iter: int) -> None:
        task_id = _integer("cur_iter", cur_iter, 0)
        if task_id >= self.num_tasks:
            raise ValueError("task out of range")
        self.task = task_id
        self._update_size()

    def get_task(self, cur_iter: int) -> List[int]:
        task_id = _integer("cur_iter", cur_iter, 0)
        if task_id >= self.num_tasks:
            raise ValueError("task out of range")
        return list(self.indices[task_id])


class OnlineTestSampler(Sampler):
    """Select test examples from seen classes in dataset-index order."""

    def __init__(
        self,
        data_source: Optional[Sized],
        seen_classes: object = _UNSET,
        *,
        exposed_class: object = _UNSET,
    ) -> None:
        if data_source is None:
            raise TypeError("data_source must not be None")
        if seen_classes is not _UNSET and exposed_class is not _UNSET:
            raise TypeError("pass seen_classes or exposed_class, not both")
        if seen_classes is _UNSET:
            if exposed_class is _UNSET:
                raise TypeError("seen_classes is required")
            seen_classes = exposed_class

        self.data_source = data_source
        self.targets = _labels_from(data_source, ("labels", "targets"))
        self.classes = np.unique(self.targets)
        normalized = self._normalize_seen(seen_classes)
        self.seen_classes = tuple(normalized)
        self.exposed_class = self.seen_classes

        if normalized:
            mask = np.isin(self.targets, np.asarray(normalized))
            self.indices = np.flatnonzero(mask).tolist()
        else:
            self.indices = []
        self.num_samples = len(self.indices)
        self.total_size = self.num_samples
        self.num_selected_samples = self.num_samples

    @staticmethod
    def _normalize_seen(seen_classes: object) -> List[object]:
        if isinstance(seen_classes, (bool, np.bool_)):
            raise TypeError("a scalar seen_classes value must be a class count")
        try:
            class_count = operator.index(seen_classes)
        except TypeError:
            if isinstance(seen_classes, (str, bytes)):
                raise TypeError("seen_classes must be a count or an iterable")
            try:
                return list(seen_classes)
            except TypeError as exc:
                raise TypeError(
                    "seen_classes must be a count or an iterable"
                ) from exc
        if class_count < 0:
            raise ValueError("seen class count must not be negative")
        return list(range(class_count))

    def __iter__(self) -> Iterable[int]:
        return iter(self.indices)

    def __len__(self) -> int:
        return self.num_selected_samples
