import logging

import torch
import torch.distributed as dist
import numpy as np
from torch.utils.data.sampler import Sampler
from typing import Optional, Sized, Iterable, Tuple
from torch.utils.data import Dataset


def _partition_evenly(values, num_parts):
    """Split values into deterministic, near-equal parts without dropping remainders."""
    quotient, remainder = divmod(len(values), num_parts)
    partitions = []
    start = 0
    for part_id in range(num_parts):
        width = quotient + int(part_id < remainder)
        partitions.append(values[start:start + width])
        start += width
    return partitions


def _shuffle(values, generator):
    if not values:
        return []
    order = torch.randperm(len(values), generator=generator).tolist()
    return [values[index] for index in order]


class IndexedDataset(Dataset):
    def __init__(self, dataset:Dataset) -> None:
        super().__init__()
        self.dataset = dataset
        self.targets = dataset.labels
        self.classes = np.unique(dataset.labels)
    def __getitem__(self, index, tf=True):
        return self.dataset.__getitem__(index, tf=tf)
    def __len__(self):
        return len(self.dataset)


class OnlineSampler(Sampler):
    def __init__(self, data_source: Optional[Sized], num_tasks: int, m: int,  rnd_seed: int) -> None:

        if num_tasks <= 0:
            raise ValueError("num_tasks must be positive")
        if not 0 <= m <= 100:
            raise ValueError("m must be between 0 and 100")

        self.data_source    = data_source
        self.classes    = self.data_source.classes
        self.targets    = self.data_source.targets
        self.generator  = torch.Generator().manual_seed(rnd_seed)

        self.task = 0

        self.m  = m

        n = 0
        self.disjoint_num   = len(self.classes) * n // 100
        self.blurry_num     = len(self.classes) - self.disjoint_num

        # Divide classes into N% of disjoint and (100 - N)% of blurry
        class_order = _shuffle(list(self.classes), self.generator)
        self.disjoint_classes = _partition_evenly(
            class_order[:self.disjoint_num], num_tasks
        )
        self.blurry_classes = _partition_evenly(
            class_order[self.disjoint_num:], num_tasks
        )

        logging.debug("D1 disjoint classes: %s", self.disjoint_classes)
        logging.debug("D1 blurry classes: %s", self.blurry_classes)
        # Get indices of disjoint and blurry classes
        self.disjoint_indices   = [[] for _ in range(num_tasks)]
        self.blurry_indices     = [[] for _ in range(num_tasks)]
        for i in range(len(self.targets)):
            for j in range(num_tasks):
                if self.targets[i] in self.disjoint_classes[j]:
                    self.disjoint_indices[j].append(i)
                    break
                elif self.targets[i] in self.blurry_classes[j]:
                    self.blurry_indices[j].append(i)
                    break

        # Randomly shuffle M% of blurry indices
        blurred = []
        for i in range(num_tasks):
            self.blurry_indices[i] = _shuffle(
                self.blurry_indices[i], self.generator
            )
            num_to_blur = len(self.blurry_indices[i]) * m // 100
            blurred += self.blurry_indices[i][:num_to_blur]
            self.blurry_indices[i] = self.blurry_indices[i][num_to_blur:]
        blurred = _shuffle(blurred, self.generator)
        logging.debug("D1 redistributed blurry examples: %s", len(blurred))
        for i, partition in enumerate(_partition_evenly(blurred, num_tasks)):
            self.blurry_indices[i] += partition

        # Keep the historical two-pass shuffle so existing divisible streams retain
        # the same generator progression; the first pass was part of prior runs.
        self.indices = [[] for _ in range(num_tasks)]
        for i in range(num_tasks):
            # print("task %d: disjoint %d, blurry %d" % (i, len(self.disjoint_indices[i]), len(self.blurry_indices[i])))
            self.indices[i] = self.disjoint_indices[i] + self.blurry_indices[i]
            self.indices[i] = _shuffle(self.indices[i], self.generator)

        self.indices = [[] for _ in range(num_tasks)]
        for i in range(num_tasks):
            self.indices[i] = self.disjoint_indices[i] + self.blurry_indices[i]
            self.indices[i] = _shuffle(self.indices[i], self.generator)

        self.num_samples = int(len(self.indices[self.task]))
        self.total_size = self.num_samples
        self.num_selected_samples = int(len(self.indices[self.task]))

    def __iter__(self) -> Iterable[int]:
        return iter(self.indices[self.task])

    def __len__(self) -> int:
        return self.num_selected_samples

    def set_task(self, cur_iter: int)-> None:
        if cur_iter >= len(self.indices) or cur_iter < 0:
            raise ValueError("task out of range")
        self.task = cur_iter

        self.num_samples = int(len(self.indices[self.task]))
        self.total_size = self.num_samples
        self.num_selected_samples = int(len(self.indices[self.task]))

    def get_task(self, cur_iter: int)-> Iterable[int]:
        indices = self.indices[cur_iter][self.rank:self.total_size:self.num_replicas]
        assert len(indices) == self.num_samples
        return indices[:self.num_selected_samples]

class OnlineTestSampler(Sampler):
    def __init__(self, data_source: Optional[Sized], exposed_class : Iterable[int], num_replicas: int=None, rank: int=None) -> None:
        self.data_source    = data_source
        self.targets    = self.data_source.labels
        self.classes    = np.unique(self.targets)
        self.exposed_class  = exposed_class
        self.indices    = [i for i in range(self.data_source.__len__()) if self.targets[i] in self.exposed_class]

        if num_replicas is not None:
            if not dist.is_available():
                raise RuntimeError("Distibuted package is not available, but you are trying to use it.")
            num_replicas = dist.get_world_size()
        if rank is not None:
            if not dist.is_available():
                raise RuntimeError("Distibuted package is not available, but you are trying to use it.")
            rank = dist.get_rank()

        self.distributed = num_replicas is not None and rank is not None
        self.num_replicas = num_replicas if num_replicas is not None else 1
        self.rank = rank if rank is not None else 0

        if self.distributed:
            self.num_samples = int(len(self.indices) // self.num_replicas)
            self.total_size = self.num_samples * self.num_replicas
            self.num_selected_samples = int(len(self.indices) // self.num_replicas)
        else:
            self.num_samples = int(len(self.indices))
            self.total_size = self.num_samples
            self.num_selected_samples = int(len(self.indices))

    def __iter__(self) -> Iterable[int]:
        if self.distributed:
            # subsample
            indices = self.indices[self.rank:self.total_size:self.num_replicas]
            assert len(indices) == self.num_samples
            return iter(indices[:self.num_selected_samples])
        else:
            return iter(self.indices)

    def __len__(self) -> int:
        return self.num_selected_samples
