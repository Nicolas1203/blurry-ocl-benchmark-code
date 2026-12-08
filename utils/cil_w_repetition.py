import torch
import torch.distributed as dist
import numpy as np
from torch.utils.data.sampler import Sampler
from typing import Optional, Sized, Iterable, Tuple
from torch.utils.data import Dataset


class IndexedDataset(Dataset):
    def __init__(self, dataset: Dataset) -> None:
        super().__init__()
        self.dataset = dataset
        # assume dataset.labels exists and is a 1D array-like
        self.targets = np.asarray(dataset.labels)
        self.classes = np.unique(self.targets)

    def __getitem__(self, index, tf=True):
        return self.dataset.__getitem__(index, tf=tf)

    def __len__(self):
        return len(self.dataset)


class OnlineSampler(Sampler):
    """
    Multi-Gaussian class-based continual sampler.
    Each class has:
      - a unique center on a global task timeline
      - a class-specific sigma
    Each task samples according to Gaussian overlap.
    """
    """
    Class-Incremental Learning sampler with repetition.
    When training task t, samples come from:
      - current task with prob (1 - p_replay)
      - previous tasks with prob p_replay
    """
    def __init__(
        self,
        data_source,
        num_tasks: int,
        p_replay: float = 0.2,
        rnd_seed: int = 0,
    ):
        assert 0.0 <= p_replay <= 1.0

        self.data_source = data_source
        self.targets = np.asarray(data_source.targets)
        self.classes = np.asarray(data_source.classes)
        self.num_tasks = num_tasks
        self.p_replay = p_replay

        self.generator = torch.Generator().manual_seed(rnd_seed)

        # --------------------------------------------------
        # 1) Split classes across tasks (CIL)
        # --------------------------------------------------
        class_order = torch.randperm(len(self.classes), generator=self.generator)
        classes_per_task = len(self.classes) // num_tasks

        self.task_classes = []
        for t in range(num_tasks):
            start = t * classes_per_task
            end = len(self.classes) if t == num_tasks - 1 else (t + 1) * classes_per_task
            self.task_classes.append(self.classes[class_order[start:end]])

        # --------------------------------------------------
        # 2) Precompute indices per task
        # --------------------------------------------------
        self.task_indices = [[] for _ in range(num_tasks)]

        for idx, y in enumerate(self.targets):
            for t in range(num_tasks):
                if y in self.task_classes[t]:
                    self.task_indices[t].append(idx)
                    break

        # Shuffle each task once
        for t in range(num_tasks):
            perm = torch.randperm(len(self.task_indices[t]), generator=self.generator)
            self.task_indices[t] = torch.tensor(self.task_indices[t])[perm].tolist()

        self.task = 0
        self.num_selected_samples = len(self.task_indices[0])

    # --------------------------------------------------
    # Iteration logic (where repetition happens)
    # --------------------------------------------------
    def __iter__(self) -> Iterable[int]:
        cur_indices = self.task_indices[self.task]
        num_samples = len(cur_indices)

        if self.task == 0 or self.p_replay == 0.0:
            return iter(cur_indices)

        num_replay = int(self.p_replay * num_samples)
        num_current = num_samples - num_replay

        # Sample current task
        current = torch.tensor(cur_indices)[
            torch.randperm(len(cur_indices), generator=self.generator)[:num_current]
        ]

        # Pool previous tasks
        prev_pool = []
        for t in range(self.task):
            prev_pool += self.task_indices[t]

        prev_pool = torch.tensor(prev_pool)
        replay = prev_pool[
            torch.randint(
                high=len(prev_pool),
                size=(num_replay,),
                generator=self.generator,
            )
        ]

        mixed = torch.cat([current, replay])
        mixed = mixed[torch.randperm(len(mixed), generator=self.generator)]

        return iter(mixed.tolist())

    def __len__(self) -> int:
        return self.num_selected_samples

    def set_task(self, task_id: int) -> None:
        if task_id < 0 or task_id >= self.num_tasks:
            raise ValueError("Task index out of range")
        self.task = task_id
        self.num_selected_samples = len(self.task_indices[self.task])