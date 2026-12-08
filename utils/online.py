import numpy as np
import torch
from torch.utils.data import Dataset
from torch.utils.data.sampler import Sampler
from typing import Iterable, Optional, Sized


class IndexedDataset(Dataset):
    def __init__(self, dataset: Dataset) -> None:
        super().__init__()
        self.dataset = dataset
        self.targets = np.asarray(dataset.labels)
        self.classes = np.unique(self.targets)

    def __getitem__(self, index, tf=True):
        return self.dataset.__getitem__(index, tf=tf)

    def __len__(self):
        return len(self.dataset)


class OnlineSampler(Sampler):
    """Fully mixed online stream.

    The stream is still split into `num_tasks` windows so the existing trainer can
    evaluate periodically, but every window receives a shuffled slice from every
    class whenever enough class samples exist. This makes the setup non-
    incremental and close to an online i.i.d. pass over the full training set.
    """

    def __init__(
        self,
        data_source: Optional[Sized],
        num_tasks: int,
        rnd_seed: int = 0,
    ) -> None:
        self.data_source = data_source
        self.targets = np.asarray(self.data_source.targets)
        self.classes = np.asarray(self.data_source.classes)
        self.num_tasks = num_tasks
        self.generator = torch.Generator().manual_seed(rnd_seed)

        self.indices = [[] for _ in range(num_tasks)]
        for cls in self.classes:
            class_indices = np.where(self.targets == cls)[0].tolist()
            if not class_indices:
                continue
            shuffled = torch.tensor(class_indices)[
                torch.randperm(len(class_indices), generator=self.generator)
            ].tolist()
            for offset, index in enumerate(shuffled):
                self.indices[offset % num_tasks].append(index)

        for task_id in range(num_tasks):
            if not self.indices[task_id]:
                continue
            self.indices[task_id] = torch.tensor(self.indices[task_id])[
                torch.randperm(len(self.indices[task_id]), generator=self.generator)
            ].tolist()

        self.task = 0
        self.num_selected_samples = len(self.indices[0])

    def __iter__(self) -> Iterable[int]:
        return iter(self.indices[self.task])

    def __len__(self) -> int:
        return self.num_selected_samples

    def set_task(self, task_id: int) -> None:
        if task_id < 0 or task_id >= self.num_tasks:
            raise ValueError("task out of range")
        self.task = task_id
        self.num_selected_samples = len(self.indices[self.task])

    def get_task(self, task_id: int) -> Iterable[int]:
        if task_id < 0 or task_id >= self.num_tasks:
            raise ValueError("task out of range")
        return self.indices[task_id]
