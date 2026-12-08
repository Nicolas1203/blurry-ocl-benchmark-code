import torch
import numpy as np
from torch.utils.data.sampler import Sampler
from typing import Optional, Sized, Iterable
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
    Task-aligned Gaussian stream sampler.

    Classes retain the same task assignment as the corresponding D0
    class-incremental stream.  Every class in one task shares a Gaussian
    temporal center, so the classes are mixed within the task and ``sigma``
    controls only the smooth overlap between neighboring task groups.

    ``sigma`` is expressed in average class-spacing units:

        position_std = sigma * number_of_examples / number_of_classes

    With the survey default of five classes per task, ``sigma=5`` therefore
    gives a standard deviation of one task interval.
    """

    def __init__(
        self,
        data_source: Optional[Sized],
        num_tasks: int,
        sigma: float = 5.0,
        rnd_seed: int = 0,
        init_cls: Optional[int] = None,
        increment: Optional[int] = None,
    ) -> None:

        self.data_source = data_source
        self.targets = np.asarray(self.data_source.targets)
        self.classes = np.asarray(self.data_source.classes)
        self.num_tasks = int(num_tasks)
        self.sigma = float(sigma)

        self.generator = torch.Generator().manual_seed(rnd_seed)

        N = len(self.targets)
        if N == 0:
            raise ValueError("Gaussian schedule requires a non-empty dataset")
        if self.num_tasks <= 0:
            raise ValueError("num_tasks must be positive")
        if self.sigma <= 0:
            raise ValueError("sigma must be positive")
        if len(self.classes) < self.num_tasks:
            raise ValueError("num_tasks cannot exceed the number of classes")

        task_classes = self._d0_task_classes(init_cls, increment)
        if len(task_classes) != self.num_tasks:
            raise ValueError(
                "D0 task partition has {} tasks, but num_tasks={}".format(
                    len(task_classes), self.num_tasks
                )
            )

        self.task_classes = [
            [int(class_id) for class_id in classes]
            for classes in task_classes
        ]
        self.class_to_task = {
            class_id: task_id
            for task_id, classes in enumerate(self.task_classes)
            for class_id in classes
        }

        task_spacing = N / self.num_tasks
        class_spacing = N / len(self.classes)
        self.position_std = self.sigma * class_spacing
        task_centers = torch.tensor(
            [
                (self.class_to_task[int(class_id)] + 0.5) * task_spacing
                for class_id in self.targets
            ],
            dtype=torch.float64,
        )
        positions = task_centers + (
            torch.randn(N, generator=self.generator, dtype=torch.float64)
            * self.position_std
        )

        # Sorting a continuous, unbounded timeline avoids the artificial ties
        # produced by clipping broad Gaussians at the first/last position.
        order = torch.argsort(positions)

        self.indices = [[] for _ in range(num_tasks)]
        chunk = N // num_tasks

        for t in range(num_tasks):
            start = t * chunk
            end = N if t == num_tasks - 1 else (t + 1) * chunk
            self.indices[t] = order[start:end].tolist()

        self.task = 0
        self.num_selected_samples = len(self.indices[0])

    def _d0_task_classes(
        self,
        init_cls: Optional[int],
        increment: Optional[int],
    ) -> list[np.ndarray]:
        """Reproduce DataManager's mapped-label partition used by D0."""
        ordered_classes = np.sort(self.classes)
        if init_cls is None and increment is None:
            return [
                values
                for values in np.array_split(ordered_classes, self.num_tasks)
                if len(values) > 0
            ]

        if init_cls is None or increment is None:
            raise ValueError("init_cls and increment must be provided together")
        init_cls = int(init_cls)
        increment = int(increment)
        if init_cls <= 0 or increment <= 0:
            raise ValueError("init_cls and increment must be positive")
        if init_cls > len(ordered_classes):
            raise ValueError("init_cls cannot exceed the number of classes")

        task_sizes = [init_cls]
        while sum(task_sizes) + increment < len(ordered_classes):
            task_sizes.append(increment)
        remainder = len(ordered_classes) - sum(task_sizes)
        if remainder > 0:
            task_sizes.append(remainder)

        task_classes = []
        start = 0
        for task_size in task_sizes:
            task_classes.append(ordered_classes[start : start + task_size])
            start += task_size
        return task_classes

    # --------------------------------------------------------------
    # Sampler API
    # --------------------------------------------------------------
    def __iter__(self) -> Iterable[int]:
        return iter(self.indices[self.task])

    def __len__(self) -> int:
        return self.num_selected_samples

    def set_task(self, task_id: int) -> None:
        if task_id < 0 or task_id >= self.num_tasks:
            raise ValueError("Task index out of range")
        self.task = task_id
        self.num_selected_samples = len(self.indices[self.task])
