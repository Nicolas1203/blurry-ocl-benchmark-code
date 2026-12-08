import torch
import numpy as np
from torch.utils.data.sampler import Sampler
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
    def __init__(
        self,
        data_source,
        num_tasks: int,
        sigma_min: float = 0.01,
        sigma_max: float = 10.0,
        rnd_seed: int = 0,
    ):
        # Explicitly cast to float to prevent TypeError if strings are passed
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)

        self.data_source = data_source
        self.targets = np.asarray(self.data_source.targets)
        self.classes = np.asarray(self.data_source.classes)
        self.num_tasks = num_tasks

        self.generator = torch.Generator().manual_seed(rnd_seed)

        N = len(self.targets)

        # --------------------------------------------------
        # 1) Assign each class a UNIQUE task-center + sigma
        # --------------------------------------------------
        class_order = torch.randperm(len(self.classes), generator=self.generator)

        self.class_params = {}
        for i, cls in enumerate(self.classes[class_order]):
            mu = (i + 0.5) * num_tasks / len(self.classes)  # CENTER IN TASK SPACE
            sigma = self.sigma_min + torch.rand(
                1, generator=self.generator
            ).item() * (self.sigma_max - self.sigma_min)
            self.class_params[int(cls)] = (mu, sigma)

        # --------------------------------------------------
        # 2) Pre-group indices per class
        # --------------------------------------------------
        self.class_indices = {}
        for idx, y in enumerate(self.targets):
            self.class_indices.setdefault(int(y), []).append(idx)

        # --------------------------------------------------
        # 3) Build task-specific indices USING GAUSSIAN WEIGHTS
        # --------------------------------------------------
        self.indices = [[] for _ in range(num_tasks)]

        task_centers = torch.arange(num_tasks, dtype=torch.float)

        for cls, idxs in self.class_indices.items():
            mu, sigma = self.class_params[cls]

            # Gaussian over tasks. Very small sigmas can underflow to all zeros;
            # in that limit the intended distribution is effectively one-hot.
            weights = torch.exp(-0.5 * ((task_centers - mu) / sigma) ** 2)
            weight_sum = weights.sum()
            if not torch.isfinite(weight_sum) or weight_sum.item() <= 0:
                weights = torch.zeros_like(task_centers)
                weights[int(torch.argmin(torch.abs(task_centers - mu)).item())] = 1.0
            else:
                weights = weights / weight_sum

            # Convert the probability mass into exact integer counts using the
            # largest-remainder method.  A single class permutation is then
            # partitioned across windows.  This guarantees that every example
            # appears exactly once: no rounding loss, reuse, or omission.
            expected_counts = weights.double() * len(idxs)
            counts = torch.floor(expected_counts).long()
            remainder = len(idxs) - int(counts.sum().item())
            if remainder > 0:
                fractional = expected_counts - counts.double()
                recipients = torch.argsort(
                    fractional, descending=True, stable=True
                )[:remainder]
                counts[recipients] += 1

            perm = torch.randperm(len(idxs), generator=self.generator)
            offset = 0
            for t, count in enumerate(counts.tolist()):
                if count > 0:
                    selected = perm[offset : offset + count]
                    self.indices[t].extend([idxs[i] for i in selected])
                offset += count
            if offset != len(idxs):
                raise RuntimeError("TVD allocation did not consume every example")

        # Shuffle each task
        for t in range(num_tasks):
            if len(self.indices[t]) > 0:
                self.indices[t] = torch.tensor(self.indices[t])[
                    torch.randperm(len(self.indices[t]), generator=self.generator)
                ].tolist()

        self.task = 0
        self.num_selected_samples = len(self.indices[0])

    def __iter__(self):
        return iter(self.indices[self.task])

    def __len__(self):
        return self.num_selected_samples

    def set_task(self, task_id: int) -> None:
        if task_id < 0 or task_id >= self.num_tasks:
            raise ValueError("Task index out of range")
        self.task = task_id
        self.num_selected_samples = len(self.indices[self.task])
