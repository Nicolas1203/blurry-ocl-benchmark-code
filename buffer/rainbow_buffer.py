import torch
import numpy as np


class RainbowBuffer:
    def __init__(self, max_size, device='cuda', prune_every=100):
        self.max_size = max_size
        self.device = device
        self.data = {}
        self.prune_every = prune_every
        self.step_count = 0

    def _stored_size(self):
        return sum(len(cls_data['imgs']) for cls_data in self.data.values())

    def update(self, imgs, labels, uncertainties, losses):
        imgs, labels = imgs.detach().cpu(), labels.detach().cpu()
        priorities = uncertainties.detach().cpu() + losses.detach().cpu()

        for i in range(len(labels)):
            l_idx = labels[i].item()
            if l_idx not in self.data:
                self.data[l_idx] = {'imgs': imgs[i:i+1], 'priorities': priorities[i:i+1]}
            else:
                self.data[l_idx]['imgs'] = torch.cat([self.data[l_idx]['imgs'], imgs[i:i+1]])
                self.data[l_idx]['priorities'] = torch.cat([self.data[l_idx]['priorities'], priorities[i:i+1]])

        self.step_count += 1
        # Keep the advertised memory budget exact. The periodic condition is kept
        # only as a no-op cleanup path when the buffer is already under budget.
        if self._stored_size() > self.max_size or self.step_count % self.prune_every == 0:
            self._enforce_limit()

    def _enforce_limit(self):
        n_classes = len(self.data)
        if n_classes == 0: return
        per_class_limit = self.max_size // n_classes

        for label in self.data:
            cls_data = self.data[label]
            n_present = len(cls_data['imgs'])
            if n_present > per_class_limit:
                # RAINBOW RANKING: Sort by priority
                sorted_priorities, indices = torch.sort(cls_data['priorities'], descending=True)

                # Instead of Top-K, use an interval to get DIVERSITY
                # This ensures we get some 'hard' and some 'easy' samples
                interval = n_present / per_class_limit
                selected_indices = indices[(torch.arange(per_class_limit) * interval).long()]

                self.data[label]['imgs'] = cls_data['imgs'][selected_indices]
                self.data[label]['priorities'] = cls_data['priorities'][selected_indices]

    def random_retrieve(self, n_imgs):
        # Optimized retrieval
        all_imgs = []
        all_labels = []

        for label, cls_data in self.data.items():
            all_imgs.append(cls_data['imgs'])
            all_labels.append(torch.full((len(cls_data['imgs']),), label, dtype=torch.long))

        if not all_imgs:
            return torch.tensor([]), torch.tensor([])

        flat_imgs = torch.cat(all_imgs)
        flat_labels = torch.cat(all_labels)

        num_samples = min(n_imgs, len(flat_imgs))
        indices = torch.randperm(len(flat_imgs))[:num_samples]

        return flat_imgs[indices].to(self.device), flat_labels[indices].to(self.device)
