import torch
import numpy as np
import random as r
from buffer.buffer import Reservoir


class DerBuffer(Reservoir):
    def __init__(self, max_size=200, img_size=32, nb_ch=3, n_classes=10, **kwargs):
        super().__init__(max_size, img_size, nb_ch, n_classes, **kwargs)
        self.register_buffer('buffer_logits', torch.FloatTensor(self.max_size, n_classes).fill_(0))

    def stack_data(self, img, label, logits):
        if self.n_seen_so_far < self.max_size:
            self.buffer_imgs[self.n_seen_so_far] = img
            self.buffer_labels[self.n_seen_so_far] = label
            self.buffer_logits[self.n_seen_so_far] = logits
            self.n_added_so_far += 1

    def replace_data(self, idx, img, label, logits):
        self.buffer_imgs[idx] = img
        self.buffer_labels[idx] = label
        self.buffer_logits[idx] = logits
        self.n_added_so_far += 1

    def random_retrieve(self, n_imgs=100):
        if self.n_added_so_far < n_imgs:
            return self.buffer_imgs[:self.n_added_so_far], self.buffer_labels[:self.n_added_so_far], self.buffer_logits[:self.n_added_so_far]

        ret_indexes = r.sample(np.arange(min(self.n_added_so_far, self.max_size)).tolist(), n_imgs)
        ret_imgs = self.buffer_imgs[ret_indexes]
        ret_labels = self.buffer_labels[ret_indexes]
        ret_logits = self.buffer_logits[ret_indexes]

        return ret_imgs, ret_labels, ret_logits

    def update(self, imgs, labels, logits, **kwargs):
        for stream_img, stream_label, stream_logits in zip(imgs, labels, logits):
            reservoir_idx = int(r.random() * (self.n_seen_so_far + 1))
            if self.n_seen_so_far < self.max_size:
                reservoir_idx = self.n_added_so_far
            if reservoir_idx < self.max_size:
                if self.drop_method == 'random':
                    self.replace_data(reservoir_idx, stream_img, stream_label, stream_logits)
                else:
                    raise NotImplementedError("Only random update is implemented here.")
            self.n_seen_so_far += 1