"""Small classifier heads used by the public continual-learning models.

This local implementation intentionally keeps only the linear head exercised by
the current model factory. The unused legacy cosine/proxy heads were removed as
part of the public-release provenance cleanup.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SimpleLinear(nn.Module):
    """A linear classifier that returns the mapping expected by learners."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Preserve the initialization used by the archived implementation.
        nn.init.kaiming_uniform_(self.weight, nonlinearity="linear")
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"logits": F.linear(inputs, self.weight, self.bias)}
