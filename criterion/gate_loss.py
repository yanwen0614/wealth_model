"""GateLoss: BCE loss for trading gate head with pos_weight.

Used by training/trainer.py when CNNTransformer gate_head=True:
  total_loss = emd_loss(logits, y_cls) + gate_lambda * gate_loss(gate, gate_label)

pos_weight < 1 biases the model toward predicting 0 (skip trading).
"""

import torch
import torch.nn.functional as F
from torch import nn


class GateLoss(nn.Module):
    """Binary cross-entropy for trading gate sigmoid output.

    Args:
        pos_weight: weight for positive class (target=1). < 1 biases toward 0 (skip).
    """

    def __init__(self, pos_weight: float = 0.5):
        super().__init__()
        self.pos_weight = pos_weight

    def forward(self, gate_pred: torch.Tensor, gate_target: torch.Tensor) -> torch.Tensor:
        """Compute weighted BCE.

        pos_weight applies to the positive class (target=1). When pos_weight < 1,
        false negatives are penalized less, biasing the model toward predicting 0.

        Args:
            gate_pred: sigmoid output [batch], values in [0, 1]
            gate_target: binary labels [batch], values in {0, 1}

        Returns:
            scalar loss
        """
        weight = torch.ones_like(gate_target)
        weight[gate_target > 0.5] = self.pos_weight
        return F.binary_cross_entropy(gate_pred, gate_target, weight=weight)
