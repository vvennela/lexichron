from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
from transformers import AutoModel

from .config import HEADS


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.25, gamma: float = 1.5, ignore_index: int = -100):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce_loss = nn.functional.cross_entropy(
            logits,
            target,
            ignore_index=self.ignore_index,
            reduction="none",
        )
        pt = torch.exp(-ce_loss)
        return (self.alpha * (1 - pt) ** self.gamma * ce_loss).mean()


class ChronologyNER(nn.Module):
    """Four-head chronology extractor: Injury, Treatment, Cause, Prognosis."""

    def __init__(
        self,
        base_model_name: str,
        num_labels: Dict[str, int],
        focal_alpha: float = 0.25,
        focal_gamma: float = 1.5,
        o_drop_p: float = 0.30,
    ):
        super().__init__()
        self.base = AutoModel.from_pretrained(base_model_name)
        hidden = self.base.config.hidden_size
        self.dropout = nn.Dropout(0.15)

        self.injury_head = nn.Linear(hidden, num_labels["injury"])
        self.treat_head = nn.Linear(hidden, num_labels["treat"])
        self.cause_head = nn.Linear(hidden, num_labels["cause"])
        self.prog_head = nn.Linear(hidden, num_labels["prog"])

        self.losses = nn.ModuleDict({
            head: FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
            for head in HEADS
        })
        self.o_drop_p = o_drop_p

    def _drop_o_mask(self, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.o_drop_p <= 0 or not self.training:
            return mask
        keep = mask.clone()
        o_positions = (labels == 0) & mask
        drop = (torch.rand_like(labels, dtype=torch.float32) < self.o_drop_p) & o_positions
        drop[:, 0] = False
        keep[drop] = False
        return keep

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels_injury: torch.Tensor | None = None,
        labels_treat: torch.Tensor | None = None,
        labels_cause: torch.Tensor | None = None,
        labels_prog: torch.Tensor | None = None,
    ):
        output = self.base(input_ids=input_ids, attention_mask=attention_mask)
        seq = self.dropout(output.last_hidden_state)
        logits = {
            "injury": self.injury_head(seq),
            "treat": self.treat_head(seq),
            "cause": self.cause_head(seq),
            "prog": self.prog_head(seq),
        }

        labels = {
            "injury": labels_injury,
            "treat": labels_treat,
            "cause": labels_cause,
            "prog": labels_prog,
        }
        loss = None
        if labels_injury is not None:
            parts = []
            for head in HEADS:
                head_labels = labels[head]
                if head_labels is None:
                    continue
                mask = (head_labels != -100) & (attention_mask == 1)
                mask = self._drop_o_mask(head_labels, mask)
                if not mask.any():
                    continue
                flat_logits = logits[head].reshape(-1, logits[head].shape[-1])[mask.reshape(-1)]
                flat_labels = head_labels.reshape(-1)[mask.reshape(-1)]
                parts.append(self.losses[head](flat_logits, flat_labels))
            loss = sum(parts) if parts else torch.tensor(0.0, device=input_ids.device)

        return {
            "loss": loss,
            "logits": tuple(logits[head] for head in HEADS),
        }
