from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class TeamEmbeddingConfig:
    team_vocab_size: int
    team_dim: int


class TeamEmbedding(nn.Module):
    def __init__(self, cfg: TeamEmbeddingConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.team_vocab_size, cfg.team_dim, padding_idx=0)
        self.strength_head = nn.Linear(cfg.team_dim, 1)

    def forward(self, team_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e = self.emb(team_ids)
        strength = self.strength_head(e).squeeze(-1)
        return e, strength

