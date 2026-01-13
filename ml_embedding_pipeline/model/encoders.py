from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class MarketEncoderConfig:
    d_model: int
    nhead: int
    num_layers: int
    numeric_dim: int
    provider_vocab_size: int
    dropout: float = 0.1


class MarketTransformerEncoder(nn.Module):
    def __init__(self, cfg: MarketEncoderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.provider_emb = nn.Embedding(cfg.provider_vocab_size, cfg.d_model, padding_idx=0)
        self.numeric_proj = nn.Linear(cfg.numeric_dim, cfg.d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        self.dropout = nn.Dropout(cfg.dropout)

        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.d_model * 4,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.num_layers)
        self.out_norm = nn.LayerNorm(cfg.d_model)

        nn.init.normal_(self.cls, std=0.02)

    def forward(
        self,
        provider_ids: torch.Tensor,  # [B, L] int64
        numeric: torch.Tensor,  # [B, L, F] float32
        attn_mask: torch.Tensor,  # [B, L] bool (True=valid)
    ) -> torch.Tensor:
        if provider_ids.ndim != 2:
            raise ValueError("provider_ids must be [B,L]")
        if numeric.ndim != 3:
            raise ValueError("numeric must be [B,L,F]")
        if attn_mask.ndim != 2:
            raise ValueError("attn_mask must be [B,L]")

        bsz, seq_len = provider_ids.shape
        x = self.numeric_proj(numeric) + self.provider_emb(provider_ids)
        x = self.dropout(x)

        cls = self.cls.expand(bsz, 1, -1)
        x = torch.cat([cls, x], dim=1)  # [B, 1+L, D]

        # Transformer expects True where *padding* should be ignored.
        pad_mask = ~attn_mask.bool()  # [B,L]
        cls_pad = torch.zeros((bsz, 1), dtype=torch.bool, device=pad_mask.device)
        src_key_padding_mask = torch.cat([cls_pad, pad_mask], dim=1)  # [B,1+L]

        x = self.encoder(x, src_key_padding_mask=src_key_padding_mask)
        z = x[:, 0, :]
        return self.out_norm(z)

