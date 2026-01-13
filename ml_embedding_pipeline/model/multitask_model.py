from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from ml_embedding_pipeline.model.encoders import MarketEncoderConfig, MarketTransformerEncoder
from ml_embedding_pipeline.model.team_embedding import TeamEmbedding, TeamEmbeddingConfig


@dataclass(frozen=True)
class ModelConfig:
    provider_vocab_size: int
    league_vocab_size: int
    team_vocab_size: int
    market_d_model: int
    market_nhead: int
    market_num_layers: int
    team_dim: int
    raw_dim: int
    selected_dim: int
    score_num_classes: int
    league_dim: int = 32


@dataclass(frozen=True)
class ModelOutput:
    z_raw: torch.Tensor
    z_selected: torch.Tensor
    z_asia: torch.Tensor
    z_bigsmall: torch.Tensor
    z_europe: torch.Tensor
    home_strength: torch.Tensor
    away_strength: torch.Tensor
    logits_wdl: torch.Tensor
    logits_goals: torch.Tensor
    logits_score: torch.Tensor


class MultiTaskOddsModel(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.enc_asia = MarketTransformerEncoder(
            MarketEncoderConfig(
                d_model=cfg.market_d_model,
                nhead=cfg.market_nhead,
                num_layers=cfg.market_num_layers,
                numeric_dim=6,
                provider_vocab_size=cfg.provider_vocab_size,
            )
        )
        self.enc_bigsmall = MarketTransformerEncoder(
            MarketEncoderConfig(
                d_model=cfg.market_d_model,
                nhead=cfg.market_nhead,
                num_layers=cfg.market_num_layers,
                numeric_dim=6,
                provider_vocab_size=cfg.provider_vocab_size,
            )
        )
        self.enc_europe = MarketTransformerEncoder(
            MarketEncoderConfig(
                d_model=cfg.market_d_model,
                nhead=cfg.market_nhead,
                num_layers=cfg.market_num_layers,
                numeric_dim=7,
                provider_vocab_size=cfg.provider_vocab_size,
            )
        )

        self.league_emb = nn.Embedding(cfg.league_vocab_size, cfg.league_dim, padding_idx=0)
        self.team = TeamEmbedding(TeamEmbeddingConfig(team_vocab_size=cfg.team_vocab_size, team_dim=cfg.team_dim))

        fusion_in = cfg.market_d_model * 3
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, cfg.market_d_model),
            nn.GELU(),
            nn.LayerNorm(cfg.market_d_model),
        )

        team_feat_dim = cfg.team_dim * 4
        all_in = cfg.market_d_model + team_feat_dim + cfg.league_dim
        self.raw_mlp = nn.Sequential(
            nn.Linear(all_in, cfg.raw_dim),
            nn.GELU(),
            nn.LayerNorm(cfg.raw_dim),
        )
        self.bottleneck = nn.Linear(cfg.raw_dim, cfg.selected_dim)

        self.head_wdl = nn.Linear(cfg.raw_dim, 3)
        self.head_goals = nn.Linear(cfg.raw_dim, 8)
        self.head_score = nn.Linear(cfg.raw_dim, cfg.score_num_classes)

    def forward(
        self,
        *,
        asia_provider: torch.Tensor,
        asia_numeric: torch.Tensor,
        asia_mask: torch.Tensor,
        bigsmall_provider: torch.Tensor,
        bigsmall_numeric: torch.Tensor,
        bigsmall_mask: torch.Tensor,
        europe_provider: torch.Tensor,
        europe_numeric: torch.Tensor,
        europe_mask: torch.Tensor,
        league_id: torch.Tensor,
        home_team_id: torch.Tensor,
        away_team_id: torch.Tensor,
    ) -> ModelOutput:
        z_asia = self.enc_asia(asia_provider, asia_numeric, asia_mask)
        z_bigsmall = self.enc_bigsmall(bigsmall_provider, bigsmall_numeric, bigsmall_mask)
        z_europe = self.enc_europe(europe_provider, europe_numeric, europe_mask)

        z_market = self.fusion(torch.cat([z_asia, z_bigsmall, z_europe], dim=-1))

        e_home, home_strength = self.team(home_team_id)
        e_away, away_strength = self.team(away_team_id)

        z_team = torch.cat([e_home, e_away, e_home - e_away, e_home * e_away], dim=-1)
        z_league = self.league_emb(league_id)

        z_all = torch.cat([z_market, z_team, z_league], dim=-1)
        z_raw = self.raw_mlp(z_all)
        z_selected = self.bottleneck(z_raw)

        logits_wdl = self.head_wdl(z_raw)
        logits_goals = self.head_goals(z_raw)
        logits_score = self.head_score(z_raw)

        return ModelOutput(
            z_raw=z_raw,
            z_selected=z_selected,
            z_asia=z_asia,
            z_bigsmall=z_bigsmall,
            z_europe=z_europe,
            home_strength=home_strength,
            away_strength=away_strength,
            logits_wdl=logits_wdl,
            logits_goals=logits_goals,
            logits_score=logits_score,
        )

