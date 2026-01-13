from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable

import torch
from torch.utils.data import DataLoader, Dataset

from ml_embedding_pipeline.tokens.build_tokens import (
    build_asia_sequence,
    build_bigsmall_sequence,
    build_europe_sequence,
)
from ml_embedding_pipeline.train.id_vocab import IdVocab


@dataclass(frozen=True)
class MatchInput:
    match_id: int
    match_datetime: datetime
    league_id: int
    home_team_id: int
    away_team_id: int
    asia_rows: list[dict[str, Any]]
    bigsmall_rows: list[dict[str, Any]]
    europe_rows: list[dict[str, Any]]


class InferDataset(Dataset):
    def __init__(
        self,
        items: list[MatchInput],
        *,
        provider_vocab: IdVocab,
        league_vocab: IdVocab,
        team_vocab: IdVocab,
        max_len_asia: int,
        max_len_bigsmall: int,
        max_len_europe: int,
    ) -> None:
        self.items = items
        self.provider_vocab = provider_vocab
        self.league_vocab = league_vocab
        self.team_vocab = team_vocab
        self.max_len_asia = max_len_asia
        self.max_len_bigsmall = max_len_bigsmall
        self.max_len_europe = max_len_europe

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        it = self.items[idx]
        cutoff = it.match_datetime
        asia_seq = build_asia_sequence(it.asia_rows, cutoff_time=cutoff, max_len=self.max_len_asia)
        bigsmall_seq = build_bigsmall_sequence(it.bigsmall_rows, cutoff_time=cutoff, max_len=self.max_len_bigsmall)
        europe_seq = build_europe_sequence(it.europe_rows, cutoff_time=cutoff, max_len=self.max_len_europe)

        def enc_providers(pids: list[int]) -> list[int]:
            return [self.provider_vocab.encode(pid) for pid in pids]

        return {
            "match_id": torch.tensor(it.match_id, dtype=torch.long),
            "asia_provider": torch.tensor(enc_providers(asia_seq.provider_ids), dtype=torch.long),
            "asia_numeric": torch.tensor(asia_seq.numeric, dtype=torch.float32),
            "asia_mask": torch.tensor(asia_seq.attn_mask, dtype=torch.bool),
            "bigsmall_provider": torch.tensor(enc_providers(bigsmall_seq.provider_ids), dtype=torch.long),
            "bigsmall_numeric": torch.tensor(bigsmall_seq.numeric, dtype=torch.float32),
            "bigsmall_mask": torch.tensor(bigsmall_seq.attn_mask, dtype=torch.bool),
            "europe_provider": torch.tensor(enc_providers(europe_seq.provider_ids), dtype=torch.long),
            "europe_numeric": torch.tensor(europe_seq.numeric, dtype=torch.float32),
            "europe_mask": torch.tensor(europe_seq.attn_mask, dtype=torch.bool),
            "league_id": torch.tensor(self.league_vocab.encode(it.league_id), dtype=torch.long),
            "home_team_id": torch.tensor(self.team_vocab.encode(it.home_team_id), dtype=torch.long),
            "away_team_id": torch.tensor(self.team_vocab.encode(it.away_team_id), dtype=torch.long),
        }


@dataclass(frozen=True)
class EmbeddedMatch:
    match_id: int
    cutoff_time: datetime
    emb_raw: list[float]
    emb_selected: list[float]
    emb_asia: list[float]
    emb_bigsmall: list[float]
    emb_europe: list[float]
    home_strength: float
    away_strength: float


def embed_matches(
    *,
    model: torch.nn.Module,
    items: list[MatchInput],
    provider_vocab: IdVocab,
    league_vocab: IdVocab,
    team_vocab: IdVocab,
    max_len_asia: int,
    max_len_bigsmall: int,
    max_len_europe: int,
    batch_size: int = 256,
    device: str | torch.device = "cpu",
) -> list[EmbeddedMatch]:
    cutoff_by_match_id = {it.match_id: it.match_datetime for it in items}
    ds = InferDataset(
        items,
        provider_vocab=provider_vocab,
        league_vocab=league_vocab,
        team_vocab=team_vocab,
        max_len_asia=max_len_asia,
        max_len_bigsmall=max_len_bigsmall,
        max_len_europe=max_len_europe,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    device = torch.device(device)
    model = model.to(device)
    model.eval()

    out_rows: list[EmbeddedMatch] = []
    with torch.no_grad():
        for batch in loader:
            match_ids = batch["match_id"].tolist()
            batch = {k: v.to(device) for k, v in batch.items() if k != "match_id"}
            out = model(
                asia_provider=batch["asia_provider"],
                asia_numeric=batch["asia_numeric"],
                asia_mask=batch["asia_mask"],
                bigsmall_provider=batch["bigsmall_provider"],
                bigsmall_numeric=batch["bigsmall_numeric"],
                bigsmall_mask=batch["bigsmall_mask"],
                europe_provider=batch["europe_provider"],
                europe_numeric=batch["europe_numeric"],
                europe_mask=batch["europe_mask"],
                league_id=batch["league_id"],
                home_team_id=batch["home_team_id"],
                away_team_id=batch["away_team_id"],
            )

            z_raw = out.z_raw.detach().cpu().float().tolist()
            z_sel = out.z_selected.detach().cpu().float().tolist()
            z_asia = out.z_asia.detach().cpu().float().tolist()
            z_big = out.z_bigsmall.detach().cpu().float().tolist()
            z_eur = out.z_europe.detach().cpu().float().tolist()
            hs = out.home_strength.detach().cpu().float().tolist()
            aws = out.away_strength.detach().cpu().float().tolist()

            for i, mid in enumerate(match_ids):
                out_rows.append(
                    EmbeddedMatch(
                        match_id=int(mid),
                        cutoff_time=cutoff_by_match_id[int(mid)],
                        emb_raw=[float(x) for x in z_raw[i]],
                        emb_selected=[float(x) for x in z_sel[i]],
                        emb_asia=[float(x) for x in z_asia[i]],
                        emb_bigsmall=[float(x) for x in z_big[i]],
                        emb_europe=[float(x) for x in z_eur[i]],
                        home_strength=float(hs[i]),
                        away_strength=float(aws[i]),
                    )
                )
    return out_rows
