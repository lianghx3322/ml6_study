from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List

import torch
from torch.utils.data import Dataset

from ml_embedding_pipeline.labels.parse_score import build_labels, parse_score_json
from ml_embedding_pipeline.tokens.build_tokens import build_asia_sequence, build_bigsmall_sequence, build_europe_sequence


@dataclass(frozen=True)
class Example:
    match_id: int
    match_datetime: datetime
    league_id_enc: int
    home_team_id_enc: int
    away_team_id_enc: int
    asia_provider_enc: List[int]
    asia_numeric: List[List[float]]
    asia_mask: List[int]
    bigsmall_provider_enc: List[int]
    bigsmall_numeric: List[List[float]]
    bigsmall_mask: List[int]
    europe_provider_enc: List[int]
    europe_numeric: List[List[float]]
    europe_mask: List[int]
    y_wdl: int
    y_goals: int
    y_score: int


class OddsDataset(Dataset):
    def __init__(self, examples: List[Example]) -> None:
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ex = self.examples[idx]
        return {
            "asia_provider": torch.tensor(ex.asia_provider_enc, dtype=torch.long),
            "asia_numeric": torch.tensor(ex.asia_numeric, dtype=torch.float32),
            "asia_mask": torch.tensor(ex.asia_mask, dtype=torch.bool),
            "bigsmall_provider": torch.tensor(ex.bigsmall_provider_enc, dtype=torch.long),
            "bigsmall_numeric": torch.tensor(ex.bigsmall_numeric, dtype=torch.float32),
            "bigsmall_mask": torch.tensor(ex.bigsmall_mask, dtype=torch.bool),
            "europe_provider": torch.tensor(ex.europe_provider_enc, dtype=torch.long),
            "europe_numeric": torch.tensor(ex.europe_numeric, dtype=torch.float32),
            "europe_mask": torch.tensor(ex.europe_mask, dtype=torch.bool),
            "league_id": torch.tensor(ex.league_id_enc, dtype=torch.long),
            "home_team_id": torch.tensor(ex.home_team_id_enc, dtype=torch.long),
            "away_team_id": torch.tensor(ex.away_team_id_enc, dtype=torch.long),
            "y_wdl": torch.tensor(ex.y_wdl, dtype=torch.long),
            "y_goals": torch.tensor(ex.y_goals, dtype=torch.long),
            "y_score": torch.tensor(ex.y_score, dtype=torch.long),
        }


def build_examples_chunked(
    *,
    matches: List[Dict[str, Any]],
    odds_asia: List[Dict[str, Any]],
    odds_bigsmall: List[Dict[str, Any]],
    odds_europe: List[Dict[str, Any]],
    score_to_id: Dict[str, int],
    label_rules: Dict[str, Any],
    provider_encode,
    league_encode,
    team_encode,
    max_len_asia: int,
    max_len_bigsmall: int,
    max_len_europe: int,
) -> List[Example]:
    asia_by_match: Dict[int, List[Dict[str, Any]]] = {}
    for r in odds_asia:
        asia_by_match.setdefault(int(r["match_id"]), []).append(r)

    bigsmall_by_match: Dict[int, List[Dict[str, Any]]] = {}
    for r in odds_bigsmall:
        bigsmall_by_match.setdefault(int(r["match_id"]), []).append(r)

    europe_by_match: Dict[int, List[Dict[str, Any]]] = {}
    for r in odds_europe:
        europe_by_match.setdefault(int(r["match_id"]), []).append(r)

    examples: List[Example] = []
    for m in matches:
        parsed = parse_score_json(m["score"])
        if parsed is None:
            continue
        labs = build_labels(
            parsed,
            goals_cap=int(label_rules["goals_cap"]),
            max_home=int(label_rules["max_home"]),
            max_away=int(label_rules["max_away"]),
            max_total=int(label_rules["max_total"]),
            other_label=str(label_rules["other_label"]),
        )
        y_score = score_to_id.get(labs.score_class)
        if y_score is None:
            continue

        mid = int(m["match_id"])
        cutoff = m["match_datetime"]
        asia_seq = build_asia_sequence(asia_by_match.get(mid, []), cutoff_time=cutoff, max_len=max_len_asia)
        big_seq = build_bigsmall_sequence(bigsmall_by_match.get(mid, []), cutoff_time=cutoff, max_len=max_len_bigsmall)
        eur_seq = build_europe_sequence(europe_by_match.get(mid, []), cutoff_time=cutoff, max_len=max_len_europe)

        examples.append(
            Example(
                match_id=mid,
                match_datetime=cutoff,
                league_id_enc=int(league_encode(int(m["league_id"]))),
                home_team_id_enc=int(team_encode(int(m["home_team_id"]))),
                away_team_id_enc=int(team_encode(int(m["away_team_id"]))),
                asia_provider_enc=[int(provider_encode(pid)) for pid in asia_seq.provider_ids],
                asia_numeric=asia_seq.numeric,
                asia_mask=asia_seq.attn_mask,
                bigsmall_provider_enc=[int(provider_encode(pid)) for pid in big_seq.provider_ids],
                bigsmall_numeric=big_seq.numeric,
                bigsmall_mask=big_seq.attn_mask,
                europe_provider_enc=[int(provider_encode(pid)) for pid in eur_seq.provider_ids],
                europe_numeric=eur_seq.numeric,
                europe_mask=eur_seq.attn_mask,
                y_wdl=labs.wdl,
                y_goals=labs.goals_0_7,
                y_score=int(y_score),
            )
        )
    return examples
