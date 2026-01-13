from datetime import datetime
from typing import Any, List, Tuple

from ml_embedding_pipeline.tokens.parse_handicap import parse_handicap


class PaddedSequence:
    def __init__(self, provider_ids, numeric, attn_mask):
        self.provider_ids = provider_ids
        self.numeric = numeric
        self.attn_mask = attn_mask  # 1=valid,0=pad


def _to_float(x: Any) -> float:
    if x is None:
        return 0.0
    try:
        return float(x)
    except Exception:
        return 0.0


def _to_int(x: Any) -> int:
    if x is None:
        return 0
    try:
        return int(x)
    except Exception:
        return 0


def _build_padded(
    events,  # type: List[Tuple[int, List[float]]]
    max_len: int,
    numeric_dim: int,
    keep: str = "closest",
) -> PaddedSequence:
    if max_len <= 0:
        raise ValueError("max_len must be > 0")

    if keep == "closest":
        kept = events[-max_len:]  # events already sorted far->near; keep closest-to-kickoff
    else:
        raise ValueError(f"Unsupported keep={keep}")

    pad_n = max_len - len(kept)
    provider_ids = [0] * pad_n + [pid for pid, _ in kept]
    numeric = [[0.0] * numeric_dim for _ in range(pad_n)] + [v for _, v in kept]
    attn_mask = [0] * pad_n + [1] * len(kept)
    return PaddedSequence(provider_ids=provider_ids, numeric=numeric, attn_mask=attn_mask)


def build_asia_sequence(
    odds_rows,  # type: List[dict]
    cutoff_time: datetime,
    max_len: int,
) -> PaddedSequence:
    events = []  # type: List[Tuple[int, List[float]]]
    for r in odds_rows:
        dt = (cutoff_time - r["change_time"]).total_seconds()
        if dt < 0:
            continue
        pid = int(r["provider_id"])
        handicap = parse_handicap(r.get("handicap"))
        vec = [
            float(dt),
            _to_float(r.get("home_win_odds")),
            _to_float(r.get("away_win_odds")),
            0.0 if handicap is None else float(handicap),
            float(_to_int(r.get("home_updown"))),
            float(_to_int(r.get("away_updown"))),
        ]
        events.append((pid, vec))
    events.sort(key=lambda x: x[1][0], reverse=True)  # far->near (dt desc)
    return _build_padded(events=events, max_len=max_len, numeric_dim=6)


def build_bigsmall_sequence(
    odds_rows,  # type: List[dict]
    cutoff_time: datetime,
    max_len: int,
) -> PaddedSequence:
    events = []  # type: List[Tuple[int, List[float]]]
    for r in odds_rows:
        dt = (cutoff_time - r["change_time"]).total_seconds()
        if dt < 0:
            continue
        pid = int(r["provider_id"])
        handicap = parse_handicap(r.get("handicap"))
        vec = [
            float(dt),
            _to_float(r.get("big_odds")),
            _to_float(r.get("small_odds")),
            0.0 if handicap is None else float(handicap),
            float(_to_int(r.get("big_updown"))),
            float(_to_int(r.get("small_updown"))),
        ]
        events.append((pid, vec))
    events.sort(key=lambda x: x[1][0], reverse=True)
    return _build_padded(events=events, max_len=max_len, numeric_dim=6)


def build_europe_sequence(
    odds_rows,  # type: List[dict]
    cutoff_time: datetime,
    max_len: int,
) -> PaddedSequence:
    events = []  # type: List[Tuple[int, List[float]]]
    for r in odds_rows:
        dt = (cutoff_time - r["change_time"]).total_seconds()
        if dt < 0:
            continue
        pid = int(r["provider_id"])
        vec = [
            float(dt),
            _to_float(r.get("win_odds")),
            _to_float(r.get("draw_odds")),
            _to_float(r.get("lose_odds")),
            float(_to_int(r.get("win_updown"))),
            float(_to_int(r.get("draw_updown"))),
            float(_to_int(r.get("lose_updown"))),
        ]
        events.append((pid, vec))
    events.sort(key=lambda x: x[1][0], reverse=True)
    return _build_padded(events=events, max_len=max_len, numeric_dim=7)
