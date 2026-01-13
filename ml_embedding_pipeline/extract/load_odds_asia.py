from __future__ import annotations

from datetime import datetime
from typing import Any

import psycopg

from ml_embedding_pipeline.extract.load_odds_common import _load_odds_for_match_cutoffs


def load_asia_odds_for_matches(
    conn: psycopg.Connection,
    table: str,
    match_cutoffs: list[tuple[int, datetime]],
    providers: list[int],
    cols: dict[str, str],
) -> list[dict[str, Any]]:
    select_cols = [
        f"o.{cols['match_id']} AS match_id",
        f"o.{cols['provider_id']} AS provider_id",
        f"o.{cols['change_time']} AS change_time",
        f"o.{cols['home_win_odds']} AS home_win_odds",
        f"o.{cols['away_win_odds']} AS away_win_odds",
        f"o.{cols['handicap']} AS handicap",
        f"o.{cols['home_updown']} AS home_updown",
        f"o.{cols['away_updown']} AS away_updown",
    ]
    return _load_odds_for_match_cutoffs(
        conn=conn,
        table=table,
        match_cutoffs=match_cutoffs,
        providers=providers,
        match_id_col=cols["match_id"],
        provider_id_col=cols["provider_id"],
        change_time_col=cols["change_time"],
        select_cols=select_cols,
    )
