from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import psycopg

from ml_embedding_pipeline.extract.load_odds_asia import load_asia_odds_for_matches
from ml_embedding_pipeline.extract.load_odds_bigsmall import load_bigsmall_odds_for_matches
from ml_embedding_pipeline.extract.load_odds_europe import load_europe_odds_for_matches
from ml_embedding_pipeline.infer.embed_matches import MatchInput


def chunked(values: list[int], chunk_size: int) -> Iterator[list[int]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    for i in range(0, len(values), chunk_size):
        yield values[i : i + chunk_size]


def build_match_inputs(
    *,
    conn: psycopg.Connection,
    matches: list[dict[str, Any]],
    tbl_asia: str,
    tbl_bigsmall: str,
    tbl_europe: str,
    providers_asia: list[int],
    providers_bigsmall: list[int],
    providers_europe: list[int],
    cols_asia: dict[str, str],
    cols_bigsmall: dict[str, str],
    cols_europe: dict[str, str],
) -> list[MatchInput]:
    match_cutoffs = [(int(m["match_id"]), m["match_datetime"]) for m in matches]
    odds_asia = load_asia_odds_for_matches(conn, tbl_asia, match_cutoffs, providers_asia, cols_asia)
    odds_bigsmall = load_bigsmall_odds_for_matches(conn, tbl_bigsmall, match_cutoffs, providers_bigsmall, cols_bigsmall)
    odds_europe = load_europe_odds_for_matches(conn, tbl_europe, match_cutoffs, providers_europe, cols_europe)

    asia_by_match: dict[int, list[dict[str, Any]]] = {}
    for r in odds_asia:
        asia_by_match.setdefault(int(r["match_id"]), []).append(r)
    big_by_match: dict[int, list[dict[str, Any]]] = {}
    for r in odds_bigsmall:
        big_by_match.setdefault(int(r["match_id"]), []).append(r)
    eur_by_match: dict[int, list[dict[str, Any]]] = {}
    for r in odds_europe:
        eur_by_match.setdefault(int(r["match_id"]), []).append(r)

    items: list[MatchInput] = []
    for m in matches:
        mid = int(m["match_id"])
        items.append(
            MatchInput(
                match_id=mid,
                match_datetime=m["match_datetime"],
                league_id=int(m["league_id"]),
                home_team_id=int(m["home_team_id"]),
                away_team_id=int(m["away_team_id"]),
                asia_rows=asia_by_match.get(mid, []),
                bigsmall_rows=big_by_match.get(mid, []),
                europe_rows=eur_by_match.get(mid, []),
            )
        )
    return items
