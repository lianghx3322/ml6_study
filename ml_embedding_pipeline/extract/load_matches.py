from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import psycopg


@dataclass(frozen=True)
class MatchRow:
    match_id: int
    league_id: int
    match_datetime: datetime
    score: str
    home_team_id: int
    away_team_id: int


def load_matches_between(
    conn: psycopg.Connection,
    view_train_matches: str,
    start_dt: datetime,
    end_dt: datetime,
) -> list[MatchRow]:
    sql = f"""
      SELECT match_id, league_id, match_datetime, score, home_team_id, away_team_id
      FROM {view_train_matches}
      WHERE match_datetime BETWEEN %s AND %s
      ORDER BY match_datetime
    """
    rows = conn.execute(sql, (start_dt, end_dt)).fetchall()
    return [
        MatchRow(
            match_id=int(r["match_id"]),
            league_id=int(r["league_id"]),
            match_datetime=r["match_datetime"],
            score=r["score"],
            home_team_id=int(r["home_team_id"]),
            away_team_id=int(r["away_team_id"]),
        )
        for r in rows
    ]


def load_matches_after(
    conn: psycopg.Connection,
    view_train_matches: str,
    after_dt: datetime,
    limit: int | None = None,
) -> list[MatchRow]:
    sql = f"""
      SELECT match_id, league_id, match_datetime, score, home_team_id, away_team_id
      FROM {view_train_matches}
      WHERE match_datetime > %s
      ORDER BY match_datetime
    """
    params: list[object] = [after_dt]
    if limit is not None:
        sql += " LIMIT %s"
        params.append(int(limit))
    rows = conn.execute(sql, params).fetchall()
    return [
        MatchRow(
            match_id=int(r["match_id"]),
            league_id=int(r["league_id"]),
            match_datetime=r["match_datetime"],
            score=r["score"],
            home_team_id=int(r["home_team_id"]),
            away_team_id=int(r["away_team_id"]),
        )
        for r in rows
    ]

