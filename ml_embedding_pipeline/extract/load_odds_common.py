from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import psycopg


@dataclass(frozen=True)
class OddsRow:
    match_id: int
    provider_id: int
    change_time: datetime
    fields: dict[str, Any]


def _load_odds_for_matches(
    conn: psycopg.Connection,
    table: str,
    match_ids: list[int],
    providers: list[int],
    match_id_col: str,
    provider_id_col: str,
    change_time_col: str,
    select_cols: list[str],
    view_train_matches: str,
) -> list[dict[str, Any]]:
    if not match_ids:
        return []
    cols_sql = ", ".join(select_cols)
    sql = f"""
      SELECT {cols_sql}
      FROM {table} o
      JOIN (
        SELECT match_id, match_datetime
        FROM {view_train_matches}
        WHERE match_id = ANY(%s)
      ) m ON m.match_id = o.{match_id_col}
      WHERE o.{provider_id_col} = ANY(%s)
        AND o.{change_time_col} <= m.match_datetime
    """
    return conn.execute(sql, (match_ids, providers)).fetchall()


def _load_odds_for_match_cutoffs(
    conn: psycopg.Connection,
    table: str,
    match_cutoffs: list[tuple[int, datetime]],
    providers: list[int],
    match_id_col: str,
    provider_id_col: str,
    change_time_col: str,
    select_cols: list[str],
) -> list[dict[str, Any]]:
    """
    Efficient odds loader: caller provides the driving set (match_id, cutoff_time),
    so we don't need to join back to matches/v_train_matches for every market.
    """
    if not match_cutoffs:
        return []

    match_ids = [int(mid) for mid, _ in match_cutoffs]
    cutoff_times = [dt for _, dt in match_cutoffs]

    cols_sql = ", ".join(select_cols)
    sql = f"""
      WITH t AS (
        SELECT *
        FROM unnest(%s::bigint[], %s::timestamptz[])
          AS t(match_id, cutoff_time)
      )
      SELECT {cols_sql}
      FROM {table} o
      JOIN t ON t.match_id = o.{match_id_col}
      WHERE o.{provider_id_col} = ANY(%s)
        AND o.{change_time_col} <= t.cutoff_time
    """
    return conn.execute(sql, (match_ids, cutoff_times, providers)).fetchall()
