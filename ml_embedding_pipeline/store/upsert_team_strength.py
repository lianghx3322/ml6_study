from __future__ import annotations

from dataclasses import dataclass

import psycopg


@dataclass(frozen=True)
class UpsertTeamEmbeddingRow:
    team_id: int
    feature_version: str
    emb: list[float]
    strength_scalar: float | None


@dataclass(frozen=True)
class UpsertMatchStrengthRow:
    match_id: int
    feature_version: str
    home_team_id: int
    away_team_id: int
    home_strength: float | None
    away_strength: float | None


def upsert_team_embeddings(conn: psycopg.Connection, rows: list[UpsertTeamEmbeddingRow], batch_size: int = 2000) -> None:
    if not rows:
        return
    sql = """
      INSERT INTO ml.team_embeddings
      (team_id, feature_version, dim, emb, strength_scalar)
      VALUES (%s,%s,%s,%s,%s)
      ON CONFLICT (team_id, feature_version)
      DO UPDATE SET
        generated_at=now(),
        dim=EXCLUDED.dim,
        emb=EXCLUDED.emb,
        strength_scalar=EXCLUDED.strength_scalar
    """
    for i in range(0, len(rows), batch_size):
        chunk = rows[i : i + batch_size]
        params = [(r.team_id, r.feature_version, len(r.emb), r.emb, r.strength_scalar) for r in chunk]
        with conn.cursor() as cur:
            cur.executemany(sql, params)


def upsert_match_strength(conn: psycopg.Connection, rows: list[UpsertMatchStrengthRow], batch_size: int = 2000) -> None:
    if not rows:
        return
    sql = """
      INSERT INTO ml.match_team_strength
      (match_id, feature_version, home_team_id, away_team_id, home_strength, away_strength, strength_diff)
      VALUES (%s,%s,%s,%s,%s,%s,%s)
      ON CONFLICT (match_id, feature_version)
      DO UPDATE SET
        generated_at=now(),
        home_team_id=EXCLUDED.home_team_id,
        away_team_id=EXCLUDED.away_team_id,
        home_strength=EXCLUDED.home_strength,
        away_strength=EXCLUDED.away_strength,
        strength_diff=EXCLUDED.strength_diff
    """
    for i in range(0, len(rows), batch_size):
        chunk = rows[i : i + batch_size]
        params = [
            (
                r.match_id,
                r.feature_version,
                r.home_team_id,
                r.away_team_id,
                r.home_strength,
                r.away_strength,
                None if (r.home_strength is None or r.away_strength is None) else (r.home_strength - r.away_strength),
            )
            for r in chunk
        ]
        with conn.cursor() as cur:
            cur.executemany(sql, params)
