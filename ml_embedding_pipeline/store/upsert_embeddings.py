from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import psycopg


@dataclass(frozen=True)
class UpsertEmbeddingsRow:
    match_id: int
    feature_version: str
    cutoff_time: datetime
    emb_raw: list[float]
    emb_selected: list[float]
    emb_asia: list[float] | None = None
    emb_bigsmall: list[float] | None = None
    emb_europe: list[float] | None = None


def upsert_match_embeddings(conn: psycopg.Connection, rows: list[UpsertEmbeddingsRow], batch_size: int = 1000) -> None:
    if not rows:
        return

    raw_sql = """
      INSERT INTO ml.match_embeddings_raw
      (match_id, feature_version, cutoff_time, dim, emb_raw, emb_asia, emb_bigsmall, emb_europe)
      VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
      ON CONFLICT (match_id, feature_version)
      DO UPDATE SET
        cutoff_time=EXCLUDED.cutoff_time,
        generated_at=now(),
        dim=EXCLUDED.dim,
        emb_raw=EXCLUDED.emb_raw,
        emb_asia=EXCLUDED.emb_asia,
        emb_bigsmall=EXCLUDED.emb_bigsmall,
        emb_europe=EXCLUDED.emb_europe
    """
    sel_sql = """
      INSERT INTO ml.match_embeddings_selected
      (match_id, feature_version, cutoff_time, dim, emb_selected)
      VALUES (%s,%s,%s,%s,%s)
      ON CONFLICT (match_id, feature_version)
      DO UPDATE SET
        cutoff_time=EXCLUDED.cutoff_time,
        generated_at=now(),
        dim=EXCLUDED.dim,
        emb_selected=EXCLUDED.emb_selected
    """

    for i in range(0, len(rows), batch_size):
        chunk = rows[i : i + batch_size]
        raw_params = [
            (
                r.match_id,
                r.feature_version,
                r.cutoff_time,
                len(r.emb_raw),
                r.emb_raw,
                r.emb_asia,
                r.emb_bigsmall,
                r.emb_europe,
            )
            for r in chunk
        ]
        sel_params = [
            (
                r.match_id,
                r.feature_version,
                r.cutoff_time,
                len(r.emb_selected),
                r.emb_selected,
            )
            for r in chunk
        ]
        with conn.cursor() as cur:
            cur.executemany(raw_sql, raw_params)
            cur.executemany(sel_sql, sel_params)
