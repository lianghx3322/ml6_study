from __future__ import annotations

from datetime import datetime

import psycopg


def get_watermark(conn: psycopg.Connection, job_name: str) -> datetime | None:
    row = conn.execute("SELECT last_match_dt FROM ml.feature_jobs WHERE job_name=%s", (job_name,)).fetchone()
    if not row:
        return None
    return row["last_match_dt"]


def ensure_job(conn: psycopg.Connection, job_name: str) -> None:
    conn.execute(
        """
        INSERT INTO ml.feature_jobs(job_name, last_match_dt)
        VALUES (%s, NULL)
        ON CONFLICT (job_name) DO NOTHING
        """,
        (job_name,),
    )


def set_watermark(conn: psycopg.Connection, job_name: str, last_match_dt: datetime) -> None:
    conn.execute(
        """
        UPDATE ml.feature_jobs
        SET last_match_dt=%s, updated_at=now()
        WHERE job_name=%s
        """,
        (last_match_dt, job_name),
    )

