from __future__ import annotations

import psycopg


def activate_feature_version(conn: psycopg.Connection, feature_version: str, comment: str | None = None) -> None:
    conn.execute(
        """
        INSERT INTO ml.feature_versions(feature_version, is_active, comment)
        VALUES (%s, TRUE, %s)
        ON CONFLICT (feature_version)
        DO UPDATE SET is_active=TRUE, comment=EXCLUDED.comment
        """,
        (feature_version, comment),
    )
    conn.execute(
        """
        UPDATE ml.feature_versions
        SET is_active = FALSE
        WHERE feature_version <> %s
        """,
        (feature_version,),
    )


def get_active_feature_version(conn: psycopg.Connection) -> str | None:
    row = conn.execute(
        "SELECT feature_version FROM ml.feature_versions WHERE is_active = TRUE ORDER BY created_at DESC LIMIT 1"
    ).fetchone()
    if not row:
        return None
    return str(row["feature_version"])

