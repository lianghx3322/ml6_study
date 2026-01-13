from __future__ import annotations

import psycopg
from psycopg.rows import dict_row

from ml_embedding_pipeline.config.db_env import load_db_config


def connect() -> psycopg.Connection:
    cfg = load_db_config()
    return psycopg.connect(cfg.dsn, row_factory=dict_row)

