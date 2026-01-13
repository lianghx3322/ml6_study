# ml_embedding_pipeline

Implements the pipeline described in the spec: load `matches/odds` from Postgres, build variable-length odds sequences (no hand-written feature rules / no statistical feature engineering), train a multi-task model that learns match/team embeddings, and upsert embeddings back to Postgres (`ttdb`).

## Quick start

1) Configure DB env:

```bash
export POSTGRES_HOST=192.168.1.78
export POSTGRES_PORT=5432
export POSTGRES_USER=root
export POSTGRES_PASSWORD=postgres
export POSTGRES_DB=ttdb
```

2) Run DDL (once):

```bash
psql "postgresql://$POSTGRES_USER:$POSTGRES_PASSWORD@$POSTGRES_HOST:$POSTGRES_PORT/$POSTGRES_DB" \
  -f ml_embedding_pipeline/sql/ddl_ml.sql \
  -f ml_embedding_pipeline/sql/view_train_matches.sql
```

3) Backfill (train + embed + write):

```bash
python -m ml_embedding_pipeline.jobs.run_backfill \
  --artifact-root artifacts \
  --start-dt 2024-01-01T00:00:00Z \
  --end-dt 2026-01-01T00:00:00Z
```

4) Daily incremental (embed + write):

```bash
python -m ml_embedding_pipeline.jobs.run_daily --artifact-root artifacts
```

## One-shot runner (with DB precheck + staged logs)

```bash
chmod +x ml_embedding_pipeline/jobs/run_pipeline.sh
export MAMBA_PREFIX=/data/ml6_study/.py311   # optional (default: ./\.py311)
ml_embedding_pipeline/jobs/run_pipeline.sh start \
  --start-dt 2024-01-01T00:00:00Z \
  --end-dt 2026-01-01T00:00:00Z
```

## Tests

```bash
python3 -m unittest discover -s tests -p 'test_*.py'
```
