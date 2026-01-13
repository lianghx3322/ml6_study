from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from ml_embedding_pipeline.config.settings import Settings
from ml_embedding_pipeline.extract.db import connect
from ml_embedding_pipeline.extract.load_matches import load_matches_after
from ml_embedding_pipeline.infer.embed_matches import embed_matches
from ml_embedding_pipeline.labels.parse_score import parse_score_json
from ml_embedding_pipeline.store.feature_version import get_active_feature_version
from ml_embedding_pipeline.store.upsert_embeddings import UpsertEmbeddingsRow, upsert_match_embeddings
from ml_embedding_pipeline.store.upsert_team_strength import (
    UpsertMatchStrengthRow,
    UpsertTeamEmbeddingRow,
    upsert_match_strength,
    upsert_team_embeddings,
)
from ml_embedding_pipeline.store.watermark import ensure_job, get_watermark, set_watermark
from ml_embedding_pipeline.train.artifacts import load_artifacts
from ml_embedding_pipeline.jobs.common import build_match_inputs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", default="ml_embedding_pipeline/config/settings.yaml")
    ap.add_argument("--artifact-root", default="artifacts")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--page-size", type=int, default=2000)
    ap.add_argument("--infer-batch-size", type=int, default=256)
    ap.add_argument("--job-name", default="daily_embed")
    args = ap.parse_args()

    settings = Settings.load(args.settings)
    providers_asia = list(map(int, settings.get("providers.asia")))
    providers_bigsmall = list(map(int, settings.get("providers.bigsmall")))
    providers_europe = list(map(int, settings.get("providers.europe")))
    if 643 in providers_bigsmall:
        raise SystemExit("Invalid settings: providers.bigsmall must not include 643")

    max_len_asia = int(settings.get("max_len.asia"))
    max_len_bigsmall = int(settings.get("max_len.bigsmall"))
    max_len_europe = int(settings.get("max_len.europe"))

    view_train_matches = str(settings.get("db.view_train_matches"))
    tbl_asia = str(settings.get("db.tables.asia_odds"))
    tbl_bigsmall = str(settings.get("db.tables.bigsmall_odds"))
    tbl_europe = str(settings.get("db.tables.europe_odds"))
    cols_asia = dict(settings.get("columns.asia_odds"))
    cols_bigsmall = dict(settings.get("columns.bigsmall_odds"))
    cols_europe = dict(settings.get("columns.europe_odds"))

    with connect() as conn:
        ensure_job(conn, args.job_name)
        wm = get_watermark(conn, args.job_name)
        if wm is None:
            wm = datetime(1970, 1, 1, tzinfo=timezone.utc)

        feature_version = get_active_feature_version(conn)
        if not feature_version:
            raise SystemExit("No active feature_version in ml.feature_versions")

        artifact_dir = Path(args.artifact_root) / feature_version
        model, saved = load_artifacts(artifact_dir, map_location="cpu")

        cur_after = wm
        newest_dt = wm
        team_rows: dict[int, UpsertTeamEmbeddingRow] = {}

        while True:
            page = [
                {
                    "match_id": m.match_id,
                    "league_id": m.league_id,
                    "match_datetime": m.match_datetime,
                    "score": m.score,
                    "home_team_id": m.home_team_id,
                    "away_team_id": m.away_team_id,
                }
                for m in load_matches_after(conn, view_train_matches, cur_after, limit=args.page_size)
            ]
            if not page:
                break
            page_last_dt = page[-1]["match_datetime"]

            # Filter out score parse failures early.
            page = [m for m in page if parse_score_json(m["score"]) is not None]
            if not page:
                cur_after = page_last_dt
                continue

            items = build_match_inputs(
                conn=conn,
                matches=page,
                tbl_asia=tbl_asia,
                tbl_bigsmall=tbl_bigsmall,
                tbl_europe=tbl_europe,
                providers_asia=providers_asia,
                providers_bigsmall=providers_bigsmall,
                providers_europe=providers_europe,
                cols_asia=cols_asia,
                cols_bigsmall=cols_bigsmall,
                cols_europe=cols_europe,
            )
            emb = embed_matches(
                model=model,
                items=items,
                provider_vocab=saved.provider_vocab,
                league_vocab=saved.league_vocab,
                team_vocab=saved.team_vocab,
                max_len_asia=max_len_asia,
                max_len_bigsmall=max_len_bigsmall,
                max_len_europe=max_len_europe,
                batch_size=args.infer_batch_size,
                device=args.device,
            )

            up_rows: list[UpsertEmbeddingsRow] = []
            ms_rows: list[UpsertMatchStrengthRow] = []
            for it, e in zip(items, emb, strict=False):
                up_rows.append(
                    UpsertEmbeddingsRow(
                        match_id=it.match_id,
                        feature_version=saved.feature_version,
                        cutoff_time=it.match_datetime,
                        emb_raw=e.emb_raw,
                        emb_selected=e.emb_selected,
                        emb_asia=e.emb_asia,
                        emb_bigsmall=e.emb_bigsmall,
                        emb_europe=e.emb_europe,
                    )
                )
                home_enc = saved.team_vocab.encode(it.home_team_id)
                away_enc = saved.team_vocab.encode(it.away_team_id)
                ms_rows.append(
                    UpsertMatchStrengthRow(
                        match_id=it.match_id,
                        feature_version=saved.feature_version,
                        home_team_id=it.home_team_id,
                        away_team_id=it.away_team_id,
                        home_strength=None if home_enc == saved.team_vocab.unk_id else e.home_strength,
                        away_strength=None if away_enc == saved.team_vocab.unk_id else e.away_strength,
                    )
                )

                for tid in (it.home_team_id, it.away_team_id):
                    enc = saved.team_vocab.encode(tid)
                    if enc in (saved.team_vocab.pad_id, saved.team_vocab.unk_id):
                        continue
                    if tid in team_rows:
                        continue
                    w = model.team.emb.weight[enc].detach().cpu().float()
                    strength = model.team.strength_head(w).squeeze(-1).detach().cpu().float().item()
                    team_rows[tid] = UpsertTeamEmbeddingRow(
                        team_id=tid,
                        feature_version=saved.feature_version,
                        emb=[float(x) for x in w.tolist()],
                        strength_scalar=float(strength),
                    )

            upsert_match_embeddings(conn, up_rows)
            upsert_match_strength(conn, ms_rows)
            conn.commit()

            cur_after = page_last_dt
            if page_last_dt > newest_dt:
                newest_dt = page_last_dt

        upsert_team_embeddings(conn, list(team_rows.values()))
        if newest_dt > wm:
            set_watermark(conn, args.job_name, newest_dt)
        conn.commit()

    print(f"daily done: feature_version={feature_version} watermark={newest_dt.isoformat()}")


if __name__ == "__main__":
    main()
