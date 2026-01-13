from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from ml_embedding_pipeline.config.settings import Settings
from ml_embedding_pipeline.extract.db import connect
from ml_embedding_pipeline.extract.load_matches import load_matches_between
from ml_embedding_pipeline.infer.embed_matches import embed_matches
from ml_embedding_pipeline.labels.parse_score import parse_score_json
from ml_embedding_pipeline.store.feature_version import activate_feature_version
from ml_embedding_pipeline.store.upsert_embeddings import UpsertEmbeddingsRow, upsert_match_embeddings
from ml_embedding_pipeline.store.upsert_team_strength import (
    UpsertMatchStrengthRow,
    UpsertTeamEmbeddingRow,
    upsert_match_strength,
    upsert_team_embeddings,
)
from ml_embedding_pipeline.train.artifacts import load_artifacts
from ml_embedding_pipeline.train.train_multitask import train_and_save
from ml_embedding_pipeline.jobs.common import build_match_inputs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", default="ml_embedding_pipeline/config/settings.yaml")
    ap.add_argument("--artifact-root", default="artifacts")
    ap.add_argument("--feature-version", default=None, help="If set, use this feature version for artifacts")
    ap.add_argument("--skip-train", action="store_true", help="Skip training and only embed+write using existing artifacts")
    ap.add_argument("--comment", default="backfill")
    ap.add_argument("--start-dt", required=True, help="e.g. 2024-01-01T00:00:00Z")
    ap.add_argument("--end-dt", required=True, help="e.g. 2026-01-01T00:00:00Z")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--matches-chunk", type=int, default=2000)
    ap.add_argument("--infer-batch-size", type=int, default=256)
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

    start_dt = datetime.fromisoformat(args.start_dt.replace("Z", "+00:00"))
    end_dt = datetime.fromisoformat(args.end_dt.replace("Z", "+00:00"))

    if args.skip_train:
        if not args.feature_version:
            raise SystemExit("--skip-train requires --feature-version")
        artifact_dir = Path(args.artifact_root) / str(args.feature_version)
    else:
        artifact_dir = train_and_save(
            settings_path=args.settings,
            artifact_root=args.artifact_root,
            start_dt=start_dt,
            end_dt=end_dt,
            device=args.device,
            feature_version=args.feature_version,
        )
    model, saved = load_artifacts(artifact_dir, map_location="cpu")

    with connect() as conn:
        conn.execute("SELECT 1")  # smoke check
        activate_feature_version(conn, saved.feature_version, comment=args.comment)
        conn.commit()

        matches = [
            {
                "match_id": m.match_id,
                "league_id": m.league_id,
                "match_datetime": m.match_datetime,
                "score": m.score,
                "home_team_id": m.home_team_id,
                "away_team_id": m.away_team_id,
            }
            for m in load_matches_between(conn, view_train_matches, start_dt, end_dt)
        ]

        team_rows_all: dict[int, UpsertTeamEmbeddingRow] = {}

        for i in range(0, len(matches), args.matches_chunk):
            chunk_matches = matches[i : i + args.matches_chunk]

            items = build_match_inputs(
                conn=conn,
                matches=chunk_matches,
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

            # Quality gate: score parse must succeed (even for embedding jobs).
            score_by_mid = {int(m["match_id"]): m["score"] for m in chunk_matches}
            items = [it for it in items if parse_score_json(score_by_mid.get(it.match_id, "")) is not None]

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

                # Collect team embeddings for teams seen in this chunk.
                for tid in (it.home_team_id, it.away_team_id):
                    enc = saved.team_vocab.encode(tid)
                    if enc in (saved.team_vocab.pad_id, saved.team_vocab.unk_id):
                        continue
                    if tid in team_rows_all:
                        continue
                    w = model.team.emb.weight[enc].detach().cpu().float()
                    strength = model.team.strength_head(w).squeeze(-1).detach().cpu().float().item()
                    team_rows_all[tid] = UpsertTeamEmbeddingRow(
                        team_id=tid,
                        feature_version=saved.feature_version,
                        emb=[float(x) for x in w.tolist()],
                        strength_scalar=float(strength),
                    )

            upsert_match_embeddings(conn, up_rows)
            upsert_match_strength(conn, ms_rows)
            conn.commit()

        upsert_team_embeddings(conn, list(team_rows_all.values()))
        conn.commit()

    print(f"backfill done: feature_version={saved.feature_version} artifact_dir={artifact_dir}")


if __name__ == "__main__":
    main()
