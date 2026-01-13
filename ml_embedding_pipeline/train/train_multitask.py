from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from ml_embedding_pipeline.config.settings import Settings
from ml_embedding_pipeline.extract.db import connect
from ml_embedding_pipeline.extract.load_matches import load_matches_between
from ml_embedding_pipeline.extract.load_odds_asia import load_asia_odds_for_matches
from ml_embedding_pipeline.extract.load_odds_bigsmall import load_bigsmall_odds_for_matches
from ml_embedding_pipeline.extract.load_odds_europe import load_europe_odds_for_matches
from ml_embedding_pipeline.labels.build_score_vocab import build_score_vocab
from ml_embedding_pipeline.model.multitask_model import ModelConfig, MultiTaskOddsModel
from ml_embedding_pipeline.train.artifacts import save_artifacts
from ml_embedding_pipeline.train.dataset import OddsDataset, build_examples_chunked
from ml_embedding_pipeline.train.id_vocab import build_vocab
from ml_embedding_pipeline.train.split_by_time import split_by_time


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None) -> None:
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logp = torch.log_softmax(logits, dim=-1)
        p = torch.exp(logp)
        tgt_logp = logp.gather(dim=-1, index=target.unsqueeze(-1)).squeeze(-1)
        tgt_p = p.gather(dim=-1, index=target.unsqueeze(-1)).squeeze(-1)
        loss = -(1.0 - tgt_p) ** self.gamma * tgt_logp
        if self.weight is not None:
            w = self.weight.gather(dim=0, index=target)
            loss = loss * w
        return loss.mean()


def _now_feature_version() -> str:
    dt = datetime.now(tz=timezone.utc)
    return dt.strftime("v%Y%m%d_%H%M")


def train_and_save(
    *,
    settings_path: str,
    artifact_root: str,
    start_dt: datetime,
    end_dt: datetime,
    device: str,
    feature_version: str | None = None,
    matches_chunk: int = 2000,
) -> Path:
    settings = Settings.load(settings_path)
    providers_asia = list(map(int, settings.get("providers.asia")))
    providers_bigsmall = list(map(int, settings.get("providers.bigsmall")))
    providers_europe = list(map(int, settings.get("providers.europe")))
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

    if 643 in providers_bigsmall:
        raise RuntimeError("bigsmall providers must NOT include 643")

    score_rules = dict(settings.get("score_rules"))
    vocab = build_score_vocab(
        max_home=int(score_rules["max_home"]),
        max_away=int(score_rules["max_away"]),
        max_total=int(score_rules["max_total"]),
        other_label=str(score_rules["other_label"]),
    )

    feature_version = feature_version or _now_feature_version()
    artifact_dir = Path(artifact_root) / feature_version
    artifact_dir.mkdir(parents=True, exist_ok=True)

    provider_values = providers_asia + providers_bigsmall + providers_europe
    provider_vocab = build_vocab(provider_values)

    league_vocab = None
    team_vocab = None
    examples = []

    with connect() as conn:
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

        league_vocab = build_vocab([int(m["league_id"]) for m in matches])
        team_vocab = build_vocab([int(m["home_team_id"]) for m in matches] + [int(m["away_team_id"]) for m in matches])

        mc = int(matches_chunk)
        for i in range(0, len(matches), mc):
            chunk_matches = matches[i : i + mc]
            chunk_ids = [int(m["match_id"]) for m in chunk_matches]

            match_cutoffs = [(int(m["match_id"]), m["match_datetime"]) for m in chunk_matches]
            odds_asia = load_asia_odds_for_matches(conn, tbl_asia, match_cutoffs, providers_asia, cols_asia)
            odds_bigsmall = load_bigsmall_odds_for_matches(conn, tbl_bigsmall, match_cutoffs, providers_bigsmall, cols_bigsmall)
            odds_europe = load_europe_odds_for_matches(conn, tbl_europe, match_cutoffs, providers_europe, cols_europe)

            examples.extend(
                build_examples_chunked(
                    matches=chunk_matches,
                    odds_asia=odds_asia,
                    odds_bigsmall=odds_bigsmall,
                    odds_europe=odds_europe,
                    score_to_id=vocab.to_id,
                    label_rules=score_rules,
                    provider_encode=lambda pid: provider_vocab.encode(pid),
                    league_encode=lambda lid: league_vocab.encode(lid),
                    team_encode=lambda tid: team_vocab.encode(tid),
                    max_len_asia=max_len_asia,
                    max_len_bigsmall=max_len_bigsmall,
                    max_len_europe=max_len_europe,
                )
            )
            print(f"loaded_chunk start={i} examples={len(examples)}")

    if league_vocab is None or team_vocab is None:
        raise RuntimeError("failed to build league/team vocab")
    if not examples:
        raise SystemExit("No valid examples (score parse / label mapping).")

    dataset = OddsDataset(examples)
    split = split_by_time([ex.match_datetime for ex in examples])
    train_ds = Subset(dataset, split.train_idx)
    valid_ds = Subset(dataset, split.valid_idx)

    train_loader = DataLoader(train_ds, batch_size=int(settings.get("training.batch_size")), shuffle=True)
    valid_loader = DataLoader(valid_ds, batch_size=int(settings.get("training.batch_size")), shuffle=False)

    model_cfg = ModelConfig(
        provider_vocab_size=provider_vocab.size,
        league_vocab_size=league_vocab.size,
        team_vocab_size=team_vocab.size,
        market_d_model=int(settings.get("dims.market_d_model")),
        market_nhead=int(settings.get("dims.market_nhead")),
        market_num_layers=int(settings.get("dims.market_num_layers")),
        team_dim=int(settings.get("dims.team_dim")),
        raw_dim=int(settings.get("dims.raw_dim")),
        selected_dim=int(settings.get("dims.selected_dim")),
        score_num_classes=len(vocab.labels),
    )
    device = torch.device(device)
    model = MultiTaskOddsModel(model_cfg).to(device)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(settings.get("training.lr")),
        weight_decay=float(settings.get("training.weight_decay")),
    )
    ce = nn.CrossEntropyLoss()

    # Loss weights (optional, computed from label counts; training-only, not feature engineering).
    score_counter = Counter(ex.y_score for ex in examples)
    score_weights = torch.ones(len(vocab.labels), dtype=torch.float32)
    for cls_id, cnt in score_counter.items():
        score_weights[int(cls_id)] = 1.0 / max(float(cnt), 1.0)
    score_weights = score_weights.to(device)

    use_focal_score = bool(settings.get("training.use_focal_for_score", True))
    score_loss_fn: nn.Module = FocalLoss(gamma=2.0, weight=score_weights) if use_focal_score else nn.CrossEntropyLoss(weight=score_weights)

    alpha = float(settings.get("training.alpha_goals"))
    beta = float(settings.get("training.beta_score"))

    def run_eval() -> float:
        model.eval()
        total = 0.0
        n = 0
        with torch.no_grad():
            for batch in valid_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                out = model(
                    asia_provider=batch["asia_provider"],
                    asia_numeric=batch["asia_numeric"],
                    asia_mask=batch["asia_mask"],
                    bigsmall_provider=batch["bigsmall_provider"],
                    bigsmall_numeric=batch["bigsmall_numeric"],
                    bigsmall_mask=batch["bigsmall_mask"],
                    europe_provider=batch["europe_provider"],
                    europe_numeric=batch["europe_numeric"],
                    europe_mask=batch["europe_mask"],
                    league_id=batch["league_id"],
                    home_team_id=batch["home_team_id"],
                    away_team_id=batch["away_team_id"],
                )
                loss = (
                    ce(out.logits_wdl, batch["y_wdl"])
                    + alpha * ce(out.logits_goals, batch["y_goals"])
                    + beta * score_loss_fn(out.logits_score, batch["y_score"])
                )
                total += float(loss.item())
                n += 1
        return total / max(n, 1)

    best = 1e18
    best_state = None
    for epoch in range(int(settings.get("training.epochs"))):
        model.train()
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(
                asia_provider=batch["asia_provider"],
                asia_numeric=batch["asia_numeric"],
                asia_mask=batch["asia_mask"],
                bigsmall_provider=batch["bigsmall_provider"],
                bigsmall_numeric=batch["bigsmall_numeric"],
                bigsmall_mask=batch["bigsmall_mask"],
                europe_provider=batch["europe_provider"],
                europe_numeric=batch["europe_numeric"],
                europe_mask=batch["europe_mask"],
                league_id=batch["league_id"],
                home_team_id=batch["home_team_id"],
                away_team_id=batch["away_team_id"],
            )
            loss = (
                ce(out.logits_wdl, batch["y_wdl"])
                + alpha * ce(out.logits_goals, batch["y_goals"])
                + beta * score_loss_fn(out.logits_score, batch["y_score"])
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()

        val_loss = run_eval()
        if val_loss < best:
            best = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"epoch={epoch} valid_loss={val_loss:.4f} best={best:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    save_artifacts(
        artifact_dir=artifact_dir,
        feature_version=feature_version,
        model=model,
        model_cfg=model_cfg,
        provider_vocab=provider_vocab,
        league_vocab=league_vocab,
        team_vocab=team_vocab,
        score_to_id=vocab.to_id,
    )
    print(f"saved artifacts: {artifact_dir}")
    return artifact_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", default="ml_embedding_pipeline/config/settings.yaml")
    ap.add_argument("--artifact-root", default="artifacts")
    ap.add_argument("--feature-version", default=None)
    ap.add_argument("--start-dt", required=True, help="e.g. 2024-01-01T00:00:00Z")
    ap.add_argument("--end-dt", required=True, help="e.g. 2026-01-01T00:00:00Z")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--matches-chunk", type=int, default=2000)
    args = ap.parse_args()

    start_dt = datetime.fromisoformat(args.start_dt.replace("Z", "+00:00"))
    end_dt = datetime.fromisoformat(args.end_dt.replace("Z", "+00:00"))
    train_and_save(
        settings_path=args.settings,
        artifact_root=args.artifact_root,
        start_dt=start_dt,
        end_dt=end_dt,
        device=args.device,
        feature_version=args.feature_version,
        matches_chunk=int(args.matches_chunk),
    )


if __name__ == "__main__":
    main()
