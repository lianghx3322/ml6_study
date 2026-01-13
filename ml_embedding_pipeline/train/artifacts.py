from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from ml_embedding_pipeline.model.multitask_model import ModelConfig, MultiTaskOddsModel
from ml_embedding_pipeline.train.id_vocab import IdVocab


@dataclass(frozen=True)
class SavedArtifacts:
    feature_version: str
    model_cfg: ModelConfig
    provider_vocab: IdVocab
    league_vocab: IdVocab
    team_vocab: IdVocab
    score_to_id: dict[str, int]


def save_artifacts(
    *,
    artifact_dir: Path,
    feature_version: str,
    model: MultiTaskOddsModel,
    model_cfg: ModelConfig,
    provider_vocab: IdVocab,
    league_vocab: IdVocab,
    team_vocab: IdVocab,
    score_to_id: dict[str, int],
) -> None:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "feature_version": feature_version,
            "model_cfg": asdict(model_cfg),
            "state_dict": model.state_dict(),
        },
        artifact_dir / "model.pt",
    )
    (artifact_dir / "provider_vocab.json").write_text(json.dumps(provider_vocab.to_json(), ensure_ascii=False, indent=2))
    (artifact_dir / "league_vocab.json").write_text(json.dumps(league_vocab.to_json(), ensure_ascii=False, indent=2))
    (artifact_dir / "team_vocab.json").write_text(json.dumps(team_vocab.to_json(), ensure_ascii=False, indent=2))
    (artifact_dir / "score_label_map.json").write_text(
        json.dumps({"score_to_id": score_to_id}, ensure_ascii=False, indent=2)
    )


def load_artifacts(artifact_dir: Path, map_location: str | torch.device = "cpu") -> tuple[MultiTaskOddsModel, SavedArtifacts]:
    obj = torch.load(artifact_dir / "model.pt", map_location=map_location)
    model_cfg = ModelConfig(**obj["model_cfg"])
    model = MultiTaskOddsModel(model_cfg)
    model.load_state_dict(obj["state_dict"])
    model.eval()

    provider_vocab = IdVocab.from_json(json.loads((artifact_dir / "provider_vocab.json").read_text(encoding="utf-8")))
    league_vocab = IdVocab.from_json(json.loads((artifact_dir / "league_vocab.json").read_text(encoding="utf-8")))
    team_vocab = IdVocab.from_json(json.loads((artifact_dir / "team_vocab.json").read_text(encoding="utf-8")))
    score_to_id = json.loads((artifact_dir / "score_label_map.json").read_text(encoding="utf-8"))["score_to_id"]

    saved = SavedArtifacts(
        feature_version=str(obj["feature_version"]),
        model_cfg=model_cfg,
        provider_vocab=provider_vocab,
        league_vocab=league_vocab,
        team_vocab=team_vocab,
        score_to_id={str(k): int(v) for k, v in score_to_id.items()},
    )
    return model, saved

