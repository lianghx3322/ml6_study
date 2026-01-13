from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class IdVocab:
    pad_id: int
    unk_id: int
    value_to_id: dict[int, int]

    @property
    def size(self) -> int:
        return max(self.value_to_id.values(), default=self.unk_id) + 1

    def encode(self, value: int) -> int:
        if value == 0:
            return self.pad_id
        return self.value_to_id.get(int(value), self.unk_id)

    def to_json(self) -> dict[str, object]:
        return {
            "pad_id": self.pad_id,
            "unk_id": self.unk_id,
            "value_to_id": {str(k): v for k, v in self.value_to_id.items()},
        }

    @staticmethod
    def from_json(obj: dict[str, object]) -> "IdVocab":
        value_to_id_raw = obj["value_to_id"]
        if not isinstance(value_to_id_raw, dict):
            raise ValueError("value_to_id must be a dict")
        return IdVocab(
            pad_id=int(obj["pad_id"]),
            unk_id=int(obj["unk_id"]),
            value_to_id={int(k): int(v) for k, v in value_to_id_raw.items()},
        )


def build_vocab(values: list[int]) -> IdVocab:
    pad_id = 0
    unk_id = 1
    uniq = sorted({int(v) for v in values if int(v) != 0})
    value_to_id: dict[int, int] = {}
    next_id = 2
    for v in uniq:
        value_to_id[v] = next_id
        next_id += 1
    return IdVocab(pad_id=pad_id, unk_id=unk_id, value_to_id=value_to_id)

