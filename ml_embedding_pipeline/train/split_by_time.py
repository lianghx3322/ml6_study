from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class TimeSplit:
    train_idx: list[int]
    valid_idx: list[int]
    test_idx: list[int]


def split_by_time(match_datetimes: Sequence[datetime]) -> TimeSplit:
    idx = list(range(len(match_datetimes)))
    idx.sort(key=lambda i: match_datetimes[i])

    n = len(idx)
    n_train = int(n * 0.8)
    n_valid = int(n * 0.1)
    train_idx = idx[:n_train]
    valid_idx = idx[n_train : n_train + n_valid]
    test_idx = idx[n_train + n_valid :]
    return TimeSplit(train_idx=train_idx, valid_idx=valid_idx, test_idx=test_idx)

