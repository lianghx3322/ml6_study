import unittest
from datetime import datetime, timedelta, timezone

from ml_embedding_pipeline.tokens.build_tokens import build_asia_sequence


class TestBuildTokens(unittest.TestCase):
    def test_padding_and_truncation(self) -> None:
        cutoff = datetime(2026, 1, 1, tzinfo=timezone.utc)
        rows = []
        for i in range(10):
            rows.append(
                {
                    "match_id": 1,
                    "provider_id": 633,
                    "change_time": cutoff - timedelta(hours=i + 1),
                    "home_win_odds": 1.9,
                    "away_win_odds": 2.0,
                    "handicap": "0/0.5",
                    "home_updown": 0,
                    "away_updown": 0,
                }
            )
        seq = build_asia_sequence(rows, cutoff_time=cutoff, max_len=4)
        self.assertEqual(len(seq.provider_ids), 4)
        self.assertEqual(seq.attn_mask, [1, 1, 1, 1])
        dts = [v[0] for v in seq.numeric]
        self.assertGreater(dts[0], dts[-1])

    def test_negative_dt_skipped(self) -> None:
        cutoff = datetime(2026, 1, 1, tzinfo=timezone.utc)
        rows = [
            {
                "match_id": 1,
                "provider_id": 633,
                "change_time": cutoff + timedelta(seconds=1),
                "home_win_odds": 1.9,
                "away_win_odds": 2.0,
                "handicap": "0.25",
                "home_updown": 0,
                "away_updown": 0,
            }
        ]
        seq = build_asia_sequence(rows, cutoff_time=cutoff, max_len=2)
        self.assertEqual(seq.attn_mask, [0, 0])


if __name__ == "__main__":
    unittest.main()

