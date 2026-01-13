import unittest

from ml_embedding_pipeline.labels.build_score_vocab import build_score_vocab
from ml_embedding_pipeline.labels.parse_score import build_labels, parse_score_json


class TestParseScore(unittest.TestCase):
    def test_parse_score_json_ok(self) -> None:
        parsed = parse_score_json('["0:1","1:1","",""]')
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed.home_goals, 1)
        self.assertEqual(parsed.away_goals, 1)

    def test_parse_score_json_failures(self) -> None:
        self.assertIsNone(parse_score_json("not json"))
        self.assertIsNone(parse_score_json("[]"))
        self.assertIsNone(parse_score_json('["0:1"]'))
        self.assertIsNone(parse_score_json('["0:1", ""]'))
        self.assertIsNone(parse_score_json('["0:1", "a:b"]'))

    def test_labels(self) -> None:
        parsed = parse_score_json('["0:1","2:1","",""]')
        self.assertIsNotNone(parsed)
        assert parsed is not None
        labs = build_labels(parsed, goals_cap=7, max_home=5, max_away=5, max_total=7, other_label="OTHER")
        self.assertEqual(labs.wdl, 0)  # home win
        self.assertEqual(labs.goals_0_7, 3)
        self.assertEqual(labs.score_class, "2:1")

    def test_score_vocab_contains_other(self) -> None:
        vocab = build_score_vocab(max_home=5, max_away=5, max_total=7, other_label="OTHER")
        self.assertEqual(vocab.labels[-1], "OTHER")
        self.assertEqual(vocab.to_id["OTHER"], len(vocab.labels) - 1)


if __name__ == "__main__":
    unittest.main()

