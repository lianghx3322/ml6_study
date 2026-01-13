import unittest

from ml_embedding_pipeline.tokens.parse_handicap import parse_handicap


class TestParseHandicap(unittest.TestCase):
    def test_simple(self) -> None:
        self.assertEqual(parse_handicap("0.25"), 0.25)
        self.assertEqual(parse_handicap("-0.5"), -0.5)
        self.assertEqual(parse_handicap("1"), 1.0)

    def test_split(self) -> None:
        self.assertEqual(parse_handicap("0/0.5"), 0.25)
        self.assertEqual(parse_handicap("0.5/1"), 0.75)
        self.assertEqual(parse_handicap("-0.5/-1"), -0.75)

    def test_invalid(self) -> None:
        self.assertIsNone(parse_handicap(""))
        self.assertIsNone(parse_handicap(None))
        self.assertIsNone(parse_handicap("abc"))
        self.assertIsNone(parse_handicap("0/abc"))


if __name__ == "__main__":
    unittest.main()

