import json


class ParsedScore:
    def __init__(self, home_goals, away_goals):
        self.home_goals = int(home_goals)
        self.away_goals = int(away_goals)

    @property
    def total_goals(self) -> int:
        return self.home_goals + self.away_goals


class MatchLabels:
    def __init__(self, wdl, goals_0_7, score_class):
        self.wdl = int(wdl)  # 0=H,1=D,2=A
        self.goals_0_7 = int(goals_0_7)  # 0..7 (7 means ">=7" after cap)
        self.score_class = str(score_class)  # e.g. "1:0" or "OTHER"


def parse_score_json(score_json):
    try:
        arr = json.loads(score_json)
    except Exception:
        return None
    if not isinstance(arr, list) or len(arr) <= 1:
        return None
    ft = arr[1]
    if not isinstance(ft, str) or ":" not in ft:
        return None
    left, right = ft.split(":", 1)
    try:
        home = int(left.strip())
        away = int(right.strip())
    except Exception:
        return None
    if home < 0 or away < 0:
        return None
    return ParsedScore(home_goals=home, away_goals=away)


def build_labels(
    parsed,
    goals_cap=7,
    max_home=5,
    max_away=5,
    max_total=7,
    other_label="OTHER",
):
    if parsed.home_goals > parsed.away_goals:
        wdl = 0
    elif parsed.home_goals == parsed.away_goals:
        wdl = 1
    else:
        wdl = 2

    total = parsed.total_goals
    goals_0_7 = total if total <= goals_cap else goals_cap

    if (
        parsed.home_goals <= max_home
        and parsed.away_goals <= max_away
        and total <= max_total
    ):
        score_class = f"{parsed.home_goals}:{parsed.away_goals}"
    else:
        score_class = other_label

    return MatchLabels(wdl=wdl, goals_0_7=goals_0_7, score_class=score_class)
