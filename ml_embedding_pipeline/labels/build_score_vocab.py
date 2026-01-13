class ScoreVocab:
    def __init__(self, labels, to_id):
        self.labels = labels
        self.to_id = to_id


def build_score_vocab(
    max_home=5,
    max_away=5,
    max_total=7,
    other_label="OTHER",
):
    labels = []
    for home in range(max_home + 1):
        for away in range(max_away + 1):
            if home + away <= max_total:
                labels.append(f"{home}:{away}")
    labels.append(other_label)
    to_id = {lab: i for i, lab in enumerate(labels)}
    return ScoreVocab(labels=labels, to_id=to_id)
