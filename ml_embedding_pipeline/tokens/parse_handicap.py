import re


_NUM_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?$")


def parse_handicap(text):
    if text is None:
        return None
    s = str(text).strip()
    if not s:
        return None
    s = s.replace(" ", "")

    if "/" in s:
        left, right = s.split("/", 1)
        left = left.strip()
        right = right.strip()
        if not _NUM_RE.match(left) or not _NUM_RE.match(right):
            return None
        return (float(left) + float(right)) / 2.0

    if not _NUM_RE.match(s):
        return None
    return float(s)
