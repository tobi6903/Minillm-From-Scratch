"""Rule-based quality checks that stand in for human preference labels."""

import re

SENTENCE_END = (".", "!", "?", '"', "\u201d")


def required_words(instruction):
    m = re.search(r"^Words:(.*)$", instruction, re.M)
    return [w.strip().lower() for w in m.group(1).split(",") if w.strip()] if m else []


def features(instruction):
    m = re.search(r"^Features:(.*)$", instruction, re.M)
    return [w.strip() for w in m.group(1).split(",")] if m else []


def rubric(instruction, story, finished):
    """Automatic, rule-based quality checks. Each value is in [0, 1].

    This stands in for human preference labels: it measures instruction
    following and degeneration, not how good the story is.
    """
    text = story.strip()
    low = text.lower()
    words = required_words(instruction)
    used = (sum(bool(re.search(rf"\b{re.escape(w)}", low)) for w in words) / len(words)) if words else 1.0
    toks = re.findall(r"\w+", low)
    tri = list(zip(toks, toks[1:], toks[2:]))
    unique = len(set(tri)) / len(tri) if tri else 0.0
    feats = features(instruction)
    dialogue = 1.0
    if "Dialogue" in feats:
        dialogue = 1.0 if re.search(r'["\u201c][^"\u201c\u201d]+["\u201d]', text) else 0.0
    ended = 1.0 if finished and text.endswith(SENTENCE_END) else 0.0
    return {"words": used, "dialogue": dialogue, "unique": unique, "ended": ended}


def score(parts):
    return 3.0 * parts["words"] + parts["dialogue"] + 2.0 * parts["unique"] + parts["ended"]
