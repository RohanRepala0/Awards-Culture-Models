"""Pair candidates across venues.

Adapted from the roster resolver of georgedouzas/sports-betting (MIT): exact matches first, then prefix
similarity, accepted only when the best match is both good and clearly ahead of the runner-up. Awards need one
extra rule: two people who share only a surname ("Ben Affleck", "Casey Affleck") must never be paired.
"""

from __future__ import annotations

import re

from .contests import normalize_name

MIN_SIMILARITY = 0.8
MIN_MARGIN = 0.15
MIN_PREFIX = 3


def _prefix(one: str, other: str) -> int:
    count = 0
    for a, b in zip(one, other, strict=False):
        if a != b:
            break
        count += 1
    return count


def similarity(one: str, other: str) -> float:
    """Return how alike two normalized names are, in [0, 1], averaged over the tokens of the longer name."""
    short, long = sorted([one.split(), other.split()], key=len)
    if not short:
        return 0.0
    total = 0.0
    for token in long:
        scores = [
            _prefix(token, t) / max(len(token), len(t)) if _prefix(token, t) >= MIN_PREFIX else float(token == t)
            for t in short
        ]
        total += max(scores)
    return total / len(long)


def pair(left: list[str], right: list[str]) -> tuple[dict[str, str], list[str]]:
    """Return `{right name: left name}` and the right names left unpaired."""
    lookup = {normalize_name(n): n for n in left}
    pairs, pending = {}, []
    for name in right:
        # "Cillian Murphy - Oppenheimer" is Cillian Murphy. The full name is tried first, because a film title
        # can hold a dash of its own.
        options = [normalize_name(name), normalize_name(re.split(r"\s[-–—]\s", name)[0])]
        key = next((option for option in options if option in lookup), None)
        if key is not None:
            pairs[name] = lookup.pop(key)
        else:
            pending.append(name)
    candidates = []
    for name in pending:
        scores = sorted(((similarity(normalize_name(name), key), key) for key in lookup), reverse=True)
        if scores:
            margin = scores[0][0] - (scores[1][0] if len(scores) > 1 else 0.0)
            candidates.append((scores[0][0], margin, name, scores[0][1]))
    for score, margin, name, key in sorted(candidates, reverse=True):
        if key in lookup and score >= MIN_SIMILARITY and margin >= MIN_MARGIN:
            pairs[name] = lookup.pop(key)
    return pairs, [n for n in right if n not in pairs]
