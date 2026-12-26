"""Join section texts whose audio overlaps, without repeating the shared words."""

from __future__ import annotations

from difflib import SequenceMatcher

#: Upper bound for how many words fit into one second of speech.
WORDS_PER_SECOND = 5.0
#: Share of equal letters from which two word runs count as heard twice.
SAME_WORDS = 0.75
#: Shorter runs than this many letters must be equal.
FUZZY_LETTERS = 5
_MARKS = ".,;:!?…"


def _key(word: str) -> str:
    return "".join(ch for ch in word.casefold() if ch.isalnum())


def _digits(text: str) -> str:
    return "".join(ch for ch in text if ch.isdigit())


def _score(left: str, right: str) -> float:
    """Equal letters less the different ones; 0 when the runs do not match."""
    if left == right:
        return len(left)
    if min(len(left), len(right)) < FUZZY_LETTERS or _digits(left) != _digits(right):
        return 0.0
    matcher = SequenceMatcher(None, left, right, autojunk=False)
    if matcher.quick_ratio() < SAME_WORDS or matcher.ratio() < SAME_WORDS:
        return 0.0
    equal = sum(block.size for block in matcher.get_matching_blocks())
    return equal - (len(left) + len(right) - 2 * equal)


def join_overlapping(left: str, right: str, overlap_seconds: float) -> str:
    """Append ``right`` to ``left``; its first words may repeat left's last ones.

    The repeated run is compared letter by letter without spaces, so a compound
    split differently or one misheard word still counts.  Without a match both
    texts are kept whole: a repeated word does less harm than a lost one.
    """
    a, b = left.split(), right.split()
    if not a or not b or overlap_seconds <= 0:
        return " ".join(a + b)
    limit = int(overlap_seconds * WORDS_PER_SECOND) + 2
    keys_a = [_key(word) for word in a[-limit:]]
    keys_b = [_key(word) for word in b[:limit]]
    best = 0.0
    repeated = 0
    for i in range(1, len(keys_a) + 1):
        if not keys_a[-i]:
            continue
        run = "".join(keys_a[-i:])
        for j in range(1, len(keys_b) + 1):
            if not keys_b[j - 1]:
                continue
            score = _score(run, "".join(keys_b[:j]))
            if score > best:
                best, repeated = score, j
    # The overlap can start inside a word: "maschine" of "Spülmaschine".
    ending = "".join(keys_a)
    for j in range(1, len(keys_b) + 1):
        part = "".join(keys_b[:j])
        if len(part) > max(best, FUZZY_LETTERS - 1) and ending.endswith(part):
            best, repeated = len(part), j
    if not repeated:
        return " ".join(a + b)
    # Right heard how the sentence goes on after the repeated words, so its
    # punctuation there replaces the full stop left guessed at the cut.
    last = b[repeated - 1]
    mark = last[len(last.rstrip(_MARKS)) :]
    return " ".join(a[:-1] + [a[-1].rstrip(_MARKS) + mark] + b[repeated:])
