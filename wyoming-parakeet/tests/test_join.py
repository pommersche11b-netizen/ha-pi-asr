"""Joining section texts whose audio overlaps."""

from __future__ import annotations

import pytest

from wyoming_parakeet.join import join_overlapping


@pytest.mark.parametrize(
    ("name", "left", "right", "overlap", "expected"),
    [
        (
            "exact repeat",
            "turn on the kitchen light",
            "the kitchen light please",
            1.0,
            "turn on the kitchen light please",
        ),
        (
            "changed punctuation and case",
            "Turn on the Kitchen light.",
            "kitchen light, please.",
            1.0,
            "Turn on the Kitchen light, please.",
        ),
        (
            "fragment of a compound word",
            "schalte die Spülmaschine ein",
            "maschine ein bitte",
            1.0,
            "schalte die Spülmaschine ein bitte",
        ),
        (
            "misheard last word",
            "turn on the kitchen light",
            "the kitchen lights please",
            1.0,
            "turn on the kitchen light please",
        ),
        (
            "no match keeps everything",
            "hello world",
            "completely different",
            1.0,
            "hello world completely different",
        ),
        (
            "numbers are never treated as similar",
            "set a timer 1234",
            "1235 minutes please",
            1.0,
            "set a timer 1234 1235 minutes please",
        ),
        (
            "compound split differently",
            "endet eine fünf Spiele lange Verlustserie.",
            "Spielelange Verlustserie, sagt er.",
            1.0,
            "endet eine fünf Spiele lange Verlustserie, sagt er.",
        ),
        (
            "short word that only ends like the last one",
            "what is the weather",
            "her dog",
            1.0,
            "what is the weather her dog",
        ),
        (
            "different numbers are both kept",
            "set the heater to 15",
            "to 50 percent",
            1.0,
            "set the heater to 15 to 50 percent",
        ),
        ("empty left", "", "hello there", 1.0, "hello there"),
        ("empty right", "hello there", "", 1.0, "hello there"),
        ("both empty", "", "", 1.0, ""),
        (
            "real repetition longer than the overlap is kept",
            "one two three four five six",
            "one two three four five six seven",
            0.2,
            "one two three four five six one two three four five six seven",
        ),
        (
            "overlap zero keeps the repeat",
            "turn on the kitchen light",
            "the kitchen light please",
            0.0,
            "turn on the kitchen light the kitchen light please",
        ),
    ],
)
def test_join_overlapping(name, left, right, overlap, expected) -> None:
    assert join_overlapping(left, right, overlap) == expected, name
