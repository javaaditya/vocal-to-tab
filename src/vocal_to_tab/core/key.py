from __future__ import annotations

import re

import numpy as np

from vocal_to_tab.models import NoteEvent

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
NOTE_INDEX = {name: i for i, name in enumerate(NOTE_NAMES)}
NOTE_INDEX.update({"DB": 1, "EB": 3, "GB": 6, "AB": 8, "BB": 10})

MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
)
MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
)


def normalize_key_name(name: str) -> str:
    match = re.fullmatch(r"\s*([A-Ga-g])([#b]?)(?:\s+|\s*)(major|minor|maj|min|m)?\s*", name)
    if not match:
        raise ValueError(f"Invalid key: {name!r}")
    tonic = match.group(1).upper() + match.group(2).lower().replace("b", "b")
    tonic_lookup = tonic.upper().replace("B", "B") if len(tonic) == 1 else tonic[0] + ("#" if tonic[1] == "#" else "B")
    # normalize flats to sharps for canonical form
    tonic_key = tonic_lookup.upper()
    if tonic_key not in NOTE_INDEX:
        # handle Bb style
        tonic_key = tonic[0].upper() + "B"
        if tonic_key not in NOTE_INDEX:
            raise ValueError(f"Invalid key: {name!r}")
    tonic_idx = NOTE_INDEX[tonic_key]
    mode_token = (match.group(3) or "major").lower()
    mode = "minor" if mode_token in {"minor", "min", "m"} else "major"
    return f"{NOTE_NAMES[tonic_idx]} {mode}"


def detect_key(notes: list[NoteEvent]) -> str:
    if not notes:
        return "N/A"

    histogram = np.zeros(12, dtype=float)
    for note in notes:
        histogram[note.midi % 12] += max(note.duration_sec, 0.0) * max(note.confidence, 0.0)
    if not np.any(histogram):
        histogram = np.ones(12, dtype=float)

    histogram = (histogram - histogram.mean()) / (histogram.std() + 1e-9)
    best_score = -np.inf
    best_key = "C major"
    for mode, profile in (("major", MAJOR_PROFILE), ("minor", MINOR_PROFILE)):
        centered = (profile - profile.mean()) / profile.std()
        for tonic in range(12):
            rotated = np.roll(centered, tonic)
            score = float(np.dot(histogram, rotated))
            if score > best_score:
                best_score = score
                best_key = f"{NOTE_NAMES[tonic]} {mode}"
    return best_key
