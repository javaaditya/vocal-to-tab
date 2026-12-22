from __future__ import annotations

import numpy as np

from vocal_to_tab.models import NoteEvent

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")

MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
)
MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
)


def detect_key(notes: list[NoteEvent]) -> str:
    if not notes:
        return "N/A"

    histogram = np.zeros(12, dtype=float)
    for note in notes:
        histogram[note.midi % 12] += max(note.duration_sec, 0.0) * note.confidence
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
