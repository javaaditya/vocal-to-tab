from __future__ import annotations

import numpy as np

from vocal_to_tab.core.smooth import frames_to_notes, hz_to_midi


def test_hz_to_midi_nearest_semitone() -> None:
    assert hz_to_midi(440.0) == 69
    assert hz_to_midi(466.16) == 70
    assert hz_to_midi(82.41) == 40


def test_blip_removal() -> None:
    times = np.arange(0.0, 1.0, 0.05)
    f0 = np.full(len(times), 440.0)
    probs = np.full(len(times), 0.9)
    f0[5] = 659.25
    f0[12:14] = 329.63

    notes = frames_to_notes(times, f0, probs, min_duration_ms=100.0)

    assert [n.midi for n in notes] == [69, 64, 69]
    assert notes[1].duration_sec > 0.09
    assert notes[0].start_sec == 0.0


def test_low_confidence_frames_discarded() -> None:
    times = np.arange(0.0, 0.6, 0.05)
    f0 = np.full(len(times), 440.0)
    probs = np.full(len(times), 0.9)
    probs[3:6] = 0.2

    notes = frames_to_notes(times, f0, probs, conf_thresh=0.65, min_duration_ms=100.0)

    assert len(notes) == 2
    assert all(n.confidence >= 0.65 for n in notes)


def test_merges_consecutive_identical_midi() -> None:
    times = np.arange(0.0, 0.5, 0.05)
    f0 = np.full(len(times), 440.0)
    probs = np.linspace(0.7, 0.95, len(times))

    notes = frames_to_notes(times, f0, probs)

    assert len(notes) == 1
    assert notes[0].midi == 69
    assert notes[0].duration_sec > 0.45


def test_empty_input() -> None:
    assert frames_to_notes(np.array([]), np.array([]), np.array([])) == []
