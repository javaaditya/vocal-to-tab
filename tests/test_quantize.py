from __future__ import annotations

from vocal_to_tab.core.quantize import (
    duration_code,
    duration_parts,
    quantize_beats,
    quantize_notes,
    seconds_to_beats,
    snap_duration_beats,
)
from vocal_to_tab.models import NoteEvent


def test_seconds_to_beats_and_16th_grid() -> None:
    assert seconds_to_beats(1.0, 120.0) == 2.0
    assert seconds_to_beats(0.5, 120.0) == 1.0
    assert quantize_beats(1.13) == 1.25
    assert quantize_beats(0.13) == 0.25
    assert quantize_beats(-0.5) == 0.0


def test_snap_duration_to_standard_values() -> None:
    assert snap_duration_beats(0.24) == 0.25
    assert snap_duration_beats(0.55) == 0.5
    assert snap_duration_beats(1.05) == 1.0
    assert snap_duration_beats(1.9) == 2.0
    assert snap_duration_beats(3.8) == 4.0
    assert duration_code(0.25) == 16
    assert duration_code(0.5) == 8
    assert duration_code(1.0) == 4
    assert duration_code(2.0) == 2
    assert duration_code(4.0) == 1


def test_duration_parts_decomposes_on_grid() -> None:
    assert duration_parts(2.5) == [2, 8]
    assert duration_parts(0.75) == [8, 16]
    assert duration_parts(4.0) == [1]


def test_quantize_notes_snaps_and_avoids_overlap() -> None:
    notes = [
        NoteEvent(midi=60, start_sec=0.0, duration_sec=0.48, confidence=0.9),
        NoteEvent(midi=62, start_sec=0.51, duration_sec=0.26, confidence=0.9),
        NoteEvent(midi=64, start_sec=1.02, duration_sec=0.95, confidence=0.9),
    ]
    quantized = quantize_notes(notes, bpm=120.0)
    assert [q.start_beat for q in quantized] == [0.0, 1.0, 2.0]
    assert [q.duration_code for q in quantized] == [4, 8, 2]
