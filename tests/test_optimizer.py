from __future__ import annotations

from vocal_to_tab.core.optimizer import optimize_fretboard
from vocal_to_tab.models import NoteEvent


def note(midi: int, start: float = 0.0) -> NoteEvent:
    return NoteEvent(midi=midi, start_sec=start, duration_sec=0.4, confidence=0.9)


def test_closed_box_bias() -> None:
    tab_notes, _ = optimize_fretboard([note(64)], tone_profile="warm")
    assert tab_notes[0].note.midi == 64
    assert tab_notes[0].fret != 0

    forced, _ = optimize_fretboard([note(40)], tone_profile="warm")
    assert forced[0].string_idx == 0
    assert forced[0].fret == 0


def test_jump_minimization() -> None:
    notes = [note(m, start=i * 0.4) for i, m in enumerate([64, 64, 65, 65, 67, 66])]
    tab_notes, _ = optimize_fretboard(notes, tone_profile="warm")

    assert len(tab_notes) == len(notes)
    deltas = [abs(b.fret - a.fret) for a, b in zip(tab_notes, tab_notes[1:])]
    assert max(deltas) <= 4
    assert tab_notes[0].string_idx == tab_notes[1].string_idx
    assert tab_notes[0].fret == tab_notes[1].fret


def test_tone_profile_string_preference() -> None:
    warm, _ = optimize_fretboard([note(64)], tone_profile="warm")
    bright, _ = optimize_fretboard([note(64)], tone_profile="bright")
    assert warm[0].string_idx < bright[0].string_idx


def test_suggested_transpose_when_out_of_range() -> None:
    notes = [note(m, start=i * 0.4) for i, m in enumerate([28, 29, 30])]
    _tab_notes, transpose = optimize_fretboard(notes)
    assert 15 <= transpose <= 24


def test_suggested_transpose_zero_when_comfortable() -> None:
    notes = [note(m, start=i * 0.4) for i, m in enumerate([60, 62, 63, 64])]
    _tab_notes, transpose = optimize_fretboard(notes, tone_profile="warm")
    assert transpose == 0


def test_unknown_profile_raises() -> None:
    import pytest

    with pytest.raises(ValueError):
        optimize_fretboard([note(64)], tone_profile="unknown")
