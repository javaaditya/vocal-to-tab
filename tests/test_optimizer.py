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


def test_same_pitch_stays_in_hand_box() -> None:
    # E3 (52) surrounded by F#3/G#3 in a phrase should not jump to a far string.
    notes = [note(54, 0.0), note(52, 0.4), note(56, 0.8), note(52, 1.2), note(54, 1.6)]
    tab_notes, _ = optimize_fretboard(notes, tone_profile="warm")
    e3_tabs = [t for t in tab_notes if t.note.midi == 52]
    assert {t.string_idx for t in e3_tabs} == {1}
    assert {t.fret for t in e3_tabs} == {7}
    assert max(abs(b.fret - a.fret) for a, b in zip(tab_notes, tab_notes[1:])) <= 3


def test_mid_string_preference_over_low_strings() -> None:
    notes = [note(53, start=i * 0.4) for i in range(3)]
    tab_notes, _ = optimize_fretboard(notes, tone_profile="warm")
    assert all(t.string_idx in (2, 3, 4) for t in tab_notes)
    assert all(0 <= t.fret <= 12 for t in tab_notes)


def test_low_string_still_used_when_no_mid_equivalent() -> None:
    tab_notes, _ = optimize_fretboard([note(40)], tone_profile="warm")
    assert tab_notes[0].string_idx == 0
    assert tab_notes[0].fret == 0


def test_baritone_phrase_stays_on_low_strings_without_giant_jumps() -> None:
    # Descends across D3 (50) into baritone notes (< D3: C3=48, B2=47, A2=45) and back up.
    notes = [note(m, start=i * 0.4) for i, m in enumerate([55, 53, 52, 50, 48, 47, 45, 48, 50, 52])]
    tab_notes, _ = optimize_fretboard(notes, tone_profile="warm")

    low_tabs = [t for t in tab_notes if t.note.midi < 50]
    assert low_tabs
    assert all(t.string_idx in (0, 1) for t in low_tabs)
    deltas = [abs(b.fret - a.fret) for a, b in zip(tab_notes, tab_notes[1:])]
    assert max(deltas) <= 5
