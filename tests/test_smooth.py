from __future__ import annotations

import numpy as np
import pytest

from vocal_to_tab.core.key import detect_key, normalize_key_name
from vocal_to_tab.core.smooth import (
    _collapse_vibrato_trills,
    _fix_isolated_octave_drops,
    allowed_pitch_classes_for_key,
    frames_to_notes,
    hz_to_midi,
    snap_to_scale,
)
from vocal_to_tab.models import Articulation, NoteEvent


def test_hz_to_midi_nearest_semitone() -> None:
    assert hz_to_midi(440.0) == 69
    assert hz_to_midi(466.16) == 70
    assert hz_to_midi(82.41) == 40


def test_blip_removal() -> None:
    times = np.arange(0.0, 1.0, 0.05)
    f0 = np.full(len(times), 440.0)
    probs = np.full(len(times), 0.9)
    f0[5] = 659.25
    f0[12:15] = 329.63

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


def test_hammer_on_and_pull_off_detection() -> None:
    times = np.arange(0.0, 0.8, 0.02)
    f0 = np.full(len(times), 440.0)  # A4
    probs = np.full(len(times), 0.95)
    f0[times >= 0.3] = 493.88  # B4
    f0[times >= 0.55] = 440.0  # A4
    notes = frames_to_notes(times, f0, probs, min_duration_ms=100.0)
    assert [n.midi for n in notes] == [69, 71, 69]
    assert notes[1].articulation == Articulation.HAMMER_ON
    assert notes[2].articulation == Articulation.PULL_OFF


def test_slide_detection() -> None:
    times = np.arange(0.0, 0.8, 0.02)
    probs = np.full(len(times), 0.95)
    f0 = np.full(len(times), 440.0)  # A4
    # quick glide A4 -> A#4 -> B4 -> C5 over ~60ms
    glide_idx = np.where((times >= 0.3) & (times < 0.36))[0]
    f0[glide_idx[:2]] = 466.16
    f0[glide_idx[2:]] = 493.88
    f0[times >= 0.36] = 523.25  # C5 sustained
    notes = frames_to_notes(times, f0, probs, min_duration_ms=100.0)
    assert notes[0].midi == 69
    assert notes[-1].midi == 72
    assert notes[-1].articulation == Articulation.SLIDE_UP


def test_vibrato_detection() -> None:
    times = np.arange(0.0, 0.6, 0.01)
    probs = np.full(len(times), 0.95)
    # ~6 Hz vibrato around A4 with ~100 cents peak-to-peak
    f0 = 440.0 * (2 ** ((30 * np.sin(2 * np.pi * 6 * times)) / 1200.0))
    notes = frames_to_notes(times, f0, probs, min_duration_ms=100.0)
    assert len(notes) == 1
    assert notes[0].midi == 69
    assert notes[0].articulation == Articulation.VIBRATO


def test_detect_key_duration_weighted() -> None:
    # Many short C notes but one long E-minor-context note sequence should favor duration.
    notes = [
        NoteEvent(midi=60, start_sec=0.0, duration_sec=0.05, confidence=0.9),  # C
        NoteEvent(midi=60, start_sec=0.1, duration_sec=0.05, confidence=0.9),  # C
        NoteEvent(midi=60, start_sec=0.2, duration_sec=0.05, confidence=0.9),  # C
        NoteEvent(midi=64, start_sec=0.3, duration_sec=2.0, confidence=0.9),   # E
        NoteEvent(midi=67, start_sec=2.3, duration_sec=2.0, confidence=0.9),   # G
        NoteEvent(midi=71, start_sec=4.3, duration_sec=2.0, confidence=0.9),   # B
    ]
    assert detect_key(notes) in {"E minor", "C major", "G major"}


def test_normalize_key_name() -> None:
    assert normalize_key_name("E major") == "E major"
    assert normalize_key_name("f# minor") == "F# minor"
    assert normalize_key_name("Bb maj") == "A# major"
    assert normalize_key_name("c m") == "C minor"


def test_median_filter_suppresses_single_frame_outlier() -> None:
    times = np.arange(0.0, 0.6, 0.02)
    f0 = np.full(len(times), 440.0)
    probs = np.full(len(times), 0.95)
    f0[10] = 880.0

    notes = frames_to_notes(times, f0, probs, min_duration_ms=100.0)

    assert [n.midi for n in notes] == [69]
    assert notes[0].articulation == Articulation.NONE


def test_single_frame_attack_blip_does_not_trigger_slide_up() -> None:
    times = np.arange(0.0, 0.6, 0.02)
    probs = np.full(len(times), 0.95)
    f0 = np.full(len(times), 440.0)
    f0[(times >= 0.28) & (times < 0.3)] = 466.16
    f0[times >= 0.3] = 523.25

    notes = frames_to_notes(times, f0, probs, min_duration_ms=100.0)

    assert [n.midi for n in notes] == [69, 72]
    assert notes[-1].articulation != Articulation.SLIDE_UP


def test_slide_rejected_when_gap_too_large() -> None:
    times = np.arange(0.0, 0.8, 0.02)
    probs = np.full(len(times), 0.95)
    f0 = np.full(len(times), 440.0)
    glide_idx = np.where((times >= 0.3) & (times < 0.36))[0]
    f0[glide_idx[:2]] = 466.16
    f0[glide_idx[2:]] = 493.88
    probs[(times >= 0.36) & (times < 0.4)] = 0.1
    f0[times >= 0.4] = 523.25

    notes = frames_to_notes(times, f0, probs, min_duration_ms=100.0)

    assert [n.midi for n in notes] == [69, 72]
    assert notes[-1].articulation != Articulation.SLIDE_UP


def test_same_note_merge_across_short_breath() -> None:
    times = np.arange(0.0, 0.6, 0.02)
    f0 = np.full(len(times), 440.0)
    probs = np.full(len(times), 0.95)
    probs[12:15] = 0.1

    notes = frames_to_notes(times, f0, probs, min_duration_ms=100.0)

    assert len(notes) == 1
    assert notes[0].midi == 69
    assert notes[0].duration_sec >= 0.5


def test_scale_snapping_maps_off_key_notes() -> None:
    assert allowed_pitch_classes_for_key("C major") == {0, 2, 4, 5, 7, 9, 11}
    assert allowed_pitch_classes_for_key("A minor") == {9, 11, 0, 2, 4, 5, 7}
    notes = [
        NoteEvent(midi=61, start_sec=0.0, duration_sec=0.4, confidence=0.9),
        NoteEvent(midi=66, start_sec=0.5, duration_sec=0.4, confidence=0.9),
        NoteEvent(midi=70, start_sec=1.0, duration_sec=0.4, confidence=0.9),
    ]

    snapped = snap_to_scale(notes, "C major")

    assert [n.midi % 12 for n in snapped] == [0, 5, 9]
    assert all(abs(a.midi - b.midi) <= 1 for a, b in zip(notes, snapped))


def test_frames_to_notes_allowed_pitch_classes() -> None:
    times = np.arange(0.0, 0.6, 0.02)
    f0 = np.full(len(times), 440.0)
    probs = np.full(len(times), 0.95)
    f0[times >= 0.3] = 466.16

    notes = frames_to_notes(
        times,
        f0,
        probs,
        min_duration_ms=100.0,
        allowed_pitch_classes=allowed_pitch_classes_for_key("C major"),
    )

    assert [n.midi for n in notes] == [69]


def test_adaptive_threshold_keeps_soft_syllables() -> None:
    times = np.arange(0.0, 1.0, 0.02)
    f0 = np.full(len(times), 440.0)
    probs = np.full(len(times), 0.9)
    probs[times < 0.2] = 0.38
    probs[(times >= 0.5) & (times < 0.66)] = 0.05

    notes = frames_to_notes(times, f0, probs)

    assert notes[0].start_sec == 0.0
    assert notes[0].midi == 69
    assert notes[0].duration_sec >= 0.45
    assert len(notes) == 2


def test_hysteresis_extends_weak_tail() -> None:
    times = np.arange(0.0, 0.8, 0.02)
    f0 = np.full(len(times), 440.0)
    probs = np.full(len(times), 0.9)
    probs[times >= 0.4] = 0.30
    probs[times >= 0.7] = 0.10

    notes = frames_to_notes(times, f0, probs)

    assert len(notes) == 1
    assert notes[0].midi == 69
    assert notes[0].duration_sec >= 0.68


def test_permissive_default_min_duration_keeps_fast_syllable() -> None:
    times = np.arange(0.0, 0.2, 0.02)
    f0 = np.full(len(times), 440.0)
    probs = np.full(len(times), 0.05)
    active = (times >= 0.06) & (times < 0.12)
    probs[active] = 0.9

    notes = frames_to_notes(times, f0, probs)

    assert len(notes) == 1
    assert abs(notes[0].start_sec - 0.06) < 1e-6
    assert abs(notes[0].duration_sec - 0.06) < 1e-6


def test_explicit_conf_thresh_override() -> None:
    times = np.arange(0.0, 0.4, 0.02)
    f0 = np.full(len(times), 440.0)
    probs = np.full(len(times), 0.9)
    probs[times >= 0.2] = 0.4

    notes = frames_to_notes(times, f0, probs, conf_thresh=0.65)

    assert len(notes) == 1
    assert notes[0].duration_sec < 0.25


def test_short_phrase_start_in_key_survives() -> None:
    times = np.arange(0.0, 0.6, 0.02)
    probs = np.zeros(len(times))
    f0 = np.full(len(times), np.nan)

    quiet = (times >= 0.0) & (times < 0.12)  # low-confidence phrase opening
    f0[quiet] = 440.0  # A4, in A minor
    probs[quiet] = 0.30

    gap = (times >= 0.12) & (times < 0.3)
    f0[gap] = np.nan
    probs[gap] = 0.02

    loud = times >= 0.3
    f0[loud] = 493.88  # B4
    probs[loud] = 0.9

    notes = frames_to_notes(times, f0, probs, allowed_pitch_classes=allowed_pitch_classes_for_key("A minor"))

    assert [n.midi for n in notes[:2]] == [69, 71]
    assert notes[0].start_sec == 0.0
    assert notes[0].confidence == 0.3



def test_alternating_trill_collapses_to_sustained_vibrato() -> None:
    notes = [
        NoteEvent(midi=69, start_sec=0.0 + i * 0.10, duration_sec=0.10, confidence=0.9)
        for i in range(8)
    ]
    for i in (1, 3, 5, 7):
        notes[i].midi = 70

    collapsed, indices = _collapse_vibrato_trills(notes)

    assert len(collapsed) == 1
    assert 0 in indices
    assert collapsed[0].midi == 69
    assert collapsed[0].start_sec == 0.0
    assert collapsed[0].duration_sec == pytest.approx(0.8)
    assert collapsed[0].articulation == Articulation.VIBRATO


def test_frames_to_notes_collapses_whole_tone_vibrato_trill() -> None:
    times = np.arange(0.0, 0.8, 0.01)
    f0 = np.full(len(times), 440.0)
    probs = np.full(len(times), 0.9)
    for k in range(8):
        f0[k * 8 : (k + 1) * 8] = 440.0 if k % 2 == 0 else 493.88

    notes = frames_to_notes(times, f0, probs, min_duration_ms=45.0)

    assert len(notes) == 1
    assert notes[0].midi == 69
    assert notes[0].duration_sec >= 0.7
    assert notes[0].articulation == Articulation.VIBRATO


def test_isolated_octave_drop_lifted_into_local_register() -> None:
    notes = [
        NoteEvent(midi=72, start_sec=0.0, duration_sec=0.4, confidence=0.9),
        NoteEvent(midi=60, start_sec=0.4, duration_sec=0.12, confidence=0.7),
        NoteEvent(midi=71, start_sec=0.52, duration_sec=0.4, confidence=0.9),
    ]

    fixed = _fix_isolated_octave_drops(notes)

    assert [n.midi for n in fixed] == [72, 72, 71]
    assert fixed[1].start_sec == 0.4
    assert fixed[1].duration_sec == 0.12


def test_long_low_note_not_lifted_as_octave_drop() -> None:
    notes = [
        NoteEvent(midi=72, start_sec=0.0, duration_sec=0.3, confidence=0.9),
        NoteEvent(midi=60, start_sec=0.3, duration_sec=0.4, confidence=0.9),
        NoteEvent(midi=71, start_sec=0.7, duration_sec=0.3, confidence=0.9),
    ]

    assert [n.midi for n in _fix_isolated_octave_drops(notes)] == [72, 60, 71]


def test_frames_to_notes_corrects_octave_drop() -> None:
    times = np.arange(0.0, 0.8, 0.01)
    f0 = np.full(len(times), 493.88)
    probs = np.full(len(times), 0.9)
    f0[(times >= 0.2) & (times < 0.28)] = 246.94

    notes = frames_to_notes(times, f0, probs, min_duration_ms=45.0)

    assert len(notes) == 1
    assert notes[0].midi == 71
    assert notes[0].duration_sec == pytest.approx(0.8)


def test_vibrato_suppressed_on_short_notes() -> None:
    times = np.arange(0.0, 0.4, 0.01)
    f0 = 440.0 * (2 ** ((30 * np.sin(2 * np.pi * 6 * times)) / 1200.0))
    probs = np.full(len(times), 0.9)

    notes = frames_to_notes(times, f0, probs)

    assert len(notes) == 1
    assert notes[0].duration_sec < 0.45
    assert notes[0].articulation != Articulation.VIBRATO


def test_four_note_alternating_trill_collapses_to_vibrato() -> None:
    notes = [
        NoteEvent(midi=69, start_sec=0.00, duration_sec=0.14, confidence=0.9),
        NoteEvent(midi=71, start_sec=0.16, duration_sec=0.16, confidence=0.9),
        NoteEvent(midi=69, start_sec=0.35, duration_sec=0.14, confidence=0.9),
        NoteEvent(midi=71, start_sec=0.52, duration_sec=0.18, confidence=0.9),
    ]

    collapsed, indices = _collapse_vibrato_trills(notes)

    assert len(collapsed) == 1
    assert indices == {0}
    assert collapsed[0].midi == 71
    assert collapsed[0].start_sec == pytest.approx(0.0)
    assert collapsed[0].duration_sec == pytest.approx(0.70)
    assert collapsed[0].articulation == Articulation.VIBRATO


def test_three_note_turn_does_not_collapse_to_vibrato() -> None:
    notes = [
        NoteEvent(midi=69, start_sec=0.00, duration_sec=0.12, confidence=0.9),
        NoteEvent(midi=71, start_sec=0.12, duration_sec=0.12, confidence=0.9),
        NoteEvent(midi=69, start_sec=0.24, duration_sec=0.12, confidence=0.9),
    ]

    collapsed, indices = _collapse_vibrato_trills(notes)

    assert len(collapsed) == 3
    assert indices == set()


def test_consecutive_low_baritone_notes_not_lifted() -> None:
    notes = [
        NoteEvent(midi=60, start_sec=0.0, duration_sec=0.4, confidence=0.9),
        NoteEvent(midi=48, start_sec=0.4, duration_sec=0.15, confidence=0.9),
        NoteEvent(midi=48, start_sec=0.55, duration_sec=0.15, confidence=0.9),
        NoteEvent(midi=60, start_sec=0.7, duration_sec=0.4, confidence=0.9),
    ]

    assert [n.midi for n in _fix_isolated_octave_drops(notes)] == [60, 48, 48, 60]

    edge_notes = [
        NoteEvent(midi=48, start_sec=0.0, duration_sec=0.15, confidence=0.9),
        NoteEvent(midi=60, start_sec=0.15, duration_sec=0.4, confidence=0.9),
        NoteEvent(midi=48, start_sec=0.55, duration_sec=0.15, confidence=0.9),
    ]
    assert [n.midi for n in _fix_isolated_octave_drops(edge_notes)] == [48, 60, 48]

    leap_notes = [
        NoteEvent(midi=50, start_sec=0.0, duration_sec=0.3, confidence=0.9),
        NoteEvent(midi=48, start_sec=0.3, duration_sec=0.15, confidence=0.9),
        NoteEvent(midi=72, start_sec=0.45, duration_sec=0.4, confidence=0.9),
    ]
    assert [n.midi for n in _fix_isolated_octave_drops(leap_notes)] == [50, 48, 72]
