import numpy as np
import pytest

from vocal_to_tab.core.segmenter import (
    AcousticStats,
    analyze_acoustic_stats,
    segment_syllables,
    select_profile,
)


def test_segment_syllables_splits_phrases_with_continuous_times() -> None:
    times = np.arange(0.0, 3.0, 0.01)
    f0 = np.full(len(times), 220.0)
    periodicity = np.full(len(times), 0.95)
    rms = np.full(len(times), 0.01)

    # Two phrases separated by a real pause; second phrase has a re-articulated
    # same-pitch syllable with an energy dip and a pitch jump.
    phrase1 = (times >= 0.20) & (times < 0.80)
    phrase2a = (times >= 1.20) & (times < 1.50)
    phrase2b = (times >= 1.62) & (times < 2.10)
    rms[phrase1] = 0.20
    rms[phrase2a] = 0.22
    rms[phrase2b] = 0.24
    f0[phrase2b] = 246.94  # B3, +2 semitones
    # Leading scoop should be ignored by the high-periodicity core.
    scoop = (times >= 0.20) & (times < 0.28)
    f0[scoop] = 196.0
    periodicity[scoop] = 0.20

    notes = segment_syllables(times, f0, periodicity, rms, bpm=120.0, first_beat=0.0)

    assert len(notes) == 3
    assert [n.midi for n in notes] == [57, 57, 59]
    # Continuous onset times (no beat-grid quantization inside the core pipeline).
    assert [round(n.start_sec, 3) for n in notes] == [0.2, 1.2, 1.6]


def test_segment_syllables_preserves_first_beat_offset_independence() -> None:
    times = np.arange(0.0, 1.5, 0.01)
    f0 = np.full(len(times), 261.63)
    periodicity = np.full(len(times), 0.95)
    rms = np.full(len(times), 0.01)
    active = (times >= 0.40) & (times < 1.10)
    rms[active] = 0.20

    notes = segment_syllables(times, f0, periodicity, rms, bpm=120.0, first_beat=0.05)

    assert len(notes) == 1
    assert notes[0].midi == 60
    assert notes[0].start_sec == pytest.approx(0.40)


def test_select_profile_auto_uses_acoustic_stats() -> None:
    dense = AcousticStats(4.2, 0.7, 0.16, 144.0)
    ballad = AcousticStats(0.8, 0.6, 0.60, 64.0)
    mid = AcousticStats(2.0, 0.5, 0.30, 105.0)

    assert select_profile(dense).name == "dense"
    assert select_profile(ballad).name == "ballad"
    assert select_profile(mid).name == "pop"
    assert select_profile(mid, "dense").name == "dense"


def test_analyze_acoustic_stats_measures_voicing_and_onsets() -> None:
    times = np.arange(0.0, 2.0, 0.01)
    f0 = np.full(len(times), 220.0)
    periodicity = np.full(len(times), 0.95)
    rms = np.full(len(times), 0.005)
    rms[(times >= 0.20) & (times < 0.40)] = 0.20
    rms[(times >= 0.60) & (times < 0.80)] = 0.22

    stats = analyze_acoustic_stats(times, f0, periodicity, rms, bpm=144.0)

    assert stats.voiced_frame_ratio == pytest.approx(0.2, abs=0.02)
    assert stats.median_voiced_segment_sec == pytest.approx(0.20, abs=0.02)
    assert stats.rms_onset_rate_per_sec > 0.0
    assert stats.bpm == 144.0


def test_dense_profile_splits_tight_pitch_jump_that_ballad_keeps() -> None:
    times = np.arange(0.0, 1.0, 0.01)
    f0 = np.full(len(times), 220.0)
    periodicity = np.full(len(times), 0.95)
    rms = np.full(len(times), 0.20)
    rms[(times >= 0.20) & (times < 0.80)] = 0.20
    rms[(times < 0.20) | (times >= 0.80)] = 0.005
    f0[times >= 0.50] = 246.94  # +2 semitones

    dense_onsets = [n.start_sec for n in segment_syllables(times, f0, periodicity, rms, profile="dense")]
    ballad_onsets = [n.start_sec for n in segment_syllables(times, f0, periodicity, rms, profile="ballad")]
    # The +2 semitone jump creates a split under dense sensitivity, not ballad.
    assert any(0.45 <= t <= 0.55 for t in dense_onsets)
    assert not any(0.30 <= t <= 0.70 for t in ballad_onsets)
