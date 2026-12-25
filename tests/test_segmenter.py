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


def test_melisma_splits_distinct_stable_pitches_in_one_continuous_vowel() -> None:
    times = np.arange(0.0, 1.5, 0.01)
    f0 = np.full(len(times), 220.0)
    periodicity = np.full(len(times), 0.96)
    rms = np.where((times >= 0.20) & (times < 1.20), 0.20, 0.005)
    # One uninterrupted voiced vowel with three stable pitches and short glides.
    f0[(times >= 0.50) & (times < 0.80)] = 246.94  # B3, +2 semitones
    f0[times >= 0.80] = 277.18  # C#4, +2 semitones
    f0[(times >= 0.48) & (times < 0.52)] = 233.08
    f0[(times >= 0.78) & (times < 0.82)] = 261.63

    notes = segment_syllables(times, f0, periodicity, rms, profile="dense")

    assert [n.midi for n in notes] == [57, 59, 61]
    assert len(notes) == 3
    assert [round(n.start_sec, 2) for n in notes] == pytest.approx([0.20, 0.50, 0.80], abs=0.02)
    assert all(n.confidence == pytest.approx(0.96) for n in notes)
    # Continuous vowel: no unvoiced gap between melisma notes.
    assert notes[0].start_sec + notes[0].duration_sec == pytest.approx(notes[1].start_sec, abs=0.02)


def test_periodic_vibrato_attached_without_splitting_note() -> None:
    times = np.arange(0.0, 1.5, 0.01)
    active = (times >= 0.20) & (times < 1.20)
    rms = np.where(active, 0.20, 0.005)
    periodicity = np.full(len(times), 0.96)
    cent_deviation = 35.0 * np.sin(2.0 * np.pi * 5.5 * times)
    f0 = 220.0 * 2.0 ** (cent_deviation / 1200.0)

    notes = segment_syllables(times, f0, periodicity, rms, profile="pop")

    assert len(notes) == 1
    assert notes[0].midi == 57
    assert notes[0].articulation.value == "vibrato"
    assert notes[0].start_sec == pytest.approx(0.20, abs=0.02)
    assert notes[0].duration_sec == pytest.approx(1.00, abs=0.03)


def test_crisp_pitch_transition_scores_above_slow_scoop() -> None:
    from vocal_to_tab.core.acoustic import pass_a_from_arrays
    from vocal_to_tab.core.segmenter import (
        PROFILES,
        _boundary_signals,
        _cents,
        _frame_step,
        _phrase_spans,
        _smooth,
        _window_frames,
        _vibrato_analysis,
    )

    times = np.arange(0.0, 1.5, 0.01)
    rms = np.where((times >= 0.20) & (times < 1.20), 0.20, 0.005)
    periodicity = np.full(len(times), 0.96)
    crisp = np.full(len(times), 220.0)
    crisp[times >= 0.70] = 246.94
    scoop = np.full(len(times), 220.0)
    ramp = (times >= 0.50) & (times < 0.80)
    scoop[ramp] = 220.0 * 2.0 ** (((times[ramp] - 0.50) / 0.30) * 200.0 / 1200.0)
    scoop[times >= 0.80] = 246.94

    profile = PROFILES["pop"]
    dt = _frame_step(times)
    rms_db = 20.0 * np.log10(np.maximum(_smooth(rms, _window_frames(0.05, dt)), 1e-5))
    crisp_feat = pass_a_from_arrays(times, crisp, periodicity, rms)
    scoop_feat = pass_a_from_arrays(times, scoop, periodicity, rms)
    lo, hi = _phrase_spans(times, rms, dt)[0]

    def best_pitch_score(features, f0_hz):
        cents, _ = _vibrato_analysis(_cents(features.raw_f0_hz), features.voiced_mask, dt)
        signals = [
            _boundary_signals(features, cents, lo, hi, idx, profile, dt, rms_db)
            for idx in range(lo + 2, hi - 1)
        ]
        pitch_signals = [s for s in signals if s is not None and s.pitch_change_cents >= 190.0]
        assert pitch_signals
        return max(s.score for s in pitch_signals), max(s.pitch_velocity_cents_per_sec for s in pitch_signals)

    crisp_score, crisp_vel = best_pitch_score(crisp_feat, crisp)
    scoop_score, scoop_vel = best_pitch_score(scoop_feat, scoop)
    assert crisp_score > scoop_score
    assert crisp_vel > scoop_vel


def test_repeated_same_pitch_syllables_split_on_rms_reattack() -> None:
    times = np.arange(0.0, 1.5, 0.01)
    f0 = np.full(len(times), 220.0)
    periodicity = np.full(len(times), 0.95)
    rms = np.full(len(times), 0.005)
    rms[(times >= 0.35) & (times < 0.62)] = 0.20
    rms[(times >= 0.72) & (times < 1.10)] = 0.20

    notes = segment_syllables(times, f0, periodicity, rms, profile="pop")

    assert len(notes) == 2
    assert [n.midi for n in notes] == [57, 57]
    assert notes[0].start_sec == pytest.approx(0.35, abs=0.02)
    assert notes[1].start_sec == pytest.approx(0.72, abs=0.02)


def test_note_times_remain_continuous_not_beat_quantized() -> None:
    times = np.arange(0.0, 1.5, 0.01)
    f0 = np.full(len(times), 220.0)
    periodicity = np.full(len(times), 0.95)
    rms = np.where((times >= 0.37) & (times < 0.94), 0.20, 0.005)

    notes = segment_syllables(times, f0, periodicity, rms, bpm=120.0, profile="pop")

    assert len(notes) == 1
    assert notes[0].start_sec == pytest.approx(0.37, abs=0.01)
    assert notes[0].start_sec != pytest.approx(0.25)
    assert notes[0].start_sec != pytest.approx(0.50)
