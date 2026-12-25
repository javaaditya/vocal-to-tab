import numpy as np
import pytest

from vocal_to_tab.core.gaps import (
    GapClass,
    GapClassifierConfig,
    apply_gap_classifier,
    classify_gap,
    gap_evidence,
)
from vocal_to_tab.models import NoteEvent


def _event(start: float, duration: float, midi: int = 60) -> NoteEvent:
    return NoteEvent(midi=midi, start_sec=start, duration_sec=duration, confidence=0.9)


def test_classify_legato_bridges_small_smooth_gap() -> None:
    times = np.arange(0.0, 1.0, 0.01)
    rms = np.full(len(times), 0.20)
    per = np.full(len(times), 0.95)
    rms[(times >= 0.40) & (times < 0.48)] = 0.18

    prev, nxt = _event(0.1, 0.30), _event(0.48, 0.30)
    assert classify_gap(prev, nxt, times, rms, per) is GapClass.LEGATO
    out, counts = apply_gap_classifier([prev, nxt], times, rms, per)
    assert len(out) == 1
    assert out[0].start_sec == 0.1
    assert out[0].duration_sec == pytest.approx(0.68)
    assert counts[GapClass.LEGATO] == 1


def test_classify_reattack_keeps_boundary_on_energy_onset() -> None:
    times = np.arange(0.0, 1.0, 0.01)
    rms = np.full(len(times), 0.10)
    per = np.full(len(times), 0.90)
    rms[(times >= 0.40) & (times < 0.46)] = 0.02
    rms[(times >= 0.46) & (times < 0.50)] = 0.14

    prev, nxt = _event(0.1, 0.30), _event(0.50, 0.30)
    assert classify_gap(prev, nxt, times, rms, per) is GapClass.REATTACK
    out, counts = apply_gap_classifier([prev, nxt], times, rms, per)
    assert len(out) == 2
    assert counts[GapClass.REATTACK] == 1


def test_classify_staccato_keeps_short_silence() -> None:
    times = np.arange(0.0, 1.0, 0.01)
    rms = np.full(len(times), 0.20)
    per = np.full(len(times), 0.90)
    rms[(times >= 0.40) & (times < 0.55)] = 0.005

    prev, nxt = _event(0.1, 0.30), _event(0.55, 0.30)
    assert classify_gap(prev, nxt, times, rms, per) is GapClass.STACCATO
    out, counts = apply_gap_classifier([prev, nxt], times, rms, per)
    assert len(out) == 2
    assert counts[GapClass.STACCATO] == 1


def test_classify_breath_on_low_periodicity_sustained_dip() -> None:
    times = np.arange(0.0, 1.5, 0.01)
    rms = np.full(len(times), 0.20)
    per = np.full(len(times), 0.90)
    gap = (times >= 0.40) & (times < 0.80)
    rms[gap] = 0.02
    per[gap] = 0.25

    prev, nxt = _event(0.1, 0.30), _event(0.80, 0.30)
    assert classify_gap(prev, nxt, times, rms, per) is GapClass.BREATH
    out, counts = apply_gap_classifier([prev, nxt], times, rms, per)
    assert len(out) == 2
    assert counts[GapClass.BREATH] == 1


def test_gap_evidence_reports_dip_db_and_low_periodicity_fraction() -> None:
    times = np.arange(0.0, 1.0, 0.01)
    rms = np.full(len(times), 0.20)
    per = np.full(len(times), 0.90)
    gap = (times >= 0.40) & (times <= 0.50)
    rms[gap] = 0.10
    per[gap] = 0.30

    ev = gap_evidence(0.10, times, rms, per, 0.40, 0.50, GapClassifierConfig())
    assert ev.dip_db == pytest.approx(-6.0206, abs=0.01)
    assert ev.low_periodicity_frac == pytest.approx(1.0)
