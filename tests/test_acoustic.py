import numpy as np
import pytest

from vocal_to_tab.core.acoustic import (
    AcousticFrameData,
    PassAFeatures,
    compute_pass_a_features,
    pass_a_from_arrays,
)


def test_pass_a_features_keep_raw_hz_and_build_continuous_signals() -> None:
    times = np.arange(0.0, 1.0, 0.01)
    f0 = np.full(len(times), 440.0)
    periodicity = np.full(len(times), 0.95)
    rms = np.full(len(times), 0.005)
    f0[50] = np.nan
    periodicity[50] = 0.10
    rms[80:] = 0.20

    features = pass_a_from_arrays(times, f0, periodicity, rms)

    assert isinstance(features, PassAFeatures)
    assert features.times.shape == times.shape
    assert features.raw_f0_hz[0] == 440.0  # never MIDI-rounded
    assert np.isnan(features.raw_f0_hz[50])
    assert features.smoothed_f0_hz[0] == pytest.approx(440.0)
    assert features.periodicity[0] == pytest.approx(0.95)
    assert features.rms[80] == pytest.approx(0.20)

    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-5))
    expected_onset = np.maximum(0.0, np.diff(rms_db, prepend=rms_db[0]))
    assert features.rms_onset_strength == pytest.approx(expected_onset)
    assert features.rms_onset_strength[0] == 0.0
    assert features.rms_onset_strength[80] > 10.0  # +12 dB in one frame

    # A 200-cent jump over one 10 ms frame is 20,000 cents/sec.
    assert features.pitch_velocity_cents_per_sec[0] == pytest.approx(0.0)
    assert features.pitch_velocity_cents_per_sec[50] == pytest.approx(0.0)
    assert features.voiced_mask[0]
    assert not features.voiced_mask[50]
    assert features.voiced_mask[80]

    # Smoothed f0 may be used for slope/offline display, not quantizing pitch.
    f0[60:] = 493.88  # B4, +200 cents
    stepped = compute_pass_a_features(
        AcousticFrameData.from_arrays(times, f0, periodicity, rms)
    )
    assert stepped.smoothed_f0_hz[65] == pytest.approx(493.88, abs=1.0)
    assert stepped.pitch_velocity_cents_per_sec[60] > 1000.0


def test_pass_a_features_handle_empty_input() -> None:
    empty = np.array([], dtype=float)
    features = pass_a_from_arrays(empty, empty, empty, empty)
    assert features.times.size == 0
    assert features.voiced_mask.size == 0
