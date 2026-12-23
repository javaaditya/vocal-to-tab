from __future__ import annotations

import numpy as np
import pytest

from vocal_to_tab.audio import pitch


def test_estimate_tempo_uses_beat_track(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pitch.librosa, "load", lambda _path, **_kwargs: (np.zeros(22050), 22050))
    monkeypatch.setattr(pitch.librosa.beat, "beat_track", lambda **_kwargs: (np.array([92.0]), np.array([0])))

    assert pitch.estimate_tempo("dummy.wav") == pytest.approx(92.0)


@pytest.mark.parametrize("tempo", [0.0, -1.0, float("nan")])
def test_estimate_tempo_falls_back_on_nonpositive(monkeypatch: pytest.MonkeyPatch, tempo: float) -> None:
    monkeypatch.setattr(pitch.librosa, "load", lambda _path, **_kwargs: (np.zeros(22050), 22050))
    monkeypatch.setattr(pitch.librosa.beat, "beat_track", lambda **_kwargs: (np.array([tempo]), np.array([])))

    assert pitch.estimate_tempo("dummy.wav") == 120.0


def test_estimate_tempo_falls_back_on_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(**_kwargs: object) -> None:
        raise RuntimeError("beat tracking failed")

    monkeypatch.setattr(pitch.librosa, "load", lambda _path, **_kwargs: (np.zeros(22050), 22050))
    monkeypatch.setattr(pitch.librosa.beat, "beat_track", _fail)

    assert pitch.estimate_tempo("dummy.wav") == 120.0


@pytest.mark.parametrize(
    ("raw_bpm", "expected"),
    [(184.6, 92.3), (369.2, 92.3), (45.0, 90.0), (92.3, 92.3)],
)
def test_estimate_tempo_normalizes_octave_errors(
    monkeypatch: pytest.MonkeyPatch, raw_bpm: float, expected: float
) -> None:
    monkeypatch.setattr(pitch.librosa, "load", lambda _path, **_kwargs: (np.zeros(22050), 22050))
    monkeypatch.setattr(pitch.librosa.beat, "beat_track", lambda **_kwargs: (np.array([raw_bpm]), np.array([0])))

    assert pitch.estimate_tempo("dummy.wav") == pytest.approx(expected)


def test_normalize_bpm_invalid_falls_back() -> None:
    assert pitch.normalize_bpm(0.0) == 120.0
    assert pitch.normalize_bpm(float("nan")) == 120.0
