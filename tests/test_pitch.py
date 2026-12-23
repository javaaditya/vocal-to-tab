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


def test_preprocess_for_pyin_normalizes_and_compresses() -> None:
    y = np.array([0.0, 0.01, -0.02, 0.5, -1.0], dtype=float)
    out = pitch.preprocess_for_pyin(y, mu=4.0)
    assert out.shape == y.shape
    assert np.max(np.abs(out)) == pytest.approx(1.0)
    loud_ratio = abs(float(out[3])) / abs(float(out[1]))
    raw_ratio = abs(float(y[3])) / abs(float(y[1]))
    assert loud_ratio < raw_ratio


def test_recover_soft_pitch_frames_interpolates_gap() -> None:
    f0 = np.array([440.0, np.nan, np.nan, 440.0, np.nan], dtype=float)
    probs = np.array([0.9, 0.05, 0.05, 0.9, 0.1], dtype=float)
    rms = np.array([0.2, 0.15, 0.14, 0.2, 0.01], dtype=float)

    fixed_f0, fixed_probs = pitch.recover_soft_pitch_frames(f0, probs, rms)

    assert np.allclose(fixed_f0[:4], 440.0)
    assert np.isnan(fixed_f0[4])
    assert fixed_probs[1] > 0.3
    assert fixed_probs[2] > 0.3
    assert fixed_probs[4] == pytest.approx(0.1)


def test_extract_pitch_pyin_backend_uses_pre_emphasis(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    def fake_load(_path: str, **_kwargs: object) -> tuple[np.ndarray, int]:
        return np.array([0.0, 0.1, -0.1, 0.2], dtype=float), 22050

    def fake_pyin(y: np.ndarray, **kwargs: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        seen["y"] = y
        seen["kwargs"] = kwargs
        f0 = np.array([np.nan, 440.0, np.nan, 440.0], dtype=float)
        voiced = np.array([False, True, False, True])
        probs = np.array([0.1, 0.9, 0.1, 0.9], dtype=float)
        return f0, voiced, probs

    monkeypatch.setattr(pitch.librosa, "load", fake_load)
    monkeypatch.setattr(pitch.librosa, "pyin", fake_pyin)
    monkeypatch.setattr(pitch.librosa, "times_like", lambda f0, **_kw: np.arange(len(f0), dtype=float) * 0.01)
    monkeypatch.setattr(pitch.librosa.feature, "rms", lambda **_kw: np.array([[0.2, 0.2, 0.2, 0.2]], dtype=float))

    times, f0, probs = pitch.extract_pitch("dummy.wav", backend="pyin", pre_emphasis=True)

    assert np.max(np.abs(seen["y"])) == pytest.approx(1.0)  # normalized/compressed
    assert len(times) == 4
    assert np.isfinite(f0[1])
    assert probs[1] > 0.8
    with pytest.raises(ValueError):
        pitch.extract_pitch("dummy.wav", backend="other")  # type: ignore[arg-type]


def test_extract_pitch_torchcrepe_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    def fake_load(_path: str, **_kwargs: object) -> tuple[np.ndarray, int]:
        return np.array([0.0, 0.1, -0.1, 0.2], dtype=float), 22050

    def fake_resample(y: np.ndarray, **kwargs: object) -> np.ndarray:
        seen["resample_kwargs"] = kwargs
        return np.repeat(np.asarray(y, dtype=float), 2)

    def fake_predict(y_16k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        seen["y_16k"] = np.asarray(y_16k, dtype=float)
        return np.array([440.0, 442.0, 441.0], dtype=float), np.array([0.2, 0.95, 0.9], dtype=float)

    monkeypatch.setattr(pitch.librosa, "load", fake_load)
    monkeypatch.setattr(pitch.librosa, "resample", fake_resample)
    monkeypatch.setattr(pitch, "_torchcrepe_predict", fake_predict)

    times, f0, probs = pitch.extract_pitch("dummy.wav", backend="torchcrepe")

    assert seen["resample_kwargs"] == {"orig_sr": 22050, "target_sr": 16000}
    assert len(seen["y_16k"]) == 8
    assert np.max(np.abs(seen["y_16k"])) == pytest.approx(1.0)
    assert np.allclose(times, np.array([0.0, 0.01, 0.02]))
    assert np.allclose(f0, np.array([440.0, 442.0, 441.0]))
    assert np.allclose(probs, np.array([0.2, 0.95, 0.9]))


def test_torchcrepe_predict_uses_full_model_viterbi(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    seen: dict[str, object] = {}

    class FakeTensor:
        def __init__(self, arr: np.ndarray):
            self.arr = np.asarray(arr, dtype=float)

        def squeeze(self, _axis: int) -> "FakeTensor":
            return FakeTensor(np.squeeze(self.arr, _axis))

        def detach(self) -> "FakeTensor":
            return self

        def cpu(self) -> "FakeTensor":
            return self

        def numpy(self) -> np.ndarray:
            return self.arr

        def astype(self, _dtype: object) -> np.ndarray:
            return self.arr

    fake_torch = types.ModuleType("torch")
    fake_torch.tensor = lambda x, dtype=None: FakeTensor(x)
    fake_torch.float32 = "float32"

    fake_torchcrepe = types.ModuleType("torchcrepe")
    fake_torchcrepe.decode = types.SimpleNamespace(viterbi=object())

    def fake_predict(audio: object, sr: int, hop: int, **kwargs: object) -> tuple[FakeTensor, FakeTensor]:
        seen["sr"] = sr
        seen["hop"] = hop
        seen["kwargs"] = kwargs
        return FakeTensor(np.array([[440.0, 441.0]])), FakeTensor(np.array([[0.8, 0.9]]))

    def fake_median(periodicity: FakeTensor, win: int) -> FakeTensor:
        seen["median_win"] = win
        return periodicity

    fake_torchcrepe.predict = fake_predict
    fake_torchcrepe.filter = types.SimpleNamespace(median=fake_median)

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torchcrepe", fake_torchcrepe)

    f0, periodicity = pitch._torchcrepe_predict(np.array([0.0, 0.1, -0.1], dtype=float))

    assert seen["sr"] == 16000
    assert seen["hop"] == 160
    assert seen["median_win"] == 3
    kwargs = seen["kwargs"]
    assert kwargs["model"] == "full"
    assert kwargs["fmin"] == 65.0
    assert kwargs["fmax"] == 1046.0
    assert kwargs["decoder"] is fake_torchcrepe.decode.viterbi
    assert kwargs["return_periodicity"] is True
    assert kwargs["device"] == "cpu"
    assert np.allclose(f0, np.array([440.0, 441.0]))
    assert np.allclose(periodicity, np.array([0.8, 0.9]))
