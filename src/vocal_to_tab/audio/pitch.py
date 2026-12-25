from __future__ import annotations

from pathlib import Path
from typing import Literal, overload

import librosa
import numpy as np

PitchBackend = Literal["pyin", "torchcrepe"]
CREPE_SAMPLE_RATE = 16000
CREPE_HOP_LENGTH = 160
CREPE_FMIN = 65.0
CREPE_FMAX = 1046.0


def preprocess_for_pyin(y: np.ndarray, mu: float = 4.0) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if y.size == 0:
        return y
    y = librosa.util.normalize(y)
    y = np.sign(y) * np.log1p(mu * np.abs(y)) / np.log1p(mu)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0:
        y = y / peak
    return y


def _frame_rms(y: np.ndarray, hop_length: int, n_frames: int) -> np.ndarray:
    rms = librosa.feature.rms(y=y, hop_length=hop_length, center=True)[0]
    if len(rms) < n_frames:
        rms = np.pad(rms, (0, n_frames - len(rms)), mode="edge")
    return rms[:n_frames]


def recover_soft_pitch_frames(
    f0_hz: np.ndarray,
    voiced_probs: np.ndarray,
    rms: np.ndarray,
    *,
    prob_floor: float = 0.35,
    rms_percentile: float = 20.0,
    min_rms_ratio: float = 1.05,
    neighbor_radius: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    f0 = np.asarray(f0_hz, dtype=float).copy()
    probs = np.asarray(voiced_probs, dtype=float).copy()
    energy = np.asarray(rms, dtype=float)
    n = min(len(f0), len(probs), len(energy))
    if n == 0:
        return f0, probs

    finite_rms = energy[np.isfinite(energy)]
    active = finite_rms[finite_rms > 0]
    if active.size == 0:
        return f0, probs
    noise_floor = float(np.percentile(active, rms_percentile))
    energy_gate = noise_floor * min_rms_ratio if noise_floor > 0 else 0.0

    voiced = np.isfinite(f0) & (f0 > 0) & np.isfinite(probs) & (probs >= prob_floor)
    for i in range(n):
        if voiced[i]:
            continue
        if not np.isfinite(energy[i]) or energy[i] < energy_gate:
            continue
        left = None
        right = None
        for j in range(i - 1, max(-1, i - neighbor_radius - 1), -1):
            if voiced[j]:
                left = j
                break
        for j in range(i + 1, min(n, i + neighbor_radius + 1)):
            if voiced[j]:
                right = j
                break
        if left is None and right is None:
            continue

        if left is not None and right is not None:
            span = right - left
            t = (i - left) / span if span else 0.0
            interp_f0 = float(f0[left] + t * (f0[right] - f0[left]))
            support = min(float(probs[left]), float(probs[right]))
        else:
            src = left if left is not None else right
            assert src is not None
            interp_f0 = float(f0[src])
            support = float(probs[src])

        if not np.isfinite(interp_f0) or interp_f0 <= 0:
            continue
        f0[i] = interp_f0
        probs[i] = max(float(probs[i]) if np.isfinite(probs[i]) else 0.0, min(0.55, support * 0.8))
    return f0, probs


def _extract_pitch_pyin(
    y: np.ndarray,
    sr: int,
    hop_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    y = preprocess_for_pyin(y)
    f0, _voiced_flag, voiced_probs = librosa.pyin(
        y,
        fmin=librosa.note_to_hz("E2"),
        fmax=librosa.note_to_hz("E6"),
        sr=sr,
        hop_length=hop_length,
    )
    times = librosa.times_like(f0, sr=sr, hop_length=hop_length)
    rms = _frame_rms(y, hop_length=hop_length, n_frames=len(f0))
    f0, voiced_probs = recover_soft_pitch_frames(f0, voiced_probs, rms)
    return times, f0, voiced_probs, rms


def _torchcrepe_predict(y_16k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import torch
    import torchcrepe

    audio = torch.tensor(np.asarray(y_16k, dtype=np.float32)[np.newaxis, :], dtype=torch.float32)
    f0, periodicity = torchcrepe.predict(
        audio,
        CREPE_SAMPLE_RATE,
        CREPE_HOP_LENGTH,
        fmin=CREPE_FMIN,
        fmax=CREPE_FMAX,
        model="full",
        batch_size=1024,
        device = ("xpu"
        if hasattr(torch, "xpu") and torch.xpu.is_available()
        else "cpu"),
        decoder=torchcrepe.decode.viterbi,
        return_periodicity=True,
        pad=True,
    )
    periodicity = torchcrepe.filter.median(periodicity, 3)
    f0 = f0.squeeze(0).detach().cpu().numpy().astype(float)
    periodicity = periodicity.squeeze(0).detach().cpu().numpy().astype(float)
    return f0, periodicity


def _extract_pitch_torchcrepe(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=float)
    if y.size == 0:
        empty = np.array([], dtype=float)
        return empty, empty.copy(), empty.copy(), empty.copy()
    y = librosa.util.normalize(y)
    if sr != CREPE_SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=CREPE_SAMPLE_RATE)
    f0, periodicity = _torchcrepe_predict(y)
    times = np.arange(len(f0), dtype=float) * (CREPE_HOP_LENGTH / float(CREPE_SAMPLE_RATE))
    rms = _frame_rms(y, hop_length=CREPE_HOP_LENGTH, n_frames=len(f0))
    return times, f0, periodicity, rms


@overload
def extract_pitch(
    audio_path: str,
    sr: int = 22050,
    hop_length: int = 512,
    *,
    backend: PitchBackend = "torchcrepe",
    pre_emphasis: bool = True,
    return_features: Literal[False] = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...


@overload
def extract_pitch(
    audio_path: str,
    sr: int = 22050,
    hop_length: int = 512,
    *,
    backend: PitchBackend = "torchcrepe",
    pre_emphasis: bool = True,
    return_features: Literal[True],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray | None]]: ...


def extract_pitch(
    audio_path: str,
    sr: int = 22050,
    hop_length: int = 512,
    *,
    backend: PitchBackend = "torchcrepe",
    pre_emphasis: bool = True,
    return_features: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray | None]]:
    y, sr = librosa.load(audio_path, sr=sr, mono=True)
    if backend == "torchcrepe":
        times, f0, voiced_probs, rms = _extract_pitch_torchcrepe(y, sr)
        features: dict[str, np.ndarray | None] = {"rms": rms, "periodicity": voiced_probs}
    elif backend == "pyin":
        if pre_emphasis:
            times, f0, voiced_probs, rms = _extract_pitch_pyin(y, sr=sr, hop_length=hop_length)
        else:
            f0, _voiced_flag, voiced_probs = librosa.pyin(
                y,
                fmin=librosa.note_to_hz("E2"),
                fmax=librosa.note_to_hz("E6"),
                sr=sr,
                hop_length=hop_length,
            )
            times = librosa.times_like(f0, sr=sr, hop_length=hop_length)
            rms = _frame_rms(y, hop_length=hop_length, n_frames=len(f0))
            f0, voiced_probs = recover_soft_pitch_frames(f0, voiced_probs, rms)
        features = {"rms": rms, "periodicity": None}
    else:
        raise ValueError(f"Unsupported pitch backend: {backend}")
    if return_features:
        return times, f0, voiced_probs, features
    return times, f0, voiced_probs


def cache_torchcrepe_features(
    audio_path: str,
    cache_path: str | Path,
    *,
    sr: int = 22050,
    max_duration_sec: float | None = None,
) -> Path:
    y, sr = librosa.load(audio_path, sr=sr, mono=True, duration=max_duration_sec)
    times, f0, periodicity, rms = _extract_pitch_torchcrepe(y, sr)
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, times=times, f0=f0, periodicity=periodicity, rms=rms)
    return path


def load_cached_features(
    cache_path: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray | None]]:
    with np.load(cache_path) as data:
        times = np.asarray(data["times"], dtype=float)
        f0 = np.asarray(data["f0"], dtype=float)
        periodicity = np.asarray(data["periodicity"], dtype=float)
        rms = np.asarray(data["rms"], dtype=float)
    return times, f0, periodicity, {"rms": rms, "periodicity": periodicity}


def normalize_bpm(bpm: float) -> float:
    if not np.isfinite(bpm) or bpm <= 0.0:
        return 120.0
    while bpm > 150.0:
        bpm /= 2.0
    while bpm < 60.0:
        bpm *= 2.0
    return bpm


def estimate_tempo(audio_path: str, sr: int = 22050, fallback_bpm: float = 120.0) -> float:
    try:
        y, _ = librosa.load(audio_path, sr=sr, mono=True)
        tempo, _beats = librosa.beat.beat_track(y=y, sr=sr)
        values = np.asarray(tempo, dtype=float).ravel()
        if values.size:
            bpm = float(values[0])
            if np.isfinite(bpm) and bpm > 0.0:
                return normalize_bpm(bpm)
    except Exception:
        pass
    return fallback_bpm
