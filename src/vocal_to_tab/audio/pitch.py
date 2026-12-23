from __future__ import annotations

import librosa
import numpy as np


def extract_pitch(
    audio_path: str,
    sr: int = 22050,
    hop_length: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y, sr = librosa.load(audio_path, sr=sr, mono=True)
    f0, _voiced_flag, voiced_probs = librosa.pyin(
        y,
        fmin=librosa.note_to_hz("E2"),
        fmax=librosa.note_to_hz("E6"),
        sr=sr,
        hop_length=hop_length,
    )
    times = librosa.times_like(f0, sr=sr, hop_length=hop_length)
    return times, f0, voiced_probs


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
