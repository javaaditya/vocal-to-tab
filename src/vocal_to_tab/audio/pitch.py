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
