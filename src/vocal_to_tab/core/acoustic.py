"""Pass A: frame-level acoustic features derived directly from raw cached arrays.

No MIDI rounding happens here; all pitch quantities stay in continuous Hz / cents
so that Pass B can distinguish slow scoops, melismas, and periodic vibrato.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RMS_EPS = 1e-5
DEFAULT_MEDIAN_WINDOW = 5
DEFAULT_VOICED_PERIODICITY = 0.55


@dataclass(frozen=True, slots=True)
class AcousticFrameData:
    """Raw arrays from a cached ``.npz`` (or ``extract_pitch``), unquantized."""

    times: np.ndarray
    f0_hz: np.ndarray
    periodicity: np.ndarray
    rms: np.ndarray

    @classmethod
    def from_arrays(
        cls,
        times: np.ndarray,
        f0_hz: np.ndarray,
        periodicity: np.ndarray,
        rms: np.ndarray,
    ) -> AcousticFrameData:
        t = np.asarray(times, dtype=float)
        f = np.asarray(f0_hz, dtype=float)
        p = np.asarray(periodicity, dtype=float)
        r = np.asarray(rms, dtype=float)
        n = min(len(t), len(f), len(p), len(r))
        return cls(t[:n], f[:n], p[:n], r[:n])


@dataclass(frozen=True, slots=True)
class PassAFeatures:
    """Continuous acoustic signals consumed by the Pass B boundary detector."""

    times: np.ndarray
    raw_f0_hz: np.ndarray
    smoothed_f0_hz: np.ndarray  # slope / display only, never MIDI-rounded
    periodicity: np.ndarray
    rms: np.ndarray
    rms_onset_strength: np.ndarray  # positive RMS derivative, dB / frame
    pitch_velocity_cents_per_sec: np.ndarray  # delta cents / delta t
    voiced_mask: np.ndarray


def _frame_step(times: np.ndarray) -> float:
    diffs = np.diff(times)
    positive = diffs[diffs > 0]
    return float(np.median(positive)) if positive.size else 0.01


def _rolling_median(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or values.size <= 1:
        return values.copy()
    window = min(window, values.size if values.size % 2 else values.size - 1)
    pad = window // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    view = np.lib.stride_tricks.sliding_window_view(padded, window)
    return np.median(view, axis=1)


def _smooth_f0(raw_f0: np.ndarray, window: int) -> np.ndarray:
    """Median-filter positive f0 frames while leaving unvoiced frames NaN."""
    valid = np.isfinite(raw_f0) & (raw_f0 > 0)
    out = np.full(raw_f0.shape, np.nan, dtype=float)
    if not np.any(valid):
        return out
    idx = np.flatnonzero(valid)
    filled = np.interp(np.arange(raw_f0.size), idx, raw_f0[idx])
    smoothed = _rolling_median(filled, window)
    out[valid] = smoothed[valid]
    return out


def _rms_gate(rms: np.ndarray, noise_percentile: float = 20.0, factor: float = 2.5) -> float:
    """Energy gate relative to the quiet baseline, capped for high-duty audio."""
    positive = rms[np.isfinite(rms) & (rms > 0)]
    if positive.size == 0:
        return 0.0
    peak = float(np.max(rms))
    return min(
        max(float(np.percentile(positive, noise_percentile)) * factor, peak * 0.02),
        peak * 0.25,
    )


def compute_pass_a_features(
    data: AcousticFrameData,
    *,
    median_window: int = DEFAULT_MEDIAN_WINDOW,
    voiced_periodicity: float = DEFAULT_VOICED_PERIODICITY,
) -> PassAFeatures:
    """Compute the continuous Pass A feature frame stack from raw acoustic data."""
    times, raw_f0, periodicity, rms = (
        np.asarray(data.times, dtype=float),
        np.asarray(data.f0_hz, dtype=float),
        np.asarray(data.periodicity, dtype=float),
        np.asarray(data.rms, dtype=float),
    )
    n = min(len(times), len(raw_f0), len(periodicity), len(rms))
    if n == 0:
        empty = np.array([], dtype=float)
        return PassAFeatures(empty, empty.copy(), empty.copy(), empty.copy(), empty.copy(),
                             empty.copy(), empty.copy(), np.array([], dtype=bool))
    times, raw_f0, periodicity, rms = times[:n], raw_f0[:n], periodicity[:n], rms[:n]
    raw_f0 = np.where(np.isfinite(raw_f0) & (raw_f0 > 0), raw_f0, np.nan)
    smoothed_f0 = _smooth_f0(raw_f0, median_window)
    rms = np.nan_to_num(rms, nan=0.0)
    per = np.nan_to_num(periodicity, nan=0.0)

    rms_db = 20.0 * np.log10(np.maximum(rms, RMS_EPS))
    rms_onset_strength = np.maximum(0.0, np.diff(rms_db, prepend=rms_db[0]))

    dt = _frame_step(times)
    cents = 1200.0 * np.log2(smoothed_f0 / 440.0)
    delta_cents = np.diff(cents, prepend=cents[0])
    delta_t = np.diff(times, prepend=times[0] if times.size else 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        pitch_velocity = np.where(
            np.isfinite(delta_cents) & (delta_t > 0),
            delta_cents / np.maximum(delta_t, dt),
            0.0,
        )

    gate = _rms_gate(rms)
    voiced_mask = (
        np.isfinite(raw_f0)
        & (raw_f0 > 0)
        & np.isfinite(periodicity)
        & (per >= voiced_periodicity)
        & ((rms >= gate) | ((per >= 0.85) & (rms >= RMS_EPS)))
    )
    return PassAFeatures(
        times=times,
        raw_f0_hz=raw_f0,
        smoothed_f0_hz=smoothed_f0,
        periodicity=per,
        rms=rms,
        rms_onset_strength=rms_onset_strength,
        pitch_velocity_cents_per_sec=pitch_velocity,
        voiced_mask=voiced_mask,
    )


def pass_a_from_arrays(
    times: np.ndarray,
    f0_hz: np.ndarray,
    periodicity: np.ndarray,
    rms: np.ndarray,
    **kwargs: float | int,
) -> PassAFeatures:
    """Convenience wrapper around :func:`compute_pass_a_features`."""
    return compute_pass_a_features(
        AcousticFrameData.from_arrays(times, f0_hz, periodicity, rms), **kwargs
    )
