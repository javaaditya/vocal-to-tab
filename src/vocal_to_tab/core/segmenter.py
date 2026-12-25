from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from vocal_to_tab.core.gaps import GapClass, GapClassifierConfig, apply_gap_classifier
from vocal_to_tab.models import Articulation, NoteEvent

RMS_NOISE_PERCENTILE = 20.0
RMS_ACTIVE_FACTOR = 2.5
RMS_ACTIVE_FLOOR_FRACTION = 0.03
PHRASE_MIN_ACTIVE_SEC = 0.12
PHRASE_GAP_MIN_SEC = 0.25
SYLLABLE_MIN_GAP_SEC = 0.14
SYLLABLE_RMS_SMOOTH_SEC = 0.05
SYLLABLE_LOOKBACK_SEC = 0.10
SYLLABLE_DIP_RATIO = 0.58
SYLLABLE_BREAK_DIP_RATIO = 0.35
SYLLABLE_MIN_DIP_SEC = 0.04
SYLLABLE_ATTACK_RATIO = 1.35
SYLLABLE_PITCH_JUMP_SEMITONES = 2.0
SYLLABLE_PITCH_WINDOW_SEC = 0.06
CORE_PERIODICITY_FACTOR = 0.90
CORE_MIN_PERIODICITY = 0.70
CORE_TRIM_FRACTION = 0.20
CORE_CONSISTENCY_SEMITONES = 3.0


@dataclass(frozen=True, slots=True)
class AcousticStats:
    """Simple frame-derived song statistics used to select a sensitivity profile."""

    rms_onset_rate_per_sec: float
    voiced_frame_ratio: float
    median_voiced_segment_sec: float
    bpm: float


@dataclass(frozen=True, slots=True)
class SensitivityProfile:
    """Onset/pitch-jump sensitivity thresholds; gap classification stays in GapClassifierConfig."""

    name: str
    min_gap_sec: float
    dip_ratio: float
    attack_ratio: float
    pitch_jump_semitones: float
    pitch_window_sec: float
    core_min_periodicity: float


PROFILES: dict[str, SensitivityProfile] = {
    "ballad": SensitivityProfile("ballad", 0.18, 0.50, 1.50, 2.5, 0.08, 0.70),
    "pop": SensitivityProfile("pop", SYLLABLE_MIN_GAP_SEC, SYLLABLE_DIP_RATIO,
                              SYLLABLE_ATTACK_RATIO, SYLLABLE_PITCH_JUMP_SEMITONES,
                              SYLLABLE_PITCH_WINDOW_SEC, CORE_MIN_PERIODICITY),
    "dense": SensitivityProfile("dense", 0.10, 0.68, 1.22, 1.5, 0.045, 0.65),
}

AUTO_VOICED_PERIODICITY = 0.55
AUTO_DENSE_ONSET_RATE = 2.4
AUTO_DENSE_BPM = 130.0
AUTO_DENSE_MEDIAN_VOICED_SEC = 0.10
AUTO_DENSE_FAST_MEDIAN_VOICED_SEC = 0.20
AUTO_BALLAD_ONSET_RATE = 1.5
AUTO_BALLAD_BPM = 100.0
AUTO_BALLAD_MEDIAN_VOICED_SEC = 0.22


def _frame_step(times: np.ndarray) -> float:
    diffs = np.diff(times)
    positive = diffs[diffs > 0]
    return float(np.median(positive)) if positive.size else 0.01


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or values.size <= 1:
        return values.copy()
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(values, kernel, mode="same")


def _phrase_spans(times: np.ndarray, rms: np.ndarray, frame_step: float) -> list[tuple[int, int]]:
    positive = rms[np.isfinite(rms) & (rms > 0)]
    if positive.size == 0 or times.size == 0:
        return []
    noise_floor = float(np.percentile(positive, RMS_NOISE_PERCENTILE))
    peak = float(np.max(rms))
    gate = max(noise_floor * RMS_ACTIVE_FACTOR, peak * RMS_ACTIVE_FLOOR_FRACTION)
    active = np.isfinite(rms) & (rms >= gate)

    spans: list[tuple[int, int]] = []
    start: int | None = None
    for idx, is_active in enumerate(active):
        if is_active and start is None:
            start = idx
        elif not is_active and start is not None:
            spans.append((start, idx))
            start = None
    if start is not None:
        spans.append((start, len(active)))

    merged: list[tuple[int, int]] = []
    gap_frames = int(round(PHRASE_GAP_MIN_SEC / frame_step)) if frame_step > 0 else 0
    for lo, hi in spans:
        if merged and lo - merged[-1][1] <= gap_frames:
            merged[-1] = (merged[-1][0], hi)
        else:
            merged.append((lo, hi))
    min_frames = max(1, int(round(PHRASE_MIN_ACTIVE_SEC / frame_step))) if frame_step > 0 else 1
    return [(lo, hi) for lo, hi in merged if hi - lo >= min_frames]


def _contiguous_midis(f0: np.ndarray, lo: int, hi: int) -> np.ndarray:
    seg = f0[lo:hi]
    valid = seg[np.isfinite(seg) & (seg > 0)]
    if valid.size == 0:
        return np.array([], dtype=float)
    return 69.0 + 12.0 * np.log2(valid / 440.0)


def _syllable_onsets(
    times: np.ndarray,
    f0: np.ndarray,
    periodicity: np.ndarray,
    smooth_rms: np.ndarray,
    lo: int,
    hi: int,
    frame_step: float,
    profile: SensitivityProfile,
) -> list[int]:
    onsets = [lo]
    min_frames = max(1, int(round(profile.min_gap_sec / frame_step))) if frame_step > 0 else 1
    lookback = max(1, int(round(SYLLABLE_LOOKBACK_SEC / frame_step))) if frame_step > 0 else 1
    pitch_win = max(1, int(round(profile.pitch_window_sec / frame_step))) if frame_step > 0 else 1
    for idx in range(lo + min_frames, hi):
        if idx - onsets[-1] < min_frames:
            continue
        before = max(lo, idx - lookback)
        local_min = float(np.min(smooth_rms[before:idx]))
        current = float(smooth_rms[idx])
        attack = (
            current >= profile.attack_ratio * local_min
            and local_min <= profile.dip_ratio * current
            and current > 0.0
        )
        left = max(lo, idx - pitch_win)
        right = min(hi, idx + pitch_win)
        left_midis = _contiguous_midis(f0, left, idx)
        right_midis = _contiguous_midis(f0, idx, right)
        pitch_jump = False
        if left_midis.size and right_midis.size:
            left_per = float(np.median(periodicity[left:idx]))
            right_per = float(np.median(periodicity[idx:right]))
            if left_per >= profile.core_min_periodicity and right_per >= profile.core_min_periodicity:
                pitch_jump = (
                    abs(float(np.median(right_midis)) - float(np.median(left_midis)))
                    >= profile.pitch_jump_semitones
                )
        if attack or pitch_jump:
            onsets.append(idx)
    return onsets


def _syllable_core_midi(
    f0: np.ndarray,
    periodicity: np.ndarray,
    lo: int,
    hi: int,
    profile: SensitivityProfile,
) -> tuple[int, float]:
    seg_f0 = f0[lo:hi]
    seg_per = periodicity[lo:hi]
    valid = np.isfinite(seg_f0) & (seg_f0 > 0) & np.isfinite(seg_per)
    if not np.any(valid):
        return 60, 0.0
    per_max = float(np.max(seg_per[valid]))
    per_gate = max(profile.core_min_periodicity, CORE_PERIODICITY_FACTOR * per_max)
    core = valid & (seg_per >= per_gate)
    length = hi - lo
    trim = int(round(length * CORE_TRIM_FRACTION))
    if length - 2 * trim >= 3:
        center = np.zeros(length, dtype=bool)
        center[trim : length - trim] = True
        core &= center
    if not np.any(core):
        core = valid
    midis = 69.0 + 12.0 * np.log2(seg_f0[core] / 440.0)
    center = float(np.median(midis))
    consistent = np.abs(midis - center) <= CORE_CONSISTENCY_SEMITONES
    if np.any(consistent):
        midis = midis[consistent]
        core_per = seg_per[core][consistent]
    else:
        core_per = seg_per[core]
    return int(round(float(np.median(midis)))), float(np.median(core_per))


def _note_end_idx(
    smooth_rms: np.ndarray,
    start_idx: int,
    end_idx: int,
    frame_step: float,
) -> int:
    """Trim trailing energy decay so inter-note gaps reflect real acoustic dips."""
    seg = smooth_rms[start_idx:end_idx]
    if seg.size <= 1:
        return end_idx
    peak = float(np.max(seg))
    if peak <= 0.0:
        return end_idx
    floor = SYLLABLE_BREAK_DIP_RATIO * peak
    low = np.flatnonzero(seg < floor)
    if low.size == 0:
        return end_idx
    last_high = int(np.max(np.flatnonzero(seg >= floor)))
    candidate = last_high + 1
    # Only split on a sustained dip, not a momentary decay within a legato note.
    min_dip_frames = max(1, int(round(SYLLABLE_MIN_DIP_SEC / frame_step))) if frame_step > 0 else 1
    if end_idx - candidate < min_dip_frames:
        return end_idx
    # Guarantee the note keeps at least half of its span.
    return max(start_idx + 1, start_idx + seg.size // 2, candidate)


def analyze_acoustic_stats(
    times: np.ndarray,
    f0_hz: np.ndarray,
    periodicity: np.ndarray,
    rms: np.ndarray,
    *,
    bpm: float,
) -> AcousticStats:
    """Derive onset rate, voiced ratio, and median voiced segment length from cached frames."""
    t = np.asarray(times, dtype=float)
    f = np.asarray(f0_hz, dtype=float)
    p = np.nan_to_num(np.asarray(periodicity, dtype=float), nan=0.0)
    r = np.nan_to_num(np.asarray(rms, dtype=float), nan=0.0)
    n = min(len(t), len(f), len(p), len(r))
    if n == 0:
        return AcousticStats(0.0, 0.0, 0.0, bpm)
    t, f, p, r = t[:n], f[:n], p[:n], r[:n]
    frame_step = _frame_step(t)
    positive = r[np.isfinite(r) & (r > 0)]
    if positive.size == 0:
        return AcousticStats(0.0, 0.0, 0.0, bpm)
    gate = max(float(np.percentile(positive, RMS_NOISE_PERCENTILE)) * RMS_ACTIVE_FACTOR,
               float(np.max(r)) * RMS_ACTIVE_FLOOR_FRACTION)
    active = np.isfinite(r) & (r >= gate)
    voiced = active & np.isfinite(f) & (f > 0) & (p >= AUTO_VOICED_PERIODICITY)
    duration = max(float(t[-1] - t[0]), frame_step)
    active_sec = float(np.sum(active)) * frame_step

    smooth_frames = max(1, int(round(SYLLABLE_RMS_SMOOTH_SEC / frame_step))) if frame_step > 0 else 1
    smooth = _smooth(r, smooth_frames)
    lookback = max(1, int(round(SYLLABLE_LOOKBACK_SEC / frame_step))) if frame_step > 0 else 1
    min_frames = max(1, int(round(SYLLABLE_MIN_GAP_SEC / frame_step))) if frame_step > 0 else 1
    onsets = 0
    last = -min_frames
    for idx in range(min_frames, n):
        if not active[idx] or idx - last < min_frames:
            continue
        before = max(0, idx - lookback)
        local_min = float(np.min(smooth[before:idx]))
        current = float(smooth[idx])
        if current > 0 and current >= SYLLABLE_ATTACK_RATIO * local_min and local_min <= SYLLABLE_DIP_RATIO * current:
            onsets += 1
            last = idx

    spans: list[float] = []
    start: int | None = None
    for idx, is_voiced in enumerate(voiced):
        if is_voiced and start is None:
            start = idx
        elif not is_voiced and start is not None:
            spans.append((idx - start) * frame_step)
            start = None
    if start is not None:
        spans.append((n - start) * frame_step)
    median_voiced = float(np.median(spans)) if spans else 0.0
    return AcousticStats(
        rms_onset_rate_per_sec=onsets / max(active_sec, 0.1),
        voiced_frame_ratio=float(np.mean(voiced)),
        median_voiced_segment_sec=median_voiced,
        bpm=bpm,
    )


def select_profile(stats: AcousticStats, override: str = "auto") -> SensitivityProfile:
    """Pick a sensitivity profile from acoustic stats, or use an explicit override."""
    if override != "auto":
        return PROFILES[override]
    dense = (
        stats.rms_onset_rate_per_sec >= AUTO_DENSE_ONSET_RATE
        or (stats.bpm >= AUTO_DENSE_BPM and 0.0 < stats.median_voiced_segment_sec <= AUTO_DENSE_FAST_MEDIAN_VOICED_SEC)
        or (0.0 < stats.median_voiced_segment_sec <= AUTO_DENSE_MEDIAN_VOICED_SEC)
    )
    ballad = (
        stats.rms_onset_rate_per_sec <= AUTO_BALLAD_ONSET_RATE
        and stats.median_voiced_segment_sec >= AUTO_BALLAD_MEDIAN_VOICED_SEC
        and stats.bpm <= AUTO_BALLAD_BPM
    )
    return PROFILES["dense"] if dense else (PROFILES["ballad"] if ballad else PROFILES["pop"])


def segment_syllables(
    times: np.ndarray,
    f0_hz: np.ndarray,
    periodicity: np.ndarray,
    rms: np.ndarray | None,
    *,
    bpm: float | None = None,
    first_beat: float = 0.0,
    profile: str | SensitivityProfile = "pop",
    gap_config: GapClassifierConfig = GapClassifierConfig(),
    return_gap_counts: bool = False,
) -> list[NoteEvent] | tuple[list[NoteEvent], Counter[GapClass]]:
    """Segment monophonic notes with continuous times; quantize only at export.

    `bpm` and `first_beat` are accepted for CLI compatibility but are unused inside
    the core pipeline. Pass `return_gap_counts=True` to also get the gap-class counts.
    """
    times = np.asarray(times, dtype=float)
    f0 = np.asarray(f0_hz, dtype=float)
    per = np.asarray(periodicity, dtype=float)
    n = min(len(times), len(f0), len(per))
    if rms is None or n == 0:
        return ([], Counter()) if return_gap_counts else []
    times, f0, per, rms = times[:n], f0[:n], per[:n], np.asarray(rms[:n], dtype=float)
    if not np.any(np.isfinite(rms) & (rms > 0)):
        return ([], Counter()) if return_gap_counts else []
    selected = profile if isinstance(profile, SensitivityProfile) else PROFILES[profile]
    frame_step = _frame_step(times)
    smooth_frames = max(1, int(round(SYLLABLE_RMS_SMOOTH_SEC / frame_step))) if frame_step > 0 else 1
    smooth_rms = _smooth(np.nan_to_num(rms, nan=0.0), smooth_frames)

    notes: list[NoteEvent] = []
    for lo, hi in _phrase_spans(times, rms, frame_step):
        onsets = _syllable_onsets(times, f0, per, smooth_rms, lo, hi, frame_step, selected)
        for pos, start_idx in enumerate(onsets):
            end_idx = onsets[pos + 1] if pos + 1 < len(onsets) else hi
            midi, confidence = _syllable_core_midi(f0, per, start_idx, end_idx, selected)
            start_sec = float(times[start_idx])
            end_sec = float(times[min(_note_end_idx(smooth_rms, start_idx, end_idx, frame_step), n - 1)])
            duration = max(0.0, end_sec - start_sec)
            notes.append(
                NoteEvent(
                    midi=midi,
                    start_sec=start_sec,
                    duration_sec=duration,
                    confidence=confidence,
                    articulation=Articulation.NONE,
                )
            )
    notes, counts = apply_gap_classifier(notes, times, rms, per, gap_config)
    return (notes, counts) if return_gap_counts else notes
