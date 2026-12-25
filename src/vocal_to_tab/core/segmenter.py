"""Pass B: multi-signal boundary detection on top of continuous Pass A features.

The syllable path never rounds pitch to MIDI until a note's stable pitch center
is measured, and never quantizes times: ``start_sec`` / ``duration_sec`` stay
continuous and beat-grid quantization happens only at export.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import log10

import numpy as np

from vocal_to_tab.core.acoustic import (
    AcousticFrameData,
    PassAFeatures,
    RMS_EPS,
    _rolling_median,
    compute_pass_a_features,
    pass_a_from_arrays,
)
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

# Pass B multi-signal constants (continuous cents / dB, never MIDI steps).
PASS_B_PRE_WINDOW_SEC = 0.06
PASS_B_POST_WINDOW_SEC = 0.07
PASS_B_HOLD_WINDOW_SEC = 0.16
PASS_B_TRANSITION_MAX_SEC = 0.12
PASS_B_MAX_STABILITY_CENTS = 70.0
PASS_B_MIN_STABILITY_CENTS = 55.0
PASS_B_MIN_SEGMENT_SEC = 0.10
PASS_B_PITCH_TOLERANCE_CENTS = 10.0
PASS_B_VIBRATO_FREQ_MIN_HZ = 4.0
PASS_B_VIBRATO_FREQ_MAX_HZ = 8.5
PASS_B_VIBRATO_AMP_MIN_CENTS = 10.0
PASS_B_VIBRATO_AMP_MAX_CENTS = 90.0
PASS_B_VIBRATO_TREND_SEC = 0.29
PASS_B_VIBRATO_WINDOW_SEC = 0.45
PASS_B_VIBRATO_MIN_COVERAGE = 0.75
PASS_B_VIBRATO_MIN_CYCLES = 2.0
PASS_B_VIBRATO_REGULARITY = 0.45
PASS_B_VIBRATO_MAX_DRIFT_CENTS = 60.0
PASS_B_VIBRATO_NOTE_FRACTION = 0.45
PASS_B_MELISMA_PLATEAU_SEC = 0.12
PASS_B_MELISMA_STABILITY_CENTS = 60.0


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


@dataclass(frozen=True, slots=True)
class BoundarySignals:
    """Multi-signal acoustic evidence for a candidate note boundary."""

    idx: int
    pitch_change_cents: float
    pitch_velocity_cents_per_sec: float
    post_stability_cents: float
    rms_dip_db: float
    rms_attack_db: float
    voicing_confidence: float
    score: float


def _frame_step(times: np.ndarray) -> float:
    diffs = np.diff(times)
    positive = diffs[diffs > 0]
    return float(np.median(positive)) if positive.size else 0.01


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or values.size <= 1:
        return values.copy()
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(values, kernel, mode="same")


def _window_frames(sec: float, frame_step: float) -> int:
    return max(1, int(round(sec / frame_step))) if frame_step > 0 else 1


def _cents(f0_hz: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.isfinite(f0_hz) & (f0_hz > 0), 1200.0 * np.log2(f0_hz / 440.0), np.nan)


def _phrase_spans(times: np.ndarray, rms: np.ndarray, frame_step: float) -> list[tuple[int, int]]:
    positive = rms[np.isfinite(rms) & (rms > 0)]
    if positive.size == 0 or times.size == 0:
        return []
    noise_floor = float(np.percentile(positive, RMS_NOISE_PERCENTILE))
    peak = float(np.max(rms))
    gate = min(max(noise_floor * RMS_ACTIVE_FACTOR, peak * RMS_ACTIVE_FLOOR_FRACTION), peak * 0.5)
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
    gap_frames = _window_frames(PHRASE_GAP_MIN_SEC, frame_step)
    for lo, hi in spans:
        if merged and lo - merged[-1][1] <= gap_frames:
            merged[-1] = (merged[-1][0], hi)
        else:
            merged.append((lo, hi))
    min_frames = _window_frames(PHRASE_MIN_ACTIVE_SEC, frame_step)
    return [(lo, hi) for lo, hi in merged if hi - lo >= min_frames]


def _confident_cents(
    cents: np.ndarray,
    voiced: np.ndarray,
    periodicity: np.ndarray,
    lo: int,
    hi: int,
    min_periodicity: float,
) -> np.ndarray:
    """Continuous cents of high-confidence voiced frames in ``[lo, hi)``."""
    sel = voiced[lo:hi] & np.isfinite(cents[lo:hi]) & (periodicity[lo:hi] >= min_periodicity)
    return cents[lo:hi][sel]


def _mad(values: np.ndarray) -> float:
    if values.size == 0:
        return float("inf")
    center = float(np.median(values))
    return float(np.median(np.abs(values - center)))


def _glide_start_idx(
    cents: np.ndarray,
    voiced: np.ndarray,
    lo: int,
    idx: int,
    frame_step: float,
    max_sec: float = 0.50,
) -> int:
    """Find where the pitch movement leading into ``idx`` left its stable plateau."""
    limit = max(lo, idx - _window_frames(max_sec, frame_step))
    start = idx
    for j in range(idx - 1, limit - 1, -1):
        if not (voiced[j] and voiced[j + 1] and np.isfinite(cents[j]) and np.isfinite(cents[j + 1])):
            break
        if abs(cents[j] - cents[j + 1]) < 2.0:
            break
        start = j
    return start


def _vibrato_analysis(
    cents: np.ndarray,
    voiced: np.ndarray,
    frame_step: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Separate periodic vibrato from melodic movement.

    Returns ``(vibrato_detrended_cents, is_vibrato_frame)``: the mean pitch
    trend replaces raw cents only on frames that show sustained periodic
    oscillation around a stable mean, so vibrato never triggers note splits.
    """
    n = cents.size
    vib = np.zeros(n, dtype=bool)
    valid = voiced & np.isfinite(cents)
    if n < 5 or int(np.sum(valid)) < 5:
        return cents.copy(), vib

    idx = np.flatnonzero(valid)
    filled = np.interp(np.arange(n), idx, cents[idx])
    trend_win = max(3, _window_frames(PASS_B_VIBRATO_TREND_SEC, frame_step) | 1)
    trend = _rolling_median(filled, trend_win)
    residual = cents - trend

    win = max(3, _window_frames(PASS_B_VIBRATO_WINDOW_SEC, frame_step))
    stride = max(1, win // 6)
    duration = (win - 1) * frame_step
    for start in range(0, n - win + 1, stride):
        sl = slice(start, start + win)
        mask = valid[sl] & np.isfinite(residual[sl])
        if float(np.mean(mask)) < PASS_B_VIBRATO_MIN_COVERAGE:
            continue
        r = residual[sl][mask]
        signs = np.sign(r)
        crossings = int(np.sum((signs[1:] * signs[:-1]) < 0))
        freq = crossings / (2.0 * duration)
        if freq * duration < PASS_B_VIBRATO_MIN_CYCLES:
            continue
        if not (PASS_B_VIBRATO_FREQ_MIN_HZ <= freq <= PASS_B_VIBRATO_FREQ_MAX_HZ):
            continue
        # Regularity: a periodic oscillation correlates positively after one
        # cycle and negatively after half a cycle; random wobble does not.
        r_full = np.nan_to_num(residual[sl], nan=0.0)
        lag_full = max(1, int(round(1.0 / (freq * frame_step))))
        lag_half = max(1, int(round(0.5 / (freq * frame_step))))
        denom = float(np.dot(r_full, r_full))
        if denom <= 0.0:
            continue
        ac_full = float(np.dot(r_full[:-lag_full], r_full[lag_full:])) / denom
        ac_half = float(np.dot(r_full[:-lag_half], r_full[lag_half:])) / denom
        if ac_full - ac_half < PASS_B_VIBRATO_REGULARITY:
            continue
        amp = 0.5 * (float(np.percentile(r, 90)) - float(np.percentile(r, 10)))
        if not (PASS_B_VIBRATO_AMP_MIN_CENTS <= amp <= PASS_B_VIBRATO_AMP_MAX_CENTS):
            continue
        t = trend[sl][mask]
        if float(np.percentile(t, 90) - np.percentile(t, 10)) > PASS_B_VIBRATO_MAX_DRIFT_CENTS:
            continue
        vib[sl] |= mask
    detrended = np.where(vib, trend, cents)
    return detrended, vib


def _boundary_signals(
    features: PassAFeatures,
    cents: np.ndarray,
    lo: int,
    hi: int,
    idx: int,
    profile: SensitivityProfile,
    frame_step: float,
    rms_db: np.ndarray,
) -> BoundarySignals | None:
    """Score a candidate boundary using pitch magnitude, velocity, stability,
    RMS dip/re-attack, and voicing confidence."""
    voiced = features.voiced_mask
    per = features.periodicity
    gate = profile.core_min_periodicity
    pre_w = _window_frames(profile.pitch_window_sec, frame_step)
    post_w = _window_frames(PASS_B_POST_WINDOW_SEC, frame_step)
    hold_w = _window_frames(PASS_B_HOLD_WINDOW_SEC, frame_step)

    # Compare stable pitch plateaus on either side of the entire transition
    # (including a multi-frame scoop or slide), not just the last pre_w frames.
    glide_start = _glide_start_idx(cents, voiced, lo, idx, frame_step)
    pre_end = max(lo + 1, glide_start)
    pre_vals = _confident_cents(cents, voiced, per, max(lo, pre_end - pre_w), pre_end, gate)
    post_vals = _confident_cents(cents, voiced, per, idx, min(hi, idx + post_w), gate)
    if pre_vals.size < 2 or post_vals.size < 2:
        return None
    pre_med = float(np.median(pre_vals))
    post_med = float(np.median(post_vals))
    pitch_change = abs(post_med - pre_med)
    pitch_req = profile.pitch_jump_semitones * 100.0 - PASS_B_PITCH_TOLERANCE_CENTS

    # Post-transition stability measured over a longer hold window; a genuine
    # note change settles near its new pitch rather than continuing to wobble.
    hold_vals = _confident_cents(cents, voiced, per, idx, min(hi, idx + hold_w), gate)
    if hold_vals.size >= 2:
        near = hold_vals[np.abs(hold_vals - post_med) <= PASS_B_MIN_STABILITY_CENTS]
        post_stability = _mad(near if near.size >= 2 else hold_vals)
        pre_stability = _mad(pre_vals)
    else:
        post_stability, pre_stability = _mad(post_vals), _mad(pre_vals)

    # Transition crispness: distance between the end of the pre pitch plateau
    # and the start of the post pitch plateau. Slow scoops score lower than
    # crisp steps, but both can delimit distinct stable pitches.
    span_hi = min(hi, idx + _window_frames(PASS_B_TRANSITION_MAX_SEC * 2, frame_step))
    post_plateau = idx
    for j in range(idx, span_hi):
        c = cents[j]
        if voiced[j] and np.isfinite(c) and abs(c - post_med) <= PASS_B_MIN_STABILITY_CENTS:
            post_plateau = j
            break
    transition_sec = max(0.0, (post_plateau - glide_start) * frame_step)
    crispness = 1.0 / (1.0 + transition_sec / 0.06)

    # RMS dip *before* idx followed by a re-attack at idx; detects repeated
    # same-pitch syllables that carry no pitch-change evidence. Taking the dip
    # from before idx avoids firing on a single note's natural decay.
    lookback = _window_frames(SYLLABLE_LOOKBACK_SEC, frame_step)
    dip_lo = max(lo, idx - lookback)
    dip_slice = rms_db[dip_lo:idx]
    if dip_slice.size == 0:
        return None
    local_min_db = float(np.min(dip_slice))
    pre_peak_db = float(np.max(dip_slice))
    rms_dip_db = max(0.0, pre_peak_db - local_min_db)
    rms_attack_db = max(0.0, float(rms_db[idx]) - local_min_db)
    # Reject momentary amplitude blips that decay immediately after idx.
    sustain_idx = min(hi - 1, idx + _window_frames(0.04, frame_step))
    if rms_db[sustain_idx] < float(rms_db[idx]) - 8.0:
        rms_attack_db = 0.0

    pre_lo = max(lo, pre_end - pre_w)
    pre_per = per[pre_lo:pre_end][voiced[pre_lo:pre_end]]
    post_per = per[idx : min(hi, idx + post_w)][voiced[idx : min(hi, idx + post_w)]]
    voicing_conf = min(
        float(np.median(pre_per)) if pre_per.size else 0.0,
        float(np.median(post_per)) if post_per.size else 0.0,
    )

    dip_req_db = -20.0 * log10(max(profile.dip_ratio, 1e-3))
    attack_req_db = 20.0 * log10(max(profile.attack_ratio, 1.0))
    pitch_ok = (
        pitch_change >= pitch_req
        and post_stability <= PASS_B_MAX_STABILITY_CENTS * 1.8
        and voicing_conf >= gate
    )
    # Unvoiced consonants often precede a syllable attack, so periodicity and
    # post-transition pitch stability soften/weight RMS evidence rather than veto it.
    attack_ok = (
        rms_dip_db >= dip_req_db
        and rms_attack_db >= attack_req_db
    )
    if not (pitch_ok or attack_ok):
        return None

    conf_scale = voicing_conf / max(profile.core_min_periodicity, 0.1)
    velocity = max(
        abs(float(features.pitch_velocity_cents_per_sec[idx])),
        pitch_change / max(2.0 * pre_w * frame_step, frame_step),
    )
    # Pitch velocity distinguishes crisp note transitions (high cents/s) from
    # slow scoops/slides; both are valid boundaries but crisp ones score higher.
    velocity_factor = 0.75 + 0.25 * min(velocity / 2000.0, 1.0)
    pitch_score = (
        ((pitch_change - pitch_req) / 100.0 + 0.4 + 0.8 * crispness)
        * conf_scale
        * velocity_factor
        / (1.0 + post_stability / 120.0)
        if pitch_ok
        else 0.0
    )
    attack_score = (
        ((rms_attack_db - attack_req_db + rms_dip_db - dip_req_db) / 4.0 + 0.5)
        * (0.6 + 0.4 * voicing_conf)
        if attack_ok
        else 0.0
    )
    score = max(pitch_score, attack_score) + 0.25 * min(pitch_score, attack_score)
    return BoundarySignals(
        idx=idx,
        pitch_change_cents=pitch_change,
        pitch_velocity_cents_per_sec=velocity,
        post_stability_cents=post_stability,
        rms_dip_db=rms_dip_db,
        rms_attack_db=rms_attack_db,
        voicing_confidence=voicing_conf,
        score=score,
    )


def _snap_attack_onset(
    rms_onset_strength: np.ndarray,
    rms_db: np.ndarray,
    lo: int,
    idx: int,
    dip_db: float,
) -> int:
    """Place an attack boundary at the start of its rising edge, not its peak."""
    if dip_db <= 0.0 or idx <= lo:
        return idx
    back = idx
    for _ in range(6):
        if back <= lo or rms_onset_strength[back - 1] <= 0.5:
            break
        back -= 1
    return back


def _snap_pitch_onset(
    features: PassAFeatures,
    cents: np.ndarray,
    lo: int,
    idx: int,
    profile: SensitivityProfile,
    frame_step: float,
) -> int:
    """Align a pitch-only boundary with the start of the pitch transition."""
    return _glide_start_idx(cents, features.voiced_mask, lo, idx, frame_step)


def _detect_boundaries(
    features: PassAFeatures,
    cents: np.ndarray,
    lo: int,
    hi: int,
    profile: SensitivityProfile,
    frame_step: float,
    rms_db: np.ndarray,
    attack_ramp: np.ndarray,
) -> list[int]:
    """Non-maximum suppression over Pass B boundary evidence in one phrase."""
    candidates: list[BoundarySignals] = []
    for idx in range(lo + 2, hi - 1):
        signal = _boundary_signals(features, cents, lo, hi, idx, profile, frame_step, rms_db)
        if signal is not None:
            candidates.append(signal)
    # Local peak suppression picks the best frame in a 5-frame neighbourhood,
    # then chronological hysteresis enforces a refractory period without
    # letting a distant high-scoring candidate erase a real nearby onset.
    local_radius = 2
    peaks = [
        s
        for s in candidates
        if s.score >= max(other.score for other in candidates if abs(other.idx - s.idx) <= local_radius)
    ]
    min_sep = max(
        _window_frames(profile.min_gap_sec, frame_step),
        _window_frames(PASS_B_MIN_SEGMENT_SEC, frame_step),
    )
    accepted: list[int] = [lo]
    last = lo
    for signal in peaks:
        idx = _snap_attack_onset(attack_ramp, rms_db, lo, signal.idx, signal.rms_dip_db)
        if signal.rms_attack_db < 4.0 and signal.pitch_change_cents > 0.0:
            idx = _snap_pitch_onset(features, cents, lo, idx, profile, frame_step)
        if idx - last >= min_sep and hi - idx >= min_sep // 2:
            accepted.append(idx)
            last = idx
    return accepted


def _split_melisma(
    features: PassAFeatures,
    cents: np.ndarray,
    lo: int,
    hi: int,
    profile: SensitivityProfile,
    frame_step: float,
    rms_db: np.ndarray,
) -> list[int]:
    """Split distinct stable pitches inside one continuous voiced vowel (melisma).

    Unlike syllable onsets, melisma pitch changes need no RMS dip/re-attack,
    but the vowel must stay continuously voiced and energetic throughout.
    """
    voiced = features.voiced_mask
    per = features.periodicity
    gate = max(profile.core_min_periodicity - 0.05, 0.55)
    min_plateau = _window_frames(PASS_B_MELISMA_PLATEAU_SEC, frame_step)
    if hi - lo < 2 * min_plateau:
        return []
    # A true melisma has no sustained RMS dip or unvoiced breath between pitches.
    span_rms = rms_db[lo:hi]
    if span_rms.size and float(np.max(span_rms) - np.percentile(span_rms, 10)) > 6.0:
        return []
    if float(np.mean(voiced[lo:hi])) < 0.75:
        return []

    # Cluster contiguous frames into locally stable pitch plateaus.
    plateaus: list[tuple[int, int, float]] = []
    start: int | None = None
    center = 0.0
    for idx in range(lo, hi):
        c = cents[idx]
        ok = bool(voiced[idx] and np.isfinite(c) and per[idx] >= gate)
        if ok and (start is None or abs(c - center) <= PASS_B_MELISMA_STABILITY_CENTS):
            if start is None:
                start, center = idx, float(c)
            else:
                vals = cents[start : idx + 1][voiced[start : idx + 1]]
                center = float(np.median(vals)) if vals.size else center
        else:
            if start is not None and idx - start >= min_plateau:
                vals = cents[start:idx][voiced[start:idx]]
                if vals.size >= min_plateau:
                    plateaus.append((start, idx, float(np.median(vals))))
            start, center = (idx, float(c)) if ok else (None, 0.0)
    if start is not None and hi - start >= min_plateau:
        vals = cents[start:hi][voiced[start:hi]]
        if vals.size >= min_plateau:
            plateaus.append((start, hi, float(np.median(vals))))

    splits: list[int] = []
    req = profile.pitch_jump_semitones * 100.0 - PASS_B_PITCH_TOLERANCE_CENTS
    for (_, prev_end, prev_med), (p_lo, _, next_med) in zip(plateaus, plateaus[1:]):
        if (
            abs(next_med - prev_med) >= req
            and p_lo - lo >= min_plateau
            and p_lo - prev_end <= _window_frames(0.10, frame_step)
        ):
            splits.append(p_lo)
    return splits


def _stable_note_pitch(
    features: PassAFeatures,
    cents: np.ndarray,
    lo: int,
    hi: int,
    profile: SensitivityProfile,
) -> tuple[int, float]:
    """Measure a note's stable continuous pitch center, then round to MIDI once."""
    vals = _confident_cents(cents, features.voiced_mask, features.periodicity,
                            lo, hi, max(profile.core_min_periodicity - 0.10, 0.50))
    if vals.size < 2:
        vals = cents[lo:hi][voiced_fallback(features, lo, hi)]
    if vals.size == 0:
        return 60, 0.0
    center = float(np.median(vals))
    consistent = vals[np.abs(vals - center) <= CORE_CONSISTENCY_SEMITONES * 100.0]
    if consistent.size:
        vals = consistent
    per_vals = features.periodicity[lo:hi][features.voiced_mask[lo:hi]]
    confidence = float(np.median(per_vals)) if per_vals.size else 0.0
    return int(round(69.0 + float(np.median(vals)) / 100.0)), confidence


def voiced_fallback(features: PassAFeatures, lo: int, hi: int) -> np.ndarray:
    seg = features.raw_f0_hz[lo:hi]
    return np.isfinite(seg) & (seg > 0)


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
    min_dip_frames = _window_frames(SYLLABLE_MIN_DIP_SEC, frame_step)
    if end_idx - candidate < min_dip_frames:
        return end_idx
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
    gate = min(max(float(np.percentile(positive, RMS_NOISE_PERCENTILE)) * RMS_ACTIVE_FACTOR,
                   float(np.max(r)) * RMS_ACTIVE_FLOOR_FRACTION),
               float(np.max(r)) * 0.5)
    active = np.isfinite(r) & (r >= gate)
    voiced = active & np.isfinite(f) & (f > 0) & (p >= AUTO_VOICED_PERIODICITY)

    smooth_frames = _window_frames(SYLLABLE_RMS_SMOOTH_SEC, frame_step)
    smooth = _smooth(r, smooth_frames)
    lookback = _window_frames(SYLLABLE_LOOKBACK_SEC, frame_step)
    min_frames = _window_frames(SYLLABLE_MIN_GAP_SEC, frame_step)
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
        rms_onset_rate_per_sec=onsets / max(float(np.sum(active)) * frame_step, 0.1),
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
    """Segment monophonic notes with continuous times via Pass A + Pass B.

    Pass A builds continuous acoustic features from the raw arrays; Pass B scores
    multi-signal boundaries, separates periodic vibrato, and splits melismas.
    `bpm` and `first_beat` are accepted for CLI compatibility but unused inside
    the core pipeline. Pass `return_gap_counts=True` to also get gap-class counts.
    """
    if rms is None:
        return ([], Counter()) if return_gap_counts else []
    features = pass_a_from_arrays(times, f0_hz, periodicity, rms)
    if features.times.size == 0 or not np.any(features.rms > 0):
        return ([], Counter()) if return_gap_counts else []
    selected = profile if isinstance(profile, SensitivityProfile) else PROFILES[profile]
    frame_step = _frame_step(features.times)
    smooth_frames = _window_frames(SYLLABLE_RMS_SMOOTH_SEC, frame_step)
    smooth_rms = _smooth(features.rms, smooth_frames)
    rms_db = 20.0 * np.log10(np.maximum(smooth_rms, RMS_EPS))
    attack_ramp = np.maximum(0.0, np.diff(rms_db, prepend=rms_db[0]))

    cents = _cents(features.raw_f0_hz)
    melodic_cents, is_vibrato = _vibrato_analysis(cents, features.voiced_mask, frame_step)

    notes: list[NoteEvent] = []
    for lo, hi in _phrase_spans(features.times, features.rms, frame_step):
        # Pass A voicing gate rejects percussive / instrumental energy that has
        # no confident periodic fundamental.
        if float(np.mean(features.voiced_mask[lo:hi])) < 0.30:
            continue
        boundaries = _detect_boundaries(features, melodic_cents, lo, hi, selected, frame_step, rms_db, attack_ramp)
        for pos, start_idx in enumerate(boundaries):
            end_idx = boundaries[pos + 1] if pos + 1 < len(boundaries) else hi
            sub_splits = _split_melisma(features, melodic_cents, start_idx, end_idx, selected, frame_step, rms_db)
            span_edges = [start_idx, *sub_splits, end_idx]
            for s_idx, e_idx in zip(span_edges, span_edges[1:]):
                midi, confidence = _stable_note_pitch(features, melodic_cents, s_idx, e_idx, selected)
                start_sec = float(features.times[s_idx])
                end_sec = float(features.times[min(_note_end_idx(smooth_rms, s_idx, e_idx, frame_step), len(features.times) - 1)])
                vibrato = float(np.mean(is_vibrato[s_idx:e_idx])) >= PASS_B_VIBRATO_NOTE_FRACTION
                if notes and notes[-1].midi == midi:
                    prev = notes[-1]
                    if start_sec - (prev.start_sec + prev.duration_sec) <= 0.05:
                        new_dur = end_sec - prev.start_sec
                        notes[-1] = NoteEvent(
                            midi=prev.midi,
                            start_sec=prev.start_sec,
                            duration_sec=new_dur,
                            confidence=max(prev.confidence, confidence),
                            articulation=prev.articulation or (Articulation.VIBRATO if vibrato else None),
                        )
                        continue
                notes.append(
                    NoteEvent(
                        midi=midi,
                        start_sec=start_sec,
                        duration_sec=max(0.0, end_sec - start_sec),
                        confidence=confidence,
                        articulation=Articulation.VIBRATO if vibrato else Articulation.NONE,
                    )
                )
    notes, counts = apply_gap_classifier(notes, features.times, features.rms, features.periodicity, gap_config)
    return (notes, counts) if return_gap_counts else notes


__all__ = [
    "AcousticFrameData",
    "AcousticStats",
    "BoundarySignals",
    "PassAFeatures",
    "PROFILES",
    "SensitivityProfile",
    "analyze_acoustic_stats",
    "compute_pass_a_features",
    "pass_a_from_arrays",
    "segment_syllables",
    "select_profile",
]
