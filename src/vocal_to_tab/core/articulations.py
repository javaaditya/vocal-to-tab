"""Data-driven acoustic articulation detection for the ``clean`` preset.

Read-only with respect to the score: ``NoteEvent.midi``, ``start_sec``,
``duration_sec`` and ``TabNote.(string_idx, fret)`` are never modified. Raw
``(f0_hz, periodicity, rms)`` frames are sliced under each GAME note and
converted into a separate :class:`ArticulationPlan` consumed by alphaTex export.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from vocal_to_tab.audio.pitch import _frame_rms, extract_pitch
from vocal_to_tab.core.acoustic import AcousticFrameData
from vocal_to_tab.core.articulations_config import (
    ARTICULATION_RULES,
    CLEAN_RULES,
    DynamicLevel,
    EffectRule,
    rule_by_name,
    rules_for_preset,
)
from vocal_to_tab.models import SongScore, TabNote

LegatoEffect = Literal["h", "sl"]
RMS_EPS = 1e-5


@dataclass(frozen=True, slots=True)
class NoteEffects:
    """Emitted effects for one note, aligned 1:1 with ``SongScore.tab_notes``.

    ``legato`` is the AlphaTex 1.9.0 tag carried by the FIRST note of a
    same-string pair ({h} or {sl}); ``vibrato`` and ``dynamics`` are effects on
    this note itself. ``h``/``sl`` and ``v`` are mutually exclusive on a note.
    """

    legato: LegatoEffect | None = None
    vibrato: bool = False
    dynamics: DynamicLevel | None = None


@dataclass(frozen=True, slots=True)
class ArticulationPlan:
    preset: str
    effects: tuple[NoteEffects, ...]

    def counts(self) -> dict[str, int]:
        counts = {"h": 0, "sl": 0, "v": 0, "dy": 0}
        for eff in self.effects:
            if eff.legato == "h":
                counts["h"] += 1
            elif eff.legato == "sl":
                counts["sl"] += 1
            if eff.vibrato:
                counts["v"] += 1
            if eff.dynamics is not None:
                counts["dy"] += 1
        return counts

    def percentages(self, total_notes: int | None = None) -> dict[str, float]:
        denom = total_notes if total_notes is not None else len(self.effects)
        if denom <= 0:
            return {name: 0.0 for name in ("h", "sl", "v", "dy")}
        return {name: 100.0 * count / denom for name, count in self.counts().items()}

    def dynamic_counts(self) -> dict[str, int]:
        counts = {"p": 0, "mp": 0, "mf": 0, "f": 0}
        for eff in self.effects:
            if eff.dynamics is not None:
                counts[eff.dynamics] += 1
        return counts


def midi_to_hz(midi: int | float) -> float:
    return 440.0 * 2.0 ** ((float(midi) - 69.0) / 12.0)


def _cents(f0_hz: np.ndarray, ref_hz: float) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1200.0 * np.log2(f0_hz / ref_hz)


def _rms_db(rms: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.nan_to_num(rms, nan=0.0), RMS_EPS))


def _slice(
    frames: AcousticFrameData, t0: float, t1: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    times = np.asarray(frames.times, dtype=float)
    if times.size == 0:
        empty = np.array([], dtype=float)
        return empty, empty.copy(), empty.copy(), empty.copy()
    lo = int(np.searchsorted(times, t0, side="left"))
    hi = int(np.searchsorted(times, t1, side="right"))
    return (
        times[lo:hi],
        np.asarray(frames.f0_hz, dtype=float)[lo:hi],
        np.asarray(frames.periodicity, dtype=float)[lo:hi],
        np.asarray(frames.rms, dtype=float)[lo:hi],
    )


def _voiced_mask(f0: np.ndarray, periodicity: np.ndarray, min_periodicity: float) -> np.ndarray:
    return (
        np.isfinite(f0)
        & (f0 > 0)
        & np.isfinite(periodicity)
        & (np.nan_to_num(periodicity, nan=0.0) >= min_periodicity)
    )


def _frame_step(times: np.ndarray) -> float:
    diffs = np.diff(times)
    positive = diffs[diffs > 0]
    return float(np.median(positive)) if positive.size else 0.01


def _pair_gap(a: TabNote, b: TabNote) -> float:
    return b.note.start_sec - (a.note.start_sec + a.note.duration_sec)


def _boundary_sec(a: TabNote, b: TabNote) -> float:
    return 0.5 * (a.note.start_sec + a.note.duration_sec + b.note.start_sec)


def _h_smoothness(
    frames: AcousticFrameData, a: TabNote, b: TabNote, rule: EffectRule
) -> float | None:
    """Return a smoothness score (lower = smoother) if the ``h`` cue holds."""
    p = rule.preconditions
    if a.string_idx != b.string_idx or a.note.midi == b.note.midi:
        return None
    fret_delta = abs(b.fret - a.fret)
    if not (p["min_fret_delta"] <= fret_delta <= p["max_fret_delta"]):
        return None
    gap = _pair_gap(a, b)
    if not (p["min_gap_sec"] <= gap <= p["max_gap_sec"]):
        return None

    boundary = _boundary_sec(a, b)
    bw = float(p["boundary_window_sec"])
    _t, f0, per, _r = _slice(frames, boundary - bw, boundary + bw)
    voiced = _voiced_mask(f0, per, float(p["min_boundary_periodicity"]))
    if not np.any(voiced):
        return None

    rw = float(p["rms_window_sec"])
    _t, _f0, _per, pre_rms = _slice(frames, boundary - rw, boundary)
    _t, _f0, _per, post_rms = _slice(frames, boundary, boundary + rw)
    if pre_rms.size == 0 or post_rms.size == 0:
        return None
    pre_db, post_db = _rms_db(pre_rms), _rms_db(post_rms)
    dip_db = float(np.median(pre_db) - np.min(post_db))
    jump_db = float(np.max(post_db) - np.median(pre_db))
    if dip_db >= float(p["max_rms_dip_db"]) or jump_db > float(p["max_rms_jump_db"]):
        return None

    tol = float(p["pitch_tol_cents"])
    src_hz, tgt_hz = midi_to_hz(a.note.midi), midi_to_hz(b.note.midi)
    t, f0, per, _r = _slice(frames, boundary - 0.060, boundary + 0.120)
    voiced = _voiced_mask(f0, per, float(p["min_boundary_periodicity"]))
    if not np.any(voiced):
        return None
    tv, fv = t[voiced], f0[voiced]
    src_idx = np.flatnonzero(np.abs(_cents(fv, src_hz)) <= tol)
    tgt_idx = np.flatnonzero(np.abs(_cents(fv, tgt_hz)) <= tol)
    if src_idx.size == 0 or tgt_idx.size == 0:
        return None
    last_src = float(tv[src_idx[-1]])
    later_targets = tgt_idx[tv[tgt_idx] >= last_src]
    if later_targets.size == 0:
        return None
    transition_sec = float(tv[later_targets[0]] - last_src)
    if transition_sec >= float(p["max_transition_sec"]):
        return None

    return transition_sec + 0.02 * max(0.0, dip_db) + 0.03 * max(0.0, jump_db) + 0.5 * max(0.0, gap)


def _sl_smoothness(
    frames: AcousticFrameData, a: TabNote, b: TabNote, rule: EffectRule
) -> float | None:
    """Return a glide score (lower = smoother) if the ``sl`` cue holds."""
    p = rule.preconditions
    if a.string_idx != b.string_idx:
        return None
    semitones = abs(b.note.midi - a.note.midi)
    if semitones < int(p["min_semitones"]) or abs(b.fret - a.fret) > int(p["max_fret_delta"]):
        return None
    gap = _pair_gap(a, b)
    if not (p["min_gap_sec"] <= gap <= p["max_gap_sec"]):
        return None

    boundary = _boundary_sec(a, b)
    t, f0, per, _r = _slice(frames, boundary - 0.080, boundary + float(p["glide_max_sec"]))
    voiced = _voiced_mask(f0, per, float(p["min_periodicity"]))
    if np.count_nonzero(voiced) < 4:
        return None
    tv, fv = t[voiced], f0[voiced]
    src_hz, tgt_hz = midi_to_hz(a.note.midi), midi_to_hz(b.note.midi)
    tol = float(p["endpoint_tol_cents"])
    rel_cents = _cents(fv, src_hz)
    target_cents = float(_cents(np.array([tgt_hz]), src_hz)[0])

    near_src = np.flatnonzero(np.abs(rel_cents) <= tol)
    near_tgt = np.flatnonzero(np.abs(rel_cents - target_cents) <= tol)
    if near_src.size == 0 or near_tgt.size == 0:
        return None
    # Transition runs from the last voiced frame near the source pitch to the
    # first frame that arrives at the target pitch (excluding steady holds).
    start_idx = int(near_src[-1])
    later_targets = near_tgt[near_tgt > start_idx]
    if later_targets.size == 0:
        return None
    end_idx = int(later_targets[0])
    if end_idx - start_idx < 3:
        return None
    glide_sec = float(tv[end_idx] - tv[start_idx])
    if not (float(p["glide_min_sec"]) - 1e-6 <= glide_sec <= float(p["glide_max_sec"]) + 1e-6):
        return None

    seg = rel_cents[start_idx : end_idx + 1]
    diffs = np.diff(seg)
    if diffs.size == 0:
        return None
    direction = 1.0 if target_cents > 0 else -1.0
    monotone_fraction = float(np.mean(diffs * direction >= -15.0))
    if monotone_fraction < float(p["min_monotone_fraction"]):
        return None
    net_fraction = float((seg[-1] - seg[0]) / target_cents)
    if net_fraction < float(p["min_glide_fraction"]):
        return None

    return abs(glide_sec - 0.15) + 0.05 * (1.0 - monotone_fraction) + 0.5 * max(0.0, gap)


def _has_vibrato(
    frames: AcousticFrameData, note: TabNote, rule: EffectRule
) -> bool:
    p = rule.preconditions
    dur = note.note.duration_sec
    if dur < float(p["min_duration_sec"]):
        return False
    t0 = note.note.start_sec + float(p["skip_head_sec"])
    t1 = note.note.start_sec + dur - float(p["skip_tail_sec"])
    if t1 - t0 < float(p["min_window_sec"]):
        return False
    t, f0, per, _r = _slice(frames, t0, t1)
    if t.size < 8:
        return False
    voiced = _voiced_mask(f0, per, float(p["min_periodicity"]))
    if float(np.mean(voiced)) < float(p["min_voiced_fraction"]):
        return False
    if np.count_nonzero(voiced) < 6:
        return False

    tv, fv = t[voiced], f0[voiced]
    dt = _frame_step(tv)
    grid = np.arange(t0, t1, dt)
    if grid.size < 8:
        return False
    cents = np.interp(grid, tv, _cents(fv, midi_to_hz(note.note.midi)))
    # Remove linear pitch drift so slow scoops are not mistaken for vibrato.
    x = np.linspace(-1.0, 1.0, cents.size)
    slope, intercept = np.polyfit(x, cents, 1)
    detrended = cents - (slope * x + intercept)

    n_fft = max(256, 2 * detrended.size)
    spectrum = np.abs(np.fft.rfft(detrended * np.hanning(detrended.size), n=n_fft)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=dt)
    band = (freqs >= float(p["min_freq_hz"])) & (freqs <= float(p["max_freq_hz"]))
    if not np.any(band):
        return False
    noise_floor = float(np.median(spectrum[1:]))
    total = float(np.sum(spectrum[1:]))
    if noise_floor <= 0.0 or total <= 0.0:
        return False
    peak = float(np.max(spectrum[band]))
    if peak / noise_floor < float(p["min_peak_prominence"]):
        return False
    if peak / total < float(p["min_band_energy_ratio"]):
        return False
    depth_cents = 0.5 * float(np.percentile(detrended, 95) - np.percentile(detrended, 5))
    return float(p["min_depth_cents"]) <= depth_cents <= float(p["max_depth_cents"])


def _note_rms_db(frames: AcousticFrameData, note: TabNote) -> float | None:
    _t, _f0, per, rms = _slice(frames, note.note.start_sec, note.note.start_sec + note.note.duration_sec)
    if rms.size == 0:
        return None
    voiced = _voiced_mask(_f0, per, 0.3)
    selected = rms[voiced] if np.any(voiced) else rms
    return float(np.median(_rms_db(selected)))


def compute_dynamics(frames: AcousticFrameData, tab_notes: list[TabNote], rule: EffectRule) -> list[DynamicLevel | None]:
    """Map each note's RMS energy to ``p`` / ``mp`` / ``mf`` / ``f`` by quartile."""
    levels: tuple[DynamicLevel, ...] = rule.preconditions["levels"]
    quantiles: tuple[float, ...] = rule.preconditions["quantiles"]
    energies = [_note_rms_db(frames, note) for note in tab_notes]
    finite = np.array([e for e in energies if e is not None], dtype=float)
    if finite.size == 0:
        return [None] * len(tab_notes)
    cuts = np.quantile(finite, quantiles)
    result: list[DynamicLevel | None] = []
    for energy in energies:
        if energy is None:
            result.append(None)
        else:
            result.append(levels[int(np.searchsorted(cuts, energy, side="right"))])
    return result


def _select_by_rate(candidates: dict[int, float], max_rate: float | None, num_notes: int) -> set[int]:
    limit = len(candidates) if max_rate is None else min(len(candidates), int(np.floor(max_rate * num_notes + 1e-9)))
    ordered = sorted(candidates, key=lambda key: (candidates[key], key))
    return set(ordered[:limit])


def _longest_run(indices: set[int]) -> int:
    best = current = 0
    prev: int | None = None
    for idx in sorted(indices):
        current = current + 1 if prev is not None and idx == prev + 1 else 1
        best = max(best, current)
        prev = idx
    return best


def _note_conflicts(rule: EffectRule, eff: NoteEffects) -> bool:
    """Check whether ``eff`` violates ``rule.conflicts`` on the same note."""
    if eff.legato is not None and eff.legato in rule.conflicts:
        return True
    if eff.vibrato and "v" in rule.conflicts:
        return True
    if eff.dynamics is not None and "dy" in rule.conflicts:
        return True
    return False


def build_articulation_plan(
    score: SongScore,
    frames: AcousticFrameData,
    preset: str = "clean",
) -> ArticulationPlan:
    """Detect preset-approved effects without changing any pitch or timing field."""
    rules = rules_for_preset(preset)
    tab_notes = list(score.tab_notes)
    n = len(tab_notes)
    effects = [NoteEffects() for _ in range(n)]
    if n == 0 or frames.times.size == 0:
        return ArticulationPlan(preset=preset, effects=tuple(effects))

    sl_rule = rule_by_name(preset, "sl")
    h_rule = rule_by_name(preset, "h")
    v_rule = rule_by_name(preset, "v")
    dy_rule = rule_by_name(preset, "dy")

    sl_scores: dict[int, float] = {}
    h_scores: dict[int, float] = {}
    for i in range(n - 1):
        a, b = tab_notes[i], tab_notes[i + 1]
        sl_score = _sl_smoothness(frames, a, b, sl_rule)
        if sl_score is not None:
            sl_scores[i] = sl_score
        h_score = _h_smoothness(frames, a, b, h_rule)
        if h_score is not None:
            h_scores[i] = h_score

    # Priority 1: legato slides override hammer-ons on overlapping notes.
    sl_pairs = _select_by_rate(sl_scores, sl_rule.max_rate, n)
    sl_notes: set[int] = set()
    for i in sorted(sl_pairs, key=lambda key: (sl_scores[key], key)):
        if i in sl_notes or i + 1 in sl_notes:
            continue
        effects[i] = NoteEffects(legato="sl", vibrato=effects[i].vibrato, dynamics=effects[i].dynamics)
        sl_notes.update((i, i + 1))

    # Priority 2: hammer-ons / pull-offs, ranked by smoothness, <= 10% of notes,
    # max 2 consecutive, and never sharing a note with a slide.
    h_candidates = {i: score for i, score in h_scores.items() if i not in sl_notes and i + 1 not in sl_notes}
    h_limit = min(
        len(h_candidates),
        int(np.floor((h_rule.max_rate or 1.0) * n + 1e-9)),
    )
    max_consecutive = int(h_rule.preconditions["max_consecutive"])
    selected_h: set[int] = set()
    for i in sorted(h_candidates, key=lambda key: (h_candidates[key], key)):
        if len(selected_h) >= h_limit:
            break
        if _note_conflicts(h_rule, effects[i]) or _longest_run(selected_h | {i}) > max_consecutive:
            continue
        effects[i] = NoteEffects(legato="h", vibrato=effects[i].vibrato, dynamics=effects[i].dynamics)
        selected_h.add(i)

    # Priority 3: vibrato on sustained notes that do not carry a legato tag.
    for i, note in enumerate(tab_notes):
        if not _note_conflicts(v_rule, effects[i]) and _has_vibrato(frames, note, v_rule):
            effects[i] = NoteEffects(legato=None, vibrato=True, dynamics=effects[i].dynamics)

    # Priority 4: dynamics (orthogonal beat effect on every note with RMS data).
    dynamics = compute_dynamics(frames, tab_notes, dy_rule)
    for i, level in enumerate(dynamics):
        if level is not None:
            effects[i] = NoteEffects(
                legato=effects[i].legato, vibrato=effects[i].vibrato, dynamics=level
            )

    return ArticulationPlan(preset=preset, effects=tuple(effects))


def load_articulation_frames(
    audio_path: str | Path,
    cache_path: str | Path | None = None,
) -> AcousticFrameData:
    """Load raw (f0_hz, periodicity, rms) frames from a cache or a torchcrepe pass."""
    if cache_path is not None and Path(cache_path).is_file():
        with np.load(cache_path) as data:
            times = np.asarray(data["times"], dtype=float)
            f0 = np.asarray(data["f0"], dtype=float)
            per_key = "periodicity" if "periodicity" in data.files else "probs"
            periodicity = np.asarray(data[per_key], dtype=float)
            rms = np.asarray(data["rms"], dtype=float) if "rms" in data.files else None
        if rms is None:
            import librosa

            y, _sr = librosa.load(audio_path, sr=16000, mono=True)
            step = _frame_step(times)
            hop = max(1, int(round(step * 16000)))
            rms = _frame_rms(y, hop_length=hop, n_frames=len(times))
        return AcousticFrameData.from_arrays(times, f0, periodicity, rms)

    times, f0, periodicity, features = extract_pitch(
        str(audio_path), backend="torchcrepe", return_features=True
    )
    rms = np.asarray(features.get("rms"), dtype=float) if features.get("rms") is not None else np.zeros(len(times))
    per = np.asarray(features.get("periodicity"), dtype=float) if features.get("periodicity") is not None else periodicity
    return AcousticFrameData.from_arrays(times, f0, per, rms)


__all__ = [
    "ARTICULATION_RULES",
    "CLEAN_RULES",
    "AcousticFrameData",
    "ArticulationPlan",
    "NoteEffects",
    "build_articulation_plan",
    "compute_dynamics",
    "load_articulation_frames",
    "rule_by_name",
    "rules_for_preset",
]
