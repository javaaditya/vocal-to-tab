"""Data-driven acoustic articulation detection for ``clean`` and ``expressive``.

Read-only with respect to the score: ``NoteEvent.midi``, ``start_sec``,
``duration_sec`` and ``TabNote.(string_idx, fret)`` are never modified. Raw
``(f0_hz, periodicity, rms)`` frames are sliced under each GAME note and
converted into a separate :class:`ArticulationPlan` consumed by alphaTex export.

``predict_symbolic_articulations`` is an optional pluggable hook for a saved
scikit-learn tab-context classifier trained on ``output/gp_articulations.csv``;
without a model it falls back cleanly to these rules.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np

from vocal_to_tab.audio.pitch import _frame_rms, extract_pitch
from vocal_to_tab.core.acoustic import AcousticFrameData
from vocal_to_tab.core.articulations_config import (
    ARTICULATION_RULES,
    CLEAN_RULES,
    DynamicLevel,
    EffectRule,
    EXPRESSIVE_RULES,
    rule_by_name,
    rules_for_preset,
)
from vocal_to_tab.models import SongScore, TabNote

LegatoEffect = Literal["h", "sl"]
RMS_EPS = 1e-5
EXPRESSION_EFFECTS: tuple[str, ...] = (
    "pm", "x", "st", "lr", "tb", "tt", "f", "fo", "vs", "b"
)
SYMBOLIC_FEATURE_COLUMNS: tuple[str, ...] = (
    "pitch_delta_prev",
    "pitch_delta_next",
    "fret_delta_prev",
    "fret_delta_next",
    "same_string_prev",
    "same_string_next",
    "duration_beats",
    "prev_duration_beats",
    "next_duration_beats",
    "gap_before_beats",
    "gap_after_beats",
    "fret",
    "string_number",
)
SYMBOLIC_LABEL_COLUMNS: tuple[str, ...] = ("is_hammer_or_pull", "is_slide", "is_bend")


@dataclass(frozen=True, slots=True)
class NoteEffects:
    """Emitted effects for one note, aligned 1:1 with ``SongScore.tab_notes``.

    ``legato`` is the AlphaTex 1.9.0 tag carried by the FIRST note of a
    same-string pair ({h} or {sl}); the remaining fields are effects on this
    note itself. Conflicting effects never share a note.
    """

    legato: LegatoEffect | None = None
    vibrato: bool = False
    dynamics: DynamicLevel | None = None
    bend: bool = False
    pm: bool = False
    x: bool = False
    st: bool = False
    lr: bool = False
    tb: bool = False
    tt: bool = False
    f: bool = False
    fo: bool = False
    vs: bool = False


@dataclass(frozen=True, slots=True)
class ArticulationPlan:
    preset: str
    effects: tuple[NoteEffects, ...]

    def counts(self) -> dict[str, int]:
        names = tuple(rule.name for rule in rules_for_preset(self.preset))
        counts = {name: 0 for name in names}
        for eff in self.effects:
            if eff.legato is not None and eff.legato in counts:
                counts[eff.legato] += 1
            for name in names:
                if name not in ("h", "sl", "v", "dy"):
                    field = "bend" if name == "b" else name
                    if getattr(eff, field, False):
                        counts[name] += 1
            if eff.vibrato and "v" in counts:
                counts["v"] += 1
            if eff.dynamics is not None and "dy" in counts:
                counts["dy"] += 1
        return counts

    def percentages(self, total_notes: int | None = None) -> dict[str, float]:
        denom = total_notes if total_notes is not None else len(self.effects)
        if denom <= 0:
            return {name: 0.0 for name in self.counts()}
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


def _active_effects(eff: NoteEffects) -> set[str]:
    active: set[str] = set()
    if eff.legato is not None:
        active.add(eff.legato)
    if eff.vibrato:
        active.add("v")
    if eff.dynamics is not None:
        active.add("dy")
    for name in (*EXPRESSION_EFFECTS, "b"):
        if getattr(eff, name, False):
            active.add(name)
    return active


def _note_conflicts(rule: EffectRule, eff: NoteEffects, preset: str = "clean") -> bool:
    """Check ``rule.conflicts`` symmetrically against effects already on ``eff``."""
    active = _active_effects(eff)
    if rule.name in active:
        return True
    for other in active:
        if other in rule.conflicts or rule.name in rule_by_name(preset, other).conflicts:
            return True
    return False


@dataclass(frozen=True, slots=True)
class _NoteContext:
    """Pre-sliced acoustic features shared by expressive effect detectors."""

    frames: AcousticFrameData
    tab_notes: tuple[TabNote, ...]
    features: tuple[dict[str, float | None], ...]


def _build_note_context(frames: AcousticFrameData, tab_notes: list[TabNote]) -> _NoteContext:
    features: list[dict[str, float | None]] = []
    energies: list[float | None] = []
    for i, note in enumerate(tab_notes):
        start, dur = note.note.start_sec, note.note.duration_sec
        _t, f0, per, rms = _slice(frames, start, start + dur)
        voiced = _voiced_mask(f0, per, 0.3)
        db = _rms_db(rms)
        energy = (
            float(np.median(db[voiced]))
            if np.any(voiced)
            else (float(np.median(db)) if db.size else None)
        )
        energies.append(energy)
        k = db.size // 3
        if k >= 2:
            first, middle, last = (
                float(np.median(db[:k])),
                float(np.median(db[k : 2 * k])),
                float(np.median(db[-k:])),
            )
            trend = last - first
            swell = middle - min(first, last)
        else:
            trend, swell = 0.0, 0.0
        prev = tab_notes[i - 1] if i > 0 else None
        nxt = tab_notes[i + 1] if i + 1 < len(tab_notes) else None
        features.append(
            {
                "dur": dur,
                "gap_before": _pair_gap(prev, note) if prev is not None else None,
                "gap_after": _pair_gap(note, nxt) if nxt is not None else None,
                "rms_db": energy,
                "voiced_fraction": float(np.mean(voiced)) if rms.size else 0.0,
                "rms_peak_db": float(np.max(db)) if db.size else None,
                "rms_trend_db": trend,
                "swell_db": swell,
                "pitch_delta_prev": float(note.note.midi - prev.note.midi) if prev is not None else None,
                "fret": float(note.fret),
                "string_idx": float(note.string_idx),
            }
        )
    finite = sorted(e for e in energies if e is not None)
    for feat, energy in zip(features, energies):
        feat["rms_percentile"] = (
            float(np.searchsorted(finite, energy, side="right") / len(finite))
            if energy is not None and finite
            else None
        )
        feat["crest_db"] = (
            feat["rms_peak_db"] - energy
            if feat["rms_peak_db"] is not None and energy is not None
            else None
        )
    return _NoteContext(frames, tuple(tab_notes), tuple(features))


def _num(feat: dict[str, float | None], key: str) -> float | None:
    return feat.get(key)


def _passes(feat: dict[str, float | None], p: dict[str, Any]) -> bool:
    dur = _num(feat, "dur")
    gap_after = _num(feat, "gap_after")
    pct = _num(feat, "rms_percentile")
    if "min_duration_sec" in p and (dur is None or dur < float(p["min_duration_sec"])):
        return False
    if "max_duration_sec" in p and (dur is None or dur > float(p["max_duration_sec"])):
        return False
    if "min_gap_after_sec" in p and (gap_after is None or gap_after < float(p["min_gap_after_sec"])):
        return False
    if "max_gap_after_sec" in p and (gap_after is None or gap_after > float(p["max_gap_after_sec"])):
        return False
    if "min_rms_percentile" in p and (pct is None or pct < float(p["min_rms_percentile"])):
        return False
    if "max_rms_percentile" in p and (pct is None or pct > float(p["max_rms_percentile"])):
        return False
    return True


def _b_scoop_score(ctx: _NoteContext, i: int, rule: EffectRule) -> float | None:
    """Upward f0 scoop into GAME's target pitch (bend-up from ``fret - 2``)."""
    p = rule.preconditions
    note = ctx.tab_notes[i]
    if note.fret < int(p["min_fret"]):
        return None
    max_scoop = float(p["max_scoop_sec"])
    start = note.note.start_sec
    t, f0, per, _r = _slice(ctx.frames, start, min(start + max_scoop, start + note.note.duration_sec))
    voiced = _voiced_mask(f0, per, float(p["min_periodicity"]))
    if np.count_nonzero(voiced) < 4:
        return None
    tv, fv = t[voiced], f0[voiced]
    cents = _cents(fv, midi_to_hz(note.note.midi))
    lo, hi = -float(p["max_scoop_semitones"]) * 100.0, -float(p["min_scoop_semitones"]) * 100.0
    tol = float(p["endpoint_tol_cents"])
    below = np.flatnonzero((cents >= lo) & (cents <= hi))
    arrived = np.flatnonzero(np.abs(cents) <= tol)
    if below.size == 0 or arrived.size == 0:
        return None
    start_idx = int(below[0])
    later = arrived[arrived > start_idx]
    if later.size == 0:
        return None
    end_idx = int(later[0])
    if end_idx - start_idx < 3:
        return None
    seg = cents[start_idx : end_idx + 1]
    monotone = float(np.mean(np.diff(seg) >= -15.0))
    if monotone < float(p["min_monotone_fraction"]):
        return None
    scoop_sec = float(tv[end_idx] - tv[start_idx])
    if not (float(p["min_scoop_sec"]) <= scoop_sec <= max_scoop):
        return None
    return abs(scoop_sec - 0.10) + 0.05 * (1.0 - monotone)


def _expression_candidate(ctx: _NoteContext, i: int, rule: EffectRule) -> float | None:
    """Return a rank score (lower = stronger cue) for an expressive effect."""
    p = rule.preconditions
    feat = ctx.features[i]
    name = rule.name
    if name == "b":
        return _b_scoop_score(ctx, i, rule)
    if not _passes(feat, p):
        return None

    dur = float(feat["dur"])
    pct = float(feat["rms_percentile"] or 0.0)
    trend = float(feat["rms_trend_db"])
    if name == "pm":
        return dur + pct
    if name == "x":
        voiced = float(feat["voiced_fraction"])
        crest = float(feat["crest_db"] or 0.0)
        if voiced > float(p["max_voiced_fraction"]) or crest < float(p["min_crest_db"]):
            return None
        return voiced + 0.01 * dur
    if name == "st":
        return dur - 0.1 * float(feat["gap_after"])
    if name == "lr":
        return -dur - float(feat["gap_after"]) if feat["gap_after"] is not None else -dur
    if name == "tb":
        return -dur
    if name == "tt":
        jump = feat["pitch_delta_prev"]
        gap_before = float(feat["gap_before"] or 0.0)
        if (jump is None or abs(jump) < float(p["min_pitch_jump"])) and gap_before < float(p["min_gap_before_sec"]):
            return None
        return -pct
    if name == "f":
        if trend < float(p["min_rms_trend_db"]):
            return None
        return -trend
    if name == "fo":
        if trend > float(p["max_rms_trend_db"]):
            return None
        return trend
    if name == "vs":
        swell = float(feat["swell_db"])
        if swell < float(p["min_swell_db"]):
            return None
        return -swell
    return None


def _apply_expression_rule(
    effects: list[NoteEffects],
    ctx: _NoteContext,
    rule: EffectRule,
    preset: str,
) -> None:
    scores: dict[int, float] = {}
    for i in range(len(effects)):
        score = _expression_candidate(ctx, i, rule)
        if score is not None:
            scores[i] = score
    field = {"b": "bend"}.get(rule.name, rule.name)
    for i in sorted(_select_by_rate(scores, rule.max_rate, len(effects))):
        if _note_conflicts(rule, effects[i], preset):
            continue
        effects[i] = replace(effects[i], **{field: True})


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
        if i in sl_notes or i + 1 in sl_notes or _note_conflicts(sl_rule, effects[i], preset):
            continue
        effects[i] = replace(effects[i], legato="sl")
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
        if _note_conflicts(h_rule, effects[i], preset) or _longest_run(selected_h | {i}) > max_consecutive:
            continue
        effects[i] = replace(effects[i], legato="h")
        selected_h.add(i)

    # Priority 3: vibrato on sustained notes that do not carry a legato tag.
    for i, note in enumerate(tab_notes):
        if not _note_conflicts(v_rule, effects[i], preset) and _has_vibrato(frames, note, v_rule):
            effects[i] = replace(effects[i], vibrato=True)

    # Priority 4: dynamics (orthogonal beat effect on every note with RMS data).
    dynamics = compute_dynamics(frames, tab_notes, dy_rule)
    for i, level in enumerate(dynamics):
        if level is not None:
            effects[i] = replace(effects[i], dynamics=level)

    # Priorities 5+: expressive effects in config order, with symmetric conflicts.
    if preset == "expressive":
        ctx = _build_note_context(frames, tab_notes)
        for rule in rules:
            if rule.priority >= 5:
                _apply_expression_rule(effects, ctx, rule, preset)

    return ArticulationPlan(preset=preset, effects=tuple(effects))


def symbolic_features(
    tab_notes: Sequence[TabNote], bpm: float = 120.0
) -> list[dict[str, float]]:
    """Build the same symbolic feature rows as ``scripts/extract_gp_articulations.py``.

    Missing neighbour features are ``float('nan')``. ``bpm`` converts seconds
    into quarter-note beats used by the Guitar Pro CSV columns.
    """
    beats_per_sec = bpm / 60.0
    rows: list[dict[str, float]] = []
    for i, note in enumerate(tab_notes):
        prev = tab_notes[i - 1] if i > 0 else None
        nxt = tab_notes[i + 1] if i + 1 < len(tab_notes) else None
        nan = float("nan")
        rows.append(
            {
                "pitch_delta_prev": float(note.note.midi - prev.note.midi) if prev else nan,
                "pitch_delta_next": float(nxt.note.midi - note.note.midi) if nxt else nan,
                "fret_delta_prev": float(note.fret - prev.fret) if prev else nan,
                "fret_delta_next": float(nxt.fret - note.fret) if nxt else nan,
                "same_string_prev": float(note.string_idx == prev.string_idx) if prev else nan,
                "same_string_next": float(note.string_idx == nxt.string_idx) if nxt else nan,
                "duration_beats": note.note.duration_sec * beats_per_sec,
                "prev_duration_beats": prev.note.duration_sec * beats_per_sec if prev else nan,
                "next_duration_beats": nxt.note.duration_sec * beats_per_sec if nxt else nan,
                "gap_before_beats": (
                    (note.note.start_sec - (prev.note.start_sec + prev.note.duration_sec)) * beats_per_sec
                    if prev else nan
                ),
                "gap_after_beats": (
                    (nxt.note.start_sec - (note.note.start_sec + note.note.duration_sec)) * beats_per_sec
                    if nxt else nan
                ),
                "fret": float(note.fret),
                "string_number": float(6 - note.string_idx),
            }
        )
    return rows


def _model_predictions(model: Any, rows: list[dict[str, float]]) -> dict[str, list[bool]]:
    """Accept (n, 3) classifiers or dicts keyed by ``SYMBOLIC_LABEL_COLUMNS``."""
    matrix = np.array([[row[name] for name in SYMBOLIC_FEATURE_COLUMNS] for row in rows], dtype=float)
    pred = model.predict(matrix)
    if isinstance(pred, dict):
        return {name: [bool(v) for v in pred[name]] for name in SYMBOLIC_LABEL_COLUMNS}
    arr = np.asarray(pred)
    if arr.ndim == 2 and arr.shape[1] == 3:
        return {name: [bool(v) for v in arr[:, idx]] for idx, name in enumerate(SYMBOLIC_LABEL_COLUMNS)}
    if arr.dtype.names:
        return {name: [bool(v) for v in arr[name]] for name in SYMBOLIC_LABEL_COLUMNS}
    raise ValueError("Classifier must predict 3 columns in h/sl/b order or a label dict")


def predict_symbolic_articulations(
    tab_notes: Sequence[TabNote],
    model_path: str | Path | None = None,
    *,
    model: Any | None = None,
    frames: AcousticFrameData | None = None,
    score: SongScore | None = None,
    preset: str = "expressive",
    bpm: float = 120.0,
) -> ArticulationPlan:
    """Optional pluggable symbolic classifier hook (no training performed here).

    When ``model`` or a saved scikit-learn model at ``model_path`` is available,
    its ``predict`` output (``is_hammer_or_pull``, ``is_slide``, ``is_bend`` in
    ``SYMBOLIC_LABEL_COLUMNS`` order) overrides the corresponding rule-based
    legato/bend labels on ``tab_notes``. Otherwise the current acoustic rules
    are returned untouched. Guitar Pro CSV features/labels define the contract.
    """
    if frames is not None and score is not None:
        base = build_articulation_plan(score, frames, preset=preset)
    else:
        base = ArticulationPlan(preset=preset, effects=tuple(NoteEffects() for _ in tab_notes))
    if model is None:
        if model_path is None or not Path(model_path).is_file():
            return base
        try:
            import joblib
            model = joblib.load(model_path)
        except Exception:  # noqa: BLE001 - any unusable model falls back to rules
            return base
    try:
        pred = _model_predictions(model, symbolic_features(tab_notes, bpm))
    except Exception:  # noqa: BLE001 - any unusable model falls back to rules
        return base

    n = len(tab_notes)
    effects = list(base.effects[:n]) + [NoteEffects()] * max(0, n - len(base.effects))
    sl_rule = rule_by_name(preset, "sl")
    h_rule = rule_by_name(preset, "h")
    b_rule = rule_by_name(preset, "b") if preset == "expressive" else None
    for i in range(n):
        legato: LegatoEffect | None = None
        if pred["is_slide"][i]:
            legato = "sl"
        elif pred["is_hammer_or_pull"][i]:
            legato = "h"
        if legato is not None:
            rule = sl_rule if legato == "sl" else h_rule
            if not _note_conflicts(rule, effects[i], preset):
                effects[i] = replace(effects[i], legato=legato)
        if b_rule is not None and pred["is_bend"][i] and tab_notes[i].fret >= int(b_rule.preconditions["min_fret"]):
            if not _note_conflicts(b_rule, effects[i], preset):
                effects[i] = replace(effects[i], bend=True)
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
    "EXPRESSIVE_RULES",
    "SYMBOLIC_FEATURE_COLUMNS",
    "SYMBOLIC_LABEL_COLUMNS",
    "AcousticFrameData",
    "ArticulationPlan",
    "NoteEffects",
    "build_articulation_plan",
    "compute_dynamics",
    "load_articulation_frames",
    "predict_symbolic_articulations",
    "rule_by_name",
    "rules_for_preset",
    "symbolic_features",
]
