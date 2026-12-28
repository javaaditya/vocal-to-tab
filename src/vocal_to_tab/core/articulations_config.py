"""Single data-driven table for articulation presets.

Every effect declares its acoustic cue, structural preconditions, conflicting
effects, resolution priority (lower wins) and maximum emission rate. Detection
logic lives in :mod:`vocal_to_tab.core.articulations`; adding a new preset means
adding rules here without touching the export format.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal

EffectName = Literal[
    "h", "sl", "v", "dy",
    "b", "pm", "x", "st", "lr", "tb", "tt", "f", "fo", "vs",
]
PresetName = Literal["clean", "expressive"]
DynamicLevel = Literal["p", "mp", "mf", "f"]

# AlphaTab 1.9.0 accepts at most two brace groups after ``fret.string``: a
# note-effect group (noteProperties, plus beatProperties) and a beat-effect
# group (beatProperties only). Keep note-level and beat-level effects separate
# so exports never exceed two groups.
NOTE_LEVEL_EFFECTS: tuple[EffectName, ...] = ("h", "sl", "v", "b", "pm", "x", "st", "lr")
BEAT_LEVEL_EFFECTS: tuple[EffectName, ...] = ("dy", "f", "fo", "vs", "tt", "tb")

# Strictly excluded after the AlphaTab 1.9.0 listening test:
# g, nh, tr, waho, wahc, {s}, {p}.
EXCLUDED_EFFECTS: frozenset[str] = frozenset({"g", "nh", "tr", "waho", "wahc", "s", "p"})


@dataclass(frozen=True, slots=True)
class EffectRule:
    name: EffectName
    preset: PresetName
    required_cue: str
    preconditions: dict[str, Any]
    conflicts: tuple[str, ...]
    priority: int
    max_rate: float | None = None


# Listening-test results (AlphaTab 1.9.0 Playground):
# GOOD: h, sl/ss, v, b, pm, x, st, lr, tb, tt, f/fo/vs
# SKIP/WEAK: g, nh, tr, waho/wahc -- deliberately absent from `clean` and `expressive`.
CLEAN_RULES: tuple[EffectRule, ...] = (
    EffectRule(
        name="sl",
        preset="clean",
        required_cue="Smooth 80-250 ms f0 glide toward target pitch (>= 2 semitones)",
        preconditions={
            "min_semitones": 2,
            "max_fret_delta": 12,
            "max_gap_sec": 0.030,
            "min_gap_sec": -0.050,
            "glide_min_sec": 0.080,
            "glide_max_sec": 0.250,
            "endpoint_tol_cents": 50.0,
            "min_glide_fraction": 0.70,
            "min_monotone_fraction": 0.75,
            "min_periodicity": 0.45,
        },
        conflicts=("h", "v"),
        priority=1,
        max_rate=0.10,
    ),
    EffectRule(
        name="h",
        preset="clean",
        required_cue=(
            "Fast (<80 ms) pitch step with no attack: periodicity >= 0.5 near boundary, "
            "RMS dip < 6 dB and no > 3 dB jump after"
        ),
        preconditions={
            "min_fret_delta": 1,
            "max_fret_delta": 4,
            "max_gap_sec": 0.030,
            "min_gap_sec": -0.050,
            "min_boundary_periodicity": 0.50,
            "boundary_window_sec": 0.030,
            "rms_window_sec": 0.060,
            "max_rms_dip_db": 6.0,
            "max_rms_jump_db": 3.0,
            "max_transition_sec": 0.080,
            "pitch_tol_cents": 100.0,
            "max_consecutive": 2,
        },
        conflicts=("sl", "v"),
        priority=2,
        max_rate=0.10,
    ),
    EffectRule(
        name="v",
        preset="clean",
        required_cue="Periodic 4.5-7.5 Hz f0 oscillation of +/-30-150 cents on a sustained note",
        preconditions={
            "min_duration_sec": 0.45,
            "skip_head_sec": 0.150,
            "skip_tail_sec": 0.050,
            "min_window_sec": 0.400,  # >= ~2 vibrato cycles to prove periodicity
            "min_freq_hz": 4.5,
            "max_freq_hz": 7.5,
            "min_depth_cents": 30.0,
            "max_depth_cents": 150.0,
            "min_periodicity": 0.50,
            "min_voiced_fraction": 0.60,
            "min_peak_prominence": 10.0,  # in-band peak / median spectral bin
            "min_band_energy_ratio": 0.03,  # in-band peak / total spectral power
        },
        conflicts=("h", "sl"),
        priority=3,
        max_rate=None,
    ),
    EffectRule(
        name="dy",
        preset="clean",
        required_cue="Per-note RMS energy mapped to dy p / mp / mf / f",
        preconditions={
            "levels": ("p", "mp", "mf", "f"),
            "quantiles": (0.25, 0.50, 0.75),
        },
        conflicts=(),
        priority=4,
        max_rate=None,
    ),
)


def _expressive_rule(
    name: EffectName,
    required_cue: str,
    preconditions: dict[str, Any],
    conflicts: tuple[str, ...],
    priority: int,
    max_rate: float | None,
) -> EffectRule:
    return EffectRule(
        name=name,
        preset="expressive",
        required_cue=required_cue,
        preconditions=preconditions,
        conflicts=conflicts,
        priority=priority,
        max_rate=max_rate,
    )


# Expressive extends clean with the remaining listening-test-approved effects.
# Legato/vibrato/bend and the short-articulation effects are mutually exclusive
# so the clean core never gets muddied; dynamics remain orthogonal.
EXPRESSIVE_RULES: tuple[EffectRule, ...] = tuple(
    replace(rule, preset="expressive") for rule in CLEAN_RULES
) + (
    _expressive_rule(
        "b",
        "Upward f0 scoop into the target pitch on a fretted note (>= fret 3), whole-step bend-release",
        {
            "min_fret": 3,
            "min_duration_sec": 0.30,
            "max_scoop_sec": 0.25,
            "min_scoop_sec": 0.04,
            "min_scoop_semitones": 1.0,
            "max_scoop_semitones": 3.0,
            "endpoint_tol_cents": 55.0,
            "min_monotone_fraction": 0.70,
            "min_periodicity": 0.50,
        },
        ("h", "sl", "v", "pm", "x", "st", "lr", "tb", "tt", "f", "fo", "vs"),
        priority=5,
        max_rate=0.05,
    ),
    _expressive_rule(
        "pm",
        "Short, low-energy damped note in the lower song-relative RMS percentiles",
        {
            "max_duration_sec": 0.25,
            "max_rms_percentile": 0.35,
            "max_gap_after_sec": 0.12,
        },
        ("h", "sl", "v", "b", "x", "st", "lr", "tb", "tt", "f", "fo", "vs"),
        priority=6,
        max_rate=0.06,
    ),
    _expressive_rule(
        "x",
        "Very short unvoiced/percussive transient",
        {
            "max_duration_sec": 0.14,
            "max_voiced_fraction": 0.30,
            "min_crest_db": 4.0,
        },
        ("h", "sl", "v", "b", "pm", "st", "lr", "tb", "tt", "f", "fo", "vs"),
        priority=7,
        max_rate=0.03,
    ),
    _expressive_rule(
        "st",
        "Short note followed by a clear rest/gap",
        {
            "max_duration_sec": 0.25,
            "min_gap_after_sec": 0.05,
        },
        ("h", "sl", "v", "b", "pm", "x", "lr", "tb", "tt", "f", "fo", "vs"),
        priority=8,
        max_rate=0.08,
    ),
    _expressive_rule(
        "lr",
        "Sustained, energetic phrase-ending note",
        {
            "min_duration_sec": 0.60,
            "min_gap_after_sec": 0.08,
            "min_rms_percentile": 0.50,
        },
        ("h", "sl", "v", "b", "pm", "x", "st", "tb", "tt", "f", "fo", "vs"),
        priority=9,
        max_rate=0.05,
    ),
    _expressive_rule(
        "tb",
        "Whammy dip on a sparse sustained phrase ending",
        {
            "min_duration_sec": 0.70,
            "min_gap_after_sec": 0.10,
            "min_rms_percentile": 0.50,
        },
        ("h", "sl", "v", "b", "pm", "x", "st", "lr", "tt", "f", "fo", "vs"),
        priority=10,
        max_rate=0.02,
    ),
    _expressive_rule(
        "tt",
        "Sparse high-energy short accent following a pitch jump or rest",
        {
            "max_duration_sec": 0.20,
            "min_rms_percentile": 0.75,
            "min_pitch_jump": 5,
            "min_gap_before_sec": 0.08,
        },
        ("h", "sl", "v", "b", "pm", "x", "st", "lr", "tb", "f", "fo", "vs"),
        priority=11,
        max_rate=0.02,
    ),
    _expressive_rule(
        "f",
        "Fade-in on a long held note with rising RMS",
        {
            "min_duration_sec": 0.80,
            "min_rms_trend_db": 3.0,
        },
        ("h", "sl", "v", "b", "pm", "x", "st", "lr", "tb", "tt", "fo", "vs"),
        priority=12,
        max_rate=0.02,
    ),
    _expressive_rule(
        "fo",
        "Fade-out on a long held note with falling RMS",
        {
            "min_duration_sec": 0.80,
            "max_rms_trend_db": -3.0,
        },
        ("h", "sl", "v", "b", "pm", "x", "st", "lr", "tb", "tt", "f", "vs"),
        priority=13,
        max_rate=0.02,
    ),
    _expressive_rule(
        "vs",
        "Volume swell on a long held note with rising-then-falling RMS",
        {
            "min_duration_sec": 0.80,
            "min_swell_db": 3.0,
        },
        ("h", "sl", "v", "b", "pm", "x", "st", "lr", "tb", "tt", "f", "fo"),
        priority=14,
        max_rate=0.02,
    ),
)

ARTICULATION_RULES: dict[str, tuple[EffectRule, ...]] = {
    "clean": CLEAN_RULES,
    "expressive": EXPRESSIVE_RULES,
}


def rules_for_preset(preset: str) -> tuple[EffectRule, ...]:
    """Return rules for ``preset`` ordered by ascending priority."""
    if preset not in ARTICULATION_RULES:
        available = ", ".join(sorted(ARTICULATION_RULES))
        raise ValueError(f"Unknown articulation preset {preset!r}; available: {available}")
    return tuple(sorted(ARTICULATION_RULES[preset], key=lambda rule: rule.priority))


def rule_by_name(preset: str, name: str) -> EffectRule:
    for rule in rules_for_preset(preset):
        if rule.name == name:
            return rule
    raise KeyError(f"Effect {name!r} is not defined in preset {preset!r}")
