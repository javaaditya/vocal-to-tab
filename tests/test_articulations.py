from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from vocal_to_tab.core.acoustic import AcousticFrameData
from vocal_to_tab.core.articulations import (
    ArticulationPlan,
    NoteEffects,
    _h_smoothness,
    _longest_run,
    _sl_smoothness,
    build_articulation_plan,
    compute_dynamics,
    load_articulation_frames,
    midi_to_hz,
)
from vocal_to_tab.core.articulations_config import (
    CLEAN_RULES,
    rule_by_name,
    rules_for_preset,
)
from vocal_to_tab.export.alphatex_export import (
    emitted_dynamic_counts,
    emitted_effect_counts,
    export_alphatex,
)
from vocal_to_tab.models import NoteEvent, SongScore, TabNote


def _frames(
    duration: float,
    f0_fn,
    *,
    step: float = 0.01,
    periodicity: float = 0.9,
    rms: float = 0.2,
) -> AcousticFrameData:
    times = np.arange(0.0, duration, step)
    f0 = np.array([f0_fn(float(t)) for t in times], dtype=float)
    return AcousticFrameData.from_arrays(
        times,
        f0,
        np.full(len(times), periodicity, dtype=float),
        np.full(len(times), rms, dtype=float),
    )


def _tab(
    midi: int,
    start: float,
    dur: float,
    *,
    string_idx: int = 2,
    fret: int = 9,
) -> TabNote:
    return TabNote(
        note=NoteEvent(midi=midi, start_sec=start, duration_sec=dur, confidence=1.0),
        string_idx=string_idx,
        fret=fret,
    )


def _score(notes: list[TabNote], key: str = "F# minor") -> SongScore:
    return SongScore(title="Test", detected_key=key, suggested_transpose=0, tab_notes=notes)


def _h_pair_frames(
    start: float = 0.0,
    dur: float = 0.4,
    *,
    midi_a: int = 64,
    midi_b: int = 66,
    dip_db: float = 0.0,
    jump_db: float = 0.0,
    periodicity: float = 0.9,
) -> AcousticFrameData:
    boundary = start + dur
    src, tgt = midi_to_hz(midi_a), midi_to_hz(midi_b)
    base_rms = 0.2

    def f0_fn(t: float) -> float:
        return src if t < boundary else tgt

    def rms_fn(t: float) -> float:
        # A dip (gap/attack) or jump right after the boundary breaks legato.
        if boundary <= t < boundary + 0.05:
            return base_rms * 10 ** ((jump_db - dip_db) / 20.0)
        return base_rms

    times = np.arange(0.0, boundary + dur + 0.1, 0.01)
    return AcousticFrameData.from_arrays(
        times,
        np.array([f0_fn(float(t)) for t in times], dtype=float),
        np.full(len(times), periodicity, dtype=float),
        np.array([rms_fn(float(t)) for t in times], dtype=float),
    )


def test_clean_preset_table_is_data_driven_and_only_allows_listened_effects() -> None:
    assert tuple(rule.name for rule in rules_for_preset("clean")) == ("sl", "h", "v", "dy")
    assert {rule.name for rule in CLEAN_RULES} == {"h", "sl", "v", "dy"}
    for rule in CLEAN_RULES:
        assert rule.preset == "clean"
        assert rule.required_cue
        assert rule.preconditions
        assert isinstance(rule.conflicts, tuple)
        assert rule.priority >= 1
    assert rule_by_name("clean", "h").conflicts == ("sl", "v")
    assert rule_by_name("clean", "sl").conflicts == ("h", "v")
    assert rule_by_name("clean", "h").max_rate == 0.10
    # Effects rejected in the listening test must not appear in `clean`.
    assert not {"g", "nh", "tr", "waho", "wahc", "b", "pm", "x", "st", "lr", "tb", "tt", "f", "fo", "vs"} & {
        rule.name for rule in CLEAN_RULES
    }
    with pytest.raises(ValueError, match="Unknown articulation preset"):
        rules_for_preset("expressive")


@pytest.mark.parametrize(
    ("override", "expected"),
    [
        ({}, True),
        ({"midi_b": 70, "fret_b": 15}, False),  # 4-fret span -> too wide for h
        ({"periodicity": 0.45}, False),  # < 0.5 near boundary
        ({"dip_db": 7.0}, False),  # >= 6 dB dip
        ({"jump_db": 4.0}, False),  # > 3 dB jump after
    ],
)
def test_h_preconditions(override: dict[str, object], expected: bool) -> None:
    midi_b = int(override.get("midi_b", 66))
    fret_b = int(override.get("fret_b", 11))
    frames = _h_pair_frames(
        periodicity=float(override.get("periodicity", 0.9)),
        dip_db=float(override.get("dip_db", 0.0)),
        jump_db=float(override.get("jump_db", 0.0)),
    )
    a, b = _tab(64, 0.0, 0.4, fret=9), _tab(midi_b, 0.4, 0.4, fret=fret_b)
    result = _h_smoothness(frames, a, b, rule_by_name("clean", "h"))
    assert (result is not None) is expected


def test_h_rejects_gap_over_30ms_and_rest_between() -> None:
    frames = _h_pair_frames()
    a, b = _tab(64, 0.0, 0.4, fret=9), _tab(66, 0.44, 0.4, fret=11)
    assert _h_smoothness(frames, a, b, rule_by_name("clean", "h")) is None
    # Different string also fails.
    b_other = _tab(66, 0.4, 0.4, string_idx=3, fret=6)
    assert _h_smoothness(frames, a, b_other, rule_by_name("clean", "h")) is None


def test_sl_detects_80_250ms_glide_and_overrides_h_on_shared_note() -> None:
    # Pair (0,1): 2-semitone fast step -> h cue. Pair (1,2): 3-semitone,
    # 0.10 s glide -> sl cue. Both target note 1, but sl has higher priority
    # and h never shares a note with sl.
    n64, n66, n69 = midi_to_hz(64), midi_to_hz(66), midi_to_hz(69)
    g0, g1 = 0.76, 0.86

    def f0_fn(t: float) -> float:
        if t < 0.4:
            return n64
        if t <= g0:
            return n66
        if t >= g1:
            return n69
        frac = (t - g0) / (g1 - g0)
        return n66 * (n69 / n66) ** frac

    frames = _frames(1.2, f0_fn)
    # Pad with steady same-pitch notes so the 10% rate cap permits one sl tag.
    notes = [
        _tab(64, 0.0, 0.4, fret=9),
        _tab(66, 0.4, 0.4, fret=11),
        _tab(69, 0.8, 0.4, fret=14),
    ] + [_tab(69, 1.2 + i * 0.4, 0.4, fret=14) for i in range(9)]
    frames = _frames(notes[-1].note.start_sec + 1.0, f0_fn)
    h_rule, sl_rule = rule_by_name("clean", "h"), rule_by_name("clean", "sl")
    assert _h_smoothness(frames, notes[0], notes[1], h_rule) is not None
    assert _sl_smoothness(frames, notes[1], notes[2], sl_rule) is not None
    plan = build_articulation_plan(_score(notes), frames, "clean")
    assert [eff.legato for eff in plan.effects] == [None, "sl"] + [None] * 10


def test_sl_rejects_small_interval_and_slow_glide() -> None:
    src, tgt = midi_to_hz(64), midi_to_hz(65)  # 1 semitone
    frames = _frames(1.2, lambda t: src if t < 0.4 else tgt)
    a, b = _tab(64, 0.0, 0.4, fret=9), _tab(65, 0.4, 0.4, fret=10)
    assert _sl_smoothness(frames, a, b, rule_by_name("clean", "sl")) is None

    src, tgt = midi_to_hz(64), midi_to_hz(67)
    frames = _frames(1.2, lambda t: src if t < 0.4 else tgt)
    a, b = _tab(64, 0.0, 0.4, fret=9), _tab(67, 0.4, 0.4, fret=12)
    assert _sl_smoothness(frames, a, b, rule_by_name("clean", "sl")) is None  # step, not 80-250 ms glide


def test_vibrato_detected_only_in_core_window_with_4_5_to_7_5hz_and_30_150_cents() -> None:
    start, dur = 0.5, 1.0
    core_lo, core_hi = start + 0.15, start + dur - 0.05

    def vibrato(freq: float, depth_cents: float, window: tuple[float, float]):
        def f0_fn(t: float) -> float:
            if window[0] <= t <= window[1]:
                cents = depth_cents * np.sin(2.0 * np.pi * freq * (t - window[0]))
                return midi_to_hz(64) * 2.0 ** (cents / 1200.0)
            return midi_to_hz(64)
        return _frames(2.0, f0_fn)

    note = _tab(64, start, dur)
    for freq, depth in ((5.0, 60.0), (6.0, 100.0), (7.0, 140.0)):
        plan = build_articulation_plan(_score([note]), vibrato(freq, depth, (core_lo, core_hi)), "clean")
        assert plan.effects[0].vibrato is True

    for freq, depth, window in (
        (6.0, 60.0, (start, start + 0.15)),  # only in skipped head
        (3.0, 60.0, (core_lo, core_hi)),  # below 4.5 Hz
        (9.0, 60.0, (core_lo, core_hi)),  # above 7.5 Hz
        (6.0, 20.0, (core_lo, core_hi)),  # shallower than 30 cents
        (6.0, 200.0, (core_lo, core_hi)),  # deeper than 150 cents
    ):
        plan = build_articulation_plan(_score([note]), vibrato(freq, depth, window), "clean")
        assert plan.effects[0].vibrato is False

    short = _tab(64, start, 0.30)
    plan = build_articulation_plan(_score([short]), vibrato(6.0, 60.0, (start + 0.15, start + 0.25)), "clean")
    assert plan.effects[0].vibrato is False


def test_dynamics_maps_rms_quartiles_to_p_mp_mf_f() -> None:
    notes = [_tab(64, i * 0.5, 0.4) for i in range(4)]
    levels = [0.01, 0.05, 0.20, 1.0]
    times = np.arange(0.0, 2.0, 0.01)
    rms = np.array([levels[min(int(t // 0.5), 3)] for t in times], dtype=float)
    frames = AcousticFrameData.from_arrays(
        times,
        np.full(len(times), midi_to_hz(64)),
        np.full(len(times), 0.9),
        rms,
    )
    assert compute_dynamics(frames, notes, rule_by_name("clean", "dy")) == ["p", "mp", "mf", "f"]


def test_h_capped_at_10_percent_ranked_by_smoothness_with_max_2_in_a_row() -> None:
    count = 50
    src, tgt = midi_to_hz(64), midi_to_hz(66)
    times = np.arange(0.0, count * 0.4 + 0.2, 0.01)
    # Make pairs 0..2 deliberately rougher (small RMS dip near boundary) than the rest.
    rms = np.full(len(times), 0.2)
    for idx in range(3):
        b = (idx + 1) * 0.4
        rms[(times >= b - 0.05) & (times < b)] *= 10 ** (-5.2 / 20.0)
    frames = AcousticFrameData.from_arrays(
        times,
        np.array([src if (int(t // 0.4) % 2 == 0) else tgt for t in times], dtype=float),
        np.full(len(times), 0.9),
        rms,
    )
    notes = [
        _tab(64 if i % 2 == 0 else 66, i * 0.4, 0.4, fret=9 if i % 2 == 0 else 11)
        for i in range(count)
    ]
    plan = build_articulation_plan(_score(notes), frames, "clean")
    selected = [i for i, eff in enumerate(plan.effects) if eff.legato == "h"]
    assert len(selected) == 5  # floor(0.10 * 50)
    assert _longest_run(set(selected)) <= 2
    assert not set(selected) & {0, 1, 2}  # rougher pairs lost to smoother ones


def test_plan_counts_and_percentages() -> None:
    plan = ArticulationPlan(
        preset="clean",
        effects=(
            NoteEffects(legato="h", dynamics="mf"),
            NoteEffects(vibrato=True, dynamics="f"),
            NoteEffects(dynamics="p"),
        ),
    )
    assert plan.counts() == {"h": 1, "sl": 0, "v": 1, "dy": 3}
    assert plan.percentages(4)["h"] == pytest.approx(25.0)
    assert plan.dynamic_counts() == {"p": 1, "mp": 0, "mf": 1, "f": 1}
    assert ArticulationPlan(preset="clean", effects=()).percentages() == {
        "h": 0.0, "sl": 0.0, "v": 0.0, "dy": 0.0
    }


def test_plan_export_emits_tied_legato_last_piece_vibrato_and_dynamics(tmp_path) -> None:
    from vocal_to_tab.core.articulations import NoteEffects

    notes = [
        _tab(64, 0.0, 0.5, fret=9),
        _tab(66, 0.5, 0.5, fret=11),
        _tab(66, 1.0, 0.5, fret=11),
        _tab(66, 1.5, 1.0, fret=11),  # beats 3..5 -> tied across bar 1
        _tab(69, 2.5, 0.5, fret=14),
    ]
    score = _score(notes)
    before = [(t.note.midi, t.note.start_sec, t.note.duration_sec, t.string_idx, t.fret) for t in notes]
    plan = ArticulationPlan(
        preset="clean",
        effects=(
            NoteEffects(legato="h", dynamics="p"),
            NoteEffects(dynamics="mp"),
            NoteEffects(dynamics="mf"),
            NoteEffects(legato="sl", dynamics="f"),
            NoteEffects(vibrato=True, dynamics="mf"),
        ),
    )
    path = export_alphatex(score, tmp_path / "plan.tex", bpm=120.0, plan=plan)
    text = path.read_text(encoding="utf-8")
    assert "\\ks F#minor" in text
    assert ":4 9.4{h}{dy p} :4 11.4{dy mp} :4 11.4{dy mf} :4 11.4{dy f} |" in text
    assert ":4 -.4{sl} :4 14.4{v}{dy mf} :2 r |" in text
    assert "{s}" not in text and "{p}" not in text
    assert before == [(t.note.midi, t.note.start_sec, t.note.duration_sec, t.string_idx, t.fret) for t in notes]


def test_plan_export_strips_legato_after_rest(tmp_path) -> None:
    from vocal_to_tab.core.articulations import NoteEffects

    notes = [_tab(64, 0.0, 0.5, fret=9), _tab(66, 0.75, 0.5, fret=11)]
    plan = ArticulationPlan(preset="clean", effects=(NoteEffects(legato="h"), NoteEffects()))
    text = export_alphatex(_score(notes), tmp_path / "rest.tex", bpm=120.0, plan=plan).read_text(encoding="utf-8")
    assert ":4 9.4 :8 r :4 11.4 :4 r :8 r |" in text
    assert "{h}" not in text


def test_emitted_effect_counts_match_exported_tokens() -> None:
    tex = "\n:4 9.4{h}{dy p} :4 11.4{sl}{dy mf} :4 14.4{v}{dy f} |"
    assert emitted_effect_counts(tex) == {"h": 1, "sl": 1, "v": 1, "dy": 3}
    assert emitted_dynamic_counts(tex) == {"p": 1, "mp": 0, "mf": 1, "f": 1}
    assert emitted_effect_counts(":4 9.4{b (0 4 0)}{pm} |") == {"h": 0, "sl": 0, "v": 0, "dy": 0}


def test_load_articulation_frames_from_npz_with_probs_and_no_rms(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    times = np.arange(0.0, 0.20, 0.01)
    cache = tmp_path / "cache.npz"
    np.savez_compressed(cache, times=times, f0=np.full(len(times), 440.0), probs=np.full(len(times), 0.8))
    monkeypatch.setattr(
        "librosa.load",
        lambda _path, **_kwargs: (np.ones(3200, dtype=float), 16000),
    )
    data = load_articulation_frames("dummy.wav", cache)
    assert data.times.shape == times.shape
    assert np.allclose(data.periodicity, 0.8)
    assert np.allclose(data.rms[8:-8], 1.0)  # centered RMS tapers at the edges
