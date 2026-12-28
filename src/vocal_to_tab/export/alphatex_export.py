from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

from vocal_to_tab.core.key import normalize_key_name
from vocal_to_tab.core.quantize import (
    duration_parts,
    floor_duration_code,
    quantize_beats,
    quantize_notes,
)
from vocal_to_tab.core.articulations import ArticulationPlan
from vocal_to_tab.models import Articulation, SongScore, TabNote

BAR_BEATS = 4.0
# AlphaTab 1.9.0 note-effect tokens: {h} = hammer-on/pull-off (first note of pair,
# direction from next fret on the same string), {sl} = legato slide, {v} = vibrato,
# {b (0 4 0)} = bend-and-release (quarter tones, 4 = whole step).
# {s} (bass slap) and {p} (bass pop) are NEVER used for slides or pull-offs.
ARTICULATION_TAGS = {
    Articulation.VIBRATO: "v",
    Articulation.HAMMER_ON: "h",
    Articulation.PULL_OFF: "h",
    Articulation.SLIDE_UP: "sl",
    Articulation.SLIDE_DOWN: "sl",
    Articulation.BEND: "b (0 4 0)",
}
LEGATO_ARTICULATIONS = frozenset(
    {
        Articulation.HAMMER_ON,
        Articulation.PULL_OFF,
        Articulation.SLIDE_UP,
        Articulation.SLIDE_DOWN,
    }
)
LEGATO_BEAT_GAP_TOL = 1e-6
LEGATO_MAX_FRET_DELTA = 3
MAX_CONNECTED_GAP_BEATS = 0.25
BEND_WHOLE_STEP_FRETS = 2  # {b (0 4 0)} = 4 quarter-tones = whole step up
GUITAR_TUNING_DIRECTIVE = "\\tuning E4 B3 G3 D3 A2 E2"
# AlphaTab 1.9.0 parses \ks with a single argument that must appear in BOTH
# AlphaTex1EnumMappings.keySignature and keySignatureType. Shorthand minor tokens
# (e.g. "Am", "Em") are NOT in keySignatureType; minor keys require explicit
# "<tonic>minor" names. Indexed by canonical sharp pitch class (normalize_key_name
# converts flats to sharps), so Dbm -> C#minor, Gbm -> F#minor, Bbm -> A#minor.
ALPHATEX_MAJOR_KEYS = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")
ALPHATEX_MINOR_KEYS = (
    "Cminor",
    "C#minor",
    "Dminor",
    "D#minor",
    "Eminor",
    "Fminor",
    "F#minor",
    "Gminor",
    "G#minor",
    "Aminor",
    "A#minor",
    "Bminor",
)
SHARP_TO_PITCH_CLASS = {"C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5,
                        "F#": 6, "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11}
DEFAULT_PLAYBACK_INSTRUMENT = "Tenor Sax"
GM_PROGRAM_BY_INSTRUMENT = {
    "guitar": 27,
    "electric guitar clean": 27,
    "tenor sax": 66,
    "voice oohs": 53,
    "synth voice": 54,
}


@dataclass(slots=True)
class _Beat:
    """One quantized timeline beat (rest, full note, or bar-crossing tie piece)."""

    start_beat: float
    duration_beats: float
    code: int
    is_rest: bool = False
    tab_note: TabNote | None = None
    tab_note_index: int | None = None
    string_number: int | None = None
    fret: int | None = None
    is_tie_origin: bool = False
    is_tie_destination: bool = False


def _escape_title(title: str) -> str:
    return title.replace("\\", "\\\\").replace('"', '\\"')


def _legato_tag(articulation: Articulation) -> str:
    tag = ARTICULATION_TAGS.get(articulation)
    return f"{{{tag}}}" if tag in ("h", "sl") else ""


def _non_legato_tags(articulation: Articulation) -> str:
    # Bends are emitted by _bend_fret_and_tag together with their fret offset.
    if articulation == Articulation.VIBRATO:
        return "{v}"
    return ""


def _bend_fret_and_tag(piece: _Beat, plan: ArticulationPlan | None) -> tuple[int | None, str]:
    """Apply the whole-step bend trap fix on emitted notes.

    GAME's pitch is the *target* pitch to be heard. A ``{b (0 4 0)}`` bend up a
    whole step must therefore start 2 frets lower on the same string; if that
    starting fret would be < 1, the bend is stripped instead.
    """
    if piece.tab_note is None or piece.is_tie_destination or piece.fret is None:
        return piece.fret, ""
    if plan is not None:
        if (
            piece.tab_note_index is None
            or not 0 <= piece.tab_note_index < len(plan.effects)
            or not plan.effects[piece.tab_note_index].bend
        ):
            return piece.fret, ""
    elif piece.tab_note.note.articulation != Articulation.BEND:
        return piece.fret, ""
    start_fret = piece.fret - BEND_WHOLE_STEP_FRETS
    if start_fret < 1:
        return piece.fret, ""
    return start_fret, "{b (0 4 0)}"


def _alphatex_key_signature(key_name: str) -> str | None:
    if not key_name or key_name == "N/A":
        return None
    try:
        canonical = normalize_key_name(key_name)
    except ValueError:
        return None
    tonic, mode = canonical.split()
    table = ALPHATEX_MINOR_KEYS if mode == "minor" else ALPHATEX_MAJOR_KEYS
    return table[SHARP_TO_PITCH_CLASS[tonic]]


def _legato_tag_for_pair(
    current: _Beat, following: _Beat | None, plan: ArticulationPlan | None = None
) -> str:
    """Return the single validated AlphaTab 1.9.0 ``{h}``/``{sl}`` tag for ``current``.

    Validation happens on emitted (post-quantization) beats: the tag sits on the
    FIRST note of a same-string pair, never on a rest, on an earlier piece of a
    bar-crossing tie, or after an inserted rest/gap. A bar-crossing tied note can
    be the *destination* of a legato pair (AlphaTab 1.9.0 links to its first
    piece), but never its origin tag on an earlier tied segment.
    """
    if following is None or following.is_rest or following.is_tie_destination:
        return ""
    if current.is_rest or current.is_tie_origin or current.tab_note is None or following.tab_note is None:
        return ""
    if following.start_beat - (current.start_beat + current.duration_beats) > LEGATO_BEAT_GAP_TOL:
        return ""
    if (
        current.string_number is None
        or following.string_number is None
        or current.fret is None
        or following.fret is None
    ):
        return ""
    if current.string_number != following.string_number or current.fret == following.fret:
        return ""
    fret_delta = abs(following.fret - current.fret)
    if plan is not None:
        if (
            current.tab_note_index is None
            or following.tab_note_index != current.tab_note_index + 1
            or not 0 <= current.tab_note_index < len(plan.effects)
        ):
            return ""
        tag = plan.effects[current.tab_note_index].legato
        if tag not in ("h", "sl") or fret_delta > (4 if tag == "h" else 12):
            return ""
        return f"{{{tag}}}"
    if following.tab_note.note.articulation not in LEGATO_ARTICULATIONS or fret_delta > LEGATO_MAX_FRET_DELTA:
        return ""
    return _legato_tag(following.tab_note.note.articulation)


def _can_use_legato(current: _Beat, following: _Beat | None, plan: ArticulationPlan | None = None) -> bool:
    """Compatibility wrapper: True iff a single {h}/{sl} tag is valid on ``current``."""
    return bool(_legato_tag_for_pair(current, following, plan))


def _timeline(score: SongScore, bpm: float) -> list[_Beat]:
    """Build a continuous quantized beat timeline of rests and notes."""
    quantized = quantize_notes([tab.note for tab in score.tab_notes], bpm)
    for idx in range(1, len(quantized)):
        prev_raw = score.tab_notes[idx - 1].note
        curr_raw = score.tab_notes[idx].note
        raw_gap = curr_raw.start_sec - (prev_raw.start_sec + prev_raw.duration_sec)
        prev_end = quantized[idx - 1].start_beat + quantized[idx - 1].duration_beats
        gap = quantized[idx].start_beat - prev_end
        if raw_gap <= 1e-6 and 0.0 < gap <= MAX_CONNECTED_GAP_BEATS + 1e-9:
            quantized[idx].start_beat = prev_end

    events: list[_Beat] = []
    cursor = 0.0
    for idx, (q, tab_note) in enumerate(zip(quantized, score.tab_notes)):
        start = max(q.start_beat, cursor)
        for code in duration_parts(quantize_beats(start - cursor)):
            beats = BAR_BEATS / code
            events.append(_Beat(cursor, beats, code, is_rest=True))
            cursor += beats
        code = q.duration_code
        duration_beats = q.duration_beats
        if idx + 1 < len(quantized):
            available = quantize_beats(quantized[idx + 1].start_beat - start)
            if available > 0 and duration_beats > available:
                code = floor_duration_code(available)
                duration_beats = BAR_BEATS / code
        string_number = max(1, min(6, 6 - tab_note.string_idx))
        events.append(
            _Beat(
                start,
                duration_beats,
                code,
                tab_note=tab_note,
                tab_note_index=idx,
                string_number=string_number,
                fret=tab_note.fret,
            )
        )
        cursor = start + duration_beats
    return events


def _split_into_bars(events: list[_Beat]) -> list[list[_Beat]]:
    """Split bar-crossing notes with tie destinations instead of rest-padding."""
    bars: list[list[_Beat]] = [[]]
    for event in events:
        pos = event.start_beat
        end = pos + event.duration_beats
        first_piece = True
        while pos < end - 1e-9:
            bar_index = math.floor((pos + 1e-9) / BAR_BEATS)
            while len(bars) <= bar_index:
                bars.append([])
            bar_end = (bar_index + 1) * BAR_BEATS
            seg_end = min(end, bar_end)
            codes = duration_parts(quantize_beats(seg_end - pos))
            is_last_segment = seg_end >= end - 1e-9
            for idx, code in enumerate(codes):
                beats = BAR_BEATS / code
                is_last = is_last_segment and idx == len(codes) - 1
                if event.is_rest:
                    piece = _Beat(0.0, beats, code, is_rest=True)
                else:
                    piece = _Beat(
                        0.0,
                        beats,
                        code,
                        tab_note=event.tab_note,
                        tab_note_index=event.tab_note_index,
                        string_number=event.string_number,
                        fret=event.fret,
                        is_tie_destination=not first_piece,
                        is_tie_origin=not is_last,
                    )
                bars[bar_index].append(piece)
                first_piece = False
                pos += beats
    used = sum(piece.duration_beats for piece in bars[-1])
    if used < BAR_BEATS - 1e-9:
        for code in duration_parts(quantize_beats(BAR_BEATS - used)):
            bars[-1].append(_Beat(0.0, BAR_BEATS / code, code, is_rest=True))
    return bars


def _flatten_with_beats(bars: list[list[_Beat]]) -> list[tuple[_Beat, float]]:
    flat: list[tuple[_Beat, float]] = []
    for bar_index, bar in enumerate(bars):
        beat = 0.0
        for piece in bar:
            flat.append((piece, bar_index * BAR_BEATS + beat))
            beat += piece.duration_beats
    return flat


def _format_piece(piece: _Beat, legato_tag: str, effects: str) -> str:
    duration = f":{piece.code}"
    if piece.is_rest:
        return f"{duration} r"
    assert piece.string_number is not None
    note = f"-.{piece.string_number}" if piece.is_tie_destination else f"{piece.fret}.{piece.string_number}"
    return f"{duration} {note}{legato_tag}{effects}"


def _instrument_directive(instrument: str | int | None) -> str | None:
    if instrument is None:
        return None
    if isinstance(instrument, int):
        if 0 <= instrument <= 127:
            return f"\\instrument {instrument}"
        return None
    key = instrument.strip().lower()
    if key.isdigit():
        return _instrument_directive(int(key))
    program = GM_PROGRAM_BY_INSTRUMENT.get(key)
    if program is not None:
        return f"\\instrument {program}"
    escaped = instrument.replace("\\", "\\\\").replace('"', '\\"')
    return f'\\instrument "{escaped}"'


def _bars(
    score: SongScore,
    bpm: float,
    instrument: str | int | None = None,
    plan: ArticulationPlan | None = None,
) -> list[str]:
    """Build alphaTex metadata header + tied bar lines (no rest-padding drift)."""
    lines = [
        f'\\title "{_escape_title(score.title or "Untitled")}"',
        f"\\tempo {bpm:g}",
    ]
    key_sig = _alphatex_key_signature(score.detected_key)
    if key_sig:
        lines.append(f"\\ks {key_sig}")
    lines.append(GUITAR_TUNING_DIRECTIVE)
    directive = _instrument_directive(instrument)
    if directive:
        lines.append(directive)
    lines.extend([".", "\\ts (4 4)"])
    lines.extend(_bar_lines(score, bpm, plan))
    return lines


def _plan_effects(piece: _Beat, plan: ArticulationPlan, legato: str, bend_tag: str) -> str:
    """Render up to two AlphaTab 1.9.0 brace groups: note effects, then beat effects.

    AlphaTex accepts one note-effect group (immediately after ``fret.string``)
    and one beat-effect group; multiple properties belong inside the same group,
    separated by spaces. Legato sits first in the note group.
    """
    if piece.tab_note is None or piece.tab_note_index is None:
        return ""
    if not 0 <= piece.tab_note_index < len(plan.effects):
        return ""
    eff = plan.effects[piece.tab_note_index]
    # A bar-crossing tie destination may carry the legato tag (AlphaTab 1.9.0
    # links it to the next note), but never any other effect.
    if piece.is_tie_destination:
        return f"{{{legato.strip('{}')}}}" if legato else ""
    note_props = [token for token in (
        legato.strip("{}"),
        "v" if eff.vibrato else "",
        bend_tag.strip("{}") if eff.bend else "",
        "pm" if eff.pm else "",
        "x" if eff.x else "",
        "st" if eff.st else "",
        "lr" if eff.lr else "",
    ) if token]
    beat_props = [token for token in (
        f"dy {eff.dynamics}" if eff.dynamics is not None else "",
        "f" if eff.f else "",
        "fo" if eff.fo else "",
        "vs" if eff.vs else "",
        "tt" if eff.tt else "",
        "tb (0 -4 0)" if eff.tb else "",
    ) if token]
    note_group = f"{{{ ' '.join(note_props) }}}" if note_props else ""
    beat_group = f"{{{ ' '.join(beat_props) }}}" if beat_props else ""
    return note_group + beat_group


def _bar_lines(score: SongScore, bpm: float, plan: ArticulationPlan | None = None) -> list[str]:
    bars = _split_into_bars(_timeline(score, bpm))
    flat = _flatten_with_beats(bars)
    for piece, start_beat in flat:
        piece.start_beat = start_beat
    tokens: list[str] = []
    for idx, (piece, _start_beat) in enumerate(flat):
        following = flat[idx + 1][0] if idx + 1 < len(flat) else None
        emitted_fret, bend_tag = _bend_fret_and_tag(piece, plan)
        piece.fret = emitted_fret
        legato = _legato_tag_for_pair(piece, following, plan)
        if plan is not None:
            effects = _plan_effects(piece, plan, legato, bend_tag)
            tokens.append(_format_piece(piece, "", effects))
        else:
            effects = bend_tag + (
                _non_legato_tags(piece.tab_note.note.articulation)
                if piece.tab_note is not None and not piece.is_tie_destination
                else ""
            )
            tokens.append(_format_piece(piece, legato, effects))
    bar_texts: list[str] = []
    offset = 0
    for bar in bars:
        bar_texts.append(" ".join(tokens[offset : offset + len(bar)]) + " |")
        offset += len(bar)
    return bar_texts


def export_alphatex(
    score: SongScore,
    out_path: str | Path | None = None,
    bpm: float = 120.0,
    instrument: str | int | None = None,
    plan: ArticulationPlan | None = None,
) -> Path:
    path = Path(out_path) if out_path is not None else Path("output") / f"{score.title or 'untitled'}.tex"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = _bars(score, bpm, instrument, plan)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


EFFECT_PROPERTY_RE = re.compile(r"dy (?:p|mp|mf|f)|b \(0 4 0\)|tb \(0 -4 0\)|\S+")
EFFECT_NAMES: tuple[str, ...] = (
    "h", "sl", "v", "dy", "b", "pm", "x", "st", "lr", "tb", "tt", "f", "fo", "vs"
)
_EFFECT_TOKEN_MAP = {
    "b (0 4 0)": "b",
    "tb (0 -4 0)": "tb",
    **{f"dy {level}": "dy" for level in ("p", "mp", "mf", "f")},
}


def emitted_effect_counts(tex: str) -> dict[str, int]:
    """Count effects actually present in the exported alphaTex (post-guardrails)."""
    counts: dict[str, int] = {name: 0 for name in EFFECT_NAMES}
    for group in re.findall(r"\{([^{}]*)\}", tex):
        for token in EFFECT_PROPERTY_RE.findall(group):
            name = _EFFECT_TOKEN_MAP.get(token, token)
            if name in counts:
                counts[name] += 1
    return counts


def emitted_dynamic_counts(tex: str) -> dict[str, int]:
    """Count ``{dy p|mp|mf|f}`` beat-effect tokens in exported alphaTex."""
    found = re.findall(r"\{dy (p|mp|mf|f)\}", tex)
    return {level: found.count(level) for level in ("p", "mp", "mf", "f")}


# All spellings in ALPHATEX_MAJOR_KEYS / ALPHATEX_MINOR_KEYS are accepted by
# AlphaTab 1.9.0 as a single \ks argument (keySignature ∩ keySignatureType).
