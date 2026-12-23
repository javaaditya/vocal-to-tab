from __future__ import annotations

from pathlib import Path

from vocal_to_tab.core.key import normalize_key_name
from vocal_to_tab.core.quantize import (
    duration_parts,
    floor_duration_code,
    quantize_beats,
    quantize_notes,
)
from vocal_to_tab.models import Articulation, SongScore, TabNote

BAR_BEATS = 4.0
ARTICULATION_TAGS = {
    Articulation.VIBRATO: "v",
    Articulation.HAMMER_ON: "h",
    Articulation.PULL_OFF: "p",
    Articulation.SLIDE_UP: "s",
    Articulation.SLIDE_DOWN: "s",
}
LEGATO_ARTICULATIONS = frozenset(
    {
        Articulation.HAMMER_ON,
        Articulation.PULL_OFF,
        Articulation.SLIDE_UP,
        Articulation.SLIDE_DOWN,
    }
)
LEGATO_SUFFIXES = ("{h}", "{p}", "{s}")
LEGATO_BEAT_GAP_TOL = 1e-6


def _escape_title(title: str) -> str:
    return title.replace("\\", "\\\\").replace('"', '\\"')


def _articulation_suffix(articulation: Articulation) -> str:
    tag = ARTICULATION_TAGS.get(articulation)
    return f"{{{tag}}}" if tag else ""


def _strip_legato_suffix(token: str) -> str:
    for suffix in LEGATO_SUFFIXES:
        if token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def _rest_token(code: int) -> str:
    return f":{code} r"


def _alphatex_key_signature(key_name: str) -> str | None:
    if not key_name or key_name == "N/A":
        return None
    try:
        canonical = normalize_key_name(key_name)
    except ValueError:
        return None
    tonic, mode = canonical.split()
    if mode == "minor":
        return f"{tonic}m"
    return tonic


def _can_use_legato(tab_note: TabNote, prev_tab_note: TabNote | None, prev_end_beat: float, start_beat: float) -> bool:
    art = tab_note.note.articulation
    if art not in LEGATO_ARTICULATIONS:
        return True
    if prev_tab_note is None:
        return False
    if start_beat - prev_end_beat > LEGATO_BEAT_GAP_TOL:
        return False
    return tab_note.string_idx == prev_tab_note.string_idx


def _note_token(tab_note: TabNote, code: int, prev_tab_note: TabNote | None, prev_end_beat: float, start_beat: float) -> str:
    string_number = max(1, min(6, 6 - tab_note.string_idx))
    art = tab_note.note.articulation
    suffix = ""
    if art != Articulation.NONE and _can_use_legato(tab_note, prev_tab_note, prev_end_beat, start_beat):
        suffix = _articulation_suffix(art)
    return f":{code} {tab_note.fret}.{string_number}{suffix}"


def _beat_tokens(score: SongScore, bpm: float) -> list[tuple[str, float]]:
    quantized = quantize_notes([tab.note for tab in score.tab_notes], bpm)
    tokens: list[tuple[str, float]] = []
    cursor = 0.0
    prev_tab_note: TabNote | None = None
    prev_end_beat = 0.0
    for idx, (q, tab_note) in enumerate(zip(quantized, score.tab_notes)):
        start = max(q.start_beat, cursor)
        for code in duration_parts(quantize_beats(start - cursor)):
            tokens.append((_rest_token(code), BAR_BEATS / code))
        code = q.duration_code
        duration_beats = q.duration_beats
        if idx + 1 < len(quantized):
            available = quantize_beats(quantized[idx + 1].start_beat - start)
            if available > 0 and duration_beats > available:
                code = floor_duration_code(available)
                duration_beats = BAR_BEATS / code
        tokens.append((_note_token(tab_note, code, prev_tab_note, prev_end_beat, start), duration_beats))
        prev_tab_note = tab_note
        prev_end_beat = start + duration_beats
        cursor = prev_end_beat
    return tokens


def _bars(tokens: list[tuple[str, float]]) -> list[str]:
    bars: list[str] = []
    current: list[str] = []
    bar_beats = 0.0
    after_rest = True
    for token, beats in tokens:
        if bar_beats + beats > BAR_BEATS + 1e-9:
            pad = BAR_BEATS - bar_beats
            if pad > 1e-9:
                current.extend(_rest_token(code) for code in duration_parts(pad))
                after_rest = True
            bars.append(" ".join(current))
            current = []
            bar_beats = 0.0
        if token.endswith(" r"):
            after_rest = True
        else:
            if after_rest:
                token = _strip_legato_suffix(token)
            after_rest = False
        current.append(token)
        bar_beats += beats
        if bar_beats + 1e-9 >= BAR_BEATS:
            bars.append(" ".join(current))
            current = []
            bar_beats = 0.0
    if current or not bars:
        pad = BAR_BEATS - bar_beats
        if pad > 1e-9:
            current.extend(_rest_token(code) for code in duration_parts(pad))
        bars.append(" ".join(current))
    return [f"{bar} |" for bar in bars]


def export_alphatex(
    score: SongScore,
    out_path: str | Path | None = None,
    bpm: float = 120.0,
) -> Path:
    path = Path(out_path) if out_path is not None else Path("output") / f"{score.title or 'untitled'}.tex"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f'\\title "{_escape_title(score.title or "Untitled")}"',
        f"\\tempo {bpm:g}",
    ]
    key_sig = _alphatex_key_signature(score.detected_key)
    if key_sig:
        lines.append(f"\\ks {key_sig}")
    lines.extend([".", "\\ts (4 4)"])
    lines.extend(_bars(_beat_tokens(score, bpm)))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
