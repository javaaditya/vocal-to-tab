#!/usr/bin/env python3
"""Extract symbolic tab-context features and articulation labels from Guitar Pro files.

Scans ``input/gp_corpus/`` (or ``--corpus``) for ``.gp3``/``.gp4``/``.gp5``
scores, selects monophonic/melody tracks, and writes one row per melody note to
``output/gp_articulations.csv``. Features are purely symbolic (pitch/fret/string
intervals, durations, rests/gaps and neighbouring notes) so a tab-context
classifier (e.g. scikit-learn) can learn what guitarists actually play without
relying on vocal acoustic thresholds.

Usage:
    python scripts/extract_gp_articulations.py [--corpus input/gp_corpus]
                                               [--out output/gp_articulations.csv]
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import guitarpro as gp

GP_EXTENSIONS = frozenset({".gp3", ".gp4", ".gp5"})
# A track is considered monophonic/melody-like if at most 10% of its note beats
# are chords. Rests stay in the timeline so gap features capture phrasing.
MAX_CHORD_FRACTION = 0.10
MIN_MELODY_NOTES = 4

FEATURE_COLUMNS = (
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
LABEL_COLUMNS = ("is_hammer_or_pull", "is_slide", "is_bend")
META_COLUMNS = ("file", "track", "track_name", "measure", "start_beat", "midi")
CSV_COLUMNS = META_COLUMNS + FEATURE_COLUMNS + LABEL_COLUMNS

SLIDE_LABEL_TYPES = frozenset({gp.SlideType.legatoSlideTo, gp.SlideType.shiftSlideTo})


@dataclass(frozen=True, slots=True)
class _Event:
    start_beat: float
    duration_beats: float
    note: gp.Note | None  # None = rest
    midi: int | None
    measure: int


def _ticks_to_beats(ticks: int) -> float:
    return ticks / gp.Duration.quarterTime


def _is_playable(note: gp.Note) -> bool:
    return note.type in (gp.NoteType.normal, gp.NoteType.tie)


def _note_midi(track: gp.Track, note: gp.Note) -> int | None:
    index = note.string - 1
    if not 0 <= index < len(track.strings):
        return None
    return int(track.strings[index].value) + int(note.value)


def _track_events(track: gp.Track) -> tuple[list[_Event], int, int]:
    """Return timeline events plus (single_note_beats, chord_beats) counts."""
    raw: list[tuple[float, float, int, list[gp.Note]]] = []
    for measure in track.measures:
        for voice in measure.voices:
            for beat in voice.beats:
                if beat.status == gp.BeatStatus.empty:
                    continue
                start = _ticks_to_beats(measure.header.start + beat.start)
                duration = _ticks_to_beats(beat.duration.time)
                notes = [n for n in beat.notes if _is_playable(n)]
                raw.append((start, duration, measure.header.number, notes))
    raw.sort(key=lambda item: item[0])

    single_note_beats = sum(len(item[3]) == 1 for item in raw)
    chord_beats = sum(len(item[3]) > 1 for item in raw)
    events: list[_Event] = []
    for start, duration, measure_number, notes in raw:
        if len(notes) == 1:
            note = notes[0]
            events.append(_Event(start, duration, note, _note_midi(track, note), measure_number))
        elif not notes:
            events.append(_Event(start, duration, None, None, measure_number))
        # Chord beats are ignored for melody feature extraction.
    return events, single_note_beats, chord_beats


def _label(note: gp.Note) -> dict[str, int]:
    effect = note.effect
    slides = effect.slides or ()
    return {
        "is_hammer_or_pull": int(bool(effect.hammer)),
        "is_slide": int(any(slide in SLIDE_LABEL_TYPES for slide in slides)),
        "is_bend": int(bool(effect.isBend)),
    }


def _num(value: float | int | None) -> str:
    return "" if value is None else f"{value:g}" if isinstance(value, float) else str(value)


def _rows_for_track(path: Path, track: gp.Track, track_index: int) -> list[dict[str, str]]:
    events, single_beats, chord_beats = _track_events(track)
    if single_beats < MIN_MELODY_NOTES or chord_beats > MAX_CHORD_FRACTION * (single_beats + chord_beats):
        return []
    note_indices = [i for i, event in enumerate(events) if event.note is not None]
    rows: list[dict[str, str]] = []
    for pos, idx in enumerate(note_indices):
        event = events[idx]
        assert event.note is not None
        prev = events[note_indices[pos - 1]] if pos > 0 else None
        nxt = events[note_indices[pos + 1]] if pos + 1 < len(note_indices) else None
        note = event.note
        fret = int(note.value)
        string_number = int(note.string)
        pitch_delta_prev = event.midi - prev.midi if prev is not None and prev.midi is not None and event.midi is not None else None
        pitch_delta_next = nxt.midi - event.midi if nxt is not None and nxt.midi is not None and event.midi is not None else None
        fret_delta_prev = fret - int(prev.note.value) if prev is not None and prev.note is not None else None
        fret_delta_next = int(nxt.note.value) - fret if nxt is not None and nxt.note is not None else None
        same_string_prev = int(prev.note.string == string_number) if prev is not None and prev.note is not None else None
        same_string_next = int(nxt.note.string == string_number) if nxt is not None and nxt.note is not None else None
        gap_before = event.start_beat - (prev.start_beat + prev.duration_beats) if prev is not None else None
        gap_after = nxt.start_beat - (event.start_beat + event.duration_beats) if nxt is not None else None
        row: dict[str, str] = {
            "file": path.name,
            "track": str(track_index),
            "track_name": track.name or "",
            "measure": str(event.measure),
            "start_beat": _num(event.start_beat),
            "midi": _num(event.midi),
            "pitch_delta_prev": _num(pitch_delta_prev),
            "pitch_delta_next": _num(pitch_delta_next),
            "fret_delta_prev": _num(fret_delta_prev),
            "fret_delta_next": _num(fret_delta_next),
            "same_string_prev": _num(same_string_prev),
            "same_string_next": _num(same_string_next),
            "duration_beats": _num(event.duration_beats),
            "prev_duration_beats": _num(prev.duration_beats) if prev is not None else "",
            "next_duration_beats": _num(nxt.duration_beats) if nxt is not None else "",
            "gap_before_beats": _num(gap_before),
            "gap_after_beats": _num(gap_after),
            "fret": str(fret),
            "string_number": str(string_number),
        }
        row.update({name: str(value) for name, value in _label(note).items()})
        rows.append(row)
    return rows


def _parse(path: Path) -> gp.Song:
    try:
        return gp.parse(str(path))
    except UnicodeDecodeError:
        return gp.parse(str(path), encoding="utf-8")


def extract(corpus: Path, out_path: Path) -> dict[str, int]:
    files = sorted(p for p in corpus.rglob("*") if p.suffix.lower() in GP_EXTENSIONS) if corpus.is_dir() else []
    rows: list[dict[str, str]] = []
    parsed = 0
    failed = 0
    for path in files:
        try:
            song = _parse(path)
        except Exception as exc:  # noqa: BLE001 - a corrupt score must not abort the corpus
            failed += 1
            print(f"  WARNING: failed to parse {path.name}: {exc}", file=sys.stderr)
            continue
        parsed += 1
        for track_index, track in enumerate(song.tracks):
            if track.isPercussionTrack:
                continue
            rows.extend(_rows_for_track(path, track, track_index))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Files found: {len(files)} | files parsed: {parsed} | failed: {failed}")
    print(f"Total notes extracted: {len(rows)}")
    total = len(rows)
    for label in LABEL_COLUMNS:
        count = sum(int(row[label]) for row in rows)
        pct = 100.0 * count / total if total else 0.0
        print(f"  {label}: {count} ({pct:.2f}%)")
    print(f"CSV: {out_path}")
    if not files:
        print(f"{corpus} is empty and ready for .gp3/.gp4/.gp5 files.")
    return {"files": len(files), "parsed": parsed, "failed": failed, "notes": total}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("input/gp_corpus"))
    parser.add_argument("--out", type=Path, default=Path("output/gp_articulations.csv"))
    args = parser.parse_args(argv)
    extract(args.corpus, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
