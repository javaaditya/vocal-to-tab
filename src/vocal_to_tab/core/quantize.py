from __future__ import annotations

from dataclasses import dataclass

from vocal_to_tab.models import NoteEvent

GRID_BEATS = 0.25
STANDARD_DURATION_BEATS = (0.25, 0.5, 1.0, 2.0, 4.0)
DURATION_CODE_BY_BEATS = ((1, 4.0), (2, 2.0), (4, 1.0), (8, 0.5), (16, 0.25))


@dataclass(slots=True)
class QuantizedNote:
    note: NoteEvent
    start_beat: float
    duration_beats: float
    duration_code: int


def seconds_to_beats(seconds: float, bpm: float) -> float:
    return seconds * bpm / 60.0


def beats_to_seconds(beats: float, bpm: float) -> float:
    return beats * 60.0 / bpm


def quantize_beats(beats: float, grid: float = GRID_BEATS) -> float:
    return max(0.0, round(beats / grid) * grid)


def snap_duration_beats(beats: float) -> float:
    return min(STANDARD_DURATION_BEATS, key=lambda value: (abs(value - beats), value))


def duration_code(beats: float) -> int:
    return int(round(4.0 / snap_duration_beats(beats)))


def floor_duration_code(beats: float) -> int:
    for code, value in DURATION_CODE_BY_BEATS:
        if beats + 1e-9 >= value:
            return code
    return 16


def duration_parts(beats: float) -> list[int]:
    remaining = quantize_beats(beats)
    parts: list[int] = []
    for code, value in DURATION_CODE_BY_BEATS:
        while remaining + 1e-9 >= value:
            parts.append(code)
            remaining -= value
    return parts


def quantize_note(note: NoteEvent, bpm: float) -> QuantizedNote:
    start_beat = quantize_beats(seconds_to_beats(note.start_sec, bpm))
    duration_beats = snap_duration_beats(seconds_to_beats(note.duration_sec, bpm))
    return QuantizedNote(
        note=note,
        start_beat=start_beat,
        duration_beats=duration_beats,
        duration_code=duration_code(duration_beats),
    )


def quantize_notes(notes: list[NoteEvent], bpm: float) -> list[QuantizedNote]:
    result = [quantize_note(note, bpm) for note in notes]
    for idx in range(1, len(result)):
        prev_end = result[idx - 1].start_beat + result[idx - 1].duration_beats
        if result[idx].start_beat < prev_end:
            result[idx].start_beat = quantize_beats(prev_end)
    for idx in range(len(result) - 1):
        available = result[idx + 1].start_beat - result[idx].start_beat
        if available > 0 and result[idx].duration_beats > available:
            code = floor_duration_code(available)
            result[idx].duration_code = code
            result[idx].duration_beats = 4.0 / code
    return result
