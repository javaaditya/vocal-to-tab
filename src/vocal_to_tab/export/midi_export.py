from __future__ import annotations

from collections import Counter
from pathlib import Path

import mido

from vocal_to_tab.models import Articulation, SongScore


ARTICULATION_CC = {
    Articulation.SLIDE_UP: 102,
    Articulation.SLIDE_DOWN: 103,
    Articulation.HAMMER_ON: 104,
    Articulation.PULL_OFF: 105,
    Articulation.VIBRATO: 106,
}


def _clamp(value: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, value))


def _velocity(confidence: float) -> int:
    # scale [0,1] confidence to a musical velocity range
    return _clamp(int(round(40 + max(0.0, min(1.0, confidence)) * 70)), 1, 127)


def export_midi(
    score: SongScore,
    out_path: str | Path,
    ticks_per_beat: int = 480,
    tempo_bpm: float = 120.0,
    program: int = 27,
) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    mid = mido.MidiFile(ticks_per_beat=ticks_per_beat)
    track = mido.MidiTrack()
    mid.tracks.append(track)

    tempo = mido.bpm2tempo(tempo_bpm)
    track.append(mido.MetaMessage("track_name", name=score.title or "Vocal Lead", time=0))
    track.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))
    track.append(mido.Message("program_change", program=_clamp(program, 0, 127), time=0))

    events: list[tuple[int, int, mido.Message]] = []  # (abs_tick, order, msg)
    for tab_note in score.tab_notes:
        note = tab_note.note
        start_tick = int(round(mido.second2tick(max(0.0, note.start_sec), ticks_per_beat, tempo)))
        end_tick = int(round(mido.second2tick(max(0.0, note.start_sec + max(note.duration_sec, 0.01)), ticks_per_beat, tempo)))
        if end_tick <= start_tick:
            end_tick = start_tick + 1
        vel = _velocity(note.confidence)
        pitch = _clamp(int(note.midi), 0, 127)
        events.append((start_tick, 1, mido.Message("note_on", note=pitch, velocity=vel, time=0)))
        events.append((end_tick, 0, mido.Message("note_off", note=pitch, velocity=0, time=0)))

    events.sort(key=lambda e: (e[0], e[1]))
    last_tick = 0
    for abs_tick, _order, msg in events:
        delta = max(0, abs_tick - last_tick)
        msg.time = delta
        track.append(msg)
        last_tick = abs_tick

    track.append(mido.MetaMessage("end_of_track", time=0))
    mid.save(path)
    return path


def articulation_counts(score: SongScore) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for tab_note in score.tab_notes:
        art = tab_note.note.articulation
        if art != Articulation.NONE:
            counts[art.value] += 1
    return dict(counts)
