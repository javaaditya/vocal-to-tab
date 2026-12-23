from __future__ import annotations

from pathlib import Path

import mido

from vocal_to_tab.export.midi_export import articulation_counts, export_midi
from vocal_to_tab.models import Articulation, NoteEvent, SongScore, TabNote


def _note(midi: int, start: float, dur: float = 0.4, conf: float = 0.8, art: Articulation = Articulation.NONE) -> TabNote:
    return TabNote(
        note=NoteEvent(midi=midi, start_sec=start, duration_sec=dur, confidence=conf, articulation=art),
        string_idx=2,
        fret=5,
    )


def test_export_midi_creates_file_and_notes(tmp_path: Path) -> None:
    score = SongScore(
        title="Test",
        detected_key="E minor",
        suggested_transpose=0,
        tab_notes=[_note(52, 0.0, 0.5, 0.9), _note(55, 0.5, 0.25, 0.6)],
    )
    out = tmp_path / "out.mid"
    saved = export_midi(score, out)

    assert saved == out
    assert out.exists()
    mid = mido.MidiFile(out)
    assert len(mid.tracks) == 1
    msgs = [m for m in mid.tracks[0] if m.type in {"note_on", "note_off"}]
    assert [(m.type, m.note, m.velocity) for m in msgs] == [
        ("note_on", 52, 103),
        ("note_off", 52, 0),
        ("note_on", 55, 82),
        ("note_off", 55, 0),
    ]
    # second note starts when first ends (adjacent) -> non-negative timing and correct order
    note_ons = [m for m in mid.tracks[0] if m.type == "note_on"]
    assert note_ons[1].time >= 0
    assert sum(m.time for m in mid.tracks[0]) > 0


def test_export_midi_uses_clean_guitar_program(tmp_path: Path) -> None:
    score = SongScore(title="Clean", detected_key="C major", suggested_transpose=0, tab_notes=[_note(60, 0.0)])
    out = export_midi(score, tmp_path / "clean.mid")
    mid = mido.MidiFile(out)
    programs = [m.program for m in mid.tracks[0] if m.type == "program_change"]
    assert programs == [27]


def test_export_midi_configurable_program(tmp_path: Path) -> None:
    score = SongScore(title="Custom", detected_key="C major", suggested_transpose=0, tab_notes=[_note(60, 0.0)])
    out = export_midi(score, tmp_path / "custom.mid", program=30)
    mid = mido.MidiFile(out)
    programs = [m.program for m in mid.tracks[0] if m.type == "program_change"]
    assert programs == [30]


def test_export_midi_omits_articulation_cc_and_counts(tmp_path: Path) -> None:
    score = SongScore(
        title="Art",
        detected_key="C major",
        suggested_transpose=0,
        tab_notes=[
            _note(60, 0.0, 0.2, 0.8, Articulation.SLIDE_UP),
            _note(62, 0.25, 0.2, 0.8, Articulation.HAMMER_ON),
            _note(60, 0.5, 0.5, 0.8, Articulation.VIBRATO),
        ],
    )
    out = export_midi(score, tmp_path / "art.mid")
    mid = mido.MidiFile(out)
    ccs = [m for m in mid.tracks[0] if m.type == "control_change"]
    assert ccs == []
    notes = [m for m in mid.tracks[0] if m.type in {"note_on", "note_off"}]
    assert len(notes) == 6
    assert articulation_counts(score) == {"slide_up": 1, "hammer_on": 1, "vibrato": 1}


def test_export_midi_respects_custom_tempo_bpm(tmp_path: Path) -> None:
    bpm = 92.0
    score = SongScore(
        title="Creep",
        detected_key="C major",
        suggested_transpose=0,
        tab_notes=[_note(60, 0.0, 0.5, 0.9), _note(64, 1.0, 0.5, 0.9)],
    )
    out = export_midi(score, tmp_path / "creep.mid", tempo_bpm=bpm)
    mid = mido.MidiFile(out)
    tempo = mido.bpm2tempo(bpm)
    assert [m.tempo for m in mid.tracks[0] if m.type == "set_tempo"] == [tempo]

    elapsed = 0
    note_on_ticks: list[int] = []
    for msg in mid.tracks[0]:
        elapsed += msg.time
        if msg.type == "note_on":
            note_on_ticks.append(elapsed)
    expected = int(round(mido.second2tick(1.0, mid.ticks_per_beat, tempo)))
    assert note_on_ticks == [0, expected]
    assert expected != int(round(mido.second2tick(1.0, mid.ticks_per_beat, mido.bpm2tempo(120.0))))

