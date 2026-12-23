from __future__ import annotations

from pathlib import Path

import pytest

from vocal_to_tab.export.alphatex_export import export_alphatex
from vocal_to_tab.models import Articulation, NoteEvent, SongScore, TabNote


def _tab(
    midi: int,
    start: float,
    dur: float,
    string_idx: int = 2,
    fret: int = 5,
    art: Articulation = Articulation.NONE,
) -> TabNote:
    return TabNote(
        note=NoteEvent(midi=midi, start_sec=start, duration_sec=dur, confidence=0.9, articulation=art),
        string_idx=string_idx,
        fret=fret,
    )


def test_export_alphatex_uses_optimizer_positions_and_articulations(tmp_path: Path) -> None:
    score = SongScore(
        title="Test Song",
        detected_key="C major",
        suggested_transpose=0,
        tab_notes=[
            _tab(64, 0.0, 0.5, string_idx=3, fret=9, art=Articulation.VIBRATO),
            _tab(66, 0.5, 0.25, string_idx=3, fret=11, art=Articulation.HAMMER_ON),
            _tab(69, 0.75, 0.5, string_idx=2, fret=14, art=Articulation.SLIDE_UP),
        ],
    )

    out = export_alphatex(score, tmp_path / "test.tex", bpm=120.0)
    text = out.read_text(encoding="utf-8")

    assert '\\title "Test Song"' in text
    assert "\\tempo 120" in text
    assert "\\ts (4 4)" in text
    assert ":4 9.3{v} :8 11.3{h} :4 14.4{s} :4 r :8 r |" in text


def test_export_alphatex_string_mapping_and_rest_gap(tmp_path: Path) -> None:
    score = SongScore(
        title="Gap",
        detected_key="C major",
        suggested_transpose=0,
        tab_notes=[
            _tab(40, 0.0, 0.5, string_idx=0, fret=0, art=Articulation.SLIDE_DOWN),
            _tab(64, 1.0, 0.5, string_idx=5, fret=12, art=Articulation.PULL_OFF),
        ],
    )

    out = export_alphatex(score, tmp_path / "gap.tex", bpm=120.0)
    text = out.read_text(encoding="utf-8")

    assert "\\ks C" in text
    assert ":4 0.6{s} :4 r :4 12.1 :4 r |" in text


def test_export_alphatex_default_output_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    score = SongScore(title="My Tune", detected_key="C major", suggested_transpose=0, tab_notes=[])

    out = export_alphatex(score)

    assert out == Path("output") / "My Tune.tex"
    assert out.exists()
    assert ":1 r |" in out.read_text(encoding="utf-8")


def test_export_alphatex_no_legato_across_string_change(tmp_path: Path) -> None:
    score = SongScore(
        title="Legato",
        detected_key="E minor",
        suggested_transpose=0,
        tab_notes=[
            _tab(64, 0.0, 0.5, string_idx=2, fret=9),
            _tab(66, 0.5, 0.5, string_idx=1, fret=16, art=Articulation.HAMMER_ON),
        ],
    )

    text = export_alphatex(score, tmp_path / "legato.tex", bpm=120.0).read_text(encoding="utf-8")
    assert "\\ks Em" in text
    assert ":4 9.4 :4 16.5 :2 r |" in text
