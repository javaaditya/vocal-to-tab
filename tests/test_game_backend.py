from __future__ import annotations

import numpy as np
import pytest

from vocal_to_tab.audio.game_backend import parse_game_csv
from vocal_to_tab.core.articulations import AcousticFrameData
from vocal_to_tab.__main__ import main
from vocal_to_tab.models import Articulation, NoteEvent


def test_parse_game_csv_preserves_continuous_times() -> None:
    csv_text = (
        "onset,offset,pitch\n"
        "0.600,1.000,49.525\n"
        "1.000,1.237,51.373\n"
        "5.123,5.456,60.001\n"
    )
    notes = parse_game_csv(csv_text)
    assert len(notes) == 3
    assert [n.start_sec for n in notes] == [0.600, 1.000, 5.123]
    assert [n.duration_sec for n in notes] == pytest.approx([0.400, 0.237, 0.333])
    assert [n.midi for n in notes] == [50, 51, 60]
    assert all(n.confidence == 1.0 for n in notes)
    assert all(n.articulation == Articulation.NONE for n in notes)


def test_parse_game_csv_skips_zero_length_rows() -> None:
    csv_text = "onset,offset,pitch\n0.5,0.5,60.0\n1.0,0.8,62.0\n1.2,1.7,64.0\n"
    notes = parse_game_csv(csv_text)
    assert len(notes) == 1
    assert notes[0].start_sec == pytest.approx(1.2)
    assert notes[0].duration_sec == pytest.approx(0.5)
    assert notes[0].midi == 64


def test_game_segmenter_in_cli(
    tmp_path: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    notes = [
        NoteEvent(midi=50, start_sec=0.125, duration_sec=0.375, confidence=1.0),
        NoteEvent(midi=53, start_sec=0.500, duration_sec=0.250, confidence=1.0),
    ]
    calls: list[str] = []
    monkeypatch.setattr(
        "vocal_to_tab.__main__.extract_game_notes",
        lambda _path, **_kwargs: (calls.append("game"), notes)[1],
    )
    monkeypatch.setattr(
        "vocal_to_tab.__main__.extract_pitch",
        lambda *_args, **_kwargs: calls.append("pitch"),
    )
    monkeypatch.setattr("vocal_to_tab.__main__.estimate_tempo", lambda _path: 120.0)
    empty = np.array([], dtype=float)
    monkeypatch.setattr(
        "vocal_to_tab.__main__.load_articulation_frames",
        lambda *_args, **_kwargs: AcousticFrameData.from_arrays(empty, empty, empty, empty),
    )

    out = tmp_path / "game.mid"
    assert main(["run", "dummy.wav", "--segmenter", "game", "--instrument", "66", "--out", str(out)]) == 0
    assert calls == ["game"]
    tex = out.with_suffix(".tex").read_text(encoding="utf-8")
    assert "\\instrument 66" in tex
    summary = capsys.readouterr().out
    assert "Segmenter: game" in summary
    assert "Backend: GAME" in summary
    assert "Notes: 2" in summary
