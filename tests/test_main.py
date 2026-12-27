from __future__ import annotations

import numpy as np
import pytest

from vocal_to_tab.__main__ import main


def test_run_requires_no_optional_flags(tmp_path: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import mido

    times = np.arange(0.0, 0.8, 0.02)
    f0 = np.full(len(times), 440.0)
    f0[times >= 0.4] = 493.88
    probs = np.full(len(times), 0.9)
    monkeypatch.setattr("vocal_to_tab.__main__.extract_pitch", lambda _path, **_kwargs: (times, f0, probs))
    monkeypatch.setattr("vocal_to_tab.__main__.estimate_tempo", lambda _path: 92.0)

    out = tmp_path / "auto.mid"
    assert main(["run", "dummy.wav", "--out", str(out)]) == 0

    mid = mido.MidiFile(out)
    assert [m.tempo for m in mid.tracks[0] if m.type == "set_tempo"] == [mido.bpm2tempo(92.0)]
    summary = capsys.readouterr().out
    assert "BPM: 92 (source: librosa)" in summary
    assert "Auto-detected key:" in summary
    assert "Notes:" in summary
    assert "Articulations:" in summary
    assert "Preset: clean" in summary
    assert "Effects (clean):" in summary
    assert str(out) in summary

    tex = out.with_suffix(".tex")
    assert tex.exists()
    assert "\\tempo 92" in tex.read_text(encoding="utf-8")
    assert f"alphaTex: {tex}" in summary


def test_bpm_priority_user_over_lookup_over_librosa(tmp_path: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    times = np.arange(0.0, 0.8, 0.02)
    f0 = np.full(len(times), 440.0)
    probs = np.full(len(times), 0.9)
    monkeypatch.setattr("vocal_to_tab.__main__.extract_pitch", lambda _path, **_kwargs: (times, f0, probs))
    monkeypatch.setattr("vocal_to_tab.__main__.estimate_tempo", lambda _path: 77.0)

    lookup_out = tmp_path / "perfect.mid"
    assert main(["run", "perfect.wav", "--out", str(lookup_out)]) == 0
    lookup_summary = capsys.readouterr().out
    assert "BPM: 95 (source: lookup)" in lookup_summary
    assert "\\tempo 95" in lookup_out.with_suffix(".tex").read_text(encoding="utf-8")

    user_out = tmp_path / "perfect_user.mid"
    assert main(["run", "perfect.wav", "--bpm", "100", "--out", str(user_out)]) == 0
    user_summary = capsys.readouterr().out
    assert "BPM: 100 (source: user)" in user_summary
    assert "\\tempo 100" in user_out.with_suffix(".tex").read_text(encoding="utf-8")
