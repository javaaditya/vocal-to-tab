from __future__ import annotations

from pathlib import Path

import pytest

from vocal_to_tab.core.key import NOTE_NAMES
from vocal_to_tab.export.alphatex_export import _alphatex_key_signature, export_alphatex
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
            _tab(69, 0.75, 0.5, string_idx=3, fret=14, art=Articulation.SLIDE_UP),
        ],
    )

    out = export_alphatex(score, tmp_path / "test.tex", bpm=120.0)
    text = out.read_text(encoding="utf-8")

    assert '\\title "Test Song"' in text
    assert "\\tempo 120" in text
    assert "\\ts (4 4)" in text
    assert ":4 9.3{v} :8 11.3{h} :4 14.3{s} :4 r :8 r |" in text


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
    assert ":4 0.6 :4 r :4 12.1 :4 r |" in text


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
            _tab(69, 1.0, 0.5, string_idx=2, fret=14, art=Articulation.SLIDE_UP),
        ],
    )

    text = export_alphatex(score, tmp_path / "legato.tex", bpm=120.0).read_text(encoding="utf-8")
    assert "\\ks Eminor" in text
    assert ":4 9.4 :4 16.5 :4 14.4 :4 r |" in text


def test_export_alphatex_strips_legato_after_rest_on_sustained_notes(tmp_path: Path) -> None:
    # At 120 BPM, 1 beat = 0.5s.
    # Whole notes after bar-wrap padding (rests inserted at end of bar) must strip {h}/{p}/{s} but keep {v}.
    # Half notes after an explicit rest must also strip {h}/{p}/{s} while keeping {v}.
    for art, expected_suffix in (
        (Articulation.HAMMER_ON, ""),
        (Articulation.PULL_OFF, ""),
        (Articulation.SLIDE_UP, ""),
        (Articulation.SLIDE_DOWN, ""),
        (Articulation.VIBRATO, "{v}"),
    ):
        score = SongScore(
            title="Standalone",
            detected_key="C major",
            suggested_transpose=0,
            tab_notes=[
                _tab(64, 0.0, 1.5, string_idx=2, fret=14),  # 3 beats -> leaves 1 beat pad before whole note
                _tab(66, 1.5, 2.0, string_idx=2, fret=16, art=art),  # wraps to next bar as :1 after :4 r
                _tab(64, 4.0, 1.0, string_idx=2, fret=14, art=art),  # explicit :2 r before :2
            ],
        )
        text = export_alphatex(score, tmp_path / f"standalone_{art.value}.tex", bpm=120.0).read_text(
            encoding="utf-8"
        )
        assert f":1 16.4{expected_suffix} |" in text
        assert f":4 r :2 14.4{expected_suffix} :4 r |" in text


def test_export_alphatex_emits_tuning_with_non_guitar_instrument(tmp_path: Path) -> None:
    score = SongScore(
        title="Sax",
        detected_key="C major",
        suggested_transpose=0,
        tab_notes=[_tab(64, 0.0, 0.5, string_idx=3, fret=9)],
    )

    text = export_alphatex(score, tmp_path / "sax.tex", bpm=120.0, instrument="Tenor Sax").read_text(
        encoding="utf-8"
    )

    assert "\\tuning E4 B3 G3 D3 A2 E2" in text
    assert "\\instrument 66" in text
    assert text.index("\\tuning E4 B3 G3 D3 A2 E2") < text.index("\\instrument 66")


@pytest.mark.parametrize(
    ("detected_key", "expected_ks"),
    [
        ("G# major", "\\ks Ab"),
        ("G# minor", "\\ks G#minor"),
        ("G#m", "\\ks G#minor"),
        ("g#m", "\\ks G#minor"),
        ("Ab minor", "\\ks G#minor"),
        ("Ab major", "\\ks Ab"),
        ("A# minor", "\\ks A#minor"),
        ("Bb minor", "\\ks A#minor"),
    ],
)
def test_export_alphatex_normalizes_keys_for_alphatex_190(
    tmp_path: Path, detected_key: str, expected_ks: str
) -> None:
    score = SongScore(title="Sharp Key", detected_key=detected_key, suggested_transpose=0, tab_notes=[])

    text = export_alphatex(score, tmp_path / "key.tex", bpm=120.0, instrument=66).read_text(encoding="utf-8")

    assert expected_ks in text
    assert "\\tuning E4 B3 G3 D3 A2 E2" in text
    assert "\\instrument 66" in text
    assert text.index("\\tuning E4 B3 G3 D3 A2 E2") < text.index("\\instrument 66")


@pytest.mark.parametrize("detected_key", ["Dbm", "dbm", "Db minor", "C#m", "c#m", "C# minor"])
def test_export_alphatex_maps_db_minor_to_alphatex_190_c_sharp_minor(
    tmp_path: Path, detected_key: str
) -> None:
    score = SongScore(title="C# Minor", detected_key=detected_key, suggested_transpose=0, tab_notes=[])

    text = export_alphatex(score, tmp_path / "c_sharp_minor.tex", bpm=120.0).read_text(encoding="utf-8")

    assert "\\ks C#minor" in text
    assert "\\ks Dbm" not in text


@pytest.mark.parametrize(("detected_key", "expected_ks"), [("F# minor", "\\ks F#minor"), ("Gbm", "\\ks F#minor")])
def test_export_alphatex_maps_gb_minor_to_alphatex_190_f_sharp_minor(
    tmp_path: Path, detected_key: str, expected_ks: str
) -> None:
    score = SongScore(title="F# Minor", detected_key=detected_key, suggested_transpose=0, tab_notes=[])

    text = export_alphatex(score, tmp_path / "f_sharp_minor.tex", bpm=120.0).read_text(encoding="utf-8")

    assert expected_ks in text
    assert "\\ks Gbm" not in text


@pytest.mark.parametrize(
    ("detected_key", "expected_ks"),
    [
        ("Am", "Aminor"),
        ("A minor", "Aminor"),
        ("Dm", "Dminor"),
        ("Gm", "Gminor"),
        ("Em", "Eminor"),
        ("Ebm", "D#minor"),
        ("Bbm", "A#minor"),
    ],
)
def test_export_alphatex_emits_explicit_minor_name(detected_key: str, expected_ks: str) -> None:
    assert _alphatex_key_signature(detected_key) == expected_ks


# Exact \ks token list from AlphaTab v1.9.0
# packages/alphatab/src/importer/alphaTex/AlphaTex1LanguageDefinitions.ts ('ks').
# Shorthand minor tokens ("am", "em", ...) are NOT accepted; minor keys require
# explicit "<tonic>minor" spellings.
ALPHATAB_190_KS_TOKENS = frozenset(
    {
        "cb", "gb", "db", "ab", "eb", "bb", "f", "c", "g", "d", "a", "e", "b", "f#", "c#",
        "cbmajor", "abminor", "gbmajor", "ebminor", "dbmajor", "bbminor", "abmajor", "fminor",
        "ebmajor", "cminor", "bbmajor", "gminor", "fmajor", "dminor", "cmajor", "aminor",
        "gmajor", "eminor", "dmajor", "bminor", "amajor", "f#minor", "emajor", "c#minor",
        "bmajor", "g#minor", "f#major", "d#minor", "c#major", "a#minor",
    }
)


@pytest.mark.parametrize("mode", ["major", "minor"])
def test_alphatex_key_signature_all_24_keys_valid_in_alphatex_190(mode: str) -> None:
    for tonic in NOTE_NAMES:
        key_sig = _alphatex_key_signature(f"{tonic} {mode}")
        assert key_sig is not None
        assert key_sig.lower() in ALPHATAB_190_KS_TOKENS, f"\\ks {key_sig} is invalid in AlphaTab 1.9.0"
        assert key_sig not in {"Dbm", "Gbm"}
