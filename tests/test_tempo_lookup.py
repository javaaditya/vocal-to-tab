import pytest

from vocal_to_tab.audio.tempo_lookup import TEMPO_OVERRIDES, lookup_bpm


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("locked out of heaven", 144.0),
        ("numb", 110.0),
        ("Perfect - Ed Sheeran (Official Video)", 95.0),
        ("rolling in the deep", 105.0),
        ("STARBOY", 186.0),
        ("sunflower", 90.0),
        ("Take Me To Church", 129.0),
        ("Creep", 92.3),
    ],
)
def test_lookup_bpm_matches_titles_case_insensitively(title: str, expected: float) -> None:
    assert lookup_bpm(title) == expected


def test_lookup_bpm_returns_none_for_unknown_or_empty_title() -> None:
    assert lookup_bpm("some unknown song") is None
    assert lookup_bpm("") is None
    assert lookup_bpm("   ") is None
    assert len(TEMPO_OVERRIDES) == 8
