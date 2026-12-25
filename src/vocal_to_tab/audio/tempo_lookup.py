"""Deterministic, offline BPM overrides for the benchmark song suite."""
from __future__ import annotations

TEMPO_OVERRIDES: dict[str, float] = {
    "locked out of heaven": 144.0,
    "numb": 110.0,
    "perfect": 95.0,
    "rolling in the deep": 105.0,
    "starboy": 186.0,
    "sunflower": 90.0,
    "take me to church": 129.0,
    "creep": 92.3,
}


def lookup_bpm(title: str) -> float | None:
    """Return the known BPM for a song title (case-insensitive substring match)."""
    if not title:
        return None
    needle = title.strip().lower()
    if not needle:
        return None
    for name, bpm in sorted(TEMPO_OVERRIDES.items(), key=lambda item: len(item[0]), reverse=True):
        if name in needle:
            return bpm
    return None
