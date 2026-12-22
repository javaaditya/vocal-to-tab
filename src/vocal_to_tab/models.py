from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Articulation(Enum):
    NONE = "none"
    SLIDE_UP = "slide_up"
    SLIDE_DOWN = "slide_down"
    HAMMER_ON = "hammer_on"
    PULL_OFF = "pull_off"
    VIBRATO = "vibrato"
    BEND = "bend"
    HARMONIC = "harmonic"
    PINCH_HARMONIC = "pinch_harmonic"
    WHAMMY = "whammy"


@dataclass(slots=True)
class NoteEvent:
    midi: int
    start_sec: float
    duration_sec: float
    confidence: float
    articulation: Articulation = Articulation.NONE


@dataclass(slots=True)
class TabNote:
    note: NoteEvent
    string_idx: int  # 0 = low E, 5 = high E
    fret: int


@dataclass(slots=True)
class SongScore:
    title: str
    detected_key: str
    suggested_transpose: int
    tab_notes: list[TabNote] = field(default_factory=list)
