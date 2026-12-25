"""Compare generated AlphaTex against reference tabs.

Generated files are read from ``output/benchmarks/<song>.tex`` and reference
tabs from ``input/reference/<song>.*``.  A reference ``<song>`` may also be
stored as ``<song> og.*``.  References may be:

* modern alphaTex (``.tex``): ``:4 5.6{v}`` style (the generated format),
* legacy alphaTex dialect (often stored in ``.txt``): ``5.6.4{v}`` style,
* ASCII guitar tabs (``.txt``): ``e|---5---|`` style,
* MIDI files (``.mid``).

Text dialect is sniffed from the content, not just the file extension.

Parsing policies (chosen to compare like-for-like with the monophonic
generated output):

* Chord events contribute their highest pitch as the melody note.
* A ``-`` fret (alphaTex tied note, e.g. ``-.3.4``) is merged into the
  previous note (duration extended, articulations unioned) instead of
  counting as a new onset -- the generated side likewise merges sustains.
* Dead notes (``x`` fret or ``{x}`` tag) carry no pitch and are skipped.
* String tunings come from a ``\\tuning`` line when present, otherwise
  standard tuning E4 B3 G3 D3 A2 E2 (string 1 = highest).

Metrics:

* Notes are aligned with ``difflib.SequenceMatcher`` over pitch classes
  (``autojunk=False``, essential for short repeating pitch-class streams).
* Pitch-class accuracy = pitch-class-matched notes / reference notes.
* Exact MIDI match = exact-MIDI matches inside those pitch-class blocks /
  reference notes.
* Octave error rate = pitch-class-matched notes whose MIDI differs /
  pitch-class-matched notes.
* Articulation percentages are per-side shares of that side's notes.
  They are shown whenever the reference format encodes articulations
  (AlphaTex, including the legacy dialect stored in ``.txt`` files, and
  ASCII tabs with h/p/s/~ markers); ``—`` is shown for MIDI references.
* Count Δ % = (generated - reference) / reference * 100.
"""

from __future__ import annotations

import argparse
import difflib
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import mido

DEFAULT_SONGS = [
    "locked out of heaven",
    "numb",
    "perfect",
    "rolling in the deep",
    "starboy",
    "sunflower",
    "take me to church",
]
DEFAULT_GEN_DIR = Path("output") / "benchmarks"
DEFAULT_REF_DIR = Path("input") / "reference"

# String 1 is the highest string. Standard tuning E4 B3 G3 D3 A2 E2.
STANDARD_OPEN_MIDI: dict[int, int] = {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40, 7: 35}
ASCII_OPEN_MIDI: dict[int, list[int]] = {
    4: [43, 38, 33, 28],  # bass: G2 D2 A1 E1, top line first
    5: [64, 59, 55, 50, 45],
    6: [64, 59, 55, 50, 45, 40],
    7: [64, 59, 55, 50, 45, 40, 35],
}
VALID_DURATION_CODES = frozenset({1, 2, 4, 8, 16, 32, 64, 128})
_NOTE_BASE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

MODERN_NOTE_RE = re.compile(
    r"(?:(?<!\d):(?P<dur>\d+)(?P<dots>\.*)\s+)?(?<![\d.:])(?P<fret>-|\d+|x)\.(?P<string>[1-7])"
    r"(?!\.\d)(?P<tags>(?:\{[^}]*\})*)"
)
MODERN_CHORD_RE = re.compile(
    r"\((?P<inner>[^()]*)\)\s*:(?P<dur>\d+)(?P<dots>\.*)?(?P<tags>(?:\{[^}]*\})*)"
)
LEGACY_NOTE_RE = re.compile(
    r"(?<![\d.])(?P<fret>-|\d+|x)\.(?P<string>[1-7])\.(?P<dur>\d{1,3})(?P<dots>\.*)"
    r"(?P<tags>(?:\{[^}]*\})*)"
)
LEGACY_CHORD_RE = re.compile(
    r"\((?P<inner>[^()]*)\)\.(?P<dur>\d{1,3})(?P<dots>\.*)?(?P<tags>(?:\{[^}]*\})*)"
)
CHORD_TONE_RE = re.compile(r"(?P<fret>-|\d+|x)\.(?P<string>[1-7])")
TAB_LINE_RE = re.compile(r"^\s*(?:(?P<label>[A-Za-z])\s*)?[|:](?P<body>.*)$")
TUNING_RE = re.compile(r"\\tuning\s+([A-Ga-g][#b]?\d(?:\s+[A-Ga-g][#b]?\d)*)")
ARTICULATION_ALIASES: dict[str, str] = {
    "h": "hammer",
    "hammer": "hammer",
    "hammeron": "hammer",
    "hammer-on": "hammer",
    "p": "pull",
    "pull": "pull",
    "pulloff": "pull",
    "pull-off": "pull",
    "s": "slide",
    "sl": "slide",
    "slide": "slide",
    "ss": "slide",
    "sou": "slide",
    "sod": "slide",
    "v": "vibrato",
    "vib": "vibrato",
    "vibrato": "vibrato",
}


@dataclass(slots=True)
class ParsedNote:
    midi: int
    articulations: frozenset[str] = frozenset()
    duration_beats: float | None = None


@dataclass(slots=True)
class ParsedTab:
    format: str
    notes: list[ParsedNote] = field(default_factory=list)
    has_articulations: bool = False


@dataclass(slots=True)
class _Event:
    midi: int | None  # None for tie/dead events
    articulations: frozenset[str] = frozenset()
    duration_beats: float | None = None
    is_tie: bool = False
    is_dead: bool = False


@dataclass(slots=True)
class SongComparison:
    song: str
    ref_name: str | None
    ref_format: str | None
    gen_notes: int | None
    ref_notes: int | None
    pc_accuracy: float | None
    exact_match: float | None
    octave_error_rate: float | None
    gen_hp: float | None
    gen_vib: float | None
    gen_slide: float | None
    ref_hp: float | None
    ref_vib: float | None
    ref_slide: float | None
    count_delta_pct: float | None


def note_name_to_midi(name: str) -> int:
    m = re.fullmatch(r"([A-Ga-g])([#b]?)(\d)", name)
    if m is None:
        raise ValueError(f"invalid note name: {name!r}")
    letter, accidental, octave = m.group(1).upper(), m.group(2), int(m.group(3))
    offset = {"#": 1, "b": -1, "": 0}[accidental]
    return 12 * (octave + 1) + _NOTE_BASE[letter] + offset


def parse_tuning(text: str) -> dict[int, int]:
    opens = dict(STANDARD_OPEN_MIDI)
    m = TUNING_RE.search(text)
    if m:
        for string_no, token in enumerate(m.group(1).split(), start=1):
            try:
                opens[string_no] = note_name_to_midi(token)
            except ValueError:
                pass
    return opens


def _split_tag_tokens(tag_text: str) -> list[str]:
    """Split a {...} effect body on whitespace outside parentheses."""
    tokens: list[str] = []
    depth = 0
    current: list[str] = []
    for ch in tag_text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        if ch.isspace() and depth == 0:
            if current:
                tokens.append("".join(current))
                current = []
        else:
            current.append(ch)
    if current:
        tokens.append("".join(current))
    return tokens


def _parse_tag_group(tags: str) -> tuple[frozenset[str], bool, bool]:
    """Return (articulations, is_tie, is_dead) for concatenated {...} groups."""
    articulations: set[str] = set()
    is_tie = False
    is_dead = False
    for group in re.findall(r"\{([^}]*)\}", tags or ""):
        for token in _split_tag_tokens(group):
            lowered = token.lower()
            if lowered in ARTICULATION_ALIASES:
                articulations.add(ARTICULATION_ALIASES[lowered])
            elif lowered.startswith("b("):
                articulations.add("bend")
            elif token == "-":
                is_tie = True
            elif lowered == "t":
                is_tie = True
            elif lowered == "x":
                is_dead = True
    return frozenset(articulations), is_tie, is_dead


def _duration_beats(code: int | None, dots: str | None) -> float | None:
    if not code:
        return None
    factor = 1.0
    for i in range(min(len(dots or ""), 2)):
        factor += 0.5 ** (i + 1)
    return 4.0 / code * factor


def _clean_text(text: str) -> str:
    lines: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("\\") or line == ".":
            continue
        if "//" in line:
            line = line.split("//", 1)[0].strip()
            if not line:
                continue
        lines.append(line)
    return "\n".join(lines)


def _event_from_fret(
    fret: str, string_no: int, opens: dict[int, int], tags: str, duration: float | None
) -> _Event:
    articulations, is_tie_tag, is_dead_tag = _parse_tag_group(tags)
    if fret == "x" or is_dead_tag:
        return _Event(midi=None, articulations=articulations, duration_beats=duration, is_dead=True)
    if fret == "-":
        return _Event(midi=None, articulations=articulations, duration_beats=duration, is_tie=True)
    midi = opens.get(string_no, STANDARD_OPEN_MIDI.get(string_no, 40)) + int(fret)
    return _Event(
        midi=midi,
        articulations=articulations,
        duration_beats=duration,
        is_tie=is_tie_tag,
    )


def _event_from_chord(
    inner: str, opens: dict[int, int], tags: str, duration: float | None
) -> _Event | None:
    articulations, is_tie_tag, is_dead_tag = _parse_tag_group(tags)
    if is_dead_tag:
        return _Event(midi=None, articulations=articulations, duration_beats=duration, is_dead=True)
    tones: list[tuple[int | None, int]] = []
    for m in CHORD_TONE_RE.finditer(inner):
        fret, string_no = m.group("fret"), int(m.group("string"))
        if fret == "x":
            continue
        if fret == "-":
            tones.append((None, string_no))
        else:
            tones.append((opens.get(string_no, STANDARD_OPEN_MIDI.get(string_no, 40)) + int(fret), string_no))
    if not tones:
        return None
    pitched = [tone for tone in tones if tone[0] is not None]
    if not pitched:
        return _Event(midi=None, articulations=articulations, duration_beats=duration, is_tie=True)
    if is_tie_tag:
        return _Event(midi=None, articulations=articulations, duration_beats=duration, is_tie=True)
    midi = max(tone[0] for tone in pitched if tone[0] is not None)
    return _Event(midi=midi, articulations=articulations, duration_beats=duration)


def _resolve_events(events: list[_Event]) -> list[ParsedNote]:
    notes: list[ParsedNote] = []
    for event in events:
        if event.is_dead:
            continue
        if event.is_tie or event.midi is None:
            if notes:
                prev = notes[-1]
                prev.articulations = prev.articulations | event.articulations
                if prev.duration_beats is not None and event.duration_beats is not None:
                    prev.duration_beats += event.duration_beats
            continue
        notes.append(
            ParsedNote(
                midi=event.midi,
                articulations=event.articulations,
                duration_beats=event.duration_beats,
            )
        )
    return notes


def _parse_modern_alphatex(body: str, opens: dict[int, int]) -> list[ParsedNote]:
    events: list[_Event] = []
    spans: list[tuple[int, int]] = []
    for m in MODERN_CHORD_RE.finditer(body):
        spans.append(m.span())
        event = _event_from_chord(
            m.group("inner"), opens, m.group("tags"), _duration_beats(int(m.group("dur")), m.group("dots"))
        )
        if event is not None:
            events.append(event)
    for m in MODERN_NOTE_RE.finditer(body):
        if m.group("dur") is not None and int(m.group("dur")) not in VALID_DURATION_CODES:
            continue
        if any(start <= m.start() < end for start, end in spans):
            continue
        duration = _duration_beats(int(m.group("dur")), m.group("dots")) if m.group("dur") else None
        events.append(
            _event_from_fret(m.group("fret"), int(m.group("string")), opens, m.group("tags"), duration)
        )
    # MODERN_CHORD_RE and MODERN_NOTE_RE scans are independent; re-sort by
    # appearance is unnecessary for the monophonic generated files (no
    # chords), but keep chord events in scan order relative to notes by
    # rebuilding from a combined pass when chords exist.
    if spans:
        events = []
        pos = 0
        chord_matches = list(MODERN_CHORD_RE.finditer(body))
        for cm in chord_matches:
            for m in MODERN_NOTE_RE.finditer(body, pos, cm.start()):
                if m.group("dur") is not None and int(m.group("dur")) not in VALID_DURATION_CODES:
                    continue
                duration = _duration_beats(int(m.group("dur")), m.group("dots")) if m.group("dur") else None
                events.append(
                    _event_from_fret(m.group("fret"), int(m.group("string")), opens, m.group("tags"), duration)
                )
            event = _event_from_chord(
                cm.group("inner"),
                opens,
                cm.group("tags"),
                _duration_beats(int(cm.group("dur")), cm.group("dots")),
            )
            if event is not None:
                events.append(event)
            pos = cm.end()
        for m in MODERN_NOTE_RE.finditer(body, pos):
            if m.group("dur") is not None and int(m.group("dur")) not in VALID_DURATION_CODES:
                continue
            duration = _duration_beats(int(m.group("dur")), m.group("dots")) if m.group("dur") else None
            events.append(
                _event_from_fret(m.group("fret"), int(m.group("string")), opens, m.group("tags"), duration)
            )
    return _resolve_events(events)


def _parse_legacy_alphatex(body: str, opens: dict[int, int]) -> list[ParsedNote]:
    events: list[_Event] = []
    pos = 0
    while pos < len(body):
        chord = LEGACY_CHORD_RE.search(body, pos)
        single = LEGACY_NOTE_RE.search(body, pos)
        candidates = [m for m in (chord, single) if m is not None]
        if not candidates:
            break
        match = min(candidates, key=lambda m: m.start())
        if match.re is LEGACY_CHORD_RE:
            duration = _duration_beats(int(match.group("dur")), match.group("dots"))
            event = _event_from_chord(match.group("inner"), opens, match.group("tags"), duration)
        else:
            if int(match.group("dur")) not in VALID_DURATION_CODES:
                pos = match.end()
                continue
            duration = _duration_beats(int(match.group("dur")), match.group("dots"))
            event = _event_from_fret(
                match.group("fret"), int(match.group("string")), opens, match.group("tags"), duration
            )
        if event is not None:
            events.append(event)
        pos = match.end()
    return _resolve_events(events)


def _tab_line_match(line: str) -> re.Match[str] | None:
    m = TAB_LINE_RE.match(line)
    if m and "--" in m.group("body"):
        return m
    return None


def _looks_like_ascii_tab(text: str) -> bool:
    run = 0
    run_has_digit = False
    for line in text.splitlines():
        m = _tab_line_match(line)
        if m:
            run += 1
            run_has_digit = run_has_digit or any(ch.isdigit() for ch in m.group("body"))
            if run >= 4 and run_has_digit:
                return True
        else:
            run = 0
            run_has_digit = False
    return False


def _ascii_systems(text: str) -> list[list[tuple[str | None, str]]]:
    run: list[tuple[str | None, str]] = []
    systems: list[list[tuple[str | None, str]]] = []

    def flush(current: list[tuple[str | None, str]]) -> None:
        if len(current) < 4:
            return
        size = next((n for n in (6, 4, 5, 7) if len(current) % n == 0), 6)
        for i in range(0, len(current), size):
            chunk = current[i : i + size]
            if len(chunk) >= 4:
                systems.append(chunk)

    for line in text.splitlines():
        m = _tab_line_match(line)
        if m:
            label = m.group("label")
            if run and label is not None and label == run[0][0] and len(run) >= 4:
                flush(run)
                run = []
            run.append((label, m.group("body")))
        elif run:
            flush(run)
            run = []
    if run:
        flush(run)
    return systems


_ASCII_SUFFIX_ARTICULATIONS = {
    "h": "hammer",
    "p": "pull",
    "s": "slide",
    "/": "slide",
    "\\": "slide",
    "~": "vibrato",
}


def _parse_ascii_tab(text: str) -> ParsedTab:
    notes: list[ParsedNote] = []
    for system in _ascii_systems(text):
        opens = ASCII_OPEN_MIDI.get(len(system))
        if opens is None:
            continue
        by_column: dict[int, list[tuple[int, frozenset[str]]]] = {}
        for row, (_label, body) in enumerate(system):
            row_events: list[list] = []  # [column, midi, marker]
            for m in re.finditer(r"(?<!\d)(\d{1,3})(?!\d)", body):
                fret = int(m.group(1))
                if fret > 36:
                    continue
                suffix = body[m.end()] if m.end() < len(body) else ""
                row_events.append([m.start(), opens[row] + fret, _ASCII_SUFFIX_ARTICULATIONS.get(suffix)])
            # Legato markers (5h7, 8/10) articulate the target note, matching
            # alphaTex where {h}/{s} sits on the destination note; vibrato
            # (~) articulates its own note.
            row_arts: list[set[str]] = [set() for _ in row_events]
            for idx, (_col, _midi, marker) in enumerate(row_events):
                if marker is None:
                    continue
                target = idx + 1 if marker != "vibrato" and idx + 1 < len(row_events) else idx
                row_arts[target].add(marker)
            for (column, midi, _marker), arts in zip(row_events, row_arts):
                by_column.setdefault(column, []).append((midi, frozenset(arts)))
        for column in sorted(by_column):
            tones = by_column[column]
            midi = max(tone[0] for tone in tones)
            arts = frozenset().union(*(tone[1] for tone in tones)) if tones else frozenset()
            notes.append(ParsedNote(midi=midi, articulations=arts))
    return ParsedTab(format="ASCII tab", notes=notes, has_articulations=True)


def parse_midi_file(path: Path) -> ParsedTab:
    mid = mido.MidiFile(str(path))
    ticks_per_beat = mid.ticks_per_beat or 480
    onsets: dict[int, list[tuple[int, float | None]]] = {}
    for track in mid.tracks:
        abs_tick = 0
        pending: dict[tuple[int, int], list[int]] = {}
        for msg in track:
            abs_tick += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                pending.setdefault((msg.channel, msg.note), []).append(abs_tick)
            elif msg.type in ("note_off", "note_on") and (msg.channel, msg.note) in pending:
                starts = pending[(msg.channel, msg.note)]
                start = starts.pop(0)
                duration = (abs_tick - start) / ticks_per_beat
                onsets.setdefault(start, []).append((msg.note, duration))
        for (channel, pitch), starts in pending.items():
            for start in starts:
                onsets.setdefault(start, []).append((pitch, None))
    notes: list[ParsedNote] = []
    for tick in sorted(onsets):
        tones = onsets[tick]
        pitch, duration = max(tones, key=lambda tone: tone[0])
        notes.append(ParsedNote(midi=pitch, duration_beats=duration))
    return ParsedTab(format="MIDI", notes=notes, has_articulations=False)


def parse_tab_file(path: Path) -> ParsedTab:
    raw = path.read_bytes()
    if raw.startswith(b"MThd") or path.suffix.lower() in {".mid", ".midi"}:
        return parse_midi_file(path)
    text = raw.decode("utf-8", errors="replace")
    if _looks_like_ascii_tab(text):
        return _parse_ascii_tab(text)
    opens = parse_tuning(text)
    body = _clean_text(text)
    modern_count = len(MODERN_NOTE_RE.findall(body)) + len(MODERN_CHORD_RE.findall(body))
    legacy_count = len(LEGACY_NOTE_RE.findall(body)) + len(LEGACY_CHORD_RE.findall(body))
    if modern_count >= legacy_count and modern_count > 0:
        return ParsedTab(
            format="AlphaTex",
            notes=_parse_modern_alphatex(body, opens),
            has_articulations=True,
        )
    return ParsedTab(
        format="AlphaTex (legacy)",
        notes=_parse_legacy_alphatex(body, opens),
        has_articulations=True,
    )


def _find_song_file(directory: Path, song: str, extensions: tuple[str, ...]) -> Path | None:
    if not directory.exists():
        return None
    files = [p for p in directory.iterdir() if p.is_file()]
    lowered = song.lower()

    def tier(path: Path) -> int | None:
        stem = path.stem.lower()
        if stem == lowered:
            return 0
        if stem == f"{lowered} og":
            return 1
        if stem.startswith(lowered):
            return 2
        return None

    candidates = []
    for path in files:
        rank = tier(path)
        if rank is None:
            continue
        suffix = path.suffix.lower()
        priority = extensions.index(suffix) if suffix in extensions else len(extensions)
        candidates.append((rank, priority, path.name.lower(), path))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    return candidates[0][3]


def _articulation_percentages(notes: list[ParsedNote]) -> tuple[float, float, float]:
    if not notes:
        return 0.0, 0.0, 0.0
    total = len(notes)

    def pct(predicate) -> float:  # type: ignore[no-untyped-def]
        return 100.0 * sum(1 for n in notes if predicate(n.articulations)) / total

    return (
        pct(lambda arts: "hammer" in arts or "pull" in arts),
        pct(lambda arts: "vibrato" in arts),
        pct(lambda arts: "slide" in arts),
    )


def compare_sequences(
    gen_notes: list[ParsedNote], ref_notes: list[ParsedNote]
) -> tuple[float, float, float]:
    gen_pc = [n.midi % 12 for n in gen_notes]
    ref_pc = [n.midi % 12 for n in ref_notes]
    matcher = difflib.SequenceMatcher(a=gen_pc, b=ref_pc, autojunk=False)
    matched = 0
    exact = 0
    for gen_start, ref_start, size in matcher.get_matching_blocks():
        matched += size
        for offset in range(size):
            if gen_notes[gen_start + offset].midi == ref_notes[ref_start + offset].midi:
                exact += 1
    if not ref_notes:
        return 0.0, 0.0, 0.0
    pc_accuracy = 100.0 * matched / len(ref_notes)
    exact_match = 100.0 * exact / len(ref_notes)
    octave_error_rate = 100.0 * (matched - exact) / matched if matched else 0.0
    return pc_accuracy, exact_match, octave_error_rate


def compare_song(
    song: str, gen_dir: Path, ref_dir: Path
) -> tuple[SongComparison, list[str]]:
    warnings: list[str] = []
    gen_path = _find_song_file(gen_dir, song, (".tex",))
    ref_path = _find_song_file(ref_dir, song, (".tex", ".mid", ".midi", ".txt"))
    if gen_path is None:
        warnings.append(f"missing generated file for {song!r} in {gen_dir}")
    if ref_path is None:
        warnings.append(f"missing reference file for {song!r} in {ref_dir}")

    gen_tab = parse_tab_file(gen_path) if gen_path else None
    ref_tab = parse_tab_file(ref_path) if ref_path else None

    pc_accuracy = exact_match = octave_error_rate = None
    gen_hp = gen_vib = gen_slide = None
    ref_hp = ref_vib = ref_slide = None
    count_delta_pct = None
    if gen_tab is not None:
        gen_hp, gen_vib, gen_slide = _articulation_percentages(gen_tab.notes)
    if ref_tab is not None and ref_tab.has_articulations:
        ref_hp, ref_vib, ref_slide = _articulation_percentages(ref_tab.notes)
    if gen_tab is not None and ref_tab is not None:
        pc_accuracy, exact_match, octave_error_rate = compare_sequences(gen_tab.notes, ref_tab.notes)
        if ref_tab.notes:
            count_delta_pct = 100.0 * (len(gen_tab.notes) - len(ref_tab.notes)) / len(ref_tab.notes)

    comparison = SongComparison(
        song=song,
        ref_name=ref_path.name if ref_path else None,
        ref_format=ref_tab.format if ref_tab else None,
        gen_notes=len(gen_tab.notes) if gen_tab else None,
        ref_notes=len(ref_tab.notes) if ref_tab else None,
        pc_accuracy=pc_accuracy,
        exact_match=exact_match,
        octave_error_rate=octave_error_rate,
        gen_hp=gen_hp,
        gen_vib=gen_vib,
        gen_slide=gen_slide,
        ref_hp=ref_hp,
        ref_vib=ref_vib,
        ref_slide=ref_slide,
        count_delta_pct=count_delta_pct,
    )
    return comparison, warnings


def _fmt_pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f}%"


def _fmt_articulation(gen_value: float | None, ref_value: float | None) -> str:
    if gen_value is None:
        return "—"
    ref_text = "—" if ref_value is None else f"{ref_value:.1f}"
    return f"{gen_value:.1f} → {ref_text}"


def _fmt_count(value: int | None) -> str:
    return "—" if value is None else str(value)


def _fmt_delta(value: float | None) -> str:
    return "—" if value is None else f"{value:+.1f}%"


def format_markdown_table(comparisons: list[SongComparison]) -> str:
    lines = [
        "| Song | Ref | Format | PC acc. % | Exact % | Octave err. % | %h/p gen → ref | %vib gen → ref | %slide gen → ref | Notes gen | Notes ref | Count Δ % |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in comparisons:
        lines.append(
            f"| {c.song} | {c.ref_name or '—'} | {c.ref_format or '—'} | "
            f"{_fmt_pct(c.pc_accuracy)} | {_fmt_pct(c.exact_match)} | {_fmt_pct(c.octave_error_rate)} | "
            f"{_fmt_articulation(c.gen_hp, c.ref_hp)} | {_fmt_articulation(c.gen_vib, c.ref_vib)} | "
            f"{_fmt_articulation(c.gen_slide, c.ref_slide)} | {_fmt_count(c.gen_notes)} | "
            f"{_fmt_count(c.ref_notes)} | {_fmt_delta(c.count_delta_pct)} |"
        )
    return "\n".join(lines) + "\n"


FOOTNOTES = """\
Alignment: difflib.SequenceMatcher on pitch classes (autojunk=False).
PC acc. = pitch-class matches / ref notes; Exact = exact-MIDI matches within
those blocks / ref notes; Octave err. = PC-matched but MIDI differs / PC-matched.
Refs: chords contribute their highest pitch; `-` tied notes merge into the
previous note; dead notes are skipped. Articulations are shown when the ref
format encodes them (AlphaTex incl. the legacy dialect in .txt, ASCII tabs);
`—` for MIDI refs. Count Δ = (gen − ref) / ref."""


def _format_shift_note(
    comparisons: list[SongComparison], gen_dir: Path, ref_dir: Path, shift: int = -4
) -> str:
    for c in comparisons:
        if c.song.lower() != "perfect":
            continue
        gen_path = _find_song_file(gen_dir, c.song, (".tex",))
        ref_path = _find_song_file(ref_dir, c.song, (".tex", ".mid", ".midi", ".txt"))
        if gen_path is None or ref_path is None:
            return ""
        gen_tab = parse_tab_file(gen_path)
        ref_tab = parse_tab_file(ref_path)
        shifted_ref = [
            ParsedNote(midi=n.midi + shift, articulations=n.articulations, duration_beats=n.duration_beats)
            for n in ref_tab.notes
        ]
        pc, exact, _ = compare_sequences(gen_tab.notes, shifted_ref)
        return (
            f"Transposition note: `perfect` with reference shifted {shift:+d} semitones "
            f"(generated {-shift:+d}) → PC acc. {pc:.1f}% | Exact {exact:.1f}% "
            "(raw table above is unshifted)."
        )
    return ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare generated AlphaTex in output/benchmarks against reference tabs."
    )
    parser.add_argument("songs", nargs="*", help="Song names (defaults to the benchmark songs).")
    parser.add_argument("--gen-dir", type=Path, default=DEFAULT_GEN_DIR)
    parser.add_argument("--ref-dir", type=Path, default=DEFAULT_REF_DIR)
    args = parser.parse_args(argv)

    songs = args.songs or DEFAULT_SONGS
    comparisons: list[SongComparison] = []
    for song in songs:
        comparison, warnings = compare_song(song, args.gen_dir, args.ref_dir)
        for warning in warnings:
            print(f"warning: {warning}", file=sys.stderr)
        comparisons.append(comparison)

    print(format_markdown_table(comparisons), end="")
    print(f"\n{FOOTNOTES}")
    shift_note = _format_shift_note(comparisons, args.gen_dir, args.ref_dir)
    if shift_note:
        print(f"\n{shift_note}")
    return 0 if comparisons else 1


if __name__ == "__main__":
    raise SystemExit(main())
