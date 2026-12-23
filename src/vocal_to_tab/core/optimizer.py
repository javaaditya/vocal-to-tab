from __future__ import annotations

import numpy as np

from vocal_to_tab.models import NoteEvent, TabNote

STANDARD_TUNING: tuple[int, ...] = (40, 45, 50, 55, 59, 64)
MAX_FRET = 24
COMFORT_FRET_MIN = 5
COMFORT_FRET_MAX = 9

STRING_COSTS: dict[str, tuple[float, ...]] = {
    "warm": (1.5, 0.8, 0.0, 0.0, 5.0, 6.0),
    "bright": (6.0, 5.0, 3.0, 1.5, 0.0, 0.0),
}

OPEN_STRING_PENALTY = 12.0
JUMP_THRESHOLD = 3
JUMP_PENALTY = 14.0
JUMP_EXTRA_PER_FRET = 5.0
UNPLAYABLE_PENALTY = 60.0
LOW_STRING_PENALTY = 1.5
LOW_STRING_INDICES = frozenset({0, 1})
MID_STRING_INDICES = (2, 3, 4)
MID_STRING_FRET_MAX = 12


def _has_mid_string_equivalent(midi: int, tuning: tuple[int, ...]) -> bool:
    return any(
        0 <= midi - tuning[string_idx] <= MID_STRING_FRET_MAX
        for string_idx in MID_STRING_INDICES
        if string_idx < len(tuning)
    )


def _candidates(
    note: NoteEvent,
    tuning: tuple[int, ...],
    string_costs: tuple[float, ...],
) -> list[tuple[int, int, float]]:
    candidates: list[tuple[int, int, float]] = []
    prefer_mid_strings = _has_mid_string_equivalent(note.midi, tuning)
    for string_idx, open_midi in enumerate(tuning):
        literal_fret = note.midi - open_midi
        fret = max(0, min(MAX_FRET, literal_fret))
        cost = string_costs[string_idx]
        if fret == 0:
            cost += OPEN_STRING_PENALTY
        if prefer_mid_strings and string_idx in LOW_STRING_INDICES:
            cost += LOW_STRING_PENALTY
        cost += 0.35 * abs(fret - 7)
        # mild bias toward middle-of-neck comfort box
        if fret < COMFORT_FRET_MIN:
            cost += 0.4 * (COMFORT_FRET_MIN - fret)
        elif fret > COMFORT_FRET_MAX + 3:
            cost += 0.2 * (fret - (COMFORT_FRET_MAX + 3))
        if literal_fret != fret:
            cost += UNPLAYABLE_PENALTY
        candidates.append((string_idx, fret, cost))
    return candidates


def _transition_cost(prev: tuple[int, int], curr: tuple[int, int]) -> float:
    fret_delta = abs(curr[1] - prev[1])
    string_delta = abs(curr[0] - prev[0])
    cost = fret_delta + 2.0 * string_delta
    if fret_delta > JUMP_THRESHOLD:
        cost += JUMP_PENALTY + JUMP_EXTRA_PER_FRET * (fret_delta - JUMP_THRESHOLD)
    return cost


def _suggested_transpose(
    notes: list[NoteEvent],
    tab_notes: list[TabNote],
    tuning: tuple[int, ...],
) -> int:
    if not notes:
        return 0

    literal_frets = [
        note.midi - tuning[tab_note.string_idx]
        for note, tab_note in zip(notes, tab_notes)
    ]
    playable = all(0 <= fret <= MAX_FRET for fret in literal_frets)
    in_comfort = sum(COMFORT_FRET_MIN <= fret <= COMFORT_FRET_MAX for fret in literal_frets)
    if playable and in_comfort >= len(literal_frets) * 0.7:
        return 0

    def score(offset: int) -> float:
        total = 0.0
        for fret in literal_frets:
            shifted = fret + offset
            total += max(0, COMFORT_FRET_MIN - shifted) ** 2
            total += max(0, shifted - COMFORT_FRET_MAX) ** 2
            total += 0.1 * abs(shifted - 7)
            if shifted < 0 or shifted > MAX_FRET:
                total += 100.0
        return total

    return min(range(-24, 25), key=score)


def optimize_fretboard(
    notes: list[NoteEvent],
    tuning: tuple[int, ...] = STANDARD_TUNING,
    tone_profile: str = "warm",
) -> tuple[list[TabNote], int]:
    if not notes:
        return [], 0
    if tone_profile not in STRING_COSTS:
        raise ValueError(f"Unknown tone_profile: {tone_profile!r}")
    if len(tuning) == 0:
        raise ValueError("tuning must contain at least one string")

    string_costs = STRING_COSTS[tone_profile]
    states = [_candidates(note, tuning, string_costs) for note in notes]
    widths = [len(s) for s in states]

    costs: list[np.ndarray] = [
        np.array([c for _, _, c in states[0]], dtype=float)
    ]
    backpointers: list[list[int]] = []

    for i in range(1, len(notes)):
        prev_costs = costs[-1]
        prev_states = states[i - 1]
        curr_states = states[i]
        best_costs = np.empty(widths[i], dtype=float)
        pointers: list[int] = []
        for j, (_str, _fret, emission) in enumerate(curr_states):
            transition = np.array(
                [
                    _transition_cost((prev_states[k][0], prev_states[k][1]), (curr_states[j][0], curr_states[j][1]))
                    for k in range(widths[i - 1])
                ],
                dtype=float,
            )
            totals = prev_costs + transition
            k_best = int(np.argmin(totals))
            best_costs[j] = totals[k_best] + emission
            pointers.append(k_best)
        costs.append(best_costs)
        backpointers.append(pointers)

    chosen: list[tuple[int, int]] = [(-1, -1)] * len(notes)
    idx = int(np.argmin(costs[-1]))
    chosen[-1] = (states[-1][idx][0], states[-1][idx][1])
    for i in range(len(notes) - 2, -1, -1):
        idx = backpointers[i][idx]
        chosen[i] = (states[i][idx][0], states[i][idx][1])

    tab_notes = [
        TabNote(note=note, string_idx=string_idx, fret=fret)
        for note, (string_idx, fret) in zip(notes, chosen)
    ]
    return tab_notes, _suggested_transpose(notes, tab_notes, tuning)
