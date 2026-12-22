from __future__ import annotations

import numpy as np

from vocal_to_tab.models import Articulation, NoteEvent


def hz_to_midi(f0_hz: float) -> int:
    return int(round(69.0 + 12.0 * np.log2(f0_hz / 440.0)))


def frames_to_notes(
    times: np.ndarray,
    f0_hz: np.ndarray,
    voiced_probs: np.ndarray,
    conf_thresh: float = 0.65,
    min_duration_ms: float = 100.0,
) -> list[NoteEvent]:
    times = np.asarray(times, dtype=float)
    f0_hz = np.asarray(f0_hz, dtype=float)
    voiced_probs = np.asarray(voiced_probs, dtype=float)
    n = min(len(times), len(f0_hz), len(voiced_probs))
    if n == 0:
        return []

    diffs = np.diff(times)
    positive_diffs = diffs[diffs > 0]
    frame_step = float(np.median(positive_diffs)) if len(positive_diffs) else 0.0
    notes: list[NoteEvent] = []
    run_midi: int | None = None
    run_start = 0
    run_end = 0
    run_confs: list[float] = []

    def flush() -> None:
        if run_midi is None:
            return
        duration = float(times[run_end] - times[run_start]) + frame_step
        if duration * 1000.0 + 1e-9 >= min_duration_ms:
            notes.append(
                NoteEvent(
                    midi=run_midi,
                    start_sec=float(times[run_start]),
                    duration_sec=duration,
                    confidence=float(np.mean(run_confs)),
                    articulation=Articulation.NONE,
                )
            )

    for i in range(n):
        hz = f0_hz[i]
        prob = voiced_probs[i]
        if not np.isfinite(hz) or hz <= 0.0 or not np.isfinite(prob) or prob < conf_thresh:
            flush()
            run_midi = None
            run_confs = []
            continue

        midi = hz_to_midi(float(hz))
        if run_midi is None:
            run_midi = midi
            run_start = i
            run_end = i
            run_confs = [float(prob)]
        elif midi == run_midi:
            run_end = i
            run_confs.append(float(prob))
        else:
            flush()
            run_midi = midi
            run_start = i
            run_end = i
            run_confs = [float(prob)]

    flush()

    merged: list[NoteEvent] = []
    for note in notes:
        gap = note.start_sec - (merged[-1].start_sec + merged[-1].duration_sec) if merged else 0.0
        if merged and merged[-1].midi == note.midi and gap <= 2 * frame_step + 1e-9:
            prev = merged[-1]
            weight = prev.duration_sec + note.duration_sec
            prev.confidence = (prev.confidence * prev.duration_sec + note.confidence * note.duration_sec) / weight
            prev.duration_sec = note.start_sec + note.duration_sec - prev.start_sec
        else:
            merged.append(note)
    return merged
