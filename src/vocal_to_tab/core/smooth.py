from __future__ import annotations

import numpy as np

from vocal_to_tab.core.key import NOTE_INDEX, normalize_key_name
from vocal_to_tab.models import Articulation, NoteEvent

MEDIAN_WINDOW = 5
SAME_NOTE_MERGE_GAP_SEC = 0.12
GLIDE_MAX_GAP_FACTOR = 1.5
GLIDE_MAX_DURATION_SEC = 0.12
ADAPTIVE_FLOOR = 0.25
ADAPTIVE_ONSET_MIN = 0.30
ADAPTIVE_ONSET_MAX = 0.50
ADAPTIVE_ONSET_PERCENTILE = 20.0
MAJOR_INTERVALS = frozenset({0, 2, 4, 5, 7, 9, 11})
MINOR_INTERVALS = frozenset({0, 2, 3, 5, 7, 8, 10})


def hz_to_midi(f0_hz: float) -> int:
    return int(round(69.0 + 12.0 * np.log2(f0_hz / 440.0)))


def _median_frame_step(times: np.ndarray) -> float:
    diffs = np.diff(times)
    positive_diffs = diffs[diffs > 0]
    return float(np.median(positive_diffs)) if len(positive_diffs) else 0.0


def _adaptive_thresholds(voiced_probs: np.ndarray) -> tuple[float, float]:
    valid = voiced_probs[np.isfinite(voiced_probs)]
    active = valid[valid > ADAPTIVE_FLOOR]
    if active.size == 0:
        return ADAPTIVE_FLOOR, ADAPTIVE_FLOOR
    onset = float(np.percentile(active, ADAPTIVE_ONSET_PERCENTILE))
    onset = float(np.clip(onset, ADAPTIVE_ONSET_MIN, ADAPTIVE_ONSET_MAX))
    return onset, ADAPTIVE_FLOOR


def _median_filter_voiced(midis: list[int], window: int = MEDIAN_WINDOW) -> list[int]:
    if len(midis) < 3:
        return list(midis)
    half = window // 2
    return [int(np.median(midis[max(0, i - half) : min(len(midis), i + half + 1)])) for i in range(len(midis))]


def allowed_pitch_classes_for_key(key_name: str) -> set[int]:
    tonic_name, mode = normalize_key_name(key_name).split()
    tonic = NOTE_INDEX[tonic_name]
    intervals = MAJOR_INTERVALS if mode == "major" else MINOR_INTERVALS
    return {(tonic + interval) % 12 for interval in intervals}


def snap_midi_to_pitch_classes(midi: int, allowed_pitch_classes: set[int]) -> int:
    if not allowed_pitch_classes:
        return midi
    return min(
        (
            midi + delta
            for pc in allowed_pitch_classes
            for delta in ((pc - midi) % 12, (pc - midi) % 12 - 12)
        ),
        key=lambda candidate: (abs(candidate - midi), candidate),
    )


def snap_to_scale(notes: list[NoteEvent], key_name: str) -> list[NoteEvent]:
    allowed = allowed_pitch_classes_for_key(key_name)
    snapped = [
        NoteEvent(
            midi=snap_midi_to_pitch_classes(note.midi, allowed),
            start_sec=note.start_sec,
            duration_sec=note.duration_sec,
            confidence=note.confidence,
            articulation=note.articulation,
        )
        for note in notes
    ]
    return _merge_same_notes(snapped)


def _has_vibrato(hz_values: list[float], duration_sec: float) -> bool:
    if duration_sec <= 0.35 or len(hz_values) < 6:
        return False
    arr = np.asarray(hz_values, dtype=float)
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if len(arr) < 6:
        return False
    cents = 1200.0 * np.log2(arr / np.median(arr))
    cents = cents - float(np.mean(cents))
    if float(np.max(cents) - np.min(cents)) < 35.0:
        return False
    zero_crossings = int(np.sum(np.diff(np.signbit(cents)) != 0))
    # At least ~2 full cycles worth of alternation over the note.
    return zero_crossings >= 4


def _segment_to_note(
    midi: int,
    start_idx: int,
    end_idx: int,
    confs: list[float],
    hz_values: list[float],
    times: np.ndarray,
    frame_step: float,
) -> NoteEvent:
    duration = float(times[end_idx] - times[start_idx]) + frame_step
    note = NoteEvent(
        midi=midi,
        start_sec=float(times[start_idx]),
        duration_sec=duration,
        confidence=float(np.mean(confs)) if confs else 0.0,
        articulation=Articulation.NONE,
    )
    if _has_vibrato(hz_values, duration):
        note.articulation = Articulation.VIBRATO
    return note


def _raw_gap(left: dict[str, object], right: dict[str, object], times: np.ndarray, frame_step: float) -> float:
    return float(times[int(right["start_idx"])] - times[int(left["end_idx"])]) - frame_step


def _merge_same_notes(notes: list[NoteEvent]) -> list[NoteEvent]:
    merged: list[NoteEvent] = []
    for note in notes:
        gap = note.start_sec - (merged[-1].start_sec + merged[-1].duration_sec) if merged else 0.0
        if merged and merged[-1].midi == note.midi and gap <= SAME_NOTE_MERGE_GAP_SEC + 1e-9:
            prev = merged[-1]
            weight = prev.duration_sec + note.duration_sec
            prev.confidence = (prev.confidence * prev.duration_sec + note.confidence * note.duration_sec) / weight
            prev.duration_sec = note.start_sec + note.duration_sec - prev.start_sec
            if prev.articulation == Articulation.NONE:
                prev.articulation = note.articulation
        else:
            merged.append(note)
    return merged


def frames_to_notes(
    times: np.ndarray,
    f0_hz: np.ndarray,
    voiced_probs: np.ndarray,
    conf_thresh: float | None = None,
    min_duration_ms: float = 45.0,
    allowed_pitch_classes: set[int] | None = None,
) -> list[NoteEvent]:
    times = np.asarray(times, dtype=float)
    f0_hz = np.asarray(f0_hz, dtype=float)
    voiced_probs = np.asarray(voiced_probs, dtype=float)
    n = min(len(times), len(f0_hz), len(voiced_probs))
    if n == 0:
        return []

    frame_step = _median_frame_step(times)
    start_thresh, sustain_thresh = (
        _adaptive_thresholds(voiced_probs) if conf_thresh is None else (conf_thresh, conf_thresh)
    )
    voiced_indices: list[int] = []
    voiced_midis: list[int] = []
    note_active = False
    for i in range(n):
        hz = f0_hz[i]
        prob = voiced_probs[i]
        thresh = start_thresh if not note_active else sustain_thresh
        voiced = np.isfinite(hz) and hz > 0.0 and np.isfinite(prob) and prob >= thresh
        note_active = bool(voiced)
        if voiced:
            voiced_indices.append(i)
            voiced_midis.append(hz_to_midi(float(hz)))
    frame_midis = dict(zip(voiced_indices, _median_filter_voiced(voiced_midis)))

    raw_segments: list[dict[str, object]] = []
    run_midi: int | None = None
    run_start = 0
    run_end = 0
    run_confs: list[float] = []
    run_hz: list[float] = []

    def flush_run() -> None:
        nonlocal run_midi, run_confs, run_hz
        if run_midi is None:
            return
        raw_segments.append(
            {
                "midi": run_midi,
                "start_idx": run_start,
                "end_idx": run_end,
                "confs": run_confs.copy(),
                "hz": run_hz.copy(),
            }
        )
        run_midi = None
        run_confs = []
        run_hz = []

    for i in voiced_indices:
        if run_midi is not None and i > run_end + 1:
            flush_run()
        midi = frame_midis[i]
        prob = float(voiced_probs[i])
        hz = float(f0_hz[i])
        if run_midi is None:
            run_midi = midi
            run_start = i
            run_end = i
            run_confs = [prob]
            run_hz = [hz]
        elif midi == run_midi:
            run_end = i
            run_confs.append(prob)
            run_hz.append(hz)
        else:
            flush_run()
            run_midi = midi
            run_start = i
            run_end = i
            run_confs = [prob]
            run_hz = [hz]
    flush_run()

    # Collapse short monotonic glide runs into a slide annotation on the following stable note.
    collapsed: list[dict[str, object]] = []
    i = 0
    min_duration_sec = min_duration_ms / 1000.0
    max_glide_gap = frame_step * GLIDE_MAX_GAP_FACTOR + 1e-9
    while i < len(raw_segments):
        seg = raw_segments[i]
        seg_dur = float(times[int(seg["end_idx"])] - times[int(seg["start_idx"])]) + frame_step
        if seg_dur + 1e-9 < min_duration_sec:
            j = i
            glide_midis = [int(raw_segments[j]["midi"])]
            glide_start = int(raw_segments[j]["start_idx"])
            glide_end = int(raw_segments[j]["end_idx"])
            glide_duration = float(times[glide_end] - times[glide_start]) + frame_step
            ok_glide = True
            while j + 1 < len(raw_segments):
                nxt = raw_segments[j + 1]
                nxt_dur = float(times[int(nxt["end_idx"])] - times[int(nxt["start_idx"])]) + frame_step
                interval = int(nxt["midi"]) - int(raw_segments[j]["midi"])
                gap = _raw_gap(raw_segments[j], nxt, times, frame_step)
                if nxt_dur + 1e-9 >= min_duration_sec:
                    break
                if abs(interval) != 1 or gap > max_glide_gap:
                    ok_glide = False
                    break
                glide_midis.append(int(nxt["midi"]))
                glide_end = int(nxt["end_idx"])
                glide_duration = float(times[glide_end] - times[glide_start]) + frame_step
                j += 1
            prev_seg = collapsed[-1] if collapsed else None
            next_seg = raw_segments[j + 1] if j + 1 < len(raw_segments) else None
            gap_from_prev = prev_seg is None or _raw_gap(prev_seg, seg, times, frame_step) <= max_glide_gap
            gap_to_next = next_seg is not None and _raw_gap(raw_segments[j], next_seg, times, frame_step) <= max_glide_gap
            if next_seg is not None:
                total_span = abs(int(next_seg["midi"]) - (int(prev_seg["midi"]) if prev_seg else int(seg["midi"])))
            else:
                total_span = abs(glide_midis[-1] - glide_midis[0]) + (1 if len(glide_midis) == 1 else 0)
            is_monotonic = len(glide_midis) >= 2 and all(
                (glide_midis[k + 1] - glide_midis[k]) == (glide_midis[1] - glide_midis[0])
                for k in range(len(glide_midis) - 1)
            )
            direction_consistent = True
            if prev_seg is not None and next_seg is not None:
                direction = int(next_seg["midi"]) - int(prev_seg["midi"])
                direction_consistent = direction != 0 and ((direction > 0) == (glide_midis[-1] >= glide_midis[0]))
            if (
                ok_glide
                and len(glide_midis) >= 2
                and is_monotonic
                and direction_consistent
                and gap_from_prev
                and gap_to_next
                and glide_duration <= GLIDE_MAX_DURATION_SEC
                and total_span >= 2
            ):
                nxt = dict(next_seg)
                prev_midi = int(prev_seg["midi"]) if prev_seg is not None else int(seg["midi"])
                nxt["_incoming_slide_from"] = prev_midi
                collapsed.append(nxt)
                i = j + 2
                continue
            # Not a glide: drop short blip. Bridge neighbors when it is an isolated outlier.
            if prev_seg is not None and j + 1 < len(raw_segments):
                nxt_seg = raw_segments[j + 1]
                if int(prev_seg["midi"]) == int(nxt_seg["midi"]):
                    prev_seg["end_idx"] = int(nxt_seg["end_idx"])
                    prev_seg["confs"] = list(prev_seg["confs"]) + list(nxt_seg["confs"])  # type: ignore[arg-type]
                    prev_seg["hz"] = list(prev_seg["hz"]) + list(nxt_seg["hz"])  # type: ignore[arg-type]
                    i = j + 2
                    continue
            i = j + 1
            continue
        collapsed.append(dict(seg))
        i += 1

    notes: list[NoteEvent] = []
    for seg in collapsed:
        note = _segment_to_note(
            midi=int(seg["midi"]),
            start_idx=int(seg["start_idx"]),
            end_idx=int(seg["end_idx"]),
            confs=list(seg["confs"]),  # type: ignore[arg-type]
            hz_values=list(seg["hz"]),  # type: ignore[arg-type]
            times=times,
            frame_step=frame_step,
        )
        if note.duration_sec * 1000.0 + 1e-9 < min_duration_ms:
            continue
        incoming_from = seg.get("_incoming_slide_from")
        if incoming_from is not None:
            note.articulation = Articulation.SLIDE_UP if note.midi > int(incoming_from) else Articulation.SLIDE_DOWN
        notes.append(note)

    if allowed_pitch_classes is not None:
        notes = [
            NoteEvent(
                midi=snap_midi_to_pitch_classes(note.midi, allowed_pitch_classes),
                start_sec=note.start_sec,
                duration_sec=note.duration_sec,
                confidence=note.confidence,
                articulation=note.articulation,
            )
            for note in notes
        ]

    merged = _merge_same_notes(notes)

    # Post-pass for hammer-on / pull-off on fast legato adjacent notes.
    for idx in range(1, len(merged)):
        prev = merged[idx - 1]
        curr = merged[idx]
        gap = curr.start_sec - (prev.start_sec + prev.duration_sec)
        interval = curr.midi - prev.midi
        if (
            curr.articulation == Articulation.NONE
            and gap <= max(frame_step * 2.0, 0.03)
            and 1 <= abs(interval) <= 2
            and prev.duration_sec >= 0.05
            and curr.duration_sec >= 0.05
        ):
            curr.articulation = Articulation.HAMMER_ON if interval > 0 else Articulation.PULL_OFF
    return merged
