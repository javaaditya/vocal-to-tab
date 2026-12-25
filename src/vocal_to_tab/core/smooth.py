from __future__ import annotations

import numpy as np

from vocal_to_tab.core.key import NOTE_INDEX, detect_key, normalize_key_name
from vocal_to_tab.models import Articulation, NoteEvent

MEDIAN_WINDOW = 5
PITCH_HYSTERESIS_SEMITONES = 0.5
PITCH_STABILITY_SEC = 0.08
KEY_SNAP_MAX_DURATION_SEC = 0.60
KEY_SNAP_MAX_SEMITONES = 2
PHRASE_GAP_FILL_MAX_SEC = 0.15
PHRASE_REST_MIN_SEC = 0.25
GAP_REF_WINDOW_SEC = 0.05
STACCATO_RMS_DROP_RATIO = 0.45
LEGATO_RMS_MIN_RATIO = 0.60
STACCATO_PERIODICITY_MIN = 0.35
LEGATO_PERIODICITY_RATIO = 0.70
SAME_NOTE_MERGE_GAP_SEC = 0.14
GLIDE_MAX_GAP_FACTOR = 1.5
GLIDE_MAX_DURATION_SEC = 0.18
ADAPTIVE_FLOOR = 0.25
ADAPTIVE_ONSET_MIN = 0.30
ADAPTIVE_ONSET_MAX = 0.50
ADAPTIVE_ONSET_PERCENTILE = 20.0
VIBRATO_MIN_DURATION_SEC = 0.45
VIBRATO_MIN_DEPTH_CENTS = 80.0
VIBRATO_MIN_ZERO_CROSSINGS = 8
GUITAR_VIBRATO_MIN_DURATION_SEC = 0.90
GUITAR_VIBRATO_DOMINANCE = 1.6
TRILL_MAX_NOTE_SEC = 0.18
TRILL_MAX_GAP_SEC = 0.04
TRILL_MAX_INTERVAL = 2
TRILL_MIN_NOTES = 4
LEGATO_MAX_GAP_SEC = 0.01
LEGATO_MAX_NOTE_SEC = 0.30
LEGATO_MAX_PAIR_SEC = 0.60
LEGATO_MIN_CONFIDENCE = 0.75
BLIP_ABSORB_MAX_SEC = 0.07
BLIP_ABSORB_MAX_INTERVAL = 2
BLIP_DOMINANCE_RATIO = 2.0
BLIP_CONTOUR_WINDOW = 3
OCTAVE_DROP_MAX_DURATION_SEC = 0.25
OCTAVE_DROP_MIN_SEMITONES = 11.0
OCTAVE_DROP_MAX_SEMITONES = 13.0
OCTAVE_SPIKE_WINDOW = 3
OCTAVE_SPIKE_TOLERANCE = 4
OCTAVE_SPIKE_MIN_SEMITONES = 10.0
OCTAVE_SPIKE_MAX_SEMITONES = 16.0
OCTAVE_SPIKE_MAX_DURATION_SEC = 0.55
OCTAVE_SPIKE_MAX_RUN = 3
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


def _hysteresis_frame_midis(
    times: np.ndarray,
    f0_hz: np.ndarray,
    voiced_indices: list[int],
    frame_step: float,
    *,
    tolerance_semitones: float = PITCH_HYSTERESIS_SEMITONES,
    stability_sec: float = PITCH_STABILITY_SEC,
    median_window: int = MEDIAN_WINDOW,
) -> list[int]:
    if not voiced_indices:
        return []
    continuous = np.array(
        [69.0 + 12.0 * np.log2(float(f0_hz[i]) / 440.0) for i in voiced_indices],
        dtype=float,
    )
    if median_window >= 3 and len(continuous) >= 3:
        half = median_window // 2
        continuous = np.array(
            [
                float(np.median(continuous[max(0, k - half) : min(len(continuous), k + half + 1)]))
                for k in range(len(continuous))
            ],
            dtype=float,
        )
    required_frames = max(1, int(round(stability_sec / frame_step))) if frame_step > 0 else 1
    out: list[int] = []
    active: int | None = None
    pending: int | None = None
    pending_since = 0
    for k, midi_cont in enumerate(continuous):
        candidate = int(round(float(midi_cont)))
        if active is None:
            active = candidate
            out.append(active)
            continue
        if abs(float(midi_cont) - active) <= tolerance_semitones:
            pending = None
            out.append(active)
            continue
        if pending == candidate:
            if k - pending_since >= required_frames - 1:
                active = candidate
                pending = None
                retro_start = len(out) - (k - pending_since)
                for j in range(retro_start, len(out)):
                    out[j] = active
                out.append(active)
            else:
                out.append(active)
        else:
            pending = candidate
            pending_since = k
            out.append(active)
    return out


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


def snap_out_of_key_notes(
    notes: list[NoteEvent],
    key_name: str | None = None,
    *,
    max_duration_sec: float = KEY_SNAP_MAX_DURATION_SEC,
    max_semitones: int = KEY_SNAP_MAX_SEMITONES,
) -> list[NoteEvent]:
    key = key_name or detect_key(notes)
    if key == "N/A":
        return list(notes)
    allowed = allowed_pitch_classes_for_key(key)
    out: list[NoteEvent] = []
    for note in notes:
        if note.midi % 12 in allowed or note.duration_sec + 1e-9 > max_duration_sec:
            out.append(note)
            continue
        snapped = snap_midi_to_pitch_classes(note.midi, allowed)
        if abs(snapped - note.midi) <= max_semitones:
            out.append(_with_note_fields(note, midi=snapped))
        else:
            out.append(note)
    return _merge_same_notes(out)


def _gap_feature_levels(
    times: np.ndarray,
    values: np.ndarray | None,
    start_sec: float,
    end_sec: float,
) -> tuple[float, float]:
    if values is None:
        return float("nan"), float("nan")
    t = np.asarray(times, dtype=float)
    arr = np.asarray(values, dtype=float)
    n = min(len(t), len(arr))
    if n == 0:
        return float("nan"), float("nan")
    t, arr = t[:n], arr[:n]
    finite = np.isfinite(arr)
    if not np.any(finite):
        return float("nan"), float("nan")
    gap_mask = finite & (t > start_sec + 1e-9) & (t < end_sec - 1e-9)
    if np.any(gap_mask):
        gap_level = float(np.median(arr[gap_mask]))
    else:
        gap_level = float(np.interp((start_sec + end_sec) / 2.0, t[finite], arr[finite]))
    ref_mask = finite & (
        ((t >= start_sec - GAP_REF_WINDOW_SEC) & (t <= start_sec))
        | ((t >= end_sec) & (t <= end_sec + GAP_REF_WINDOW_SEC))
    )
    ref_values = arr[ref_mask]
    positive = ref_values[ref_values > 0]
    if positive.size:
        ref_values = positive
    ref_level = float(np.median(ref_values)) if ref_values.size else float("nan")
    return gap_level, ref_level


def _gap_is_legato(
    gap_sec: float,
    rms_gap: float,
    rms_ref: float,
    periodicity_gap: float,
    periodicity_ref: float,
) -> bool:
    if gap_sec > PHRASE_REST_MIN_SEC + 1e-9:
        return False
    has_rms = np.isfinite(rms_gap) and np.isfinite(rms_ref) and rms_ref > 0
    has_periodicity = (
        np.isfinite(periodicity_gap) and np.isfinite(periodicity_ref) and periodicity_ref > 0
    )
    if not has_rms and not has_periodicity:
        return gap_sec <= PHRASE_GAP_FILL_MAX_SEC + 1e-9
    if has_rms:
        ratio = rms_gap / rms_ref
        if ratio < STACCATO_RMS_DROP_RATIO:
            return False
        if ratio < LEGATO_RMS_MIN_RATIO and gap_sec > PHRASE_GAP_FILL_MAX_SEC + 1e-9:
            return False
    if has_periodicity:
        if periodicity_gap < STACCATO_PERIODICITY_MIN and periodicity_ref >= STACCATO_PERIODICITY_MIN:
            return False
        if (
            periodicity_gap < periodicity_ref * LEGATO_PERIODICITY_RATIO
            and gap_sec > PHRASE_GAP_FILL_MAX_SEC + 1e-9
        ):
            return False
    return True


def _fill_phrase_gaps(
    notes: list[NoteEvent],
    max_gap_sec: float = PHRASE_GAP_FILL_MAX_SEC,
    *,
    times: np.ndarray | None = None,
    rms: np.ndarray | None = None,
    periodicity: np.ndarray | None = None,
) -> list[NoteEvent]:
    if len(notes) < 2:
        return list(notes)
    has_features = times is not None and (rms is not None or periodicity is not None)
    out = list(notes)
    for idx in range(len(out) - 1):
        gap = out[idx + 1].start_sec - (out[idx].start_sec + out[idx].duration_sec)
        if gap <= 0.0 or gap > PHRASE_REST_MIN_SEC + 1e-9:
            continue
        if has_features:
            assert times is not None
            prev_end = out[idx].start_sec + out[idx].duration_sec
            next_start = out[idx + 1].start_sec
            rms_gap, rms_ref = _gap_feature_levels(times, rms, prev_end, next_start)
            per_gap, per_ref = _gap_feature_levels(times, periodicity, prev_end, next_start)
            close = _gap_is_legato(gap, rms_gap, rms_ref, per_gap, per_ref)
        else:
            close = gap <= max_gap_sec + 1e-9
        if close:
            out[idx] = _with_note_fields(
                out[idx], duration_sec=out[idx + 1].start_sec - out[idx].start_sec
            )
    return out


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
    if duration_sec < VIBRATO_MIN_DURATION_SEC or len(hz_values) < 6:
        return False
    arr = np.asarray(hz_values, dtype=float)
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if len(arr) < 6:
        return False
    cents = 1200.0 * np.log2(arr / np.median(arr))
    cents = cents - float(np.mean(cents))
    if float(np.max(cents) - np.min(cents)) < VIBRATO_MIN_DEPTH_CENTS:
        return False
    zero_crossings = int(np.sum(np.diff(np.signbit(cents)) != 0))
    return zero_crossings >= VIBRATO_MIN_ZERO_CROSSINGS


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
            if Articulation.VIBRATO in (prev.articulation, note.articulation):
                prev.articulation = Articulation.VIBRATO
            else:
                prev.articulation = Articulation.NONE
        else:
            merged.append(note)
    return merged



def _with_note_fields(
    note: NoteEvent,
    *,
    midi: int | None = None,
    articulation: Articulation | None = None,
    start_sec: float | None = None,
    duration_sec: float | None = None,
) -> NoteEvent:
    return NoteEvent(
        midi=note.midi if midi is None else midi,
        start_sec=note.start_sec if start_sec is None else start_sec,
        duration_sec=note.duration_sec if duration_sec is None else duration_sec,
        confidence=note.confidence,
        articulation=note.articulation if articulation is None else articulation,
    )


def _fix_isolated_octave_drops(notes: list[NoteEvent]) -> list[NoteEvent]:
    if len(notes) < 3:
        return list(notes)
    out = list(notes)
    for idx in range(1, len(notes) - 1):
        note = notes[idx]
        if note.duration_sec >= OCTAVE_DROP_MAX_DURATION_SEC:
            continue
        prev_drop = notes[idx - 1].midi - note.midi
        next_drop = notes[idx + 1].midi - note.midi
        if (
            OCTAVE_DROP_MIN_SEMITONES <= prev_drop <= OCTAVE_DROP_MAX_SEMITONES
            and OCTAVE_DROP_MIN_SEMITONES <= next_drop <= OCTAVE_DROP_MAX_SEMITONES
        ):
            out[idx] = _with_note_fields(note, midi=note.midi + 12)
        prev_spike = note.midi - notes[idx - 1].midi
        next_spike = note.midi - notes[idx + 1].midi
        if (
            OCTAVE_DROP_MIN_SEMITONES <= prev_spike <= OCTAVE_DROP_MAX_SEMITONES
            and OCTAVE_DROP_MIN_SEMITONES <= next_spike <= OCTAVE_DROP_MAX_SEMITONES
        ):
            out[idx] = _with_note_fields(note, midi=note.midi - 12)
    return out


def _fix_octave_spikes(notes: list[NoteEvent]) -> list[NoteEvent]:
    if len(notes) < 5:
        return list(notes)
    out = list(notes)
    idx = 0
    while idx < len(notes):
        note = notes[idx]
        if note.duration_sec > OCTAVE_SPIKE_MAX_DURATION_SEC:
            idx += 1
            continue
        left = notes[max(0, idx - OCTAVE_SPIKE_WINDOW) : idx]
        right = notes[idx + 1 : idx + 1 + OCTAVE_SPIKE_WINDOW]
        context = left + right
        if len(context) < 4 or not left or not right:
            idx += 1
            continue
        local_median = float(np.median([n.midi for n in context]))
        dev = note.midi - local_median
        is_high_spike = OCTAVE_SPIKE_MIN_SEMITONES <= dev <= OCTAVE_SPIKE_MAX_SEMITONES
        is_low_dip = -OCTAVE_SPIKE_MAX_SEMITONES <= dev <= -OCTAVE_SPIKE_MIN_SEMITONES
        if not (is_high_spike or is_low_dip):
            idx += 1
            continue
        shift = -12 if is_high_spike else 12
        candidate = note.midi + shift
        support = sum(abs(n.midi - local_median) <= OCTAVE_SPIKE_TOLERANCE for n in context)
        if abs(candidate - local_median) > OCTAVE_SPIKE_TOLERANCE or support < len(context) - 1:
            idx += 1
            continue
        run_end = idx + 1
        while (
            run_end < len(notes)
            and run_end - idx < OCTAVE_SPIKE_MAX_RUN
            and notes[run_end].duration_sec <= OCTAVE_SPIKE_MAX_DURATION_SEC
            and (
                OCTAVE_SPIKE_MIN_SEMITONES <= notes[run_end].midi - local_median <= OCTAVE_SPIKE_MAX_SEMITONES
                if is_high_spike
                else -OCTAVE_SPIKE_MAX_SEMITONES <= notes[run_end].midi - local_median <= -OCTAVE_SPIKE_MIN_SEMITONES
            )
        ):
            run_end += 1
        for k in range(idx, run_end):
            out[k] = _with_note_fields(notes[k], midi=notes[k].midi + shift)
        idx = run_end
    return out


def _merge_short_micro_notes(notes: list[NoteEvent]) -> list[NoteEvent]:
    if len(notes) < 3:
        return list(notes)
    out = list(notes)
    idx = 0
    while idx < len(out):
        note = out[idx]
        if note.duration_sec >= BLIP_ABSORB_MAX_SEC:
            idx += 1
            continue
        prev = out[idx - 1] if idx > 0 else None
        nxt = out[idx + 1] if idx + 1 < len(out) else None
        prev_ok = (
            prev is not None
            and prev.duration_sec >= note.duration_sec * BLIP_DOMINANCE_RATIO
            and abs(note.midi - prev.midi) <= BLIP_ABSORB_MAX_INTERVAL
        )
        nxt_ok = (
            nxt is not None
            and nxt.duration_sec >= note.duration_sec * BLIP_DOMINANCE_RATIO
            and abs(note.midi - nxt.midi) <= BLIP_ABSORB_MAX_INTERVAL
        )
        if not (prev_ok or nxt_ok):
            idx += 1
            continue
        if prev_ok and (not nxt_ok or prev.duration_sec >= nxt.duration_sec):
            host = idx - 1
        else:
            host = idx + 1
        host_note = out[host]
        context = [n.midi for k, n in enumerate(out) if abs(k - idx) <= BLIP_CONTOUR_WINDOW and k != idx]
        local_median = float(np.median(context)) if context else float(host_note.midi)
        if abs(host_note.midi - local_median) > abs(note.midi - local_median):
            idx += 1
            continue
        if host < idx:
            merged_end = note.start_sec + note.duration_sec
            if nxt is not None and merged_end > nxt.start_sec:
                merged_end = nxt.start_sec
        else:
            merged_end = host_note.start_sec + host_note.duration_sec
        weight = host_note.duration_sec + note.duration_sec
        confidence = (host_note.confidence * host_note.duration_sec + note.confidence * note.duration_sec) / weight
        articulation = (
            Articulation.VIBRATO
            if Articulation.VIBRATO in (host_note.articulation, note.articulation)
            else Articulation.NONE
        )
        out[host] = NoteEvent(
            midi=host_note.midi,
            start_sec=min(host_note.start_sec, note.start_sec),
            duration_sec=max(merged_end, note.start_sec + note.duration_sec) - min(host_note.start_sec, note.start_sec),
            confidence=confidence,
            articulation=articulation,
        )
        del out[idx]
        if host > idx:
            idx += 1
    return out


def _prune_guitar_vibrato(notes: list[NoteEvent]) -> list[NoteEvent]:
    if not notes:
        return []
    out: list[NoteEvent] = []
    for idx, note in enumerate(notes):
        if note.articulation != Articulation.VIBRATO:
            out.append(note)
            continue
        if note.duration_sec + 1e-9 < GUITAR_VIBRATO_MIN_DURATION_SEC:
            out.append(_with_note_fields(note, articulation=Articulation.NONE))
            continue
        neighbors = [n.duration_sec for k, n in enumerate(notes) if abs(k - idx) <= 2 and k != idx]
        if neighbors:
            local_median = float(np.median(neighbors))
            if note.duration_sec + 1e-9 < GUITAR_VIBRATO_DOMINANCE * local_median:
                out.append(_with_note_fields(note, articulation=Articulation.NONE))
                continue
        out.append(note)
    return out


def _trill_run_end(notes: list[NoteEvent], start: int) -> int:
    if notes[start].duration_sec > TRILL_MAX_NOTE_SEC + 1e-9:
        return start + 1
    pitch_a = notes[start].midi
    pitch_b: int | None = None
    end = start + 1
    while end < len(notes):
        prev = notes[end - 1]
        curr = notes[end]
        if curr.duration_sec > TRILL_MAX_NOTE_SEC + 1e-9:
            break
        gap = curr.start_sec - (prev.start_sec + prev.duration_sec)
        if gap < -1e-6 or gap > TRILL_MAX_GAP_SEC + 1e-9:
            break
        if curr.midi == prev.midi:
            break
        if pitch_b is None:
            pitch_b = curr.midi
            if abs(pitch_b - pitch_a) > TRILL_MAX_INTERVAL:
                break
        else:
            expected = pitch_a if prev.midi == pitch_b else pitch_b
            if curr.midi != expected:
                break
        end += 1
    return end


def _collapse_vibrato_trills(notes: list[NoteEvent]) -> tuple[list[NoteEvent], set[int]]:
    out: list[NoteEvent] = []
    collapsed_indices: set[int] = set()
    idx = 0
    while idx < len(notes):
        end = _trill_run_end(notes, idx)
        if end - idx >= TRILL_MIN_NOTES:
            run = notes[idx:end]
            duration_by_midi: dict[int, float] = {}
            for note in run:
                duration_by_midi[note.midi] = duration_by_midi.get(note.midi, 0.0) + note.duration_sec
            median_midi = int(np.floor(float(np.median([note.midi for note in run]))))
            dominant = max(
                duration_by_midi,
                key=lambda midi: (duration_by_midi[midi], -abs(midi - median_midi)),
            )
            total_duration = run[-1].start_sec + run[-1].duration_sec - run[0].start_sec
            weight = sum(note.duration_sec for note in run)
            confidence = sum(note.confidence * note.duration_sec for note in run) / weight if weight > 0 else 0.0
            out.append(
                NoteEvent(
                    midi=dominant,
                    start_sec=run[0].start_sec,
                    duration_sec=total_duration,
                    confidence=confidence,
                    articulation=Articulation.VIBRATO,
                )
            )
            collapsed_indices.add(len(out) - 1)
            idx = end
        else:
            out.append(notes[idx])
            idx += 1
    return out, collapsed_indices


def frames_to_notes(
    times: np.ndarray,
    f0_hz: np.ndarray,
    voiced_probs: np.ndarray,
    conf_thresh: float | None = None,
    min_duration_ms: float = 45.0,
    allowed_pitch_classes: set[int] | None = None,
    auto_key_snap: bool = False,
    rms: np.ndarray | None = None,
    periodicity: np.ndarray | None = None,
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
    note_active = False
    last_voiced_idx: int | None = None
    soft_phrase_floor = max(0.20, sustain_thresh - 0.10)
    for i in range(n):
        hz = f0_hz[i]
        prob = voiced_probs[i]
        thresh = start_thresh if not note_active else sustain_thresh
        voiced = np.isfinite(hz) and hz > 0.0 and np.isfinite(prob) and prob >= thresh
        if not voiced and np.isfinite(hz) and hz > 0.0 and np.isfinite(prob) and prob >= soft_phrase_floor:
            gap_frames = i if last_voiced_idx is None else (i - last_voiced_idx - 1)
            gap_sec = gap_frames * frame_step
            midi = hz_to_midi(float(hz))
            in_key = allowed_pitch_classes is None or (midi % 12) in allowed_pitch_classes
            is_phrase_start = (not note_active) and (last_voiced_idx is None or gap_sec >= 0.18)
            if is_phrase_start and in_key:
                voiced = True
        note_active = bool(voiced)
        if voiced:
            voiced_indices.append(i)
            last_voiced_idx = i
    stabilized_midis = _hysteresis_frame_midis(times, f0_hz, voiced_indices, frame_step)
    frame_midis = dict(zip(voiced_indices, stabilized_midis))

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
                and glide_duration <= GLIDE_MAX_DURATION_SEC + 1e-9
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
            seg_conf = float(np.mean(seg["confs"])) if seg["confs"] else 0.0  # type: ignore[arg-type]
            seg_midi = int(seg["midi"])
            in_key = allowed_pitch_classes is None or (seg_midi % 12) in allowed_pitch_classes
            phrase_gap = 999.0 if prev_seg is None else _raw_gap(prev_seg, seg, times, frame_step)
            is_phrase_start = prev_seg is None or phrase_gap >= 0.18
            soft_but_plausible = seg_conf >= max(0.20, sustain_thresh - 0.10)
            if is_phrase_start and in_key and soft_but_plausible and seg_dur >= 0.025:
                collapsed.append(dict(seg))
                i = j + 1
                continue
            i = j + 1
            continue
        collapsed.append(dict(seg))
        i += 1

    notes: list[NoteEvent] = []
    for seg_idx, seg in enumerate(collapsed):
        note = _segment_to_note(
            midi=int(seg["midi"]),
            start_idx=int(seg["start_idx"]),
            end_idx=int(seg["end_idx"]),
            confs=list(seg["confs"]),  # type: ignore[arg-type]
            hz_values=list(seg["hz"]),  # type: ignore[arg-type]
            times=times,
            frame_step=frame_step,
        )
        min_ms = min_duration_ms
        if note.duration_sec * 1000.0 + 1e-9 < min_ms:
            prev_end_sec = None
            if seg_idx > 0:
                prev = collapsed[seg_idx - 1]
                prev_end_sec = float(times[int(prev["end_idx"])]) + frame_step
            is_phrase_start = prev_end_sec is None or (note.start_sec - prev_end_sec) >= 0.18
            in_key = allowed_pitch_classes is None or (note.midi % 12) in allowed_pitch_classes
            soft_but_plausible = note.confidence >= max(0.20, sustain_thresh - 0.10)
            if is_phrase_start and in_key and soft_but_plausible and note.duration_sec * 1000.0 >= 25.0:
                min_ms = 25.0
        if note.duration_sec * 1000.0 + 1e-9 < min_ms:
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
    merged = _merge_same_notes(_fix_isolated_octave_drops(merged))
    merged, collapsed_vibrato_indices = _collapse_vibrato_trills(merged)
    merged = _fix_octave_spikes(merged)
    merged = _merge_short_micro_notes(merged)
    merged = _prune_guitar_vibrato(merged)
    if auto_key_snap and allowed_pitch_classes is None:
        merged = snap_out_of_key_notes(merged)
    merged = _fill_phrase_gaps(merged, times=times, rms=rms, periodicity=periodicity)

    for idx in range(1, len(merged)):
        if idx in collapsed_vibrato_indices or (idx - 1) in collapsed_vibrato_indices:
            continue
        prev = merged[idx - 1]
        curr = merged[idx]
        gap = curr.start_sec - (prev.start_sec + prev.duration_sec)
        interval = curr.midi - prev.midi
        if (
            curr.articulation == Articulation.NONE
            and gap <= LEGATO_MAX_GAP_SEC + 1e-9
            and 1 <= abs(interval) <= TRILL_MAX_INTERVAL
            and prev.duration_sec >= 0.05
            and curr.duration_sec >= 0.05
            and prev.duration_sec <= LEGATO_MAX_NOTE_SEC + 1e-9
            and curr.duration_sec <= LEGATO_MAX_NOTE_SEC + 1e-9
            and prev.duration_sec + curr.duration_sec <= LEGATO_MAX_PAIR_SEC + 1e-9
            and min(prev.confidence, curr.confidence) >= LEGATO_MIN_CONFIDENCE
        ):
            curr.articulation = Articulation.HAMMER_ON if interval > 0 else Articulation.PULL_OFF
    return merged
