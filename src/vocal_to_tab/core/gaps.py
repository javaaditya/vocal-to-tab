from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import Enum

import numpy as np

from vocal_to_tab.models import Articulation, NoteEvent


class GapClass(str, Enum):
    BREATH = "BREATH"
    LEGATO = "LEGATO"
    REATTACK = "REATTACK"
    STACCATO = "STACCATO"


@dataclass(frozen=True, slots=True)
class GapClassifierConfig:
    """All thresholds for the audio-aware 4-class gap classifier."""

    legato_max_gap_sec: float = 0.16
    staccato_max_gap_sec: float = 0.25
    breath_min_gap_sec: float = 0.30
    reattack_max_gap_sec: float = 0.45
    reattack_min_gap_sec: float = 0.10

    legato_max_dip_db: float = 6.0
    staccato_min_dip_db: float = 20.0
    breath_min_dip_db: float = 16.0
    staccato_onset_max_ratio: float = 10.0
    legato_max_onset_ratio: float = 1.6
    legato_max_pitch_delta_semitones: int = 1

    low_periodicity_threshold: float = 0.55
    legato_max_low_periodicity_frac: float = 0.20
    breath_min_low_periodicity_frac: float = 0.45

    reattack_min_onset_ratio: float = 2.0
    reattack_max_pitch_delta_semitones: int = 2
    rms_epsilon: float = 1e-5
    context_sec: float = 0.06


@dataclass(frozen=True, slots=True)
class GapEvidence:
    dip_db: float
    low_periodicity_frac: float
    onset_ratio: float
    gap_sec: float


def gap_evidence(
    gap_sec: float,
    times: np.ndarray,
    rms: np.ndarray,
    periodicity: np.ndarray,
    gap_start: float,
    gap_end: float,
    config: GapClassifierConfig,
) -> GapEvidence:
    t = np.asarray(times, dtype=float)
    r = np.nan_to_num(np.asarray(rms, dtype=float), nan=0.0)
    p = np.nan_to_num(np.asarray(periodicity, dtype=float), nan=0.0)
    n = min(len(t), len(r), len(p))
    if n == 0:
        return GapEvidence(0.0, 0.0, 1.0, gap_sec)
    t, r, p = t[:n], r[:n], p[:n]

    in_gap = (t >= gap_start) & (t < gap_end)
    ctx = (
        ((t >= gap_start - config.context_sec) & (t < gap_start))
        | ((t >= gap_end) & (t <= gap_end + config.context_sec))
    )
    gap_rms = r[in_gap]
    gap_per = p[in_gap]
    ref_rms = r[ctx]
    if ref_rms.size == 0:
        ref_rms = r
    rms_ref = float(np.median(ref_rms)) if ref_rms.size else config.rms_epsilon
    rms_min = float(np.min(gap_rms)) if gap_rms.size else rms_ref
    # Onset energy: definite RMS rise inside the gap toward its end (new attack),
    # or immediate post-gap energy relative to the gap floor.
    late = (t >= gap_start + 0.5 * max(gap_sec, config.context_sec)) & (t < gap_end)
    late_rms = r[late]
    onset_peak = float(np.max(late_rms)) if late_rms.size else rms_ref
    dip_db = 20.0 * np.log10(max(rms_min, config.rms_epsilon) / max(rms_ref, config.rms_epsilon))
    low_per_frac = float(np.mean(gap_per < config.low_periodicity_threshold)) if gap_per.size else 0.0
    onset_ratio = onset_peak / max(rms_min, config.rms_epsilon)
    return GapEvidence(float(dip_db), low_per_frac, float(onset_ratio), gap_sec)


def classify_gap(
    prev: NoteEvent,
    nxt: NoteEvent,
    times: np.ndarray,
    rms: np.ndarray,
    periodicity: np.ndarray,
    config: GapClassifierConfig = GapClassifierConfig(),
) -> GapClass:
    """Classify one inter-note gap from raw RMS / periodicity evidence."""
    gap_start = prev.start_sec + prev.duration_sec
    gap_end = nxt.start_sec
    gap_sec = gap_end - gap_start
    ev = gap_evidence(gap_sec, times, rms, periodicity, gap_start, gap_end, config)
    pitch_delta = abs(nxt.midi - prev.midi)

    if gap_sec >= config.breath_min_gap_sec and (
        ev.low_periodicity_frac >= config.breath_min_low_periodicity_frac
        or ev.dip_db <= -config.breath_min_dip_db
    ):
        return GapClass.BREATH
    if (
        gap_sec <= config.legato_max_gap_sec
        and abs(ev.dip_db) <= config.legato_max_dip_db
        and ev.low_periodicity_frac <= config.legato_max_low_periodicity_frac
        and ev.onset_ratio <= config.legato_max_onset_ratio
        and pitch_delta <= config.legato_max_pitch_delta_semitones
    ):
        return GapClass.LEGATO
    if (
        config.reattack_min_gap_sec - 1e-9 <= gap_sec <= config.reattack_max_gap_sec
        and ev.onset_ratio >= config.reattack_min_onset_ratio
        and pitch_delta <= config.reattack_max_pitch_delta_semitones
    ):
        return GapClass.REATTACK
    if (
        gap_sec <= config.staccato_max_gap_sec
        and ev.dip_db <= -config.staccato_min_dip_db
        and ev.onset_ratio < config.staccato_onset_max_ratio
    ):
        return GapClass.STACCATO
    return GapClass.BREATH if gap_sec >= config.breath_min_gap_sec else GapClass.STACCATO


def apply_gap_classifier(
    notes: list[NoteEvent],
    times: np.ndarray,
    rms: np.ndarray | None,
    periodicity: np.ndarray | None,
    config: GapClassifierConfig = GapClassifierConfig(),
) -> tuple[list[NoteEvent], Counter[GapClass]]:
    """Bridge LEGATO gaps; leave BREATH / REATTACK / STACCATO boundaries intact."""
    if len(notes) < 2 or rms is None or periodicity is None:
        return list(notes), Counter()
    out: list[NoteEvent] = [NoteEvent(
        midi=n.midi,
        start_sec=n.start_sec,
        duration_sec=n.duration_sec,
        confidence=n.confidence,
        articulation=n.articulation,
    ) for n in notes]
    counts: Counter[GapClass] = Counter()
    idx = 0
    while idx + 1 < len(out):
        gap_sec = out[idx + 1].start_sec - (out[idx].start_sec + out[idx].duration_sec)
        if gap_sec <= 0:
            idx += 1
            continue
        kind = classify_gap(out[idx], out[idx + 1], times, rms, periodicity, config)
        counts[kind] += 1
        if kind is GapClass.LEGATO:
            nxt = out[idx + 1]
            prev = out[idx]
            out[idx] = NoteEvent(
                midi=prev.midi,
                start_sec=prev.start_sec,
                duration_sec=nxt.start_sec + nxt.duration_sec - prev.start_sec,
                confidence=max(prev.confidence, nxt.confidence),
                articulation=(
                    Articulation.VIBRATO
                    if Articulation.VIBRATO in (prev.articulation, nxt.articulation)
                    else Articulation.NONE
                ),
            )
            del out[idx + 1]
        elif kind is GapClass.REATTACK:
            # Crisp separate attack, but sustained energy up to the next onset.
            out[idx] = NoteEvent(
                midi=out[idx].midi,
                start_sec=out[idx].start_sec,
                duration_sec=out[idx + 1].start_sec - out[idx].start_sec,
                confidence=out[idx].confidence,
                articulation=out[idx].articulation,
            )
            idx += 1
        else:
            idx += 1
    return out, counts
