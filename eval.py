#!/usr/bin/env python3
"""VocalDito baseline evaluation for the current monophonic pipeline.

Only the 20 DEV tracks are evaluated here. The 20 HELD_OUT tracks are reserved
for final evaluation after tuning and must never be used for development.

Usage:
    .venv/Scripts/python.exe eval.py
    .venv/Scripts/python.exe eval.py --predictions game_dev_predictions.json
    .venv/Scripts/python.exe eval.py --split heldout --predictions game_heldout_predictions.json

Predictions JSON (optional, for plugging in GAME or another estimator):
    {"1": {"intervals": [[start_sec, end_sec], ...], "pitches_hz": [hz, ...]}, ...}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

import mirdata
import mir_eval
import numpy as np

from vocal_to_tab.audio.pitch import estimate_tempo, extract_pitch
from vocal_to_tab.core.segmenter import analyze_acoustic_stats, segment_syllables, select_profile
from vocal_to_tab.models import NoteEvent

DATASET_NAME = "vocadito"
ALL_TRACK_IDS: tuple[str, ...] = tuple(str(i) for i in range(1, 41))
# Deterministic 20 dev / 20 held-out split; held-out IDs are never tuned on.
DEV_TRACK_IDS: tuple[str, ...] = ALL_TRACK_IDS[:20]
HELD_OUT_TRACK_IDS: tuple[str, ...] = ALL_TRACK_IDS[20:]

Estimator = Callable[[str, str], tuple[np.ndarray, np.ndarray]]


def load_dataset():
    """Initialize VocalDito through mirdata (download first if needed)."""
    dataset = mirdata.initialize(DATASET_NAME)
    missing = set(ALL_TRACK_IDS) - set(dataset.track_ids)
    if missing:
        raise RuntimeError(
            f"VocalDito is missing track IDs {sorted(missing)}; "
            "run mirdata.initialize('vocadito').download() first."
        )
    return dataset


def score(track, est_intervals: np.ndarray, est_hz: np.ndarray) -> float:
    """Best note F1 over the two human annotators (mir_eval, offset_ratio=None)."""
    return max(
        mir_eval.transcription.precision_recall_f1_overlap(
            ref.intervals, ref.pitches, est_intervals, est_hz,
            offset_ratio=None
        )[2]
        for ref in (track.notes_a1, track.notes_a2)
    )


def score_details(
    track, est_intervals: np.ndarray, est_hz: np.ndarray
) -> tuple[float, float, float, str]:
    """F1, precision, recall, and winning annotator name for the best annotator."""
    results = [
        (
            mir_eval.transcription.precision_recall_f1_overlap(
                ref.intervals, ref.pitches, est_intervals, est_hz,
                offset_ratio=None
            ),
            name,
        )
        for name, ref in (("a1", track.notes_a1), ("a2", track.notes_a2))
    ]
    (precision, recall, f_measure, _), annotator = max(results, key=lambda item: item[0][2])
    return float(f_measure), float(precision), float(recall), annotator


def pipeline_estimate(track_id: str, audio_path: str, profile: str = "auto") -> tuple[np.ndarray, np.ndarray]:
    """Run Stages 1-2 (torchcrepe pitch + syllable segmenter), unquantized.

    Returns ``(est_intervals, est_hz)`` in seconds and Hz, straight from
    ``NoteEvent.start_sec`` / ``duration_sec`` / ``midi`` with no quantization.
    """
    times, f0_hz, voiced_probs, features = extract_pitch(
        audio_path, backend="torchcrepe", return_features=True
    )
    rms = features.get("rms")
    bpm = estimate_tempo(audio_path)
    stats = (
        analyze_acoustic_stats(times, f0_hz, voiced_probs, rms, bpm=bpm)
        if rms is not None
        else None
    )
    chosen_profile = select_profile(
        stats, "pop" if profile == "auto" and stats is None else profile
    )
    notes: list[NoteEvent] = segment_syllables(
        times, f0_hz, voiced_probs, rms, bpm=bpm, profile=chosen_profile
    )
    intervals = np.array(
        [[n.start_sec, n.start_sec + n.duration_sec] for n in notes], dtype=float
    ).reshape(-1, 2)
    pitches_hz = np.array(
        [440.0 * 2.0 ** ((n.midi - 69) / 12.0) for n in notes], dtype=float
    )
    return intervals, pitches_hz


def evaluate(
    track_ids: tuple[str, ...], estimator: Estimator, *, dataset=None
) -> list[tuple[str, float, float, float, str, int]]:
    """Evaluate the given track IDs; returns per-track rows (id, F, P, R, annotator, n_est)."""
    if dataset is None:
        dataset = load_dataset()
    rows: list[tuple[str, float, float, float, str, int]] = []
    for track_id in track_ids:
        track = dataset.track(track_id)
        est_intervals, est_hz = estimator(track_id, track.audio_path)
        f_measure, precision, recall, annotator = score_details(track, est_intervals, est_hz)
        rows.append((track_id, f_measure, precision, recall, annotator, len(est_intervals)))
    return rows


def print_report(
    rows: list[tuple[str, float, float, float, str, int]], label: str, model_name: str = "baseline"
) -> None:
    print(f"VocalDito {label} {model_name}")
    print(f"{'Track':>5} {'F':>8} {'P':>8} {'R':>8} {'Annotator':>9} {'Est notes':>9}")
    for track_id, f_measure, precision, recall, annotator, n_est in rows:
        print(
            f"{track_id:>5} {f_measure:8.4f} {precision:8.4f} {recall:8.4f} "
            f"{annotator:>9} {n_est:9d}"
        )
    mean_f = float(np.mean([r[1] for r in rows]))
    mean_p = float(np.mean([r[2] for r in rows]))
    mean_r = float(np.mean([r[3] for r in rows]))
    print(f"\nMean over {len(rows)} {label} tracks: F={mean_f:.4f}  P={mean_p:.4f}  R={mean_r:.4f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split",
        choices=("dev", "heldout"),
        default="dev",
        help="Track split to evaluate (default: dev; heldout for final unbiased check).",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=None,
        help="Optional JSON of external predictions keyed by track ID "
        "({'intervals': [[start, end], ...], 'pitches_hz': [hz, ...]}).",
    )
    args = parser.parse_args(argv)
    track_ids = DEV_TRACK_IDS if args.split == "dev" else HELD_OUT_TRACK_IDS

    if args.predictions is not None:
        data = json.loads(args.predictions.read_text(encoding="utf-8"))

        def external_estimate(track_id: str, _audio_path: str) -> tuple[np.ndarray, np.ndarray]:
            item = data[track_id]
            return (
                np.asarray(item["intervals"], dtype=float).reshape(-1, 2),
                np.asarray(item["pitches_hz"], dtype=float),
            )

        estimator: Estimator = external_estimate
    else:
        estimator = pipeline_estimate

    rows = evaluate(track_ids, estimator)
    model_name = "GAME predictions" if args.predictions is not None else "(--segmenter syllable --profile auto)"
    print_report(rows, args.split, model_name=model_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
