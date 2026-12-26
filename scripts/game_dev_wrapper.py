#!/usr/bin/env python3
"""Run GAME (openvpi/GAME) on one VocalDito split and export eval.py predictions.

GAME's own ``infer.py extract`` is called on CPU with float MIDI numbers, then
converted to unquantized (start_sec, end_sec, hz) notes. Default split is DEV
("1".."20"); HELD_OUT ("21".."40") is only for the one-time unbiased check.

Usage:
    .venv/Scripts/python.exe scripts/game_dev_wrapper.py \
        --game-dir <GAME checkout> --model <model.pt> \
        --output game_dev_predictions.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import mirdata

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval import DEV_TRACK_IDS, HELD_OUT_TRACK_IDS

DEFAULT_GAME_DIR = Path(r"C:\Users\javaa\AppData\Local\Temp\opencode\GAME")
DEFAULT_MODEL = Path(
    r"C:\Users\javaa\AppData\Local\Temp\opencode\GAME-weights\small\GAME-1.0-small\model.pt"
)
DEFAULT_SHIM = Path(r"C:\Users\javaa\AppData\Local\Temp\opencode\game-shim")


def midi_to_hz(midi: float) -> float:
    return 440.0 * 2.0 ** ((midi - 69.0) / 12.0)


def run_game(
    game_dir: Path,
    model: Path,
    audio_dir: Path,
    csv_dir: Path,
    shim_dir: Path | None,
    batch_size: int,
    nsteps: int,
) -> None:
    env = os.environ.copy()
    py_path = [str(game_dir)]
    if shim_dir is not None and shim_dir.is_dir():
        py_path.append(str(shim_dir))
    env["PYTHONPATH"] = os.pathsep.join(
        ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []) + py_path
    )
    cmd = [
        sys.executable,
        str(game_dir / "infer.py"),
        "extract",
        str(audio_dir),
        "-m",
        str(model),
        "--input-formats",
        "wav",
        "--output-formats",
        "csv",
        "--pitch-format",
        "number",
        "--output-dir",
        str(csv_dir),
        "--batch-size",
        str(batch_size),
        "--nsteps",
        str(nsteps),
    ]
    subprocess.run(cmd, env=env, check=True)


def load_csv_predictions(csv_dir: Path, track_ids: tuple[str, ...]) -> dict[str, dict]:
    predictions: dict[str, dict] = {}
    for track_id in track_ids:
        csv_path = csv_dir / f"vocadito_{track_id}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing GAME output for dev track {track_id}: {csv_path}")
        intervals: list[list[float]] = []
        pitches_hz: list[float] = []
        with csv_path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                start = float(row["onset"])
                end = float(row["offset"])
                midi = float(row["pitch"])
                if end <= start:
                    continue
                intervals.append([start, end])
                pitches_hz.append(midi_to_hz(midi))
        predictions[track_id] = {"intervals": intervals, "pitches_hz": pitches_hz}
    return predictions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-dir", type=Path, default=DEFAULT_GAME_DIR)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--shim-dir", type=Path, default=DEFAULT_SHIM)
    parser.add_argument(
        "--split", choices=("dev", "heldout"), default="dev",
        help="VocalDito split to run (default: dev).",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("game_dev_predictions.json"),
        help="Destination predictions JSON (eval.py --predictions format).",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--nsteps", type=int, default=8)
    args = parser.parse_args(argv)

    if not args.game_dir.is_dir():
        raise FileNotFoundError(f"GAME checkout not found: {args.game_dir}")
    if not args.model.is_file():
        raise FileNotFoundError(f"GAME model weights not found: {args.model}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    track_ids = DEV_TRACK_IDS if args.split == "dev" else HELD_OUT_TRACK_IDS

    dataset = mirdata.initialize("vocadito")
    with tempfile.TemporaryDirectory(prefix=f"game_{args.split}_") as tmp:
        audio_dir = Path(tmp) / "audio"
        csv_dir = Path(tmp) / "csv"
        audio_dir.mkdir()
        csv_dir.mkdir()
        for track_id in track_ids:
            track = dataset.track(track_id)
            shutil.copyfile(track.audio_path, audio_dir / f"vocadito_{track_id}.wav")
        run_game(
            game_dir=args.game_dir,
            model=args.model,
            audio_dir=audio_dir,
            csv_dir=csv_dir,
            shim_dir=args.shim_dir,
            batch_size=args.batch_size,
            nsteps=args.nsteps,
        )
        predictions = load_csv_predictions(csv_dir, track_ids)

    args.output.write_text(json.dumps(predictions, indent=2), encoding="utf-8")
    total_notes = sum(len(v["intervals"]) for v in predictions.values())
    print(
        f"Wrote {total_notes} unquantized notes across {len(predictions)} {args.split} tracks "
        f"to {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
