"""GAME (openvpi/GAME) backend for monophonic singing note extraction.

Runs GAME's official ``infer.py extract`` on CPU (or CUDA if GAME detects it)
with floating-point MIDI output and converts the resulting unquantized
``(onset, offset, midi)`` notes directly into :class:`NoteEvent` objects.

Continuous ``start_sec`` and ``duration_sec`` are preserved untouched until
export-time quantization; only pitch is rounded to the nearest integer MIDI
semitone because ``NoteEvent.midi`` and the fretboard optimizer are integer-MIDI.
"""
from __future__ import annotations

import csv
import math
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from vocal_to_tab.models import Articulation, NoteEvent

_DEFAULT_OPENCODE = Path(tempfile.gettempdir()) / "opencode"
DEFAULT_GAME_DIR = Path(os.environ.get("VOCAL_TO_TAB_GAME_DIR", str(_DEFAULT_OPENCODE / "GAME")))
DEFAULT_GAME_MODEL = Path(
    os.environ.get(
        "VOCAL_TO_TAB_GAME_MODEL",
        str(_DEFAULT_OPENCODE / "GAME-weights" / "small" / "GAME-1.0-small" / "model.pt"),
    )
)
DEFAULT_GAME_SHIM = Path(
    os.environ.get("VOCAL_TO_TAB_GAME_SHIM", str(_DEFAULT_OPENCODE / "game-shim"))
)


@dataclass(frozen=True, slots=True)
class GameConfig:
    game_dir: Path = DEFAULT_GAME_DIR
    model_path: Path = DEFAULT_GAME_MODEL
    shim_dir: Path | None = DEFAULT_GAME_SHIM
    batch_size: int = 1
    nsteps: int = 8


def parse_game_csv(csv_text: str) -> list[NoteEvent]:
    """Convert GAME's ``onset,offset,pitch`` CSV (float MIDI) into NoteEvents.

    Times stay continuous; zero-length or non-finite rows are skipped.
    """
    notes: list[NoteEvent] = []
    reader = csv.DictReader(csv_text.splitlines())
    for row in reader:
        onset = float(row["onset"])
        offset = float(row["offset"])
        pitch = float(row["pitch"])
        if not all(math.isfinite(v) for v in (onset, offset, pitch)):
            continue
        duration = offset - onset
        if duration <= 0.0:
            continue
        midi = max(0, min(127, int(round(pitch))))
        notes.append(
            NoteEvent(
                midi=midi,
                start_sec=onset,
                duration_sec=duration,
                confidence=1.0,
                articulation=Articulation.NONE,
            )
        )
    return notes


def _game_env(config: GameConfig) -> dict[str, str]:
    env = os.environ.copy()
    paths = [str(config.game_dir)]
    if config.shim_dir is not None and config.shim_dir.is_dir():
        paths.append(str(config.shim_dir))
    env["PYTHONPATH"] = os.pathsep.join(([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []) + paths)
    return env


def _run_game(audio_copy: Path, csv_dir: Path, config: GameConfig) -> None:
    cmd = [
        sys.executable,
        str(config.game_dir / "infer.py"),
        "extract",
        str(audio_copy.parent),
        "-m",
        str(config.model_path),
        "--input-formats",
        audio_copy.suffix.lstrip(".").lower(),
        "--output-formats",
        "csv",
        "--pitch-format",
        "number",
        "--output-dir",
        str(csv_dir),
        "--batch-size",
        str(config.batch_size),
        "--nsteps",
        str(config.nsteps),
    ]
    result = subprocess.run(
        cmd,
        env=_game_env(config),
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        tail = (result.stderr or result.stdout or "").strip()[-1500:]
        raise RuntimeError(f"GAME inference failed (exit {result.returncode}):\n{tail}")


def extract_game_notes(audio_path: str | Path, config: GameConfig | None = None) -> list[NoteEvent]:
    """Run GAME on one audio file and return its unquantized NoteEvents."""
    if config is None:
        config = GameConfig()
    source = Path(audio_path)
    if not source.is_file():
        raise FileNotFoundError(f"Audio file not found: {source}")
    infer_script = config.game_dir / "infer.py"
    if not infer_script.is_file():
        raise FileNotFoundError(
            f"GAME checkout not found at {config.game_dir}; "
            "set VOCAL_TO_TAB_GAME_DIR or pass --game-dir."
        )
    if not config.model_path.is_file():
        raise FileNotFoundError(
            f"GAME model weights not found at {config.model_path}; "
            "set VOCAL_TO_TAB_GAME_MODEL or pass --game-model."
        )

    with tempfile.TemporaryDirectory(prefix="vocal_to_tab_game_") as tmp:
        audio_dir = Path(tmp) / "audio"
        csv_dir = Path(tmp) / "csv"
        audio_dir.mkdir()
        csv_dir.mkdir()
        audio_copy = audio_dir / source.name
        shutil.copyfile(source, audio_copy)
        _run_game(audio_copy, csv_dir, config)
        csv_path = csv_dir / f"{source.stem}.csv"
        if not csv_path.is_file():
            raise RuntimeError(f"GAME did not produce expected output: {csv_path}")
        return parse_game_csv(csv_path.read_text(encoding="utf-8"))
