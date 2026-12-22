from __future__ import annotations

import argparse
from pathlib import Path

from vocal_to_tab.audio.pitch import extract_pitch
from vocal_to_tab.core.key import NOTE_NAMES, detect_key
from vocal_to_tab.core.optimizer import optimize_fretboard
from vocal_to_tab.core.smooth import frames_to_notes
from vocal_to_tab.models import TabNote


def midi_to_name(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def format_tab_note(tab_note: TabNote) -> str:
    string_names = ("E2", "A2", "D3", "G3", "B3", "E4")
    note = tab_note.note
    return (
        f"  {note.start_sec:6.2f}s  {midi_to_name(note.midi):4s} "
        f"(midi {note.midi:2d})  string {string_names[tab_note.string_idx]} "
        f"[{tab_note.string_idx}]  fret {tab_note.fret:2d}  "
        f"dur {note.duration_sec:.2f}s  conf {note.confidence:.2f}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vocal_to_tab")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="Run Stages 1-3 on a vocal audio file")
    run_parser.add_argument("audio_path", type=str)
    run_parser.add_argument("--style", choices=("warm", "bright"), default="warm")
    run_parser.add_argument("--key", type=str, default=None, help="Override detected key")
    run_parser.add_argument("--title", type=str, default=None)
    args = parser.parse_args(argv)

    if args.command == "run":
        title = args.title or Path(args.audio_path).stem
        times, f0_hz, voiced_probs = extract_pitch(args.audio_path)
        notes = frames_to_notes(times, f0_hz, voiced_probs)
        tab_notes, suggested_transpose = optimize_fretboard(notes, tone_profile=args.style)
        key = args.key or detect_key(notes)

        print(f"Title: {title}")
        print(f"Style: {args.style}")
        print(f"Detected key: {key}")
        print(f"Notes: {len(tab_notes)}")
        if notes:
            low = min(n.midi for n in notes)
            high = max(n.midi for n in notes)
            print(f"Detected range: {midi_to_name(low)} ({low}) - {midi_to_name(high)} ({high})")
        else:
            print("Detected range: N/A")
        sign = "+" if suggested_transpose > 0 else ""
        print(f"Suggested transpose: {sign}{suggested_transpose} semitones")
        print(f"First {min(15, len(tab_notes))} tab notes:")
        for tab_note in tab_notes[:15]:
            print(format_tab_note(tab_note))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
