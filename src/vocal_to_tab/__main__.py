from __future__ import annotations

import argparse
from pathlib import Path

from vocal_to_tab.audio.pitch import estimate_tempo, extract_pitch
from vocal_to_tab.core.key import NOTE_NAMES, detect_key, normalize_key_name
from vocal_to_tab.core.optimizer import optimize_fretboard
from vocal_to_tab.core.smooth import allowed_pitch_classes_for_key, frames_to_notes, snap_to_scale
from vocal_to_tab.export.alphatex_export import export_alphatex
from vocal_to_tab.export.midi_export import articulation_counts, export_midi
from vocal_to_tab.models import SongScore, TabNote


def midi_to_name(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def format_tab_note(tab_note: TabNote) -> str:
    string_names = ("E2", "A2", "D3", "G3", "B3", "E4")
    note = tab_note.note
    art = f"  art {note.articulation.value}" if note.articulation.value != "none" else ""
    return (
        f"  {note.start_sec:6.2f}s  {midi_to_name(note.midi):4s} "
        f"(midi {note.midi:2d})  string {string_names[tab_note.string_idx]} "
        f"[{tab_note.string_idx}]  fret {tab_note.fret:2d}  "
        f"dur {note.duration_sec:.2f}s  conf {note.confidence:.2f}{art}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vocal_to_tab")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="Run Stages 1-3 on a vocal audio file")
    run_parser.add_argument("audio_path", type=str)
    run_parser.add_argument("--style", choices=("warm", "bright"), default="warm")
    run_parser.add_argument("--backend", choices=("torchcrepe", "pyin"), default="torchcrepe")
    run_parser.add_argument("--out", type=str, default=None, help="Optional MIDI output path")
    run_parser.add_argument("--title", type=str, default=None)

    run_parser.add_argument("--key", type=str, default=None, help=argparse.SUPPRESS)
    run_parser.add_argument(
        "--snap",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=argparse.SUPPRESS,
    )
    run_parser.add_argument("--bpm", type=float, default=None, help=argparse.SUPPRESS)
    run_parser.add_argument("--conf", type=float, default=None, help=argparse.SUPPRESS)
    run_parser.add_argument("--min-ms", type=float, default=45.0, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.command == "run":
        title = args.title or Path(args.audio_path).stem
        explicit_key = normalize_key_name(args.key) if args.key else None
        snap = True if args.snap is None else args.snap
        allowed = allowed_pitch_classes_for_key(explicit_key) if explicit_key and snap else None
        times, f0_hz, voiced_probs = extract_pitch(args.audio_path, backend=args.backend)
        note_kwargs = {"conf_thresh": args.conf, "min_duration_ms": args.min_ms}
        notes = frames_to_notes(times, f0_hz, voiced_probs, allowed_pitch_classes=allowed, **note_kwargs)
        bpm = args.bpm if args.bpm is not None and args.bpm > 0 else estimate_tempo(args.audio_path)
        detected_key = (
            detect_key(frames_to_notes(times, f0_hz, voiced_probs, **note_kwargs)) if args.key else detect_key(notes)
        )
        key = explicit_key or detected_key
        if snap and explicit_key is None and key != "N/A":
            notes = snap_to_scale(notes, key)
        tab_notes, suggested_transpose = optimize_fretboard(notes, tone_profile=args.style)
        score = SongScore(
            title=title,
            detected_key=key,
            suggested_transpose=suggested_transpose,
            tab_notes=tab_notes,
        )
        out_path = Path(args.out) if args.out else Path("output") / f"{title}.mid"
        saved = export_midi(score, out_path, tempo_bpm=bpm)
        saved_tex = export_alphatex(score, out_path.with_suffix(".tex"), bpm=bpm)

        counts = articulation_counts(score)
        sign = "+" if suggested_transpose > 0 else ""
        print(f"Title: {title}")
        print(f"Style: {args.style}")
        print(f"Backend: {args.backend}")
        print(f"Auto-detected BPM: {bpm:.1f}" if args.bpm is None else f"BPM (override): {bpm:.1f}")
        print(f"Auto-detected key: {key}" if explicit_key is None else f"Key (override): {key}")
        print(f"Notes: {len(tab_notes)}")
        print(f"Suggested transpose: {sign}{suggested_transpose} semitones")
        print(f"Articulations: {counts if counts else '{}'}")
        print(f"MIDI: {saved}")
        print(f"alphaTex: {saved_tex}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
