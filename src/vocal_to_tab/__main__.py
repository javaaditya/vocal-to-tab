from __future__ import annotations

import argparse
from pathlib import Path

from vocal_to_tab.audio.game_backend import DEFAULT_GAME_DIR, DEFAULT_GAME_MODEL, GameConfig, extract_game_notes
from vocal_to_tab.audio.pitch import estimate_tempo, extract_pitch, load_cached_features
from vocal_to_tab.audio.tempo_lookup import lookup_bpm
from vocal_to_tab.core.articulations import (
    AcousticFrameData,
    ArticulationPlan,
    load_articulation_frames,
    predict_symbolic_articulations,
)
from vocal_to_tab.core.articulations_config import rules_for_preset
from vocal_to_tab.core.key import NOTE_NAMES, detect_key, normalize_key_name
from vocal_to_tab.core.optimizer import optimize_fretboard
from vocal_to_tab.core.segmenter import analyze_acoustic_stats, segment_syllables, select_profile
from vocal_to_tab.core.smooth import allowed_pitch_classes_for_key, frames_to_notes, snap_to_scale
from vocal_to_tab.export.alphatex_export import (
    GM_PROGRAM_BY_INSTRUMENT,
    emitted_dynamic_counts,
    emitted_effect_counts,
    export_alphatex,
)
from vocal_to_tab.export.midi_export import articulation_counts, export_midi
from vocal_to_tab.models import NoteEvent, SongScore, TabNote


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


def write_score_csv(notes: list[NoteEvent], bpm: float, out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scale = bpm / 60.0
    lines = [f"# bpm={bpm:g}", "start_beat,duration_beats,midi,articulation"]
    for note in notes:
        start_beat = round(note.start_sec * scale, 4)
        duration_beats = round(note.duration_sec * scale, 4)
        art = "normal" if note.articulation.value == "none" else note.articulation.value
        lines.append(f"{start_beat:g},{duration_beats:g},{note.midi},{art}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vocal_to_tab")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="Run Stages 1-3 on a vocal audio file")
    run_parser.add_argument("audio_path", type=str)
    run_parser.add_argument("--style", choices=("warm", "bright"), default="warm")
    run_parser.add_argument("--backend", choices=("torchcrepe", "pyin"), default="torchcrepe")
    run_parser.add_argument("--out", type=str, default=None, help="Optional MIDI output path")
    run_parser.add_argument("--pitch-cache", type=str, default=None, help="Optional cached torchcrepe .npz path")
    run_parser.add_argument("--score-csv", type=str, default=None, help="Optional score.py output.csv path")
    run_parser.add_argument("--segmenter", choices=("legacy", "syllable", "game"), default="legacy")
    run_parser.add_argument(
        "--preset", choices=("clean", "expressive"), default="clean", help="Articulation preset (default: clean)"
    )
    run_parser.add_argument(
        "--articulation-model", type=str, default=None, help="Optional saved sklearn symbolic articulation model"
    )
    run_parser.add_argument("--game-dir", type=str, default=str(DEFAULT_GAME_DIR), help=argparse.SUPPRESS)
    run_parser.add_argument("--game-model", type=str, default=str(DEFAULT_GAME_MODEL), help=argparse.SUPPRESS)
    run_parser.add_argument(
        "--profile",
        choices=("auto", "ballad", "pop", "dense"),
        default="auto",
        help="Syllable sensitivity profile (default: auto from acoustic stats)",
    )
    run_parser.add_argument(
        "--snap-key",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Snap short out-of-key notes to the detected scale (default: off)",
    )
    run_parser.add_argument("--first-beat", type=float, default=0.0, help="Beat-zero offset in seconds")
    run_parser.add_argument("--title", type=str, default=None)
    run_parser.add_argument(
        "--instrument",
        type=str,
        default=None,
        help="Playback instrument name or GM program (e.g. 'Tenor Sax' or 66).",
    )

    run_parser.add_argument("--key", type=str, default=None, help=argparse.SUPPRESS)
    run_parser.add_argument(
        "--snap",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=argparse.SUPPRESS,
    )
    run_parser.add_argument("--bpm", type=float, default=None, help="Exact tempo in BPM (overrides lookup / librosa)")
    run_parser.add_argument("--conf", type=float, default=None, help=argparse.SUPPRESS)
    run_parser.add_argument("--min-ms", type=float, default=45.0, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.command == "run":
        title = args.title or Path(args.audio_path).stem
        if args.bpm is not None and args.bpm > 0:
            bpm, bpm_source = args.bpm, "user"
        else:
            looked_up = lookup_bpm(title)
            if looked_up is not None:
                bpm, bpm_source = looked_up, "lookup"
            else:
                bpm, bpm_source = estimate_tempo(args.audio_path), "librosa"
        if args.segmenter == "syllable" and bpm <= 0:
            parser.error("--bpm > 0 is required when --segmenter syllable is used")
        explicit_key = normalize_key_name(args.key) if args.key else None
        snap = True if args.snap is None else args.snap
        allowed = allowed_pitch_classes_for_key(explicit_key) if explicit_key and snap else None
        note_kwargs = {"conf_thresh": args.conf, "min_duration_ms": args.min_ms}
        chosen_profile = None
        frame_data: AcousticFrameData | None = None
        if args.segmenter == "game":
            game_config = GameConfig(
                game_dir=Path(args.game_dir), model_path=Path(args.game_model)
            )
            notes = extract_game_notes(args.audio_path, config=game_config)
            frame_data = load_articulation_frames(args.audio_path, args.pitch_cache)
        else:
            if args.pitch_cache:
                times, f0_hz, voiced_probs, features = load_cached_features(args.pitch_cache)
            else:
                pitch_result = extract_pitch(args.audio_path, backend=args.backend, return_features=True)
                if len(pitch_result) == 4:
                    times, f0_hz, voiced_probs, features = pitch_result
                else:
                    times, f0_hz, voiced_probs = pitch_result
                    features = {}
            rms_frames = features.get("rms")
            periodicity_frames = features.get("periodicity")
            if rms_frames is not None:
                frame_data = AcousticFrameData.from_arrays(
                    times,
                    f0_hz,
                    periodicity_frames if periodicity_frames is not None else voiced_probs,
                    rms_frames,
                )
            if args.segmenter == "syllable":
                rms = features.get("rms")
                acoustic_stats = (
                    analyze_acoustic_stats(times, f0_hz, voiced_probs, rms, bpm=bpm)
                    if rms is not None
                    else None
                )
                chosen_profile = select_profile(
                    acoustic_stats,
                    "pop" if args.profile == "auto" and acoustic_stats is None else args.profile,
                )
                notes, gap_counts = segment_syllables(
                    times,
                    f0_hz,
                    voiced_probs,
                    rms,
                    bpm=bpm,
                    first_beat=args.first_beat,
                    profile=chosen_profile,
                    return_gap_counts=True,
                )
            else:
                notes = frames_to_notes(
                    times,
                    f0_hz,
                    voiced_probs,
                    allowed_pitch_classes=allowed,
                    auto_key_snap=args.snap_key and explicit_key is None,
                    rms=features.get("rms"),
                    periodicity=features.get("periodicity"),
                    **note_kwargs,
                )
        detected_key = detect_key(notes)
        if args.key and args.segmenter == "legacy":
            detected_key = detect_key(frames_to_notes(times, f0_hz, voiced_probs, **note_kwargs))
        key = explicit_key or detected_key
        if snap and explicit_key is not None and key != "N/A" and args.segmenter == "legacy":
            notes = snap_to_scale(notes, key)
        tab_notes, suggested_transpose = optimize_fretboard(notes, tone_profile=args.style)
        score = SongScore(
            title=title,
            detected_key=key,
            suggested_transpose=suggested_transpose,
            tab_notes=tab_notes,
        )
        out_path = Path(args.out) if args.out else Path("output") / f"{title}.mid"
        inst = args.instrument.strip() if args.instrument else None
        program = 27
        if inst is not None:
            program = (
                max(0, min(127, int(inst)))
                if inst.isdigit()
                else GM_PROGRAM_BY_INSTRUMENT.get(inst.lower(), 27)
            )
        if frame_data is not None:
            plan = predict_symbolic_articulations(
                [tab.note for tab in tab_notes],
                model_path=args.articulation_model,
                frames=frame_data,
                score=score,
                preset=args.preset,
                bpm=bpm,
            )
        else:
            plan = ArticulationPlan(preset=args.preset, effects=())
        saved = export_midi(score, out_path, tempo_bpm=bpm, program=program)
        saved_tex = export_alphatex(score, out_path.with_suffix(".tex"), bpm=bpm, instrument=inst, plan=plan)
        score_csv = write_score_csv([t.note for t in tab_notes], bpm, args.score_csv) if args.score_csv else None

        counts = articulation_counts(score)
        tex_text = saved_tex.read_text(encoding="utf-8")
        effect_counts = emitted_effect_counts(tex_text)
        effect_names = tuple(rule.name for rule in rules_for_preset(args.preset))
        effect_pct = {
            name: 100.0 * effect_counts[name] / len(tab_notes) if tab_notes else 0.0
            for name in effect_names
        }
        sign = "+" if suggested_transpose > 0 else ""
        print(f"Title: {title}")
        print(f"Style: {args.style}")
        print(f"Preset: {args.preset}")
        print(f"Segmenter: {args.segmenter}")
        print(f"Backend: {'GAME' if args.segmenter == 'game' else args.backend}")
        print(f"BPM: {bpm:g} (source: {bpm_source})")
        print(f"Auto-detected key: {key}" if explicit_key is None else f"Key (override): {key}")
        print(f"Notes: {len(tab_notes)}")
        print(f"Suggested transpose: {sign}{suggested_transpose} semitones")
        print(f"Articulations: {counts if counts else '{}'}")
        print(
            "Effects ("
            + args.preset
            + "): "
            + ", ".join(f"{name} {effect_counts[name]} ({effect_pct[name]:.1f}%)" for name in effect_names)
        )
        if effect_counts["dy"]:
            print(f"Dynamics: {emitted_dynamic_counts(tex_text)}")
        if args.segmenter == "syllable":
            print(f"Profile: {chosen_profile.name}" + (" (auto)" if args.profile == "auto" else " (override)"))
            if acoustic_stats is not None:
                print(
                    f"Acoustic stats: onset rate {acoustic_stats.rms_onset_rate_per_sec:.2f}/s, "
                    f"voiced {acoustic_stats.voiced_frame_ratio:.0%}, "
                    f"median voiced {acoustic_stats.median_voiced_segment_sec:.2f}s, "
                    f"BPM {acoustic_stats.bpm:g}"
                )
            print(f"Gap classes: {dict(gap_counts)}")
        print(f"MIDI: {saved}")
        print(f"alphaTex: {saved_tex}")
        if score_csv is not None:
            print(f"Score CSV: {score_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
