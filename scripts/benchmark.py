from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re

from vocal_to_tab.audio.pitch import estimate_tempo, extract_pitch, load_cached_features
from vocal_to_tab.audio.tempo_lookup import lookup_bpm
from vocal_to_tab.core.key import detect_key
from vocal_to_tab.core.optimizer import optimize_fretboard
from vocal_to_tab.core.segmenter import analyze_acoustic_stats, segment_syllables, select_profile
from vocal_to_tab.core.smooth import frames_to_notes
from vocal_to_tab.export.alphatex_export import export_alphatex
from vocal_to_tab.models import Articulation, SongScore

BENCHMARK_INPUT_DIR = Path("input") / "benchmarks"
BENCHMARK_OUTPUT_DIR = Path("output") / "benchmarks"
AUDIO_EXTENSIONS = frozenset({".mp3", ".wav", ".flac"})
NOTE_TOKEN_RE = re.compile(r"^:\d+\s+(\d+)\.([1-6])(?:\{([a-z]+)\})?$")
REST_TOKEN_RE = re.compile(r"^:\d+\s+r$")
PAIR_TOKEN_RE = re.compile(r":\d+\s+(?:r|\d+\.[1-6](?:\{[a-z]+\})?)")
LEGATO_TAGS = frozenset({"h", "p", "s"})


@dataclass(slots=True)
class BenchmarkMetrics:
    file_name: str
    detected_key: str
    bpm: float
    total_notes: int
    notes_per_sec: float
    pct_vib: float
    pct_hp: float
    pct_slide: float
    pct_str_2_4: float
    pct_str_5_6: float
    illegal_standalone_arts: int
    bpm_source: str = "librosa"


def collect_audio_files(paths: list[str], input_dir: Path = BENCHMARK_INPUT_DIR) -> list[Path]:
    if paths:
        return [Path(p) for p in paths]
    if not input_dir.exists():
        return []
    return sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    )


def count_illegal_standalone_articulations(tex_path: Path) -> int:
    illegal = 0
    in_measures = False
    prev_was_rest = True
    prev_string: int | None = None
    for raw_line in tex_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line == "\\ts (4 4)":
            in_measures = True
            continue
        if not in_measures or not line:
            continue
        for token in PAIR_TOKEN_RE.findall(line):
            if REST_TOKEN_RE.match(token):
                prev_was_rest = True
                prev_string = None
                continue
            match = NOTE_TOKEN_RE.match(token)
            if match is None:
                continue
            string_num = int(match.group(2))
            tag = match.group(3)
            if tag in LEGATO_TAGS and (prev_was_rest or prev_string is None or string_num != prev_string):
                illegal += 1
            prev_was_rest = False
            prev_string = string_num
    return illegal


def run_benchmark_file(
    audio_path: Path,
    out_dir: Path = BENCHMARK_OUTPUT_DIR,
    style: str = "warm",
    *,
    segmenter: str = "syllable",
    profile: str = "auto",
    bpm: float | None = None,
    instrument: str = "66",
    cache_dir: Path = Path(".cache"),
) -> BenchmarkMetrics:
    cache_path = cache_dir / f"{audio_path.stem.replace(' ', '_')}_20s.npz"
    if cache_path.is_file():
        times, f0_hz, voiced_probs, features = load_cached_features(cache_path)
    else:
        times, f0_hz, voiced_probs, features = extract_pitch(
            str(audio_path), backend="torchcrepe", return_features=True
        )
    if bpm is not None and bpm > 0:
        resolved_bpm, bpm_source = bpm, "user"
    else:
        looked_up = lookup_bpm(audio_path.stem)
        resolved_bpm, bpm_source = (
            (looked_up, "lookup") if looked_up is not None else (estimate_tempo(str(audio_path)), "librosa")
        )
    if segmenter == "syllable":
        stats = analyze_acoustic_stats(
            times, f0_hz, voiced_probs, features["rms"], bpm=resolved_bpm
        ) if features.get("rms") is not None else None
        chosen_profile = select_profile(stats, "pop" if profile == "auto" and stats is None else profile)
        notes = segment_syllables(
            times,
            f0_hz,
            voiced_probs,
            features.get("rms"),
            bpm=resolved_bpm,
            profile=chosen_profile,
        )
    else:
        notes = frames_to_notes(
            times,
            f0_hz,
            voiced_probs,
            auto_key_snap=True,
            rms=features.get("rms"),
            periodicity=features.get("periodicity"),
        )
    detected_key = detect_key(notes)
    tab_notes, suggested_transpose = optimize_fretboard(notes, tone_profile=style)
    score = SongScore(
        title=audio_path.stem,
        detected_key=detected_key,
        suggested_transpose=suggested_transpose,
        tab_notes=tab_notes,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_path = export_alphatex(score, out_dir / f"{audio_path.stem}.tex", bpm=resolved_bpm, instrument=instrument)

    total = len(tab_notes)
    duration_sec = float(times[-1]) if len(times) > 0 else 0.0
    if duration_sec <= 0.0 and total > 0:
        duration_sec = max(t.note.start_sec + t.note.duration_sec for t in tab_notes)
    notes_per_sec = (total / duration_sec) if duration_sec > 0.0 else 0.0

    def pct(count: int) -> float:
        return (100.0 * count / total) if total > 0 else 0.0

    vib_count = sum(1 for t in tab_notes if t.note.articulation == Articulation.VIBRATO)
    hp_count = sum(
        1 for t in tab_notes if t.note.articulation in {Articulation.HAMMER_ON, Articulation.PULL_OFF}
    )
    slide_count = sum(
        1 for t in tab_notes if t.note.articulation in {Articulation.SLIDE_UP, Articulation.SLIDE_DOWN}
    )
    # string_idx: 0=6(E2), 1=5(A2), 2=4(D3), 3=3(G3), 4=2(B3), 5=1(E4)
    str_2_4_count = sum(1 for t in tab_notes if t.string_idx in {2, 3, 4})
    str_5_6_count = sum(1 for t in tab_notes if t.string_idx in {0, 1})
    illegal_count = count_illegal_standalone_articulations(tex_path)

    return BenchmarkMetrics(
        file_name=audio_path.name,
        detected_key=detected_key,
        bpm=resolved_bpm,
        total_notes=total,
        notes_per_sec=notes_per_sec,
        pct_vib=pct(vib_count),
        pct_hp=pct(hp_count),
        pct_slide=pct(slide_count),
        pct_str_2_4=pct(str_2_4_count),
        pct_str_5_6=pct(str_5_6_count),
        illegal_standalone_arts=illegal_count,
        bpm_source=bpm_source,
    )


def format_markdown_report(metrics_list: list[BenchmarkMetrics]) -> str:
    lines = [
        "| File | Key | BPM (source) | Notes | Notes/s | % vib | % h/p | % slide | % str 2-4 | % str 5-6 | Illegal |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in metrics_list:
        lines.append(
            f"| {m.file_name} | {m.detected_key} | {m.bpm:.1f} ({m.bpm_source}) | {m.total_notes} | "
            f"{m.notes_per_sec:.2f} | {m.pct_vib:.1f}% | {m.pct_hp:.1f}% | {m.pct_slide:.1f}% | "
            f"{m.pct_str_2_4:.1f}% | {m.pct_str_5_6:.1f}% | {m.illegal_standalone_arts} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run cross-genre vocal-to-tab benchmarks.")
    parser.add_argument("paths", nargs="*", help="Explicit audio paths (defaults to scanning input/benchmarks/).")
    parser.add_argument("--style", choices=("warm", "bright"), default="warm")
    parser.add_argument("--out-dir", type=Path, default=BENCHMARK_OUTPUT_DIR)
    parser.add_argument("--segmenter", choices=("syllable", "legacy"), default="syllable")
    parser.add_argument("--profile", choices=("auto", "ballad", "pop", "dense"), default="auto")
    parser.add_argument("--bpm", type=float, default=None, help="Exact BPM (overrides lookup / librosa)")
    parser.add_argument("--instrument", type=str, default="66")
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache"))
    args = parser.parse_args(argv)

    audio_files = collect_audio_files(args.paths)
    if not audio_files:
        print(
            f"No benchmark audio files found in {BENCHMARK_INPUT_DIR}.\n"
            "Add .mp3, .wav, or .flac isolated vocal stems there, or pass explicit paths:\n"
            "  python scripts/benchmark.py input/benchmark.mp3"
        )
        return 0

    missing = [path for path in audio_files if not path.is_file()]
    if missing:
        for path in missing:
            print(f"Missing audio file: {path}")
        return 1

    metrics_list = [
        run_benchmark_file(
            path,
            out_dir=args.out_dir,
            style=args.style,
            segmenter=args.segmenter,
            profile=args.profile,
            bpm=args.bpm,
            instrument=args.instrument,
            cache_dir=args.cache_dir,
        )
        for path in audio_files
    ]
    report = format_markdown_report(metrics_list)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / "report.md"
    report_path.write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"\nSaved report to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
