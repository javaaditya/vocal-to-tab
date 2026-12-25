from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re

from vocal_to_tab.audio.pitch import estimate_tempo, extract_pitch
from vocal_to_tab.core.key import detect_key
from vocal_to_tab.core.optimizer import optimize_fretboard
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
) -> BenchmarkMetrics:
    times, f0_hz, voiced_probs, features = extract_pitch(str(audio_path), backend="torchcrepe", return_features=True)
    notes = frames_to_notes(
        times,
        f0_hz,
        voiced_probs,
        auto_key_snap=True,
        rms=features.get("rms"),
        periodicity=features.get("periodicity"),
    )
    bpm = estimate_tempo(str(audio_path))
    detected_key = detect_key(notes)
    tab_notes, suggested_transpose = optimize_fretboard(notes, tone_profile=style)
    score = SongScore(
        title=audio_path.stem,
        detected_key=detected_key,
        suggested_transpose=suggested_transpose,
        tab_notes=tab_notes,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_path = export_alphatex(score, out_dir / f"{audio_path.stem}.tex", bpm=bpm)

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
        bpm=bpm,
        total_notes=total,
        notes_per_sec=notes_per_sec,
        pct_vib=pct(vib_count),
        pct_hp=pct(hp_count),
        pct_slide=pct(slide_count),
        pct_str_2_4=pct(str_2_4_count),
        pct_str_5_6=pct(str_5_6_count),
        illegal_standalone_arts=illegal_count,
    )


def format_markdown_report(metrics_list: list[BenchmarkMetrics]) -> str:
    lines = [
        "| File | Key | BPM | Notes | Notes/s | % vib | % h/p | % slide | % str 2-4 | % str 5-6 | Illegal |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in metrics_list:
        lines.append(
            f"| {m.file_name} | {m.detected_key} | {m.bpm:.1f} | {m.total_notes} | "
            f"{m.notes_per_sec:.2f} | {m.pct_vib:.1f}% | {m.pct_hp:.1f}% | {m.pct_slide:.1f}% | "
            f"{m.pct_str_2_4:.1f}% | {m.pct_str_5_6:.1f}% | {m.illegal_standalone_arts} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run cross-genre vocal-to-tab benchmarks.")
    parser.add_argument("paths", nargs="*", help="Explicit audio paths (defaults to scanning input/benchmarks/).")
    parser.add_argument("--style", choices=("warm", "bright"), default="warm")
    parser.add_argument("--out-dir", type=Path, default=BENCHMARK_OUTPUT_DIR)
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

    metrics_list = [run_benchmark_file(path, out_dir=args.out_dir, style=args.style) for path in audio_files]
    report = format_markdown_report(metrics_list)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / "report.md"
    report_path.write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"\nSaved report to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
