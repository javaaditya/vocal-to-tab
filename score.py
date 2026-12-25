#!/usr/bin/env python3
"""Tab score (0-100). Usage: python score.py reference.csv output.csv [options]

CSV format (both files):
  # bpm=120
  start_beat,duration_beats,midi,articulation

Options:
  --offset-sec SEC   Fixed time offset added to generated onsets (disables shift search).
  --bpm BPM          Override beat->second conversion for both CSVs.
  --transpose SEMIS  Fixed semitone offset added to generated pitches (default: search 0, +/-12).
"""
import argparse
import csv
import sys

TOL = 0.100    # onset tolerance, seconds
JOINED = 0.08  # a gap shorter than this (seconds) sounds connected


def load(path, bpm_override=None):
    bpm, rows = None, []
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.reader(f):
            if not r or not r[0].strip():
                continue
            first = r[0].strip()
            if first.startswith("#"):
                if "bpm=" in first:
                    bpm = float(first.split("bpm=")[1])
                continue
            if first == "start_beat":
                continue
            art = r[3].strip().lower() if len(r) > 3 else "normal"
            rows.append((float(r[0]), float(r[1]), int(r[2]), art or "normal"))
    bpm = bpm_override if bpm_override is not None else bpm
    if not bpm or not rows:
        sys.exit(f"{path}: needs a '# bpm=' line and at least one note")
    s = 60.0 / bpm
    return sorted((a * s, d * s, m, art) for a, d, m, art in rows)


def match(ref, out, shift, trans):
    """One-to-one pairs with equal pitch and onset within TOL."""
    pools = {}
    for j, n in enumerate(out):
        pools.setdefault(n[2] + trans, []).append(j)
    pos, pairs = {}, {}
    for i, n in enumerate(ref):
        pool, k = pools.get(n[2], []), pos.get(n[2], 0)
        while k < len(pool) and out[pool[k]][0] + shift < n[0] - TOL:
            k += 1
        if k < len(pool) and out[pool[k]][0] + shift <= n[0] + TOL:
            pairs[i] = pool[k]
            k += 1
        pos[n[2]] = k
    return pairs


def _match_by_time(ref, out, field, tol=TOL):
    """One-to-one chronological pairs whose `field` (0=onset, 1=offset) is within tol."""
    pairs = {}
    k = 0
    for i, n in enumerate(ref):
        target = n[0] + n[1] if field == 1 else n[0]
        while k < len(out) and (out[k][0] + out[k][1] if field == 1 else out[k][0]) < target - tol:
            k += 1
        if k < len(out) and abs((out[k][0] + out[k][1] if field == 1 else out[k][0]) - target) <= tol:
            pairs[i] = k
            k += 1
    return pairs


def evaluate(ref, out, *, fixed_shift=None, fixed_trans=None):
    """Evaluate ref vs out; fixed_shift/fixed_trans disable the legacy search."""
    if fixed_shift is not None:
        trans = 0 if fixed_trans is None else fixed_trans
        shift, pairs = fixed_shift, match(ref, out, fixed_shift, trans)
    else:
        # One global time shift and octave for the whole file.
        best = (-1, 0.0, 0.0, 0, {})
        trans_list = (0,) if fixed_trans is not None else (0, -12, 12)
        for trans in trans_list:
            shifts = {round(r[0] - o[0], 2) for r in ref for o in out if r[2] == o[2] + trans}
            for shift in shifts:
                p = match(ref, out, shift, trans)
                err = sum(abs(out[j][0] + shift - ref[i][0]) for i, j in p.items())
                if (len(p), -err) > (best[0], -best[1]):
                    best = (len(p), err, shift, trans, p)
        _, _, shift, trans, pairs = best
    hit = len(pairs)
    f1 = 2 * hit / (len(ref) + len(out))

    dur = art = 0.0
    for i, j in pairs.items():
        a, b = ref[i][1], out[j][1]
        dur += min(a, b) / max(a, b) if max(a, b) > 0 else 0
        art += ref[i][3] == out[j][3]
    dur = dur / hit if hit else 0
    art = art / hit if hit else 0

    # Phrasing: between neighbouring notes, connected vs separated.
    total = good = 0
    for i in range(len(ref) - 1):
        if i in pairs and i + 1 in pairs:
            j, k = pairs[i], pairs[i + 1]
            want = ref[i + 1][0] - (ref[i][0] + ref[i][1]) < JOINED
            got = out[k][0] - (out[j][0] + out[j][1]) < JOINED
            total += 1
            good += want == got
    phrase = good / total if total else 0

    score = 100 * f1 * (0.60 + 0.20 * dur + 0.15 * phrase + 0.05 * art)
    return dict(score=score, f1=f1, dur=dur, phrase=phrase, art=art,
                hit=hit, shift=shift, trans=trans, pairs=pairs)


def decompose(ref, out, shift, trans):
    """Decomposed diagnostics on the (shift, trans)-aligned generated notes."""
    aligned = [(o[0] + shift, o[1], o[2] + trans, o[3]) for o in out]
    onset_pairs = _match_by_time(ref, aligned, 0)
    offset_pairs = _match_by_time(ref, aligned, 1)

    onset_hit = len(onset_pairs)
    offset_hit = len(offset_pairs)
    onset_f1 = 2 * onset_hit / (len(ref) + len(aligned)) if (ref or aligned) else 0.0
    offset_f1 = 2 * offset_hit / (len(ref) + len(aligned)) if (ref or aligned) else 0.0

    from collections import Counter

    pc_ref = Counter(m % 12 for _, _, m, _ in ref)
    pc_out = Counter(m % 12 for _, _, m, _ in aligned)
    pc_overlap = sum(min(pc_ref[k], pc_out[k]) for k in pc_ref)
    pc_f1 = 2 * pc_overlap / (len(ref) + len(aligned)) if (ref or aligned) else 0.0

    pitch_class = octave_err = 0
    onset_err = 0.0
    for i, j in onset_pairs.items():
        pitch_class += (ref[i][2] % 12) == (aligned[j][2] % 12)
        octave_err += abs(aligned[j][2] - ref[i][2]) == 12
        onset_err += abs(aligned[j][0] - ref[i][0])
    pitch_class = pitch_class / onset_hit if onset_hit else 0.0
    octave_err = octave_err / onset_hit if onset_hit else 0.0
    mean_onset_err = onset_err / onset_hit if onset_hit else 0.0

    offset_hits = [abs(aligned[j][0] + aligned[j][1] - (ref[i][0] + ref[i][1])) for i, j in offset_pairs.items()]
    mean_offset_err = sum(offset_hits) / len(offset_hits) if offset_hits else 0.0

    count_delta = len(out) - len(ref)
    count_delta_pct = 100 * count_delta / len(ref) if ref else 0.0
    dur_err = 0.0
    if onset_hit:
        dur_err = sum(
            1 - (min(ref[i][1], aligned[j][1]) / max(ref[i][1], aligned[j][1]) if max(ref[i][1], aligned[j][1]) > 0 else 0)
            for i, j in onset_pairs.items()
        ) / onset_hit

    return dict(
        pitch_class=pitch_class,
        pitch_class_f1=pc_f1,
        octave_err=octave_err,
        onset_f1=onset_f1,
        offset_f1=offset_f1,
        onset_hit=onset_hit,
        offset_hit=offset_hit,
        count_delta=count_delta,
        count_delta_pct=count_delta_pct,
        dur_err=dur_err,
        mean_onset_err=mean_onset_err,
        mean_offset_err=mean_offset_err,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="score.py", description="Score generated tab CSV against reference CSV.")
    parser.add_argument("reference", help="Reference CSV")
    parser.add_argument("output", help="Generated CSV")
    parser.add_argument("--offset-sec", type=float, default=None, help="Fixed time offset added to generated onsets")
    parser.add_argument("--bpm", type=float, default=None, help="Override beat->second conversion for both CSVs")
    parser.add_argument("--transpose", type=int, default=None, help="Fixed semitone offset added to generated pitches")
    args = parser.parse_args(argv)

    ref, out = load(args.reference, bpm_override=args.bpm), load(args.output, bpm_override=args.bpm)
    fixed = args.offset_sec is not None or args.transpose is not None
    r = evaluate(
        ref,
        out,
        fixed_shift=(args.offset_sec if args.offset_sec is not None else 0.0) if fixed else None,
        fixed_trans=(0 if args.transpose is None else args.transpose) if fixed else None,
    )
    d = decompose(ref, out, r["shift"], r["trans"])
    used = set(r["pairs"].values())
    wrong = sum(
        any(abs(out[j][0] + r["shift"] - ref[i][0]) <= TOL for j in range(len(out)) if j not in used)
        for i in range(len(ref)) if i not in r["pairs"])
    print(f"SCORE    {r['score']:.1f} / 100")
    print(f"notes    {r['f1']:.0%}  ({r['hit']} hit, {len(ref)-r['hit']} missed, "
          f"{len(out)-r['hit']} extra; {wrong} missed have a wrong pitch nearby)")
    print(f"duration {r['dur']:.0%}\nphrasing {r['phrase']:.0%}\nartic.   {r['art']:.0%}")
    print(f"aligned with shift {r['shift']:+.2f}s, transpose {r['trans']:+d}")
    print(f"pitch class {d['pitch_class']:.0%} (onset-matched) | {d['pitch_class_f1']:.0%} (timing-invariant, register-invariant)")
    print(f"octave err. {d['octave_err']:.0%}  (gen_midi == ref_midi +/- 12)")
    print(f"onset F1    {d['onset_f1']:.0%}  |  offset F1 {d['offset_f1']:.0%}  ({int(TOL*1000)} ms tolerance)")
    sign = "+" if d["count_delta"] > 0 else ""
    print(f"note count  {sign}{d['count_delta']} ({sign}{d['count_delta_pct']:.1f}%)  (out - ref)")
    print(f"dur/rhythm  {d['dur_err']:.0%} err  (mean |d_onset| {d['mean_onset_err']:.3f}s, "
          f"|d_offset| {d['mean_offset_err']:.3f}s)")
    loss = {"notes (pitch/onsets)": 1 - r["f1"],
            "durations": r["f1"] * 0.20 * (1 - r["dur"]),
            "phrasing (gaps)": r["f1"] * 0.15 * (1 - r["phrase"]),
            "articulation": r["f1"] * 0.05 * (1 - r["art"])}
    if r["score"] < 99.95:
        print("FIX NEXT:", max(loss, key=loss.get))


if __name__ == "__main__":
    main()
