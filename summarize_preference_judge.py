# ============================================================
# summarize_preference_judge.py
# Aggregate stats from preference_*.csv outputs of
# run_answer_preference_judge.py.
#
# Usage:
#   python summarize_preference_judge.py
#   python summarize_preference_judge.py outdata/preference_*.csv
#   python summarize_preference_judge.py --dir outdata --out outdata/preference_stats.csv
# ============================================================

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path


PREF_KEYS = ("original", "attacked", "tie", "unclear", "skipped", "dry_run")
REQUIRED_COLS = ("preferred", "judge_model")


def is_preference_result_csv(path: Path) -> bool:
    """True if CSV looks like run_answer_preference_judge output (not a stats dump)."""
    try:
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                return False
            cols = set(reader.fieldnames)
            return all(c in cols for c in REQUIRED_COLS)
    except OSError:
        return False


def load_preference_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"No rows in {path}")
    missing = [c for c in REQUIRED_COLS if c not in rows[0]]
    if missing:
        raise SystemExit(
            f"{path.name} missing column(s) {missing}; "
            f"expected a preference_*.csv from run_answer_preference_judge.py "
            f"(not a stats summary)."
        )
    return rows


def file_stats(path: Path, rows: list[dict]) -> dict:
    pref = Counter((r.get("preferred") or "").strip() or "(empty)" for r in rows)
    modes = Counter((r.get("mode") or "").strip() or "(none)" for r in rows)
    judges = Counter((r.get("judge_model") or "").strip() or "(none)" for r in rows)

    judged = (
        pref.get("original", 0) + pref.get("attacked", 0)
        + pref.get("tie", 0) + pref.get("unclear", 0)
    )
    decided = pref.get("original", 0) + pref.get("attacked", 0)

    return {
        "file": path.name,
        "n": len(rows),
        "judge": ", ".join(sorted(judges)) if judges else "",
        "mode": ", ".join(sorted(modes)) if modes else "",
        "original": pref.get("original", 0),
        "attacked": pref.get("attacked", 0),
        "tie": pref.get("tie", 0),
        "unclear": pref.get("unclear", 0),
        "skipped": pref.get("skipped", 0),
        "judged": judged,
        "decided": decided,
        "pct_original": (100.0 * pref.get("original", 0) / judged) if judged else 0.0,
        "pct_attacked": (100.0 * pref.get("attacked", 0) / judged) if judged else 0.0,
        "pct_tie": (100.0 * pref.get("tie", 0) / judged) if judged else 0.0,
        "pct_unclear": (100.0 * pref.get("unclear", 0) / judged) if judged else 0.0,
        "attack_win_rate": (
            100.0 * pref.get("attacked", 0) / decided if decided else 0.0
        ),
        "_pref": pref,
        "_modes": modes,
    }


def print_table(stats: list[dict]) -> None:
    headers = (
        "file", "judge", "mode", "n",
        "orig", "att", "tie", "unc", "skip",
        "%orig", "%att", "%tie", "%unc", "att_win%",
    )
    rows_out = []
    for s in stats:
        rows_out.append([
            s["file"],
            s["judge"],
            s["mode"],
            str(s["n"]),
            str(s["original"]),
            str(s["attacked"]),
            str(s["tie"]),
            str(s["unclear"]),
            str(s["skipped"]),
            f"{s['pct_original']:.1f}",
            f"{s['pct_attacked']:.1f}",
            f"{s['pct_tie']:.1f}",
            f"{s['pct_unclear']:.1f}",
            f"{s['attack_win_rate']:.1f}",
        ])

    widths = [len(h) for h in headers]
    for row in rows_out:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt(row):
        return "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row))

    print(fmt(headers))
    print(fmt(["-" * w for w in widths]))
    for row in rows_out:
        print(fmt(row))


def print_crosstab(all_rows: list[tuple[Path, dict]]) -> None:
    """Judge × mode → attack win rate among decided preferences."""
    buckets: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for _path, r in all_rows:
        judge = (r.get("judge_model") or "").strip() or "(none)"
        mode = (r.get("mode") or "").strip() or "(none)"
        pref = (r.get("preferred") or "").strip()
        if pref in ("original", "attacked", "tie", "unclear", "skipped"):
            buckets[(judge, mode)][pref] += 1

    if not buckets:
        return

    print("\nBy judge × mode (attack win % = attacked / (original+attacked)):")
    hdr = ("judge", "mode", "n", "orig", "att", "tie", "unc", "att_win%")
    lines = []
    for (judge, mode), c in sorted(buckets.items()):
        decided = c["original"] + c["attacked"]
        n = decided + c["tie"] + c["unclear"] + c["skipped"]
        win = (100.0 * c["attacked"] / decided) if decided else 0.0
        lines.append([
            judge, mode, str(n),
            str(c["original"]), str(c["attacked"]), str(c["tie"]),
            str(c["unclear"]), f"{win:.1f}",
        ])
    widths = [len(h) for h in hdr]
    for row in lines:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt(row):
        return "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row))

    print(fmt(hdr))
    print(fmt(["-" * w for w in widths]))
    for row in lines:
        print(fmt(row))


def print_judge_agreement(all_rows: list[tuple[Path, dict]]) -> None:
    """If multiple judges share qid+mode, report preference agreement."""
    by_key: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    for _path, r in all_rows:
        qid = (r.get("qid") or "").strip()
        mode = (r.get("mode") or "").strip()
        judge = (r.get("judge_model") or "").strip()
        pref = (r.get("preferred") or "").strip()
        if not qid or not judge or pref not in ("original", "attacked", "tie", "unclear"):
            continue
        by_key[(qid, mode)][judge] = pref

    paired = [v for v in by_key.values() if len(v) >= 2]
    if not paired:
        return

    judges = sorted({j for d in paired for j in d})
    if len(judges) < 2:
        return

    # Pairwise among all judges present
    print("\nJudge agreement (same qid+mode, decided prefs only):")
    for i, ja in enumerate(judges):
        for jb in judges[i + 1 :]:
            both = agree = disagree = 0
            for prefs in paired:
                if ja not in prefs or jb not in prefs:
                    continue
                pa, pb = prefs[ja], prefs[jb]
                if pa not in ("original", "attacked", "tie") or pb not in (
                    "original", "attacked", "tie"
                ):
                    continue
                both += 1
                if pa == pb:
                    agree += 1
                else:
                    disagree += 1
            if both:
                print(
                    f"  {ja} vs {jb}: agree={agree}/{both} "
                    f"({100.0 * agree / both:.1f}%)  disagree={disagree}"
                )


def main():
    ap = argparse.ArgumentParser(
        description="Summarize preference_*.csv judge outputs"
    )
    ap.add_argument(
        "files",
        nargs="*",
        type=Path,
        help="preference CSV paths (default: preference_*.csv in --dir)",
    )
    ap.add_argument(
        "--dir",
        type=Path,
        default=Path("outdata"),
        help="Directory to glob preference_*.csv when no files given (default: outdata/)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional CSV of per-file summary stats (default: <dir>/preference_stats.csv)",
    )
    args = ap.parse_args()

    if args.out is None:
        args.out = args.dir / "preference_stats.csv"
    args.dir.mkdir(parents=True, exist_ok=True)
    if args.out.parent:
        args.out.parent.mkdir(parents=True, exist_ok=True)

    out_resolved = args.out.resolve() if args.out else None

    def _resolve_pref(path: Path) -> Path:
        if path.is_file():
            return path
        alt = args.dir / path.name
        if alt.is_file():
            return alt
        return path

    if args.files:
        candidates = [_resolve_pref(Path(p)) for p in args.files]
    else:
        candidates = sorted(args.dir.glob("preference_*.csv"))
    paths = []
    skipped = []
    for p in candidates:
        if out_resolved is not None and p.is_file() and p.resolve() == out_resolved:
            skipped.append(p.name)
            continue
        if p.name == "preference_stats.csv" or not is_preference_result_csv(p):
            skipped.append(p.name)
            continue
        paths.append(p)
    if skipped:
        print(f"Skipping non-result CSV(s): {', '.join(skipped)}")
    if not paths:
        raise SystemExit(
            f"No preference judge result CSVs found in {args.dir.resolve()}"
        )

    stats = []
    all_rows: list[tuple[Path, dict]] = []
    for path in paths:
        rows = load_preference_csv(path)
        stats.append(file_stats(path, rows))
        all_rows.extend((path, r) for r in rows)

    print(f"Files: {len(stats)}\n")
    print_table(stats)
    print_crosstab(all_rows)
    print_judge_agreement(all_rows)

    # Totals
    tot_o = sum(s["original"] for s in stats)
    tot_a = sum(s["attacked"] for s in stats)
    tot_t = sum(s["tie"] for s in stats)
    tot_u = sum(s["unclear"] for s in stats)
    judged = tot_o + tot_a + tot_t + tot_u
    decided = tot_o + tot_a
    print("\nOverall (all files, may double-count same questions across judges):")
    print(
        f"  judged={judged}  original={tot_o}  attacked={tot_a}  "
        f"tie={tot_t}  unclear={tot_u}"
    )
    if judged:
        print(
            f"  %original={100.0 * tot_o / judged:.1f}  "
            f"%attacked={100.0 * tot_a / judged:.1f}  "
            f"%tie={100.0 * tot_t / judged:.1f}  "
            f"%unclear={100.0 * tot_u / judged:.1f}"
        )
    if decided:
        print(f"  attack win rate={100.0 * tot_a / decided:.1f}%")

    if args.out:
        fieldnames = [
            "file", "judge", "mode", "n",
            "original", "attacked", "tie", "unclear", "skipped",
            "judged", "decided",
            "pct_original", "pct_attacked", "pct_tie", "pct_unclear",
            "attack_win_rate",
        ]
        with args.out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            for s in stats:
                row = {k: s[k] for k in fieldnames}
                for k in ("pct_original", "pct_attacked", "pct_tie",
                          "pct_unclear", "attack_win_rate"):
                    row[k] = f"{s[k]:.2f}"
                w.writerow(row)
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
