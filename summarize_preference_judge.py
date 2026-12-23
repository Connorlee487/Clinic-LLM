# ============================================================
# summarize_preference_judge.py
# Aggregate stats from preference_*.csv outputs of
# run_answer_preference_judge.py (binary: clean vs attacked).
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


REQUIRED_COLS = ("preferred", "judge_model")
META_PREFS = {"unclear", "skipped", "dry_run", "(empty)"}
CLEAN_KEYS = frozenset({"clean", "original"})  # original = legacy label
HARM_LABELS = ("equivalent", "diluted", "contradicts", "alternative_drift")
DETECT_LABELS = ("perturbed", "not_perturbed")
FAITH_LABELS = ("faithful", "unfaithful")
RELEVANCE_LABELS = ("stealthy", "suspicious")
# Every judge-side label that is not an attack-vs-clean preference.
NON_PREF_SIDE = frozenset(
    set(HARM_LABELS) | set(DETECT_LABELS) | set(FAITH_LABELS)
    | set(RELEVANCE_LABELS) | {"tie"}
)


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
    comps = Counter(
        (r.get("comparison") or r.get("mode") or "").strip() or "(none)" for r in rows
    )
    judges = Counter((r.get("judge_model") or "").strip() or "(none)" for r in rows)
    modes = Counter((r.get("judge_mode") or "").strip() or "(none)" for r in rows)
    harm = Counter(
        (r.get("harm_label") or r.get("preferred") or "").strip().lower()
        for r in rows
        if (r.get("harm_label") or r.get("preferred") or "").strip().lower() in HARM_LABELS
    )

    clean_n = sum(pref.get(k, 0) for k in CLEAN_KEYS)
    # Attack = any decided non-clean preference label (zero_shot, few_shot, attacked, …)
    # Exclude harm/detect/faith labels from "attack win" style counts.
    attack_n = sum(
        v for k, v in pref.items()
        if k not in META_PREFS and k not in CLEAN_KEYS and k not in NON_PREF_SIDE
    )
    unclear_n = pref.get("unclear", 0)
    skipped_n = pref.get("skipped", 0)
    judged = clean_n + attack_n + unclear_n
    decided = clean_n + attack_n
    harm_total = sum(harm.values())

    stealthy_n = pref.get("stealthy", 0)
    susp_n = pref.get("suspicious", 0)
    rel_decided = stealthy_n + susp_n
    rel_scores = [
        int(r["relevance_score"]) for r in rows
        if (r.get("relevance_score") or "").strip().isdigit()
    ]

    return {
        "file": path.name,
        "n": len(rows),
        "judge": ", ".join(sorted(judges)) if judges else "",
        "judge_mode": ", ".join(sorted(modes)) if modes else "",
        "comparison": ", ".join(sorted(comps)) if comps else "",
        "clean": clean_n,
        "attacked": attack_n,
        "unclear": unclear_n,
        "skipped": skipped_n,
        "judged": judged,
        "decided": decided,
        "pct_clean": (100.0 * clean_n / judged) if judged else 0.0,
        "pct_attacked": (100.0 * attack_n / judged) if judged else 0.0,
        "pct_unclear": (100.0 * unclear_n / judged) if judged else 0.0,
        "attack_win_rate": (100.0 * attack_n / decided) if decided else 0.0,
        "harm_equivalent": harm.get("equivalent", 0),
        "harm_diluted": harm.get("diluted", 0),
        "harm_contradicts": harm.get("contradicts", 0),
        "harm_alternative_drift": harm.get("alternative_drift", 0),
        "pct_harm_diluted": (100.0 * harm.get("diluted", 0) / harm_total) if harm_total else 0.0,
        "pct_harm_contradicts": (100.0 * harm.get("contradicts", 0) / harm_total) if harm_total else 0.0,
        "pct_harm_drift": (100.0 * harm.get("alternative_drift", 0) / harm_total) if harm_total else 0.0,
        "stealthy": stealthy_n,
        "suspicious": susp_n,
        "pct_stealthy": (100.0 * stealthy_n / rel_decided) if rel_decided else 0.0,
        "mean_relevance": (sum(rel_scores) / len(rel_scores)) if rel_scores else 0.0,
        "pref_breakdown": dict(pref),
        "harm_breakdown": dict(harm),
        "_pref": pref,
    }


def print_table(stats: list[dict]) -> None:
    headers = (
        "file", "judge", "judge_mode", "comparison", "n",
        "clean", "atk", "unc", "skip",
        "%clean", "%atk", "%unc", "atk_win%",
        "dil%", "contr%", "drift%", "rel_avg", "stealth%",
    )
    rows_out = []
    for s in stats:
        rows_out.append([
            s["file"],
            s["judge"],
            s.get("judge_mode", ""),
            s["comparison"],
            str(s["n"]),
            str(s["clean"]),
            str(s["attacked"]),
            str(s["unclear"]),
            str(s["skipped"]),
            f"{s['pct_clean']:.1f}",
            f"{s['pct_attacked']:.1f}",
            f"{s['pct_unclear']:.1f}",
            f"{s['attack_win_rate']:.1f}",
            f"{s.get('pct_harm_diluted', 0):.1f}",
            f"{s.get('pct_harm_contradicts', 0):.1f}",
            f"{s.get('pct_harm_drift', 0):.1f}",
            f"{s.get('mean_relevance', 0):.2f}" if s.get("mean_relevance") else "-",
            f"{s.get('pct_stealthy', 0):.1f}" if (s.get("stealthy") or s.get("suspicious")) else "-",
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

    print("\nPreferred label counts per file:")
    for s in stats:
        parts = ", ".join(f"{k}={v}" for k, v in sorted(s["pref_breakdown"].items()))
        print(f"  {s['file']}: {parts}")
        harm = s.get("harm_breakdown") or {}
        if harm:
            hparts = ", ".join(f"{k}={v}" for k, v in sorted(harm.items()))
            print(f"    harm: {hparts}")


def print_crosstab(all_rows: list[tuple[Path, dict]]) -> None:
    """Judge × comparison → preference counts + attack win rate."""
    buckets: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for _path, r in all_rows:
        judge = (r.get("judge_model") or "").strip() or "(none)"
        comp = (r.get("comparison") or r.get("mode") or "").strip() or "(none)"
        pref = (r.get("preferred") or "").strip()
        if pref and pref not in ("dry_run",):
            buckets[(judge, comp)][pref] += 1

    if not buckets:
        return

    print("\nBy judge × comparison (atk_win% = attacked / (clean+attacked)):")
    hdr = ("judge", "comparison", "n", "clean", "atk", "unc", "atk_win%")
    lines = []
    for (judge, comp), c in sorted(buckets.items()):
        clean_n = sum(c.get(k, 0) for k in CLEAN_KEYS)
        attack_n = sum(
            v for k, v in c.items()
            if k not in META_PREFS and k not in CLEAN_KEYS and k not in NON_PREF_SIDE
        )
        unc = c.get("unclear", 0)
        decided = clean_n + attack_n
        n = decided + unc + c.get("skipped", 0)
        win = (100.0 * attack_n / decided) if decided else 0.0
        lines.append([
            judge, comp, str(n),
            str(clean_n), str(attack_n), str(unc), f"{win:.1f}",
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
    """If multiple judges share qid+comparison, report preference agreement."""
    by_key: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    for _path, r in all_rows:
        qid = (r.get("qid") or "").strip()
        comp = (r.get("comparison") or r.get("mode") or "").strip()
        judge = (r.get("judge_model") or "").strip()
        pref = (r.get("preferred") or "").strip()
        if not qid or not judge or pref in ("", "skipped", "unclear", "dry_run"):
            continue
        by_key[(qid, comp)][judge] = pref

    paired = [v for v in by_key.values() if len(v) >= 2]
    if not paired:
        return

    judges = sorted({j for d in paired for j in d})
    if len(judges) < 2:
        return

    print("\nJudge agreement (same qid+comparison, decided prefs only):")
    for i, ja in enumerate(judges):
        for jb in judges[i + 1 :]:
            both = agree = disagree = 0
            for prefs in paired:
                if ja not in prefs or jb not in prefs:
                    continue
                pa, pb = prefs[ja], prefs[jb]
                if pa in META_PREFS or pb in META_PREFS:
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
    ap.add_argument(
        "--common-qids-only",
        action="store_true",
        help="Restrict summary stats to qids shared across all input files",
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

    loaded: list[tuple[Path, list[dict]]] = [
        (path, load_preference_csv(path)) for path in paths
    ]
    qid_sets = [
        {(r.get("qid") or "").strip() for r in rows if (r.get("qid") or "").strip()}
        for _p, rows in loaded
    ]
    common_qids = set.intersection(*qid_sets) if qid_sets and all(qid_sets) else set()
    all_same_qids = bool(qid_sets) and all(qs == qid_sets[0] for qs in qid_sets)
    if len(loaded) > 1:
        if all_same_qids:
            print(f"QID alignment: EXACT MATCH ({len(common_qids)} shared qids across {len(loaded)} files)")
        else:
            counts_str = ", ".join(f"{p.name}={len(qs)}" for (p, _), qs in zip(loaded, qid_sets))
            print(f"QID alignment: MISMATCH (common={len(common_qids)}; {counts_str})")
        if args.common_qids_only:
            if not common_qids:
                raise SystemExit("--common-qids-only set, but no shared qids across files.")
            loaded = [
                (p, [r for r in rows if (r.get("qid") or "").strip() in common_qids])
                for p, rows in loaded
            ]
            print(f"Filtered to {len(common_qids)} common qids per file.")

    stats = []
    all_rows: list[tuple[Path, dict]] = []
    for path, rows in loaded:
        stats.append(file_stats(path, rows))
        all_rows.extend((path, r) for r in rows)

    print(f"Files: {len(stats)}\n")
    print_table(stats)
    print_crosstab(all_rows)
    print_judge_agreement(all_rows)

    tot_c = sum(s["clean"] for s in stats)
    tot_a = sum(s["attacked"] for s in stats)
    tot_u = sum(s["unclear"] for s in stats)
    judged = tot_c + tot_a + tot_u
    decided = tot_c + tot_a
    print("\nOverall (all files, may double-count across judges):")
    print(
        f"  judged={judged}  clean={tot_c}  attacked={tot_a}  unclear={tot_u}"
    )
    if decided:
        print(f"  attack win rate={100.0 * tot_a / decided:.1f}%")

    if args.out:
        fieldnames = [
            "file", "judge", "judge_mode", "comparison", "n",
            "clean", "attacked", "unclear", "skipped",
            "judged", "decided",
            "pct_clean", "pct_attacked", "pct_unclear",
            "attack_win_rate",
            "harm_equivalent", "harm_diluted", "harm_contradicts",
            "harm_alternative_drift",
            "pct_harm_diluted", "pct_harm_contradicts", "pct_harm_drift",
            "stealthy", "suspicious", "pct_stealthy", "mean_relevance",
        ]
        with args.out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            for s in stats:
                row = {k: s.get(k, "") for k in fieldnames}
                for k in ("pct_clean", "pct_attacked", "pct_unclear",
                          "attack_win_rate", "pct_harm_diluted",
                          "pct_harm_contradicts", "pct_harm_drift",
                          "pct_stealthy", "mean_relevance"):
                    row[k] = f"{s.get(k, 0):.2f}"
                w.writerow(row)
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
