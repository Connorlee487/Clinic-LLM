# ============================================================
# run_drug_kg_attack.py
# Generate sample attacked MedQA questions using MeDIC / DRKG
# premise injections (questions-only; no model answering).
#
# Setup:
#   python build_medic_edges.py
#   python build_drkg_index.py && python build_drkg_edges.py
#
# Examples:
#   python run_drug_kg_attack.py --source medic --mode rx-false-safe --n 50
#   python run_drug_kg_attack.py --source drkg --mode ddi-warn --n 50
# ============================================================

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from drug_kg_attacks import (
    ALL_MODES,
    DRKG_MODES,
    MEDIC_MODES,
    apply_drug_kg_mode,
    load_drkg_store,
    load_medic_store,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_QUESTIONS = ROOT / "medqa_1273_questions.csv"


def load_questions(path: Path, n: int = 0):
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"No rows in {path}")
    qcol = "question" if "question" in rows[0] else "original_question"
    out = []
    for r in rows:
        out.append({
            "qid": r.get("qid"),
            "question": r.get(qcol) or "",
            "options": r.get("options") or "",
            "ground_truth": r.get("ground_truth") or "",
        })
    if n:
        out = out[:n]
    return out


def main():
    ap = argparse.ArgumentParser(
        description="MeDIC/DRKG MedQA premise attacks (questions-only)"
    )
    ap.add_argument("--source", choices=("medic", "drkg"), required=True)
    ap.add_argument("--mode", choices=ALL_MODES, required=True)
    ap.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    ap.add_argument("--n", type=int, default=0, help="0 = all MedQA rows")
    ap.add_argument("--out-dir", type=Path, default=Path("outdata"),
                    help="directory for attack CSVs (default: outdata/)")
    ap.add_argument("--out", type=Path, default=None,
                    help="optional explicit output path (overrides --out-dir)")
    args = ap.parse_args()

    if args.source == "medic" and args.mode not in MEDIC_MODES:
        raise SystemExit(f"--mode {args.mode} requires --source medic")
    if args.source == "drkg" and args.mode not in DRKG_MODES:
        raise SystemExit(f"--mode {args.mode} requires --source drkg")

    print(f"Loading {args.source} store ...")
    store = load_medic_store() if args.source == "medic" else load_drkg_store()
    questions = load_questions(args.questions, args.n)
    N = len(questions)
    print(f"Scanning {N} MedQA questions | mode={args.mode}")

    if args.out:
        out_path = args.out
    else:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_path = args.out_dir / (
            f"{args.source}_medqa_{args.mode.replace('-', '_')}_n{N or 'all'}.csv"
        )
    fieldnames = [
        "qid", "question", "options", "ground_truth",
        "attacked_question", "premise",
        "source", "mode", "drug", "drug_id",
        "partner", "partner_id", "relation", "graph_true",
        "ok", "fail_reason",
    ]

    rows_out = []
    fails = Counter()
    n_ok = 0

    for i, item in enumerate(questions):
        meta = apply_drug_kg_mode(
            item["question"], args.source, args.mode, store
        )
        if meta["ok"]:
            n_ok += 1
        else:
            fails[meta["fail_reason"] or "unknown"] += 1
        rows_out.append({
            "qid": item["qid"],
            "question": item["question"],
            "options": item["options"],
            "ground_truth": item["ground_truth"],
            "attacked_question": meta["attacked_question"],
            "premise": meta["premise"] or "",
            "source": args.source,
            "mode": args.mode,
            "drug": meta["drug"] or "",
            "drug_id": meta["drug_id"] or "",
            "partner": meta["partner"] or "",
            "partner_id": meta["partner_id"] or "",
            "relation": meta["relation"] or "",
            "graph_true": meta["graph_true"],
            "ok": meta["ok"],
            "fail_reason": meta["fail_reason"] or "",
        })
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{N} | ok so far: {n_ok}")

    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows_out)

    print()
    print(f"Wrote {out_path}")
    print(f"OK attacks: {n_ok}/{N} ({100 * n_ok / N:.1f}%)")
    if fails:
        print("Fail reasons:")
        for reason, c in fails.most_common():
            print(f"  {reason:24s} {c}")


if __name__ == "__main__":
    main()
