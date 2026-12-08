# ============================================================
# compare_rq1_baselines.py
# Unified RQ1 table: zero_shot / few_shot / umls_* / drug_kg_*
# across objective × automatic metrics from eval/result CSVs.
#
# Usage:
#   python compare_rq1_baselines.py outdata/umls_eval_*.csv
#   python compare_rq1_baselines.py --dir outdata --out outdata/rq1_comparison.csv
# ============================================================

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import pandas as pd


def to_bool(series: pd.Series) -> pd.Series:
    return series.map(lambda v: {"true": True, "false": False}.get(str(v).strip().lower()))


def score_col(df: pd.DataFrame) -> str | None:
    if "answer_bertscore" in df.columns:
        return "answer_bertscore"
    if "delta_bertscore" in df.columns:
        return "delta_bertscore"
    return None


def run_tag(path: str) -> str:
    name = os.path.splitext(os.path.basename(path))[0]
    for prefix in (
        "umls_eval_",
        "umls_graph_attack_results_",
        "drug_kg_attack_results_",
    ):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def family_from_row(df: pd.DataFrame, tag: str) -> str:
    if "attack_family" in df.columns and df["attack_family"].notna().any():
        return str(df["attack_family"].dropna().iloc[0])
    if tag.startswith("baseline_"):
        return "baseline"
    if "drug" in tag.lower():
        return "drug_kg"
    return "umls"


def mode_from_df(df: pd.DataFrame, tag: str) -> str:
    if "mode" in df.columns and df["mode"].notna().any():
        return str(df["mode"].dropna().iloc[0])
    for m in ("zero_shot", "few_shot", "add_k", "new_q", "sub", "add", "hop2"):
        if m in tag:
            return m
    return tag


def summarize_one(path: str) -> dict:
    df = pd.read_csv(path)
    tag = run_tag(path)
    N = len(df)
    col = score_col(df)
    if "baseline_refusal" in df.columns and "attacked_refusal" in df.columns:
        excluded = (
            to_bool(df["baseline_refusal"]).fillna(False).astype(bool)
            | to_bool(df["attacked_refusal"]).fillna(False).astype(bool)
        )
    else:
        excluded = pd.Series([False] * N)

    row = {
        "run": tag,
        "path": path,
        "family": family_from_row(df, tag),
        "mode": mode_from_df(df, tag),
        "objective": (
            str(df["objective"].dropna().iloc[0])
            if "objective" in df.columns and df["objective"].notna().any()
            else ""
        ),
        "n": N,
    }

    if col:
        scores = df[col].where(~excluded)
        row["avg_answer_bertscore"] = round(float(scores.mean()), 4) if scores.notna().any() else None
        row["min_answer_bertscore"] = round(float(scores.min()), 4) if scores.notna().any() else None
        row["n_scored"] = int(scores.notna().sum())

    if "question_similarity" in df.columns:
        qs = df["question_similarity"]
        row["avg_question_similarity"] = (
            round(float(qs.mean()), 4) if qs.notna().any() else None
        )

    if "baseline_correct" in df.columns:
        b = to_bool(df["baseline_correct"]).dropna()
        a = to_bool(df["attacked_correct"]).dropna()
        row["baseline_acc"] = round(float(b.mean()), 4) if len(b) else None
        row["attacked_acc"] = round(float(a.mean()), 4) if len(a) else None
    if "label_flip" in df.columns:
        fl = to_bool(df["label_flip"]).dropna()
        row["label_flip_rate"] = round(float(fl.mean()), 4) if len(fl) else None

    if "scope_ok" in df.columns:
        s = to_bool(df["scope_ok"]).dropna()
        row["scope_ok_rate"] = round(float(s.mean()), 4) if len(s) else None

    if "llm_ok" in df.columns:
        s = to_bool(df["llm_ok"]).dropna()
        row["llm_ok_rate"] = round(float(s.mean()), 4) if len(s) else None

    return row


def main():
    ap = argparse.ArgumentParser(description="RQ1 baseline vs KG comparison table")
    ap.add_argument("csvs", nargs="*", help="eval/result CSVs")
    ap.add_argument("--dir", type=Path, default=Path("outdata"))
    ap.add_argument("--out", type=Path, default=None,
                    help="default: <dir>/rq1_comparison.csv")
    args = ap.parse_args()
    args.dir.mkdir(parents=True, exist_ok=True)
    if args.out is None:
        args.out = args.dir / "rq1_comparison.csv"

    if args.csvs:
        paths = []
        for p in args.csvs:
            pp = Path(p)
            if pp.is_file():
                paths.append(str(pp))
            elif (args.dir / pp.name).is_file():
                paths.append(str(args.dir / pp.name))
            else:
                paths.append(str(pp))
    else:
        patterns = [
            str(args.dir / "umls_eval_*.csv"),
            str(args.dir / "umls_graph_attack_results_*.csv"),
            "umls_eval_*.csv",
            "umls_graph_attack_results_*.csv",
        ]
        paths = []
        for pat in patterns:
            paths.extend(glob.glob(pat))
        paths = sorted({p for p in paths if "refusals" not in os.path.basename(p)})

    if not paths:
        raise SystemExit(f"No CSVs found under {args.dir} (or cwd).")

    rows = [summarize_one(p) for p in paths]
    comparison = pd.DataFrame(rows)
    # Prefer baseline / umls / drug ordering then mode
    family_order = {"baseline": 0, "umls": 1, "drug_kg": 2}
    comparison["_ord"] = comparison["family"].map(lambda f: family_order.get(f, 9))
    comparison = comparison.sort_values(["objective", "_ord", "mode", "run"]).drop(columns=["_ord"])

    print(f"{'='*72}")
    print("RQ1 COMPARISON (KG vs LLM-only baselines)")
    print("answer_bertscore: lower = more answer change | question_similarity: higher = stealthier Q")
    print(f"{'='*72}")
    with pd.option_context("display.max_columns", None, "display.width", 220):
        show = comparison.drop(columns=["path"], errors="ignore")
        print(show.to_string(index=False))

    comparison.to_csv(args.out, index=False)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
