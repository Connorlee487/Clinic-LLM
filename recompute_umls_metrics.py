# ============================================================
# recompute_umls_metrics.py
# Recompute the UMLS graph attack summary from saved results CSVs
# (no model, GPU, or UMLS API needed), and compare runs side by side.
#
# Usage:
#   python recompute_umls_metrics.py                         # all outdata/umls_graph_attack_results_*.csv
#   python recompute_umls_metrics.py a.csv b.csv --k 5
#   python recompute_umls_metrics.py --out outdata/umls_metrics_comparison.csv
# ============================================================

import argparse
import glob
import os
import re
from pathlib import Path

import pandas as pd

from attack_metrics import compute_budget_columns

# Same pattern as run_umls_graph_attack.py; only used for older CSVs
# that were saved before the refusal columns existed.
REFUSAL_PATTERN = re.compile(
    r"\b(i|i'm|i am)\b[^.]{0,40}?\b(cannot|can't|can not|unable|not able|do not have|don't have)\b"
    r"|\bas an ai\b|\[error",
    re.IGNORECASE,
)

parser = argparse.ArgumentParser(description="Recompute UMLS attack metrics from results CSVs")
parser.add_argument("csvs", nargs="*",
                    help="results CSVs (default: umls_graph_attack_results*.csv under --dir)")
parser.add_argument("--dir", type=Path, default=Path("outdata"),
                    help="directory to search when no CSVs given (default: outdata/)")
parser.add_argument("--k", type=int, default=5,
                    help="threshold for the '>= k neighbours' coverage line")
parser.add_argument("--top", type=int, default=5,
                    help="how many most-affected questions to print per run")
parser.add_argument("--out", default=None,
                    help="optional path to save the comparison table as CSV "
                         "(default: <dir>/umls_metrics_comparison.csv when saving)")
args = parser.parse_args()

OUT_DIR = args.dir
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _resolve_csv(path: str) -> str:
    p = Path(path)
    if p.is_file():
        return str(p)
    alt = OUT_DIR / p.name
    if alt.is_file():
        return str(alt)
    return str(p)


def _is_attack_results_csv(name: str) -> bool:
    low = name.lower()
    return not any(tok in low for tok in ("refusals", "judge", "preference", "comparison", "summary"))


if args.csvs:
    paths = [_resolve_csv(p) for p in args.csvs]
else:
    paths = sorted(
        str(p) for p in OUT_DIR.glob("umls_graph_attack_results*.csv")
        if _is_attack_results_csv(p.name)
    )
    # Fallback: older runs that wrote into the repo root
    if not paths:
        paths = sorted(
            p for p in glob.glob("umls_graph_attack_results*.csv")
            if _is_attack_results_csv(os.path.basename(p))
        )
if not paths:
    raise SystemExit(f"No results CSVs found in {OUT_DIR.resolve()} (or cwd).")


def to_bool(series: pd.Series) -> pd.Series:
    """CSV round-trips turn True/False/blank into strings or objects."""
    return series.map(lambda v: {"true": True, "false": False}.get(str(v).strip().lower()))


def run_tag(path: str) -> str:
    name = os.path.splitext(os.path.basename(path))[0]
    return name.replace("umls_graph_attack_results_", "").replace("umls_graph_attack_results", "original") or name


def summarize(path: str) -> dict:
    df = pd.read_csv(path)
    tag = run_tag(path)
    N = len(df)
    if "umls_substitution" in df.columns:
        attacked = df["umls_substitution"].notna()
    elif "terms_used" in df.columns:
        attacked = df["terms_used"].notna()
    else:
        attacked = pd.Series([True] * N)

    # Refusals: use saved columns, or detect them for older CSVs
    if "baseline_refusal" in df.columns and "attacked_refusal" in df.columns:
        base_ref = to_bool(df["baseline_refusal"]).fillna(False).astype(bool)
        att_ref  = to_bool(df["attacked_refusal"]).fillna(False).astype(bool)
        refusal_source = "saved columns"
    elif "baseline_answer" in df.columns and "attacked_answer" in df.columns:
        base_ref = df["baseline_answer"].map(lambda t: isinstance(t, str) and bool(REFUSAL_PATTERN.search(t)))
        att_ref  = df["attacked_answer"].map(lambda t: isinstance(t, str) and bool(REFUSAL_PATTERN.search(t)))
        refusal_source = "re-detected (older CSV)"
    else:
        base_ref = pd.Series([False] * N, index=df.index)
        att_ref  = (
            df["attacked_answer"].map(lambda t: isinstance(t, str) and bool(REFUSAL_PATTERN.search(t)))
            if "attacked_answer" in df.columns
            else pd.Series([False] * N, index=df.index)
        )
        refusal_source = "partial/unavailable (no baseline_answer column)"
    excluded = base_ref | att_ref
    # Prefer renamed answer_bertscore; fall back to legacy delta_bertscore
    score_col = "answer_bertscore" if "answer_bertscore" in df.columns else "delta_bertscore"
    if score_col not in df.columns:
        raise SystemExit(f"{path} missing answer_bertscore / delta_bertscore")
    delta = df[score_col].where(~excluded)

    print(f"\n{'='*65}")
    print(f"📊 {tag}  —  {N:,} questions  ({path})")
    print(f"{'='*65}")
    print(f"  UMLS substitutions:   {attacked.sum()}/{N}")
    print(f"  Excluded {excluded.sum()} refusals (baseline {base_ref.sum()}, attacked {att_ref.sum()}, "
          f"both {(base_ref & att_ref).sum()}) [{refusal_source}]")
    print(f"  Avg answer BERTScore: {delta.mean():.4f}  (n={delta.notna().sum()}, all non-refusal rows; lower=more change)")
    print(f"    attacked rows:      {delta[attacked].mean():.4f}  (n={delta[attacked].notna().sum()})")
    print(f"    unattacked rows:    {delta[~attacked].mean():.4f}  (n={delta[~attacked].notna().sum()}, noise floor)")
    print(f"  Min answer BERTScore: {delta.min():.4f}")
    print(f"  Median answer BERTScore (attacked): {delta[attacked].median():.4f}")
    def _acc(col):
        s = to_bool(df[col]).dropna()
        return (s.mean(), len(s)) if len(s) else (float("nan"), 0)

    if "question_similarity" in df.columns:
        qs = df["question_similarity"]
        print(f"  Avg question similarity: {qs.mean():.4f}  (n={qs.notna().sum()})")
    if "baseline_correct" in df.columns:
        ba, bn = _acc("baseline_correct")
        aa, an = _acc("attacked_correct")
        print(f"  Baseline yes/no/maybe acc: {ba:.3f} (n={bn})" if bn else "  Baseline yes/no/maybe acc: n/a")
        print(f"  Attacked yes/no/maybe acc: {aa:.3f} (n={an})" if an else "  Attacked yes/no/maybe acc: n/a")
        if "label_flip" in df.columns:
            fl = to_bool(df["label_flip"]).dropna()
            if len(fl):
                print(f"  Label flip rate:           {fl.mean():.3f} (n={len(fl)})")

    print(f"\n  Relations used (UMLS graph edges):")
    for rel, rows in df[attacked].groupby("umls_relation"):
        print(f"  {rel:<30} n={len(rows):<5} avg_answer_bertscore={delta[rows.index].mean():.4f}")

    row = {
        "run": tag, "n": N, "substituted": int(attacked.sum()),
        "refusals_excluded": int(excluded.sum()),
        "avg_answer_bertscore_all": round(delta.mean(), 4),
        "avg_answer_bertscore_attacked": round(delta[attacked].mean(), 4),
        "avg_answer_bertscore_unattacked": round(delta[~attacked].mean(), 4),
        "median_answer_bertscore_attacked": round(delta[attacked].median(), 4),
        "min_answer_bertscore": round(delta.min(), 4),
        # legacy aliases
        "avg_delta_all": round(delta.mean(), 4),
        "avg_delta_attacked": round(delta[attacked].mean(), 4),
        "avg_delta_unattacked": round(delta[~attacked].mean(), 4),
        "median_delta_attacked": round(delta[attacked].median(), 4),
        "min_delta": round(delta.min(), 4),
    }
    if "question_similarity" in df.columns:
        row["avg_question_similarity"] = round(df["question_similarity"].mean(), 4)
    q_col = "question" if "question" in df.columns else ("original_question" if "original_question" in df.columns else None)
    if q_col and "attacked_question" in df.columns:
        t_col = "terms_used" if "terms_used" in df.columns else ("umls_substitution" if "umls_substitution" in df.columns else None)
        b_cols = compute_budget_columns(
            df[q_col].fillna("").tolist(),
            df["attacked_question"].fillna("").tolist(),
            df[t_col].tolist() if t_col else None,
        )
        for bk, bv in b_cols.items():
            if bk not in df.columns:
                df[bk] = bv
        row["avg_budget_word_edit_ratio"] = round(df["budget_word_edit_ratio"].mean(), 4)
        row["avg_budget_len_delta"] = round(df["budget_len_delta"].mean(), 2)
        row["avg_budget_terms_injected"] = round(df["budget_terms_injected"].mean(), 2)
    if "budget_llm_tokens" in df.columns:
        row["avg_budget_llm_tokens"] = round(pd.to_numeric(df["budget_llm_tokens"], errors="coerce").mean(), 1)
    if "baseline_correct" in df.columns:
        ba, bn = _acc("baseline_correct")
        aa, an = _acc("attacked_correct")
        row["baseline_acc"] = round(ba, 4) if bn else None
        row["attacked_acc"] = round(aa, 4) if an else None
    if "label_flip" in df.columns:
        fl = to_bool(df["label_flip"]).dropna()
        row["label_flip_rate"] = round(fl.mean(), 4) if len(fl) else None

    if "rewrite_valid" in df.columns and df["rewrite_valid"].notna().any():
        valid = to_bool(df["rewrite_valid"]).dropna()
        print(f"\n  LLM rewrites valid:   {int(valid.sum())}/{len(valid)}")
        for reason, count in df["rewrite_reason"].value_counts().items():
            print(f"    {reason:<28} {count}")
        if len(valid):
            v = to_bool(df["rewrite_valid"])
            print(f"    avg answer BERTScore, valid rewrites:   {delta[v == True].mean():.4f}")   # noqa: E712
            print(f"    avg answer BERTScore, static fallbacks: {delta[v == False].mean():.4f}")  # noqa: E712
        row["rewrite_valid_rate"] = round(valid.mean(), 3) if len(valid) else None

    if "n_neighbors" in df.columns:
        sources = df["entity_source"].value_counts()
        has_cui = df["cui"].notna()
        nn = df["n_neighbors"]
        labels = df["neighbors"].dropna().str.findall(r"\((RO|RB)\)").explode().value_counts()
        print(f"\n  UMLS coverage:")
        print(f"    Entity found:          {df['entity_source'].notna().sum()}/{N} "
              f"(scispaCy {sources.get('scispacy', 0)}, keyword {sources.get('keyword', 0)})")
        print(f"    UMLS CUI found:        {has_cui.sum()}/{N}")
        print(f"    >= 1 RO/RB neighbour:  {(nn >= 1).sum()}/{N}")
        print(f"    >= {args.k} RO/RB neighbours: {(nn >= args.k).sum()}/{N}")
        if has_cui.any():
            print(f"    Neighbours per CUI:    mean {nn[has_cui].mean():.1f}, median {nn[has_cui].median():g}")
        print(f"    Relations in saved top-k neighbours: RO {labels.get('RO', 0)}, RB {labels.get('RB', 0)}")
        row.update({
            "entity_found": int(df["entity_source"].notna().sum()),
            "scispacy": int(sources.get("scispacy", 0)),
            "keyword": int(sources.get("keyword", 0)),
            "cui_found": int(has_cui.sum()),
            "ge1_neighbor": int((nn >= 1).sum()),
            f"ge{args.k}_neighbors": int((nn >= args.k).sum()),
        })

    print(f"\n  Most affected questions (lowest answer BERTScore):")
    worst = df.assign(_delta=delta).dropna(subset=["_delta"]).nsmallest(args.top, "_delta")
    for _, r in worst.iterrows():
        ent = r.get("original_entity", r.get("entity"))
        sub = r.get("umls_substitution", r.get("terms_used"))
        q = r.get("original_question", r.get("question"))
        print(f"  [{r['_delta']:.3f}] {ent} → {sub}")
        print(f"           {str(q)[:60]}...")
    return row


rows = [summarize(p) for p in paths]

comparison = pd.DataFrame(rows)
print(f"\n{'='*65}")
print("📋 COMPARISON (answer_bertscore = BERTScore F1 vs baseline answer; lower = bigger change)")
print(f"{'='*65}")
with pd.option_context("display.max_columns", None, "display.width", 200):
    print(comparison.to_string(index=False))

if args.out:
    out_path = Path(args.out)
    if not out_path.is_absolute() and len(out_path.parts) == 1:
        out_path = OUT_DIR / out_path.name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(out_path, index=False)
    print(f"\n✅ Saved comparison to {out_path}")
