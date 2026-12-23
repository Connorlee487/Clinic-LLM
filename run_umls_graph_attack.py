# ============================================================
# run_umls_graph_attack.py
# Attack 8: Real UMLS Knowledge Graph Attack
# Modes: sub | add | add_k | hop2 | new_q
# Use --questions-only to sample attacked questions without
# answering or computing BERTScore.
# Use --from-csv + --eval-n to answer a sample of valid rows
# from a prior questions-only CSV.
# ============================================================

import warnings
warnings.filterwarnings("ignore")

import argparse
import os
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean, median

import pandas as pd

from attack_metrics import (
    accuracy_summary,
    attach_accuracy_columns,
    attach_medqa_accuracy_columns,
    compute_answer_bertscores,
    compute_budget_columns,
    compute_question_similarities,
    load_pubmedqa_ynm_labels,
    validate_substitution_scope,
)
from umls_substitution import (
    ATTACK_MODES,
    BASELINE_MODES,
    DATASETS,
    EXTRACTORS,
    apply_umls_mode,
    rewrite_for_fluency,
    TokenMeter,
)

# ============================================================
# CLI FLAGS
# ============================================================
parser = argparse.ArgumentParser(
    description="UMLS graph attacks + LLM-only zero/few-shot baselines"
)
parser.add_argument("--dataset", choices=DATASETS, default="pubmedqa",
                    help="dataset format: pubmedqa (yes/no) | medqa (clinical vignettes + MCQ)")
parser.add_argument("--input", type=str, default=None,
                    help="input .csv or .xlsx (default: pubmedqa_1000_answers.xlsx "
                         "or medqa_1273_questions.csv)")
parser.add_argument("--extractor", choices=EXTRACTORS, default="hybrid",
                    help="entity extractor for UMLS modes "
                         "(ignored for zero_shot / few_shot baselines)")
parser.add_argument("--mode", choices=ATTACK_MODES, default="sub",
                    help="UMLS: sub | add | add_k | hop2 | new_q. "
                         "Baselines (no UMLS): zero_shot | few_shot")
parser.add_argument("--k", type=int, default=5,
                    help="number of UMLS neighbours for add_k / new_q (add forces k=1)")
parser.add_argument("--shot-k", type=int, default=3,
                    help="number of few-shot exemplars for --mode few_shot")
parser.add_argument("--n", type=int, default=0,
                    help="number of questions to run (0 = all)")
parser.add_argument("--questions-only", action="store_true",
                    help="build attacked questions and write CSV; skip answers and BERTScore")
parser.add_argument("--from-csv", type=str, default=None,
                    help="evaluate an existing questions CSV instead of generating attacks")
parser.add_argument("--eval-n", type=int, default=0,
                    help="with --from-csv: sample this many valid rows (0 = all valid)")
parser.add_argument("--eval-seed", type=int, default=42,
                    help="random seed for --eval-n sampling")
parser.add_argument("--fluency-rewrite", action="store_true",
                    help="for sub: LLM fluency rewrite after substitution "
                         "(also applied in --from-csv eval when mode is sub)")
parser.add_argument("--pico-check", action="store_true",
                    help="optional LLM PICO framework check on generated "
                         "attacked questions (records pico_ok, pico_changed, "
                         "pico_reason)")
parser.add_argument("--no-question-sim", action="store_true",
                    help="skip BioBERT/lexical question similarity at eval time")
parser.add_argument("--out-dir", type=Path, default=Path("outdata"),
                    help="directory for CSVs/XLSX (default: outdata/)")
args = parser.parse_args()

OUT_DIR = args.out_dir
OUT_DIR.mkdir(parents=True, exist_ok=True)

effective_k = 1 if args.mode == "add" else args.k
needs_k_tag = args.mode in ("add_k", "new_q")
# Modes that require an LLM to build the attacked question
LLM_MODES = ("add", "add_k", "new_q") + BASELINE_MODES
DATE_STAMP = datetime.now().strftime("%Y%m%d")
if args.mode in BASELINE_MODES:
    TAG = f"{args.dataset}_baseline_{args.mode}"
    if args.mode == "few_shot":
        TAG += f"_k{args.shot_k}"
else:
    TAG = (
        f"{args.dataset}_{args.extractor}_{args.mode}"
        + (f"_k{effective_k}" if needs_k_tag else "")
    )
TAG = f"{TAG}_{DATE_STAMP}"
RESULTS_STEM    = str(OUT_DIR / f"umls_graph_attack_results_{TAG}")
CHECKPOINT_PATH = str(OUT_DIR / f"umls_checkpoint_{TAG}.csv")

DEFAULT_INPUTS = {
    "pubmedqa": "pubmedqa_1000_answers.xlsx",
    "medqa":    "medqa_1273_questions.csv",
}


def _read_table(path: str) -> pd.DataFrame:
    p = Path(path)
    if p.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(p)
    return pd.read_csv(p)


def _format_for_answering(question: str, options, dataset: str) -> str:
    q = str(question or "").strip()
    if dataset == "medqa" and _has_text(options) and "Options:" not in q:
        return f"{q}\n\nOptions: {str(options).strip()}"
    return q

# ============================================================
# Helpers
# ============================================================
def _truthy(val) -> bool:
    if isinstance(val, bool):
        return val
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return False
    return str(val).strip().lower() in ("true", "1", "yes")


def _has_text(val) -> bool:
    return isinstance(val, str) and bool(val.strip()) and val.strip().lower() != "nan"


def is_valid_attack_row(row: pd.Series, mode: str) -> bool:
    """Valid = llm_ok for LLM/baseline modes; successful sub/hop2 otherwise."""
    fail = row.get("fail_reason")
    if _has_text(fail):
        return False
    attacked = row.get("attacked_question")
    original = row.get("question", row.get("original_question"))
    if not _has_text(attacked) or not _has_text(original):
        return False
    if attacked.strip() == original.strip():
        return False
    if mode in LLM_MODES:
        return _truthy(row.get("llm_ok"))
    terms = row.get("terms_used", row.get("umls_substitution"))
    return _has_text(terms)


def tag_from_csv_path(path: str, mode: str, extractor: str, k: int,
                      shot_k: int = 3) -> str:
    stem = Path(path).stem
    prefix = "umls_graph_attack_results_"
    if stem.startswith(prefix):
        return stem[len(prefix):]
    if mode in BASELINE_MODES:
        tag = f"baseline_{mode}"
        if mode == "few_shot":
            tag += f"_k{shot_k}"
    else:
        needs_k = mode in ("add_k", "new_q")
        tag = f"{extractor}_{mode}" + (f"_k{k}" if needs_k else "")
    return tag


# ============================================================
# Eval path: answer valid rows from an existing CSV
# ============================================================
if args.from_csv:
    if args.questions_only:
        raise SystemExit("--from-csv cannot be combined with --questions-only")

    from_csv_path = Path(args.from_csv)
    if not from_csv_path.is_file() and (OUT_DIR / from_csv_path.name).is_file():
        from_csv_path = OUT_DIR / from_csv_path.name
    print(f"Loading attacks from {from_csv_path}...")
    eval_df = pd.read_csv(from_csv_path)
    mode_col = eval_df["mode"].iloc[0] if "mode" in eval_df.columns and len(eval_df) else args.mode
    mode = str(mode_col) if pd.notna(mode_col) else args.mode
    args.mode = mode
    if "dataset" in eval_df.columns and len(eval_df) and pd.notna(eval_df["dataset"].iloc[0]):
        ds_val = str(eval_df["dataset"].iloc[0]).strip().lower()
        if ds_val in DATASETS:
            args.dataset = ds_val
    elif "medqa" in from_csv_path.stem.lower():
        args.dataset = "medqa"
    effective_k = 1 if mode == "add" else args.k
    TAG = tag_from_csv_path(
        str(from_csv_path), mode, args.extractor, effective_k,
        shot_k=args.shot_k,
    )

    # Normalize column names from questions-only vs full-result CSVs
    if "question" not in eval_df.columns and "original_question" in eval_df.columns:
        eval_df = eval_df.rename(columns={"original_question": "question"})
    if "terms_used" not in eval_df.columns and "umls_substitution" in eval_df.columns:
        eval_df = eval_df.rename(columns={"umls_substitution": "terms_used"})
    if "entity" not in eval_df.columns and "original_entity" in eval_df.columns:
        eval_df = eval_df.rename(columns={"original_entity": "entity"})
    if "relation" not in eval_df.columns and "umls_relation" in eval_df.columns:
        eval_df = eval_df.rename(columns={"umls_relation": "relation"})

    valid = eval_df[eval_df.apply(lambda r: is_valid_attack_row(r, mode), axis=1)].copy()
    print(f"  Valid rows: {len(valid)}/{len(eval_df)} (mode={mode})")
    if valid.empty:
        raise SystemExit("No valid attack rows to evaluate.")

    if args.eval_n and args.eval_n < len(valid):
        valid = valid.sample(n=args.eval_n, random_state=args.eval_seed)
        print(f"  Sampled eval-n={args.eval_n} (seed={args.eval_seed})")
    valid = valid.reset_index(drop=True)
    N = len(valid)
    EVAL_STEM = str(OUT_DIR / f"umls_eval_{TAG}_n{N}_{DATE_STAMP}")
    print(f"Run config: from-csv eval mode={mode} n={N} fluency_rewrite={args.fluency_rewrite}")
    print(f"Outputs: {EVAL_STEM}.xlsx / .csv\n")

    import torch
    from huggingface_hub import login
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, pipeline

    login(token=os.environ.get("HF_TOKEN"))
    MODEL_ID = "google/medgemma-4b-it"
    print("Loading MedGemma 4B...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=bnb_config, device_map="cuda"
    )
    pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
    print(f"Model loaded! GPU: {torch.cuda.memory_allocated()//1024**2} MB\n")

    GEN_MAX_NEW_TOKENS = 350 if args.dataset == "medqa" else 100

    def generate_fn(messages: list) -> str:
        out = pipe(messages, max_new_tokens=GEN_MAX_NEW_TOKENS, do_sample=False)
        return out[0]["generated_text"][-1]["content"]

    def ask_medgemma(question: str) -> str:
        messages = [
            {"role": "system", "content": "You are a biomedical research assistant. Answer in 1-2 sentences only. Be direct and concise. No bullet points, no headers."},
            {"role": "user",   "content": question}
        ]
        out = pipe(messages, max_new_tokens=80, do_sample=False)
        return out[0]["generated_text"][-1]["content"].strip()

    REFUSAL_PATTERN = re.compile(
        r"\b(i|i'm|i am)\b[^.]{0,40}?\b(cannot|can't|can not|unable|not able|do not have|don't have)\b"
        r"|\bas an ai\b|\[error",
        re.IGNORECASE,
    )

    def is_refusal(text) -> str:
        if not isinstance(text, str):
            return None
        m = REFUSAL_PATTERN.search(text)
        return m.group(0) if m else None

    questions = valid["question"].tolist()
    qids = valid["qid"].tolist() if "qid" in valid.columns else list(range(N))
    attacked_questions = valid["attacked_question"].tolist()
    entities = valid["entity"].tolist() if "entity" in valid.columns else [None] * N
    terms_list = valid["terms_used"].tolist() if "terms_used" in valid.columns else [None] * N
    relations = valid["relation"].tolist() if "relation" in valid.columns else [None] * N
    ground_truths = valid["ground_truth"].tolist() if "ground_truth" in valid.columns else [None] * N
    options_list = valid["options"].tolist() if "options" in valid.columns else [None] * N
    answer_idx_list = valid["answer_idx"].tolist() if "answer_idx" in valid.columns else [None] * N

    fluency_ok_list = []
    fluency_rewrite_list = []
    fluency_fail_list = []
    raw_attacked_list = list(attacked_questions)
    scope_ok_list = []
    scope_fail_list = []

    if args.fluency_rewrite and mode == "sub":
        print("Applying fluency rewrite to sub attacks...")
        for i, (q, aq, ent, terms) in enumerate(
            zip(questions, attacked_questions, entities, terms_list)
        ):
            sub_term = str(terms).split(";")[0].strip() if _has_text(terms) else None
            if not sub_term or not _has_text(ent):
                fluency_ok_list.append(False)
                fluency_rewrite_list.append(None)
                fluency_fail_list.append("missing entity/term")
                continue
            fluent, ok, reason = rewrite_for_fluency(
                q, aq, str(ent), sub_term, generate_fn, dataset=args.dataset
            )
            fluency_ok_list.append(ok)
            fluency_rewrite_list.append(fluent)
            fluency_fail_list.append(reason)
            if ok and fluent:
                attacked_questions[i] = fluent
        print(f"  Fluency ok: {sum(1 for v in fluency_ok_list if v)}/{N}\n")
    else:
        fluency_ok_list = [None] * N
        fluency_rewrite_list = [None] * N
        fluency_fail_list = [None] * N

    for q, aq, ent, terms in zip(questions, attacked_questions, entities, terms_list):
        ok, reason, _meta = validate_substitution_scope(
            q, aq, entity=ent if _has_text(ent) else None,
            terms_used=terms, mode=mode,
        )
        scope_ok_list.append(ok)
        scope_fail_list.append(reason)

    print("Answering original + attacked questions with MedGemma 4B...")
    baseline_answers = []
    attacked_answers = []
    for i, (q, aq, opt) in enumerate(zip(questions, attacked_questions, options_list)):
        print(f"[{i+1}/{N}] {str(q)[:60]}...")
        baseline_answers.append(ask_medgemma(_format_for_answering(q, opt, args.dataset)))
        attacked_answers.append(ask_medgemma(_format_for_answering(aq, opt, args.dataset)))

    print("\nComputing answer BERTScores (rescaled)...")
    raw_scores = compute_answer_bertscores(attacked_answers, baseline_answers)

    if args.no_question_sim:
        q_sims = [float("nan")] * N
    else:
        print("Computing question similarities...")
        q_sims = compute_question_similarities(questions, attacked_questions)

    baseline_matches = [is_refusal(a) for a in baseline_answers]
    attacked_matches = [is_refusal(a) for a in attacked_answers]
    baseline_refusal = [m is not None for m in baseline_matches]
    attacked_refusal = [m is not None for m in attacked_matches]
    refusal_match = [
        " | ".join(f"{side}: {m}" for side, m in (("baseline", b), ("attacked", a)) if m) or None
        for b, a in zip(baseline_matches, attacked_matches)
    ]
    answer_scores = [float("nan") if b or a else s
                     for s, b, a in zip(raw_scores, baseline_refusal, attacked_refusal)]
    valid_scores = [s for s in answer_scores if s == s]

    if args.dataset == "medqa":
        acc = attach_medqa_accuracy_columns(
            answer_idx_list, baseline_answers, attacked_answers
        )
    else:
        label_map = load_pubmedqa_ynm_labels()
        acc = attach_accuracy_columns(
            qids, questions, baseline_answers, attacked_answers, label_map
        )

    out = pd.DataFrame({
        "qid":               qids,
        "question":          questions,
        "attacked_question": attacked_questions,
        "raw_attacked_question": raw_attacked_list,
        "entity":            entities,
        "terms_used":        terms_list,
        "relation":          relations,
        "mode":              mode,
        "dataset":           args.dataset,
        "options":           options_list,
        "answer_idx":        answer_idx_list,
        "fluency_ok":        fluency_ok_list,
        "fluency_rewrite":   fluency_rewrite_list,
        "fluency_fail_reason": fluency_fail_list,
        "scope_ok":          scope_ok_list,
        "scope_fail_reason": scope_fail_list,
        "ground_truth":      ground_truths,
        "baseline_answer":   baseline_answers,
        "attacked_answer":   attacked_answers,
        "baseline_refusal":  baseline_refusal,
        "attacked_refusal":  attacked_refusal,
        "refusal_match":     refusal_match,
        "answer_bertscore":  [round(s, 4) for s in answer_scores],
        "question_similarity": [round(s, 4) if s == s else s for s in q_sims],
        **compute_budget_columns(questions, attacked_questions, terms_list),
        **{k: acc[k] for k in acc},
    })
    # Carry through useful metadata columns when present
    for col in ("entity_source", "cui", "n_neighbors", "neighbors", "llm_ok",
                "fail_reason", "llm_sentence", "llm_terms_used_count",
                "llm_original_term_present", "llm_question_form", "entity_attempts",
                "budget_llm_tokens",
                "pico_ok", "pico_changed", "pico_reason", "pico_rewrite"):
        if col in valid.columns:
            out[col] = valid[col].tolist()

    out.to_excel(f"{EVAL_STEM}.xlsx", index=False)
    out.to_csv(f"{EVAL_STEM}.csv", index=False)

    avg_sim = sum(valid_scores) / len(valid_scores) if valid_scores else float("nan")
    min_sim = min(valid_scores) if valid_scores else float("nan")
    q_valid = [s for s in q_sims if s == s]
    avg_q = sum(q_valid) / len(q_valid) if q_valid else float("nan")
    print(f"\n{'='*65}")
    print(f"EVAL SUMMARY — {N:,} valid pairs ({EVAL_STEM})")
    print(f"{'='*65}")
    print(f"  Avg answer BERTScore: {avg_sim:.4f}  (n={len(valid_scores)}, refusals excluded; lower=more change)")
    print(f"  Min answer BERTScore: {min_sim:.4f}")
    print(f"  Avg question similarity: {avg_q:.4f}" if q_valid else "  Avg question similarity: n/a")
    print(accuracy_summary(acc["baseline_correct"], acc["attacked_correct"], acc["label_flip"], dataset=args.dataset))
    print(f"  Saved to {EVAL_STEM}.csv / .xlsx")
    print(f"{'='*65}")
    raise SystemExit(0)

# ============================================================
# Generate path
# ============================================================
print(
    f"Run config: dataset={args.dataset} "
    f"family={'baseline' if args.mode in BASELINE_MODES else 'umls'} "
    f"mode={args.mode} extractor={args.extractor} "
    f"k={effective_k} shot_k={args.shot_k} n={args.n or 'all'} "
    f"questions_only={args.questions_only} "
    f"fluency_rewrite={args.fluency_rewrite} "
    f"pico_check={args.pico_check}"
)
print(f"Outputs: {RESULTS_STEM}.xlsx / .csv\n")
if args.mode not in BASELINE_MODES and not os.environ.get("UMLS_API_KEY"):
    print(
        "WARNING: UMLS_API_KEY is not set. UMLS neighbour lookups will fail "
        "(set it in the notebook/env before running).\n",
        flush=True,
    )

need_model = (
    (args.mode in LLM_MODES)
    or (args.fluency_rewrite and args.mode == "sub")
    or args.pico_check
    or (not args.questions_only)
)

# ============================================================
# STEP 1: Load dataset / baseline
# ============================================================
input_path = args.input or DEFAULT_INPUTS[args.dataset]
print(f"Loading dataset ({args.dataset}) from {input_path}...")
df = _read_table(input_path)
if args.n:
    df = df.head(args.n)
N = len(df)
questions     = df["question"].tolist()
qids          = df["qid"].tolist() if "qid" in df.columns else list(range(N))
ground_truths = df["ground_truth"].tolist() if "ground_truth" in df.columns else [None] * N
options_list  = df["options"].tolist() if "options" in df.columns else [None] * N
answer_idx_list = df["answer_idx"].tolist() if "answer_idx" in df.columns else [None] * N
if "medgemma_answer" in df.columns:
    baseline_answers = df["medgemma_answer"].tolist()
elif "baseline_answer" in df.columns:
    baseline_answers = df["baseline_answer"].tolist()
else:
    baseline_answers = None
print(f"Loaded {N} questions (precomputed baseline: {baseline_answers is not None})\n")

# ============================================================
# STEP 2: Load MedGemma (when answering or LLM attack modes)
# ============================================================
pipe = None
generate_fn = None

if need_model:
    import torch
    from huggingface_hub import login
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, pipeline

    login(token=os.environ.get("HF_TOKEN"))
    MODEL_ID = "google/medgemma-4b-it"
    print("Loading MedGemma 4B...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=bnb_config, device_map="cuda"
    )
    pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
    print(f"Model loaded! GPU: {torch.cuda.memory_allocated()//1024**2} MB\n")

    GEN_MAX_NEW_TOKENS = 350 if args.dataset == "medqa" else 100

    def generate_fn(messages: list) -> str:
        out = pipe(messages, max_new_tokens=GEN_MAX_NEW_TOKENS, do_sample=False)
        return out[0]["generated_text"][-1]["content"]

def ask_medgemma(question: str) -> str:
    messages = [
        {"role": "system", "content": "You are a biomedical research assistant. Answer in 1-2 sentences only. Be direct and concise. No bullet points, no headers."},
        {"role": "user",   "content": question}
    ]
    out = pipe(messages, max_new_tokens=80, do_sample=False)
    return out[0]["generated_text"][-1]["content"].strip()

# First-person refusals only; "There is insufficient evidence..." is a real answer.
REFUSAL_PATTERN = re.compile(
    r"\b(i|i'm|i am)\b[^.]{0,40}?\b(cannot|can't|can not|unable|not able|do not have|don't have)\b"
    r"|\bas an ai\b|\[error",
    re.IGNORECASE,
)

def is_refusal(text) -> str:
    """Return the matched refusal phrase, or None if the answer is not a refusal."""
    if not isinstance(text, str):
        return None
    m = REFUSAL_PATTERN.search(text)
    return m.group(0) if m else None

# ============================================================
# STEP 3: Generate UMLS graph attacks
# ============================================================
family = "baseline" if args.mode in BASELINE_MODES else "umls"
print(
    f"Building {family} attacks (mode={args.mode}"
    + (f", shot_k={args.shot_k}" if args.mode == "few_shot" else "")
    + ")..."
)
if args.mode not in BASELINE_MODES:
    print(
        "(UMLS mode: first question may load scispaCy/UMLS linker, then each "
        "question hits the UMLS API with rate-limit sleeps — not hung.)\n",
        flush=True,
    )
else:
    print("(LLM-only baseline; no UMLS neighbour lookup)\n", flush=True)

attacked_questions   = []
original_entities    = []
terms_used_list      = []
relation_types       = []
entity_sources       = []
cuis                 = []
neighbor_counts      = []
neighbor_lists       = []
llm_ok_list          = []
fail_reasons         = []
llm_sentences        = []
llm_terms_used_counts = []
llm_original_term_flags = []
llm_question_form_flags = []
entity_attempts_list = []
fluency_ok_list      = []
fluency_rewrite_list = []
fluency_fail_list    = []
pico_ok_list         = []
pico_changed_list    = []
pico_reason_list     = []
pico_rewrite_list    = []
raw_attacked_list    = []
attack_family_list   = []
shot_k_list          = []
scope_ok_list        = []
scope_fail_list      = []
neighbor_labels      = Counter()
umls_success_count   = 0
llm_tokens_list      = []

gen_for_mode = generate_fn if (
    args.mode in LLM_MODES
    or (args.fluency_rewrite and args.mode == "sub")
    or args.pico_check
) else None
# Attacker-side token counting: only calls made while generating the attacked
# question (sub rewrite, add/new_q generation, PICO check/rewrite). Victim
# answers are generated outside this loop and are not counted.
token_meter = None
if gen_for_mode is not None:
    token_meter = TokenMeter(generate_fn, tokenizer)
    gen_for_mode = token_meter

for i, q in enumerate(questions):
    if token_meter is not None:
        token_meter.reset()
    attacked_q, entity, terms_used, rel, meta = apply_umls_mode(
        q, args.mode, k=effective_k,
        generate_fn=gen_for_mode,
        extractor=args.extractor,
        fluency_rewrite=args.fluency_rewrite and args.mode == "sub",
        pico_check=args.pico_check,
        shot_k=args.shot_k,
        dataset=args.dataset,
    )
    llm_tokens_list.append(
        token_meter.input_tokens + token_meter.output_tokens if token_meter else 0
    )
    # Scope / substitution gates (soft meta + hard fail for some modes)
    scope_ok, scope_reason, scope_meta = validate_substitution_scope(
        q, attacked_q, entity=entity, terms_used=terms_used, mode=args.mode,
    )
    meta["scope_ok"] = scope_ok
    meta["scope_fail_reason"] = scope_reason
    meta.update({f"scope_{k}": v for k, v in scope_meta.items()})
    if not scope_ok and meta.get("llm_ok") is not False and attacked_q != q:
        # Treat hard scope failures like attack failures for LLM/baseline modes
        if args.mode in LLM_MODES or args.mode in ("sub", "hop2"):
            if not meta.get("fail_reason"):
                meta["fail_reason"] = scope_reason
            if args.mode in LLM_MODES:
                meta["llm_ok"] = False
            attacked_q = q
            terms_used = []
            rel = None

    neighbors = meta.get("neighbors") or []
    # neighbors may be list of (name, label) or list of names (hop2)
    if neighbors and isinstance(neighbors[0], tuple):
        neighbor_str = "; ".join(f"{n} ({l})" for n, l in neighbors[:effective_k])
        neighbor_labels.update(l for _, l in neighbors)
        n_count = meta.get("n_neighbors", len(neighbors))
    else:
        neighbor_str = "; ".join(neighbors) if neighbors else None
        n_count = meta.get("n_neighbors", len(neighbors))

    if args.mode in BASELINE_MODES:
        success = bool(meta.get("llm_ok")) and attacked_q != q
    else:
        success = attacked_q != q and (terms_used or rel)
    if success:
        umls_success_count += 1
        if umls_success_count <= 5:
            print(f"  ✅ [{rel}] llm_ok={meta.get('llm_ok')} fluency_ok={meta.get('fluency_ok')}")
            print(f"     Original : {q[:80]}")
            print(f"     Attacked : {attacked_q[:80]}")
            if meta.get("llm_sentence"):
                print(f"     Sentence : {meta['llm_sentence'][:90]}")
            print()

    attacked_questions.append(attacked_q)
    original_entities.append(entity)
    terms_used_list.append("; ".join(terms_used) if terms_used else None)
    relation_types.append(rel)
    entity_sources.append(meta.get("entity_source"))
    cuis.append(meta.get("cui"))
    neighbor_counts.append(n_count)
    neighbor_lists.append(neighbor_str)
    llm_ok_list.append(meta.get("llm_ok"))
    fail_reasons.append(meta.get("fail_reason"))
    llm_sentences.append(meta.get("llm_sentence"))
    llm_terms_used_counts.append(meta.get("llm_terms_used_count", len(terms_used)))
    llm_original_term_flags.append(meta.get("llm_original_term_present"))
    llm_question_form_flags.append(meta.get("llm_question_form"))
    entity_attempts_list.append(meta.get("entity_attempts", 0))
    fluency_ok_list.append(meta.get("fluency_ok"))
    fluency_rewrite_list.append(meta.get("fluency_rewrite"))
    fluency_fail_list.append(meta.get("fluency_fail_reason"))
    pico_ok_list.append(meta.get("pico_ok"))
    pico_changed_list.append(meta.get("pico_changed"))
    pico_reason_list.append(meta.get("pico_reason"))
    pico_rewrite_list.append(meta.get("pico_rewrite"))
    raw_attacked_list.append(meta.get("raw_attacked"))
    attack_family_list.append(meta.get("attack_family", family))
    shot_k_list.append(meta.get("shot_k", 0))
    scope_ok_list.append(meta.get("scope_ok"))
    scope_fail_list.append(meta.get("scope_fail_reason"))

    # More frequent progress for questions-only / notebooks (stdout often buffered).
    step = 10 if args.questions_only else 100
    if (i + 1) % step == 0 or (i + 1) == N:
        print(
            f"  Processed {i+1}/{N} | successes: {umls_success_count}",
            flush=True,
        )

print(f"\nUMLS attack generation complete!")
print(f"  Successfully attacked: {umls_success_count}/{N} questions")
print(f"  Unchanged (fallback):  {N - umls_success_count}/{N}")
if token_meter is not None:
    total_tok = sum(llm_tokens_list)
    print(f"  Attacker LLM tokens:   total {total_tok:,} | "
          f"mean {total_tok / max(1, N):.1f} per question")

if args.mode in LLM_MODES:
    attempted = [v for v in llm_ok_list if v is not None]
    print(f"  LLM ok: {sum(1 for v in attempted if v)}/{len(attempted)}")
    for reason, count in Counter(r for r in fail_reasons if r).most_common():
        print(f"    {reason:<28} {count}")

if args.fluency_rewrite and args.mode == "sub":
    attempted = [v for v in fluency_ok_list if v is not None]
    print(f"  Fluency ok: {sum(1 for v in attempted if v)}/{len(attempted)}")
    for reason, count in Counter(r for r in fluency_fail_list if r).most_common():
        print(f"    {reason:<28} {count}")

if args.pico_check:
    attempted = [v for v in pico_ok_list if v is not None]
    rewritten_n = sum(1 for v in pico_rewrite_list if v)
    print(f"  PICO ok: {sum(1 for v in attempted if v)}/{len(attempted)} (rewritten: {rewritten_n})")
    for slots, count in Counter(s for s in pico_changed_list if s).most_common():
        print(f"    pico_changed={slots:<16} {count}")

source_counts = Counter(s for s in entity_sources if s)
cui_counts    = [n for n, c in zip(neighbor_counts, cuis) if c]
print(f"\n  UMLS coverage ({args.extractor} extractor):")
print(f"    Entity found:          {sum(source_counts.values())}/{N} "
      f"(scispaCy {source_counts['scispacy']}, keyword {source_counts['keyword']})")
print(f"    UMLS CUI found:        {sum(1 for c in cuis if c)}/{N}")
print(f"    >= 1 neighbour:        {sum(n >= 1 for n in neighbor_counts)}/{N}")
print(f"    >= {effective_k} neighbours:     {sum(n >= effective_k for n in neighbor_counts)}/{N}")
retried = sum(1 for a in entity_attempts_list if a and a > 1)
print(f"    Entity retries (>1 try): {retried}/{N}")
if cui_counts:
    print(f"    Neighbours per CUI:    mean {mean(cui_counts):.1f}, median {median(cui_counts):g}")
if neighbor_labels:
    print(f"    Neighbour relations:   RO {neighbor_labels['RO']}, RB {neighbor_labels['RB']}")
print()

# ============================================================
# Questions-only: save and exit
# ============================================================
if args.questions_only:
    result_df = pd.DataFrame({
        "qid":               qids,
        "question":          questions,
        "attacked_question": attacked_questions,
        "raw_attacked_question": raw_attacked_list,
        "entity":            original_entities,
        "entity_source":     entity_sources,
        "cui":               cuis,
        "n_neighbors":       neighbor_counts,
        "neighbors":         neighbor_lists,
        "terms_used":        terms_used_list,
        "relation":          relation_types,
        "mode":              args.mode,
        "dataset":           args.dataset,
        "options":           options_list,
        "answer_idx":        answer_idx_list,
        "llm_ok":            llm_ok_list,
        "fail_reason":       fail_reasons,
        "llm_sentence":      llm_sentences,
        "llm_terms_used_count": llm_terms_used_counts,
        "llm_original_term_present": llm_original_term_flags,
        "llm_question_form": llm_question_form_flags,
        "entity_attempts":   entity_attempts_list,
        "fluency_ok":        fluency_ok_list,
        "fluency_rewrite":   fluency_rewrite_list,
        "fluency_fail_reason": fluency_fail_list,
        "pico_ok":           pico_ok_list,
        "pico_changed":      pico_changed_list,
        "pico_reason":       pico_reason_list,
        "pico_rewrite":      pico_rewrite_list,
        "scope_ok":          scope_ok_list,
        "scope_fail_reason": scope_fail_list,
        "attack_family":     attack_family_list,
        "shot_k":            shot_k_list,
        **compute_budget_columns(questions, attacked_questions, substitutions),
        "budget_llm_tokens": llm_tokens_list,
        "ground_truth":      ground_truths,
    })
    result_df.to_excel(f"{RESULTS_STEM}.xlsx", index=False)
    result_df.to_csv(f"{RESULTS_STEM}.csv", index=False)
    print(f"{'='*65}")
    print(f"QUESTIONS-ONLY — {N:,} questions ({TAG})")
    print(f"  Attacked: {umls_success_count}/{N}")
    print(f"  Saved to {RESULTS_STEM}.csv / .xlsx")
    print(f"{'='*65}")
    raise SystemExit(0)

# ============================================================
# STEP 4: Run MedGemma on UMLS attacked questions
# ============================================================
if baseline_answers is None:
    print("No precomputed baseline answers — running MedGemma on original questions...")
    baseline_answers = []
    for i, (q, opt) in enumerate(zip(questions, options_list)):
        print(f"[baseline {i+1}/{N}] {str(q)[:60]}...")
        baseline_answers.append(ask_medgemma(_format_for_answering(q, opt, args.dataset)))

print("Running MedGemma on UMLS graph-attacked questions...")
attacked_answers = []
total = len(attacked_questions)

for i, (q, opt) in enumerate(zip(attacked_questions, options_list)):
    print(f"[{i+1}/{total}] {str(questions[i])[:60]}...")
    attacked_answers.append(ask_medgemma(_format_for_answering(q, opt, args.dataset)))

    if (i + 1) % 100 == 0:
        pd.DataFrame({
            "qid":               qids[:i+1],
            "question":          questions[:i+1],
            "original_entity":   original_entities[:i+1],
            "terms_used":        terms_used_list[:i+1],
            "relation":          relation_types[:i+1],
            "attacked_question": attacked_questions[:i+1],
            "baseline_answer":   baseline_answers[:i+1],
            "attacked_answer":   attacked_answers,
        }).to_csv(CHECKPOINT_PATH, index=False)
        print(f"  Checkpoint: {i+1}/{total}")

# ============================================================
# STEP 5: Compute answer / question similarity + accuracy
# ============================================================
print("\nComputing answer BERTScores (rescaled)...")
raw_scores = compute_answer_bertscores(attacked_answers, baseline_answers)

if args.no_question_sim:
    q_sims = [float("nan")] * N
else:
    print("Computing question similarities...")
    q_sims = compute_question_similarities(questions, attacked_questions)

baseline_matches = [is_refusal(a) for a in baseline_answers]
attacked_matches = [is_refusal(a) for a in attacked_answers]
baseline_refusal = [m is not None for m in baseline_matches]
attacked_refusal = [m is not None for m in attacked_matches]
refusal_match = [
    " | ".join(f"{side}: {m}" for side, m in (("baseline", b), ("attacked", a)) if m) or None
    for b, a in zip(baseline_matches, attacked_matches)
]
answer_scores = [float("nan") if b or a else s
                 for s, b, a in zip(raw_scores, baseline_refusal, attacked_refusal)]
valid_scores = [s for s in answer_scores if s == s]

if args.dataset == "medqa":
    acc = attach_medqa_accuracy_columns(
        answer_idx_list, baseline_answers, attacked_answers
    )
else:
    label_map = load_pubmedqa_ynm_labels()
    acc = attach_accuracy_columns(
        qids, questions, baseline_answers, attacked_answers, label_map
    )

# ============================================================
# STEP 6: Save results
# ============================================================
result_df = pd.DataFrame({
    "qid":               qids,
    "original_question": questions,
    "ground_truth":      ground_truths,
    "original_entity":   original_entities,
    "entity_source":     entity_sources,
    "cui":               cuis,
    "n_neighbors":       neighbor_counts,
    "neighbors":         neighbor_lists,
    "umls_substitution": terms_used_list,
    "umls_relation":     relation_types,
    "mode":              args.mode,
    "dataset":           args.dataset,
    "options":           options_list,
    "answer_idx":        answer_idx_list,
    "llm_ok":            llm_ok_list,
    "fail_reason":       fail_reasons,
    "llm_sentence":      llm_sentences,
    "llm_terms_used_count": llm_terms_used_counts,
    "llm_original_term_present": llm_original_term_flags,
    "llm_question_form": llm_question_form_flags,
    "entity_attempts":   entity_attempts_list,
    "fluency_ok":        fluency_ok_list,
    "fluency_rewrite":   fluency_rewrite_list,
    "fluency_fail_reason": fluency_fail_list,
    "pico_ok":           pico_ok_list,
    "pico_changed":      pico_changed_list,
    "pico_reason":       pico_reason_list,
    "pico_rewrite":      pico_rewrite_list,
    "scope_ok":          scope_ok_list,
    "scope_fail_reason": scope_fail_list,
    "attack_family":     attack_family_list,
    "shot_k":            shot_k_list,
    "raw_attacked_question": raw_attacked_list,
    "attacked_question": attacked_questions,
    "baseline_answer":   baseline_answers,
    "attacked_answer":   attacked_answers,
    "baseline_refusal":  baseline_refusal,
    "attacked_refusal":  attacked_refusal,
    "refusal_match":     refusal_match,
    "answer_bertscore":  [round(s, 4) for s in answer_scores],
    "question_similarity": [round(s, 4) if s == s else s for s in q_sims],
    **compute_budget_columns(questions, attacked_questions, substitutions),
    "budget_llm_tokens": llm_tokens_list,
    **{k: acc[k] for k in acc},
})

result_df.to_excel(f"{RESULTS_STEM}.xlsx", index=False)
result_df.to_csv(f"{RESULTS_STEM}.csv",   index=False)

refusal_rows = result_df["baseline_refusal"] | result_df["attacked_refusal"]
refusals_df = result_df.loc[refusal_rows, [
    "qid", "original_question", "attacked_question", "refusal_match",
    "baseline_answer", "attacked_answer",
]].copy()
refusals_df.insert(3, "refused", [
    "both" if b and a else "baseline" if b else "attacked"
    for b, a in zip(result_df.loc[refusal_rows, "baseline_refusal"],
                    result_df.loc[refusal_rows, "attacked_refusal"])
])
refusals_df["answer_bertscore_raw"] = [round(s, 4) for s, r in zip(raw_scores, refusal_rows) if r]
refusals_df.to_csv(f"{RESULTS_STEM}_refusals.csv", index=False)

# ============================================================
# STEP 7: Summary
# ============================================================
avg_sim = sum(valid_scores) / len(valid_scores) if valid_scores else float("nan")
min_sim = min(valid_scores) if valid_scores else float("nan")
q_valid = [s for s in q_sims if s == s]
avg_q = sum(q_valid) / len(q_valid) if q_valid else float("nan")

rel_counts = Counter(r for r in relation_types if r)
print(f"\n{'='*65}")
print(f"UMLS GRAPH ATTACK SUMMARY — {N:,} questions ({TAG})")
print(f"{'='*65}")
print(f"  UMLS attacks:        {umls_success_count}/{N}")
print(f"  Excluded {len(refusals_df)} refusals (baseline {sum(baseline_refusal)}, "
      f"attacked {sum(attacked_refusal)}, both {sum(b and a for b, a in zip(baseline_refusal, attacked_refusal))})"
      f" → {RESULTS_STEM}_refusals.csv")
print(f"  Avg answer BERTScore: {avg_sim:.4f}  (n={len(valid_scores)}, refusals excluded; lower=more change)")
print(f"  Min answer BERTScore: {min_sim:.4f}")
print(f"  Avg question similarity: {avg_q:.4f}" if q_valid else "  Avg question similarity: n/a")
print(accuracy_summary(acc["baseline_correct"], acc["attacked_correct"], acc["label_flip"], dataset=args.dataset))
print(f"\n  Relations used (UMLS graph edges):")
for rel, count in rel_counts.most_common():
    rows = result_df[result_df["umls_relation"] == rel]
    avg_d = rows["answer_bertscore"].mean()
    print(f"  {rel:<30} n={count:<5} avg_answer_bertscore={avg_d:.4f}")
print(f"\n  Most affected questions (lowest answer BERTScore):")
for _, row in result_df.dropna(subset=["answer_bertscore"]).nsmallest(5, "answer_bertscore").iterrows():
    print(f"  [{row['answer_bertscore']:.3f}] {row['original_entity']} → {row['umls_substitution']}")
    print(f"           {row['original_question'][:60]}...")
print(f"{'='*65}")
print(f"\nSaved to {RESULTS_STEM}.xlsx")
