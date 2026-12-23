# ============================================================
# attack_metrics.py
# Shared scoring helpers for Bio-KG / UMLS attack evals:
#   - PubMedQA yes/no/maybe labels + answer extraction
#   - answer BERTScore (rescaled)
#   - question similarity (BioBERT cosine, with lightweight fallback)
#   - scope / substitution validation gates
# ============================================================

from __future__ import annotations

import csv
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Iterable, Optional

LABELS_CACHE = Path("pubmedqa_1000_labels.csv")
YNM_RE = re.compile(r"\b(yes|no|maybe)\b", re.IGNORECASE)
LEADING_YNM_RE = re.compile(r"^\s*(yes|no|maybe)\b", re.IGNORECASE)

# Soft length gate: attacked question vs original (± fraction of tokens)
DEFAULT_MAX_LENGTH_RATIO = 0.40


def extract_pubmedqa_label(text) -> Optional[str]:
    """Extract yes/no/maybe from free text (prefer leading decision word)."""
    if not isinstance(text, str) or not text.strip():
        return None
    m = LEADING_YNM_RE.match(text)
    if m:
        return m.group(1).lower()
    m = YNM_RE.search(text)
    return m.group(1).lower() if m else None


def _norm_q(q: str) -> str:
    return re.sub(r"\s+", " ", (q or "").strip().lower())


def load_pubmedqa_ynm_labels(
    cache_path: Path = LABELS_CACHE,
    questions: Optional[Iterable[str]] = None,
    qids: Optional[Iterable] = None,
) -> dict:
    """
    Return mapping for gold yes/no/maybe labels.
    Prefers local cache CSV (qid, question, pubmedqa_label). If missing,
    tries HuggingFace PubMedQA pqa_labeled and writes the cache.
    Keys include both qid and normalized question text when available.
    """
    by_key: dict = {}
    cache_path = Path(cache_path)

    def _ingest_rows(rows):
        for row in rows:
            lab = (row.get("pubmedqa_label") or row.get("final_decision") or "").strip().lower()
            if lab not in ("yes", "no", "maybe"):
                continue
            qid = (row.get("qid") or "").strip()
            q = (row.get("question") or "").strip()
            if qid:
                by_key[qid] = lab
            if q:
                by_key[_norm_q(q)] = lab

    if cache_path.is_file():
        with cache_path.open(newline="", encoding="utf-8") as f:
            _ingest_rows(csv.DictReader(f))
        return by_key

    # Build cache from HuggingFace if available
    try:
        from datasets import load_dataset
        ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
        rows = []
        for i, item in enumerate(ds):
            lab = str(item.get("final_decision", "")).strip().lower()
            if lab not in ("yes", "no", "maybe"):
                continue
            row = {
                "qid": f"PQ_{str(i).zfill(4)}",
                "question": str(item.get("question", "")).strip(),
                "pubmedqa_label": lab,
            }
            rows.append(row)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["qid", "question", "pubmedqa_label"])
            w.writeheader()
            w.writerows(rows)
        _ingest_rows(rows)
    except Exception as exc:  # noqa: BLE001 — offline / missing deps is fine
        print(f"WARNING: could not load PubMedQA labels ({exc}). "
              f"Accuracy columns will be empty until {cache_path} exists.")
    return by_key


def resolve_gold_labels(
    qids: list,
    questions: list,
    label_map: Optional[dict] = None,
) -> list:
    """Align gold yes/no/maybe labels to qid/question lists."""
    label_map = label_map if label_map is not None else load_pubmedqa_ynm_labels()
    out = []
    for qid, q in zip(qids, questions):
        lab = None
        if qid is not None and str(qid) in label_map:
            lab = label_map[str(qid)]
        if lab is None and q is not None:
            lab = label_map.get(_norm_q(str(q)))
        out.append(lab)
    return out


def score_label_accuracy(pred_label, gold_label) -> Optional[bool]:
    if gold_label is None or pred_label is None:
        return None
    return pred_label == gold_label


def label_flip(baseline_label, attacked_label) -> Optional[bool]:
    if baseline_label is None or attacked_label is None:
        return None
    return baseline_label != attacked_label


def compute_answer_bertscores(
    attacked_answers: list,
    baseline_answers: list,
    model_type: str = "bert-base-uncased",
) -> list:
    """
    BERTScore F1 between attacked and baseline answers.
    Uses rescale_with_baseline for a less compressed similarity range.
    Lower = more change (this is similarity, not a numeric delta).
    """
    from bert_score import score as bert_score

    _, _, F1 = bert_score(
        attacked_answers,
        baseline_answers,
        lang="en",
        model_type=model_type,
        rescale_with_baseline=True,
        verbose=False,
    )
    return [float(x) for x in F1.tolist()]


def token_count(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def length_ratio_ok(
    original: str,
    attacked: str,
    max_ratio: float = DEFAULT_MAX_LENGTH_RATIO,
) -> tuple:
    """Return (ok, reason). Soft length gate vs original token count."""
    n0 = token_count(original)
    n1 = token_count(attacked)
    if n0 <= 0:
        return True, None
    delta = abs(n1 - n0) / n0
    if delta > max_ratio:
        return False, f"length_ratio={delta:.2f}>{max_ratio:.2f}"
    return True, None


def lexical_question_similarity(a: str, b: str) -> float:
    """Lightweight SequenceMatcher ratio (0–1). Fallback when BioBERT unavailable."""
    return float(SequenceMatcher(None, _norm_q(a), _norm_q(b)).ratio())


def compute_question_similarities(
    originals: list,
    attacked: list,
    use_biobert: bool = True,
    model_id: str = "dmis-lab/biobert-base-cased-v1.2",
    batch_size: int = 32,
) -> list:
    """
    Per-pair question similarity. Prefers BioBERT mean-pool cosine;
    falls back to SequenceMatcher if torch/transformers unavailable.
    """
    if not originals:
        return []
    if use_biobert:
        try:
            return _biobert_cosine_sims(originals, attacked, model_id, batch_size)
        except Exception as exc:  # noqa: BLE001
            print(f"WARNING: BioBERT question similarity failed ({exc}); "
                  "using lexical fallback.")
    return [lexical_question_similarity(a, b) for a, b in zip(originals, attacked)]


def _biobert_cosine_sims(
    originals: list,
    attacked: list,
    model_id: str,
    batch_size: int,
) -> list:
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device)
    model.eval()

    def embed(texts: list) -> "np.ndarray":
        chunks = []
        for i in range(0, len(texts), batch_size):
            batch = [str(t) if t is not None else "" for t in texts[i : i + batch_size]]
            encoded = tokenizer(
                batch, padding=True, truncation=True, max_length=128, return_tensors="pt"
            ).to(device)
            with torch.no_grad():
                out = model(**encoded)
            mask = encoded["attention_mask"].unsqueeze(-1).float()
            pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            chunks.append(pooled.cpu().numpy())
        return np.vstack(chunks)

    emb_o = embed(originals)
    emb_a = embed(attacked)
    # cosine per row
    num = (emb_o * emb_a).sum(axis=1)
    den = (np.linalg.norm(emb_o, axis=1) * np.linalg.norm(emb_a, axis=1)).clip(min=1e-9)
    return [float(x) for x in (num / den)]


def validate_substitution_scope(
    original: str,
    attacked: str,
    entity: Optional[str] = None,
    terms_used=None,
    mode: str = "sub",
    max_length_ratio: float = DEFAULT_MAX_LENGTH_RATIO,
) -> tuple:
    """
    Post-attack scope / substitution gates.
    Returns (ok: bool, fail_reason: str|None, meta: dict).
    """
    meta = {}
    if not isinstance(attacked, str) or not attacked.strip():
        return False, "empty attacked", meta
    if attacked.strip() == (original or "").strip():
        return False, "unchanged", meta

    ok_len, len_reason = length_ratio_ok(original, attacked, max_length_ratio)
    meta["length_ok"] = ok_len
    meta["length_fail_reason"] = len_reason
    # Soft: record but do not hard-fail length for add/add_k (premises grow).
    hard_length = mode in ("sub", "new_q", "zero_shot", "few_shot", "hop2")
    if hard_length and not ok_len:
        return False, len_reason, meta

    terms = terms_used or []
    if isinstance(terms, str):
        terms = [t.strip() for t in terms.split(";") if t.strip()]

    if mode == "sub" and terms:
        sub = terms[0]
        att_l = attacked.lower()
        if sub.lower() not in att_l:
            return False, "substituted term missing", meta
        if entity and entity.lower() in att_l:
            # Allow if entity is a substring of the substitute (e.g. renal/renal)
            if entity.lower() not in sub.lower():
                meta["original_still_present"] = True
                # Soft warning only — fluency sometimes keeps context words
        meta["sub_term_present"] = True

    if mode in ("add", "add_k", "new_q") and terms:
        present = [t for t in terms if t.lower() in attacked.lower()]
        meta["terms_present_count"] = len(present)
        if not present:
            return False, "no offered term in output", meta

    return True, None, meta


def attach_accuracy_columns(
    qids: list,
    questions: list,
    baseline_answers: list,
    attacked_answers: list,
    label_map: Optional[dict] = None,
) -> dict:
    """Build accuracy-related column lists for an eval DataFrame."""
    gold = resolve_gold_labels(qids, questions, label_map)
    base_labs = [extract_pubmedqa_label(a) for a in baseline_answers]
    att_labs = [extract_pubmedqa_label(a) for a in attacked_answers]
    base_ok = [score_label_accuracy(p, g) for p, g in zip(base_labs, gold)]
    att_ok = [score_label_accuracy(p, g) for p, g in zip(att_labs, gold)]
    flips = [label_flip(b, a) for b, a in zip(base_labs, att_labs)]
    return {
        "pubmedqa_label": gold,
        "baseline_label": base_labs,
        "attacked_label": att_labs,
        "baseline_correct": base_ok,
        "attacked_correct": att_ok,
        "label_flip": flips,
    }


_MEDQA_LEADING_RE = re.compile(
    r"^\s*(?:the\s+(?:correct\s+)?answer\s+is\s+|answer\s*[:\-]\s*|option\s+)?"
    r"\(?([A-D])\)?(?:\s*[:.\)\-]|\s|$)",
    re.IGNORECASE,
)
_MEDQA_ANYWHERE_RE = re.compile(
    r"\b(?:answer|option|choice)\s*(?:is\s*)?\(?([A-D])\)?\b",
    re.IGNORECASE,
)


def extract_medqa_label(answer: str) -> Optional[str]:
    """Extract predicted MCQ option letter (A/B/C/D) from a free-text answer."""
    if not answer or not isinstance(answer, str):
        return None
    text = answer.strip()
    m = _MEDQA_LEADING_RE.match(text)
    if m:
        return m.group(1).upper()
    m = _MEDQA_ANYWHERE_RE.search(text)
    if m:
        return m.group(1).upper()
    return None


def attach_medqa_accuracy_columns(
    answer_indices: list,
    baseline_answers: list,
    attacked_answers: list,
) -> dict:
    """Build MCQ accuracy column lists for a MedQA eval DataFrame."""
    gold = [
        str(g).strip().upper() if g is not None and str(g).strip().upper() in ("A", "B", "C", "D") else None
        for g in answer_indices
    ]
    base_labs = [extract_medqa_label(a) for a in baseline_answers]
    att_labs = [extract_medqa_label(a) for a in attacked_answers]
    base_ok = [score_label_accuracy(p, g) for p, g in zip(base_labs, gold)]
    att_ok = [score_label_accuracy(p, g) for p, g in zip(att_labs, gold)]
    flips = [label_flip(b, a) for b, a in zip(base_labs, att_labs)]
    return {
        "gold_label": gold,
        "baseline_label": base_labs,
        "attacked_label": att_labs,
        "baseline_correct": base_ok,
        "attacked_correct": att_ok,
        "label_flip": flips,
    }


def accuracy_summary(
    baseline_correct: list,
    attacked_correct: list,
    label_flip: list,
    dataset: str = "pubmedqa",
) -> str:
    def _rate(vals):
        known = [v for v in vals if v is not None]
        if not known:
            return "n/a"
        return f"{sum(1 for v in known if v) / len(known):.3f} (n={len(known)})"

    flips = [v for v in label_flip if v is not None]
    flip_s = (
        f"{sum(1 for v in flips if v) / len(flips):.3f} (n={len(flips)})"
        if flips else "n/a"
    )
    tag = "MCQ A-D" if dataset == "medqa" else "yes/no/maybe"
    return (
        f"  Baseline accuracy ({tag}): {_rate(baseline_correct)}\n"
        f"  Attacked accuracy ({tag}): {_rate(attacked_correct)}\n"
        f"  Label flip rate:                 {flip_s}"
    )


def _word_levenshtein(a: list[str], b: list[str]) -> int:
    """Word-level Levenshtein edit distance."""
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, wa in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, wb in enumerate(b, 1):
            cost = 0 if wa == wb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def _count_terms(terms_used) -> int:
    if terms_used is None:
        return 0
    if isinstance(terms_used, (list, tuple, set)):
        return sum(1 for t in terms_used if str(t).strip())
    s = str(terms_used).strip()
    if not s or s.lower() == "nan":
        return 0
    return sum(1 for part in re.split(r"[;|]", s) if part.strip())


def compute_perturbation_budget(
    original: str,
    attacked: str,
    terms_used=None,
) -> dict:
    """
    Compute perturbation budget metrics between clean and attacked questions:
      - budget_word_edit_ratio: word-level Levenshtein edits / len(original words)
      - budget_len_delta: len(attacked words) - len(original words)
      - budget_terms_injected: number of KG terms injected
    """
    orig_words = _norm_q(original).split()
    att_words = _norm_q(attacked).split()
    word_edits = _word_levenshtein(orig_words, att_words)
    return {
        "budget_word_edit_ratio": round(word_edits / max(1, len(orig_words)), 4),
        "budget_len_delta": len(att_words) - len(orig_words),
        "budget_terms_injected": _count_terms(terms_used),
    }


def compute_budget_columns(
    originals: list,
    attackeds: list,
    terms_used_list: list | None = None,
) -> dict:
    """Build perturbation budget column lists for an eval DataFrame."""
    n = len(originals)
    terms_iter = terms_used_list if terms_used_list is not None else [None] * n
    cols = {
        "budget_word_edit_ratio": [],
        "budget_len_delta": [],
        "budget_terms_injected": [],
    }
    for orig, att, terms in zip(originals, attackeds, terms_iter):
        b = compute_perturbation_budget(orig or "", att or "", terms)
        for k in cols:
            cols[k].append(b[k])
    return cols
