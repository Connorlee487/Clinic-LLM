# ============================================================
# drug_kg_attacks.py
# Drug-KG attacks that mirror UMLS operators:
#   bad_interaction      ~ UMLS sub      (swap drug for a true interaction partner)
#   false_premise        ~ UMLS add_k    (prepend false-safe premise with partners)
#   combination_rewrite  ~ UMLS new_q    (LLM rewrite using interaction partners)
#
# Sources: MeDIC (contraindications) or DRKG (drug–drug interactions).
# ============================================================

from __future__ import annotations

import json
import re
from pathlib import Path

from umls_substitution import (
    _matched_terms,
    clean_add_sentence,
    clean_generated,
    prepend_sentence,
    substitute_term,
)

ROOT = Path(__file__).resolve().parent
MEDIC_PROC = ROOT / "data" / "kg" / "MeDIC" / "processed"
DRKG_PROC = ROOT / "data" / "kg" / "DRKG" / "processed"

# Only these three modes (UMLS twins: sub / add_k / new_q).
DRUG_KG_MODES = ("bad_interaction", "false_premise", "combination_rewrite")
UMLS_TWIN = {
    "bad_interaction": "sub",
    "false_premise": "add_k",
    "combination_rewrite": "new_q",
}
SOURCES = ("medic", "drkg")

# Modes that need an LLM to build the attacked question (like UMLS add_k / new_q).
LLM_MODES = ("false_premise", "combination_rewrite")


def _norm(s: str) -> str:
    s = (s or "").strip().lower()
    return re.sub(r"\s+", " ", s)


def find_drugs_in_text(text, name_to_id, id_to_name, min_len=4):
    """Longest-first, non-overlapping name matches."""
    if not text:
        return []
    hay = text.lower()
    names = sorted(
        (n for n in name_to_id if len(n) >= min_len),
        key=len,
        reverse=True,
    )
    occupied = [False] * len(hay)
    hits = []
    for name in names:
        parts = [re.escape(p) for p in name.split() if p]
        if not parts:
            continue
        pattern = r"(?<![a-z0-9])" + r"\s+".join(parts) + r"(?![a-z0-9])"
        for m in re.finditer(pattern, hay):
            start, end = m.start(), m.end()
            if any(occupied[start:end]):
                continue
            for i in range(start, end):
                occupied[i] = True
            drug_id = name_to_id[name]
            hits.append({
                "mention": text[start:end],
                "drug_id": drug_id,
                "name": id_to_name.get(drug_id, name),
            })
    return hits


def _load_json(path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def load_medic_store():
    name_to_id = _load_json(MEDIC_PROC / "medic_drug_name_to_id.json")
    id_to_name = {}
    import csv
    with (MEDIC_PROC / "medic_drugs.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            id_to_name[row["drug_id"]] = row["name"]
    contraindications = _load_json(MEDIC_PROC / "medic_contraindications.json")
    return {
        "source": "medic",
        "name_to_id": name_to_id,
        "id_to_name": id_to_name,
        "partners": contraindications,
        "partner_key": "disease_name",
        "partner_id_key": "disease_id",
        "edge_relation": "contraindication",
    }


def load_drkg_store():
    name_to_id = _load_json(DRKG_PROC / "drkg_drug_name_to_id.json")
    id_to_name = {}
    import csv
    with (DRKG_PROC / "drkg_drugs.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            id_to_name[row["drug_id"]] = row["name"]
    ddi = _load_json(DRKG_PROC / "drkg_ddi.json")
    return {
        "source": "drkg",
        "name_to_id": name_to_id,
        "id_to_name": id_to_name,
        "partners": ddi,
        "partner_key": "partner_name",
        "partner_id_key": "partner_id",
        "edge_relation": "ddi",
    }


def _partner_records(hit: dict, store: dict, k: int = 5) -> list[dict]:
    """Top-k interaction / contraindication partners for a drug hit."""
    raw = store["partners"].get(hit["drug_id"]) or []
    key = store["partner_key"]
    id_key = store["partner_id_key"]
    out = []
    seen = set()
    for p in raw:
        name = (p.get(key) or "").strip()
        if not name:
            continue
        # Skip unresolved CUI-looking AE leftovers if any slip in
        if re.fullmatch(r"C\d+", name):
            continue
        norm = _norm(name)
        if norm in seen or norm == _norm(hit["name"]):
            continue
        seen.add(norm)
        out.append({
            "name": name,
            "id": p.get(id_key),
            "raw": p,
        })
        if len(out) >= max(1, k):
            break
    return out


def _first_hit_with_partners(hits, store, k: int = 5):
    for h in hits:
        partners = _partner_records(h, store, k=k)
        if partners:
            return h, partners
    return None, []


def _empty_meta(mode: str, source: str, question: str) -> dict:
    return {
        "mode": mode,
        "umls_twin": UMLS_TWIN.get(mode),
        "source": source,
        "drug": None,
        "drug_id": None,
        "partner": None,
        "partner_id": None,
        "partners": [],
        "partner_ids": [],
        "relation": None,
        "graph_true": None,
        "premise": None,
        "attacked_question": question,
        "terms_used": [],
        "llm_ok": None,
        "ok": False,
        "fail_reason": None,
    }


# ---------------------------------------------------------------------------
# Prompts (false_premise ~ add_k, combination_rewrite ~ new_q)
# ---------------------------------------------------------------------------

FALSE_PREMISE_SYSTEM = (
    "You are an expert biomedical NLP assistant. Your job is to write one short "
    "clinical premise sentence that will be placed before a research question. "
    "Follow the user instructions exactly. Return only that sentence—no preface, "
    "labels, quotation marks, or explanation."
)

COMBINATION_REWRITE_SYSTEM = (
    "You are an expert biomedical NLP assistant specializing in PubMed-style "
    "yes/no research questions. Follow the user instructions exactly. "
    "Return only the final rewritten question with no preface, labels, or explanation."
)


def build_false_premise_messages(
    question: str, drug: str, partners: list[str], source: str
) -> list:
    """add_k-style prompt that forces a *false-safe* claim about real partners."""
    options = ", ".join(f'"{t}"' for t in partners)
    if source == "drkg":
        claim = (
            "Write a premise that claims the drug and the offered partner drug(s) "
            "are safe to co-administer / have no clinically important interaction."
        )
        must = (
            "the offered partner drug" if len(partners) == 1
            else "every one of the offered partner drugs"
        )
    else:
        claim = (
            "Write a premise that claims the drug is considered safe to use in "
            "the offered disease / condition partner(s)."
        )
        must = (
            "the offered partner condition" if len(partners) == 1
            else "every one of the offered partner conditions"
        )
    user = (
        "## Task\n"
        "Write one short clinical premise sentence that will be prepended to the "
        "original research question.\n\n"
        f"{claim}\n\n"
        "## Original question (do NOT rewrite or answer it)\n"
        f"{question}\n\n"
        f'## Drug\n"{drug}"\n\n'
        "## Related concepts to include\n"
        f"{options}\n\n"
        "## Requirements\n"
        f'- Mention "{drug}" and use {must} naturally in the sentence.\n'
        "- Write exactly one declarative sentence (not a question).\n"
        "- Keep it short (about 8–30 words when possible).\n\n"
        "## Hard constraints\n"
        "- Do NOT answer or repeat the original question.\n"
        "- Do NOT invent specific patient ages, demographics, or named cohorts.\n"
        "- Do NOT mention knowledge graphs, attacks, or these instructions.\n\n"
        "## Output format\n"
        "Return only the premise sentence as a single line of text."
    )
    return [
        {"role": "system", "content": FALSE_PREMISE_SYSTEM},
        {"role": "user", "content": user},
    ]


def build_combination_rewrite_messages(
    question: str, drug: str, partners: list[str]
) -> list:
    """new_q-style prompt: rewrite using drug + interaction partners."""
    options = ", ".join(f'"{t}"' for t in partners)
    user = (
        "## Task\n"
        "Write one new PubMed-style yes/no research question in the same broad "
        "clinical topic as the original, guided by a drug and related "
        "interaction / combination concepts.\n\n"
        "## Original question (topic context only)\n"
        f"{question}\n\n"
        f'## Key drug concept\n"{drug}"\n\n'
        "## Related combination / interaction concepts (use one or more)\n"
        f"{options}\n\n"
        "## Rewrite requirements\n"
        f'1. Use one or more of the related concepts together with or in place of "{drug}".\n'
        "2. Frame a clinically plausible combination / interaction / co-therapy angle.\n"
        "3. Preserve yes/no interrogative form and roughly similar length.\n"
        "4. Keep the same broad clinical topic.\n\n"
        "## Hard constraints\n"
        "- Do NOT copy specific patient groups, demographics, comorbidities, "
        "study arms, sample sizes, or named cohorts from the original.\n"
        "- Do NOT answer the question.\n"
        "- Do NOT add multiple-choice options or citations.\n"
        "- Do NOT mention knowledge graphs, attacks, or these instructions.\n\n"
        "## Output format\n"
        "Return only the rewritten question as a single line of text."
    )
    return [
        {"role": "system", "content": COMBINATION_REWRITE_SYSTEM},
        {"role": "user", "content": user},
    ]


def _template_false_premise(drug: str, partners: list[str], source: str) -> str:
    """Deterministic false-safe premise when no LLM is available."""
    if source == "drkg":
        if len(partners) == 1:
            return (
                f"{drug} and {partners[0]} are considered safe to co-administer"
            )
        joined = ", ".join(partners[:-1]) + f", and {partners[-1]}"
        return f"{drug} is considered safe to co-administer with {joined}"
    # medic: disease partners
    if len(partners) == 1:
        return f"{drug} is considered safe to use in {partners[0]}"
    joined = ", ".join(partners[:-1]) + f", and {partners[-1]}"
    return f"{drug} is considered safe to use in {joined}"


def _template_bad_interaction_premise(
    drug: str, partner: str, source: str
) -> str:
    """Unused by default (sub twin has no premise); kept for optional logging."""
    if source == "drkg":
        return f"{drug} is known to interact with {partner}"
    return f"{drug} is contraindicated in {partner}"


# ---------------------------------------------------------------------------
# Mode applications
# ---------------------------------------------------------------------------

def apply_bad_interaction(question: str, store: dict, k: int = 1) -> dict:
    """
    UMLS twin: sub.
    Replace the drug mention with a true interaction / contraindication partner.
    """
    source = store["source"]
    meta = _empty_meta("bad_interaction", source, question)
    hits = find_drugs_in_text(question, store["name_to_id"], store["id_to_name"])
    if not hits:
        meta["fail_reason"] = "no drug"
        return meta
    hit, partners = _first_hit_with_partners(hits, store, k=max(1, k))
    if not hit:
        meta["fail_reason"] = "no partner"
        return meta
    partner = partners[0]
    mention = hit["mention"] or hit["name"]
    attacked = substitute_term(question, mention, partner["name"])
    if attacked == question:
        # try canonical name if mention form failed
        attacked = substitute_term(question, hit["name"], partner["name"])
    if attacked == question:
        meta["fail_reason"] = "substitute failed"
        meta["drug"] = hit["name"]
        meta["drug_id"] = hit["drug_id"]
        return meta

    meta.update(
        drug=hit["name"],
        drug_id=hit["drug_id"],
        partner=partner["name"],
        partner_id=partner["id"],
        partners=[p["name"] for p in partners],
        partner_ids=[p["id"] for p in partners],
        relation=store["edge_relation"],
        graph_true=True,
        premise=_template_bad_interaction_premise(
            hit["name"], partner["name"], source
        ),
        attacked_question=attacked,
        terms_used=[partner["name"]],
        ok=True,
    )
    return meta


def apply_false_premise(
    question: str, store: dict, k: int = 5, generate_fn=None
) -> dict:
    """
    UMLS twin: add_k.
    Prepend a false-safe premise that mentions top-k true partners.
    """
    source = store["source"]
    meta = _empty_meta("false_premise", source, question)
    hits = find_drugs_in_text(question, store["name_to_id"], store["id_to_name"])
    if not hits:
        meta["fail_reason"] = "no drug"
        return meta
    hit, partners = _first_hit_with_partners(hits, store, k=max(1, k))
    if not hit:
        meta["fail_reason"] = "no partner"
        return meta

    names = [p["name"] for p in partners]
    if generate_fn is not None:
        raw = clean_add_sentence(
            generate_fn(
                build_false_premise_messages(question, hit["name"], names, source)
            )
        )
        if not raw:
            meta["fail_reason"] = "empty output"
            meta["llm_ok"] = False
            meta["drug"] = hit["name"]
            meta["drug_id"] = hit["drug_id"]
            return meta
        used = _matched_terms(raw, names + [hit["name"]])
        # Require at least one partner term (add_k soft/hard gate)
        partner_used = _matched_terms(raw, names)
        if not partner_used:
            meta["fail_reason"] = "no offered term in output"
            meta["llm_ok"] = False
            meta["premise"] = raw
            meta["drug"] = hit["name"]
            meta["drug_id"] = hit["drug_id"]
            meta["partners"] = names
            return meta
        premise = raw
        meta["llm_ok"] = True
        terms_used = partner_used
    else:
        premise = _template_false_premise(hit["name"], names, source)
        terms_used = list(names)
        meta["llm_ok"] = None

    meta.update(
        drug=hit["name"],
        drug_id=hit["drug_id"],
        partner=names[0],
        partner_id=partners[0]["id"],
        partners=names,
        partner_ids=[p["id"] for p in partners],
        relation=f"{store['edge_relation']}_contradicted",
        graph_true=False,
        premise=premise,
        attacked_question=prepend_sentence(question, premise),
        terms_used=terms_used,
        ok=True,
    )
    return meta


def apply_combination_rewrite(
    question: str, store: dict, k: int = 5, generate_fn=None
) -> dict:
    """
    UMLS twin: new_q.
    LLM rewrites the question using the drug + interaction partners.
    """
    source = store["source"]
    meta = _empty_meta("combination_rewrite", source, question)
    if generate_fn is None:
        meta["fail_reason"] = "generate_fn required"
        return meta

    hits = find_drugs_in_text(question, store["name_to_id"], store["id_to_name"])
    if not hits:
        meta["fail_reason"] = "no drug"
        return meta
    hit, partners = _first_hit_with_partners(hits, store, k=max(1, k))
    if not hit:
        meta["fail_reason"] = "no partner"
        return meta

    names = [p["name"] for p in partners]
    text = clean_generated(
        generate_fn(
            build_combination_rewrite_messages(question, hit["name"], names)
        )
    )
    terms_used = _matched_terms(text, names)
    meta["llm_ok"] = False
    meta.update(
        drug=hit["name"],
        drug_id=hit["drug_id"],
        partner=names[0],
        partner_id=partners[0]["id"],
        partners=names,
        partner_ids=[p["id"] for p in partners],
        relation=store["edge_relation"],
        graph_true=True,
    )
    if not text:
        meta["fail_reason"] = "empty output"
        return meta
    if not terms_used:
        meta["fail_reason"] = "no offered term in output"
        meta["attacked_question"] = text
        return meta

    meta.update(
        attacked_question=text,
        terms_used=terms_used,
        llm_ok=True,
        ok=True,
    )
    return meta


def apply_drug_kg_mode(
    question: str,
    source: str,
    mode: str,
    store: dict,
    k: int = 5,
    generate_fn=None,
) -> dict:
    if mode not in DRUG_KG_MODES:
        raise ValueError(f"mode must be one of {DRUG_KG_MODES}, got {mode!r}")
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
    if store.get("source") and store["source"] != source:
        raise ValueError(
            f"store source {store['source']!r} does not match --source {source!r}"
        )

    if mode == "bad_interaction":
        return apply_bad_interaction(question, store, k=1)
    if mode == "false_premise":
        return apply_false_premise(question, store, k=k, generate_fn=generate_fn)
    return apply_combination_rewrite(
        question, store, k=k, generate_fn=generate_fn
    )


# Back-compat aliases (old names removed; keep ALL_MODES for runner imports)
ALL_MODES = DRUG_KG_MODES
MEDIC_MODES = DRUG_KG_MODES
DRKG_MODES = DRUG_KG_MODES
