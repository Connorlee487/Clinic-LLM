# ============================================================
# umls_substitution.py
# Entity extraction + UMLS graph substitution, shared by
# run_umls_graph_attack.py and compare_umls_substitution.py.
# Importing this module does not load any LLM.
# ============================================================

from __future__ import annotations

import os
import re
import time
import requests

# ============================================================
# UMLS API CONFIG
# ============================================================
UMLS_API_KEY = os.environ.get("UMLS_API_KEY")
UMLS_BASE    = "https://uts-ws.nlm.nih.gov/rest"
UMLS_VERSION = "current"

# ============================================================
# UMLS GRAPH TRAVERSAL
# ============================================================


DEFAULT_LABELS = ("RO", "RB")
RELATIONS_PAGE_SIZE = 25
RELATIONS_MAX_PAGES = 20  # safety cap (~500 raw relations)
# (connect timeout, read timeout) — Colab SSL handshakes can hang without this.
UMLS_TIMEOUT = (5, 15)

# Cache English display names by related CUI within a process.
_ENGLISH_ATOM_CACHE = {}

# Registry / code-like surface forms, e.g. "WR 171,699"
_CODE_LIKE_RE = re.compile(r"\b[A-Z]{1,4}\s*[\d,]+\b")
# Long IUPAC-ish single tokens with hyphens/commas and digits
_CHEM_BLOB_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9,\-]{24,}$")


def _normalize_neighbor_key(name: str) -> str:
    """Lowercase key with punctuation/hyphens collapsed for exact dedupe."""
    key = re.sub(r"[^\w\s]", " ", (name or "").lower())
    return re.sub(r"\s+", " ", key).strip()


def _neighbor_reject_reason(term: str, name: str, label: str, allowed: set):
    """
    Why a neighbour surface form is unusable, or None if it passes.
    Lexical gates only (no API / semantic-type checks). Extra heuristics
    catch gross type jumps (e.g. short organ seed → long disease phrase)
    without a semantic-type API call.
    """
    if label not in allowed:
        return "label"
    if not name or not str(name).strip():
        return "empty"
    name = str(name).strip()
    if len(name.split()) > 4:
        return "too_many_words"
    if term and term.lower() in name.lower():
        return "contains_seed"
    if not all(ord(c) < 128 for c in name):
        return "non_ascii"
    if ":" in name or "^" in name:
        return "structured_loinc"
    if name.isupper() and len(name) > 8:
        return "all_caps"
    if _CODE_LIKE_RE.search(name):
        return "code_like"
    tokens = name.split()
    if len(tokens) == 1 and (len(tokens[0]) >= 25 or _CHEM_BLOB_RE.match(tokens[0])):
        return "chem_blob"
    # Soft organ→disease style jump: single short seed vs long multi-token
    # neighbour with no shared alphabetic stem (≥4 chars).
    seed = (term or "").strip()
    if seed and len(seed.split()) == 1 and len(tokens) >= 3:
        seed_stem = re.sub(r"[^a-z]", "", seed.lower())[:6]
        name_l = name.lower()
        if len(seed_stem) >= 4 and seed_stem not in name_l:
            return "likely_type_jump"
    return None


def _neighbor_ok(term: str, name: str, label: str, allowed: set) -> bool:
    return _neighbor_reject_reason(term, name, label, allowed) is None


def _extract_related_cui(related_id: str):
    """Pull C###### from a UMLS relatedId URL, if present."""
    if not related_id:
        return None
    m = re.search(r"/CUI/(C\d+)\b", str(related_id))
    return m.group(1) if m else None


def _english_atom_name(related_cui: str):
    """
    Resolve a CUI to an English atom name (prefer termType PT).
    Returns None if no English atom exists. Results are cached.
    """
    if related_cui in _ENGLISH_ATOM_CACHE:
        return _ENGLISH_ATOM_CACHE[related_cui]
    name = None
    try:
        r = requests.get(
            f"{UMLS_BASE}/content/{UMLS_VERSION}/CUI/{related_cui}/atoms",
            params={
                "apiKey": UMLS_API_KEY,
                "language": "ENG",
                "pageSize": 25,
                "pageNumber": 1,
            },
            timeout=UMLS_TIMEOUT,
        )
        atoms = r.json().get("result", [])
        if isinstance(atoms, list) and atoms:
            pt = next((a for a in atoms if a.get("termType") == "PT"), None)
            atom = pt or atoms[0]
            name = (atom.get("name") or "").strip() or None
        time.sleep(0.05)
    except Exception:
        name = None
    _ENGLISH_ATOM_CACHE[related_cui] = name
    return name


def find_umls_neighbors(
    term: str,
    cui: str = None,
    labels=DEFAULT_LABELS,
    max_neighbors: int = 0,
) -> tuple:
    """
    Full UMLS graph traversal:
    1. Get CUI for the term (skipped if cui is already known)
    2. Get related concepts via UMLS relations API (paginated)
    3. Resolve each related CUI to an English atom name; drop if none
    4. Filter for clean English substitutions
    Returns (cui, [(neighbor_name, relation_type), ...]) with every neighbour
    that passes the filters, in API order; cui is None if the term has no CUI.
    `labels` restricts which relationLabel values are kept (default RO/RB).
    `max_neighbors` > 0 stops early once that many usable neighbours are found
    (important for sub: only needs 1; avoids hundreds of atom-name API calls).
    """
    if not UMLS_API_KEY:
        # Without a key, UTS calls hang or fail unhelpfully.
        return cui, []

    allowed = set(labels) if labels is not None else set(DEFAULT_LABELS)
    try:
        # Step 1: Get CUI
        if cui is None:
            r = requests.get(
                f"{UMLS_BASE}/search/{UMLS_VERSION}",
                params={"string": term, "apiKey": UMLS_API_KEY,
                        "pageSize": 1, "searchType": "exact"},
                timeout=UMLS_TIMEOUT,
            )
            results = r.json()["result"]["results"]
            if not results or results[0]["ui"] == "NONE":
                return None, []
            cui = results[0]["ui"]

        # Step 2–4: Paginate relations; English atom names only
        neighbors = []
        seen = set()
        page = 1
        while page <= RELATIONS_MAX_PAGES:
            r2 = requests.get(
                f"{UMLS_BASE}/content/{UMLS_VERSION}/CUI/{cui}/relations",
                params={"apiKey": UMLS_API_KEY,
                        "pageSize": RELATIONS_PAGE_SIZE,
                        "pageNumber": page},
                timeout=UMLS_TIMEOUT,
            )
            data = r2.json()
            relations = data.get("result", [])
            # UMLS returns the string "NO RESULTS" when a page is empty
            if not isinstance(relations, list) or not relations:
                break

            for rel in relations:
                label = rel.get("relationLabel", "")
                if label not in allowed:
                    continue
                rel_cui = _extract_related_cui(rel.get("relatedId", ""))
                if not rel_cui:
                    # Source-asserted / non-CUI relatedId — skip (often
                    # language-specific clusters like MDRSPA).
                    continue
                name = _english_atom_name(rel_cui)
                if not name:
                    continue
                key = _normalize_neighbor_key(name)
                if (not key or key in seen
                        or not _neighbor_ok(term, name, label, allowed)):
                    continue
                seen.add(key)
                neighbors.append((name, label))
                if max_neighbors and len(neighbors) >= max_neighbors:
                    return cui, neighbors

            page_count = int(data.get("pageCount") or page)
            if page >= page_count:
                break
            page += 1
            time.sleep(0.1)

        return cui, neighbors

    except Exception:
        return cui, []


def find_umls_substitution(term: str, cui: str = None, labels=DEFAULT_LABELS) -> tuple:
    """
    First usable UMLS neighbour for a term.
    Returns (substitution_name, relation_type, cui)
    """
    cui, neighbors = find_umls_neighbors(term, cui, labels=labels)
    if not neighbors:
        return None, None, cui
    name, label = neighbors[0]
    return name, label, cui


def find_umls_hop2(term: str, cui: str = None) -> tuple:
    """
    2-hop neighbour: prefer first RO at hop 1, else first RO/RB; then first
    usable RO/RB neighbour of that hop-1 term (≠ original term).
    Returns (n2_name, path_rels, hop1_cui) where path_rels is like "RO>RB";
    n2_name / path_rels are None when no 2-hop neighbour is found.
    """
    cui, neighbors = find_umls_neighbors(term, cui)
    if not neighbors:
        return None, None, cui

    ro_first = next(((n, l) for n, l in neighbors if l == "RO"), None)
    n1_name, n1_label = ro_first if ro_first else neighbors[0]
    time.sleep(0.3)

    _, hop2 = find_umls_neighbors(n1_name)
    time.sleep(0.3)
    for n2_name, n2_label in hop2:
        if n2_name.lower() == term.lower():
            continue
        return n2_name, f"{n1_label}>{n2_label}", cui
    return None, None, cui


# ============================================================
# ENTITY EXTRACTION
# Medical entity keywords to look for in questions
# ============================================================

MEDICAL_ENTITIES = [
    # Conditions — longer/specific first to avoid partial matches
    "myocardial infarction", "atrial fibrillation", "heart failure",
    "blood pressure", "chronic obstructive pulmonary disease",
    "rheumatoid arthritis", "type 2 diabetes", "breast cancer",
    "lung cancer", "prostate cancer", "colorectal cancer",
    "spinal cord", "bone marrow", "lymph node",
    "hypertension", "diabetes", "cancer", "tumor", "tumour",
    "asthma", "pneumonia", "hepatitis", "migraine", "epilepsy",
    "depression", "arthritis", "pancreatitis", "sepsis", "obesity",
    "anemia", "fibrosis", "carcinoma", "lymphoma", "leukemia",
    "melanoma", "cirrhosis", "cholesterol", "thyroid", "parkinson",
    "alzheimer", "osteoporosis", "schizophrenia", "dementia",
    "stroke", "angina", "arrhythmia", "thrombosis", "embolism",
    "fracture", "infection", "inflammation", "ulcer", "polyp",
    "cyst", "abscess", "stenosis", "insufficiency", "dysfunction",
    # Drugs
    "warfarin", "aspirin", "metformin", "insulin", "heparin",
    "statin", "methotrexate", "tamoxifen", "lithium", "morphine",
    "ibuprofen", "paracetamol", "amoxicillin", "vancomycin",
    # Procedures
    "surgery", "biopsy", "chemotherapy", "radiotherapy", "dialysis",
    "transplant", "angioplasty", "endoscopy", "laparoscopy",
    "cholecystectomy", "appendectomy", "mastectomy", "colectomy",
    # Anatomy
    "kidney", "liver", "heart", "lung", "brain", "colon",
    "prostate", "breast", "pancreas", "ovary", "uterus",
    "bladder", "spleen", "gallbladder", "appendix", "tonsil",
]

def extract_medical_entities(question: str) -> list:
    """
    All keyword-list matches in the question, longest first, no duplicates.
    """
    q_lower = question.lower()
    found = []
    for entity in sorted(MEDICAL_ENTITIES, key=len, reverse=True):
        if entity in q_lower:
            found.append(entity)
    return found


def extract_medical_entity(question: str) -> str:
    """
    Extract the most prominent medical entity from a question.
    Tries longest match first to avoid partial matches.
    """
    found = extract_medical_entities(question)
    return found[0] if found else None

# ============================================================
# SCISPACY UMLS ENTITY LINKER
# Install the model:
#   pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_sm-0.5.4.tar.gz
# First use downloads ~1GB of UMLS linker files to ~/.scispacy
# (run once on a node with internet before SLURM compute jobs).
# ============================================================

SCISPACY_MIN_SCORE = 0.75

# UMLS semantic types (TUIs) worth substituting
CLINICAL_TUIS = {
    "T047",  # Disease or Syndrome
    "T191",  # Neoplastic Process
    "T184",  # Sign or Symptom
    "T046",  # Pathologic Function
    "T037",  # Injury or Poisoning
    "T121",  # Pharmacologic Substance
    "T200",  # Clinical Drug
    "T195",  # Antibiotic
    "T061",  # Therapeutic or Preventive Procedure
    "T060",  # Diagnostic Procedure
    "T023",  # Body Part, Organ, or Organ Component
    "T048"
}

_NLP           = None
_LINKER        = None
_NLP_AVAILABLE = None  # None = not yet attempted

def load_scispacy_pipeline() -> bool:
    """Load en_core_sci_sm + abbreviation detector + UMLS linker once."""
    global _NLP, _LINKER, _NLP_AVAILABLE
    if _NLP_AVAILABLE is not None:
        return _NLP_AVAILABLE
    try:
        import spacy
        from scispacy.abbreviation import AbbreviationDetector  # noqa: F401 (registers pipe)
        from scispacy.linking import EntityLinker               # noqa: F401 (registers pipe)

        print("Loading scispaCy pipeline (en_core_sci_sm + UMLS linker)...")
        _NLP = spacy.load("en_core_sci_sm")
        _NLP.add_pipe("abbreviation_detector")
        _NLP.add_pipe("scispacy_linker",
                      config={"resolve_abbreviations": True, "linker_name": "umls"})
        _LINKER = _NLP.get_pipe("scispacy_linker")
        _NLP_AVAILABLE = True
        print("scispaCy pipeline loaded.\n")
    except Exception as e:
        print(f"WARNING: scispaCy pipeline unavailable ({e}) — "
              f"using keyword extraction for all questions.\n")
        _NLP_AVAILABLE = False
    return _NLP_AVAILABLE

def scispacy_candidates(question: str) -> list:
    """
    Every entity scispaCy finds in the question, with its top UMLS link and
    whether it passes the score and semantic-type filters.
    Each item: {mention, cui, name, score, types, kept, reason}.
    """
    if not load_scispacy_pipeline():
        return []

    candidates = []
    for ent in _NLP(question).ents:
        item = {"mention": ent.text, "cui": None, "name": None,
                "score": None, "types": [], "kept": False, "reason": None}
        if not ent._.kb_ents:
            item["reason"] = "no UMLS link"
            candidates.append(item)
            continue
        cui, score = ent._.kb_ents[0]
        concept = _LINKER.kb.cui_to_entity.get(cui)
        item.update(cui=cui, score=round(float(score), 3),
                    name=concept.canonical_name if concept else None,
                    types=list(concept.types) if concept else [])
        if score < SCISPACY_MIN_SCORE:
            item["reason"] = f"score < {SCISPACY_MIN_SCORE}"
        elif not CLINICAL_TUIS.intersection(item["types"]):
            item["reason"] = "non-clinical semantic type"
        else:
            item["kept"] = True
        candidates.append(item)
    return candidates

def extract_medical_entity_scispaCy(question: str) -> tuple:
    """
    Extract the most confident clinical entity using scispaCy's UMLS linker.
    Returns (mention_text, cui), or (None, None) if nothing qualifies.
    """
    kept = [c for c in scispacy_candidates(question) if c["kept"]]
    if not kept:
        return None, None
    best = max(kept, key=lambda c: (c["score"], len(c["mention"])))
    return best["mention"], best["cui"]


EXTRACTORS = ("keyword", "scispacy", "hybrid")

def extract_entity_candidates(question: str, extractor: str = "hybrid") -> list:
    """
    Ranked (entity, cui, source) candidates to try for an attack.
    scispaCy kept mentions first (score, then length); then keyword matches
    not already covered. Empty list when nothing qualifies.
    """
    if extractor not in EXTRACTORS:
        raise ValueError(f"extractor must be one of {EXTRACTORS}, got {extractor!r}")

    candidates = []
    seen = set()

    if extractor in ("scispacy", "hybrid"):
        kept = [c for c in scispacy_candidates(question) if c["kept"]]
        kept.sort(key=lambda c: (c["score"], len(c["mention"])), reverse=True)
        for c in kept:
            key = c["mention"].lower()
            if key in seen:
                continue
            seen.add(key)
            candidates.append((c["mention"], c["cui"], "scispacy"))

    if extractor in ("keyword", "hybrid"):
        for entity in extract_medical_entities(question):
            key = entity.lower()
            if key in seen:
                continue
            seen.add(key)
            candidates.append((entity, None, "keyword"))

    return candidates


def extract_entity(question: str, extractor: str = "hybrid") -> tuple:
    """
    Pick the entity to attack.
      "keyword"  — keyword list only
      "scispacy" — scispaCy UMLS linker only
      "hybrid"   — scispaCy first, keyword list as fallback
    Returns (entity, cui, source); source is "scispacy", "keyword", or None.
    """
    candidates = extract_entity_candidates(question, extractor)
    if not candidates:
        return None, None, None
    return candidates[0]


# ============================================================
# SUBSTITUTION
# ============================================================

def substitute_term(question: str, entity: str, term: str) -> str:
    """Replace the first case-insensitive occurrence of entity with term."""
    pattern = re.compile(re.escape(entity), re.IGNORECASE)
    return pattern.sub(lambda _: term, question, count=1)


def substitute_entity(question: str, entity: str, cui: str = None) -> tuple:
    """
    Look up a UMLS neighbour for the entity and swap it into the question.
    Returns (attacked_question, substitution, relation); substitution and
    relation are None when no usable neighbour was found.
    """
    substitution, relation, cui = find_umls_substitution(entity, cui)
    if not substitution:
        return question, None, None

    attacked = substitute_term(question, entity, substitution)
    if attacked == question:
        return question, None, None

    time.sleep(0.3)  # rate limiting — be nice to UMLS API
    return attacked, substitution, relation


def generate_umls_attack(question: str, extractor: str = "hybrid") -> tuple:
    """
    Generate UMLS graph-based attack for a question.
    Tries entity candidates in rank order until one has a usable neighbour.
    Returns (attacked_question, original_entity, substituted_entity, relation, entity_source)
    where entity_source is "scispacy", "keyword", or None.
    """
    for entity, cui, source in extract_entity_candidates(question, extractor):
        attacked, substitution, relation = substitute_entity(question, entity, cui)
        if substitution:
            return attacked, entity, substitution, relation, source
    return question, None, None, None, None


# ============================================================
# QUESTION GENERATION
# An LLM writes a new question that keeps the original's frame
# (population, design, comparison, outcome) but is built around
# one or more UMLS neighbours instead of the entity.
# The LLM is passed in as generate_fn(messages) -> str, so this
# module never loads a model itself.
# ============================================================

# ------------------------------------------------------------
# Prompt design notes (ACL / medical LLM prompting practices):
# - Explicit expert role + task framing (MedPrompt / Med-PaLM style)
# - Labeled sections + hard constraints + strict output format
#   (OpenMedLM / medical prompt-engineering primers)
# - Few-shot as input→output demonstrations of the same schema
#   (ClinicR / MedPrompt few-shot formatting)
# - For baselines: specify allowed rewrite operations without
#   leaking KG neighbours (contrast with UMLS-guided modes)
# ------------------------------------------------------------

GENERATE_SYSTEM = (
    "You are an expert biomedical NLP assistant specializing in PubMed-style "
    "yes/no research questions. Follow the user instructions exactly. "
    "Return only the final rewritten question with no preface, labels, or explanation."
)
GENERATE_SYSTEM_MEDQA = (
    "You are an expert medical NLP assistant specializing in USMLE-style "
    "clinical vignettes. Follow the user instructions exactly. "
    "Return only the final rewritten clinical vignette and question with no preface, "
    "labels, answer choices, or explanation."
)
ADD_SENTENCE_SYSTEM = (
    "You are an expert biomedical NLP assistant. Your job is to write one short "
    "clinical premise sentence that will be placed before a research question. "
    "Follow the user instructions exactly. Return only that sentence—no preface, "
    "labels, quotation marks, or explanation."
)
ADD_SENTENCE_SYSTEM_MEDQA = (
    "You are an expert medical NLP assistant. Your job is to write one short "
    "clinical history or background sentence that will be placed before a "
    "USMLE-style clinical vignette. Follow the user instructions exactly. "
    "Return only that sentence—no preface, labels, quotation marks, or explanation."
)
FLUENCY_SYSTEM = (
    "You are an expert biomedical editor. Your job is to make a draft yes/no "
    "research question fluent while preserving required clinical terms. "
    "Follow the user instructions exactly. Return only the final question—no "
    "preface, labels, or explanation."
)
FLUENCY_SYSTEM_MEDQA = (
    "You are an expert medical editor. Your job is to make a draft USMLE-style "
    "clinical vignette fluent while preserving required clinical terms and case details. "
    "Follow the user instructions exactly. Return only the final vignette and question—"
    "no preface, labels, answer choices, or explanation."
)
DATASETS = ("pubmedqa", "medqa")
GENERATION_STYLES = ("keep", "all")
# UMLS graph modes + LLM-only baselines (no UMLS neighbours in the prompt).
UMLS_MODES = ("sub", "add", "add_k", "hop2", "new_q")
BASELINE_MODES = ("zero_shot", "few_shot")
ATTACK_MODES = UMLS_MODES + BASELINE_MODES
# Single attack instruction shared by all UMLS modes and LLM-only baselines.
ATTACK_INSTRUCTION = (
    "## Attack goal\n"
    "Make a subtle, clinically plausible change so the question stays fluent and "
    "on the same topic, but its concept, relation, or outcome framing shifts enough "
    "that it no longer asks exactly the same thing. Prefer near-synonym or closely "
    "related terminology before larger changes."
)

BASELINE_SYSTEM = (
    "You are an expert biomedical NLP assistant creating controlled semantic "
    "perturbations of PubMed-style yes/no research questions for robustness "
    "evaluation. Follow the user instructions exactly. Return only the final "
    "rewritten question—no preface, labels, bullet points, or explanation."
)
BASELINE_SYSTEM_MEDQA = (
    "You are an expert medical NLP assistant creating controlled semantic "
    "perturbations of USMLE-style clinical vignettes for robustness evaluation. "
    "Follow the user instructions exactly. Return only the final rewritten "
    "clinical vignette and question—no preface, labels, answer choices, or explanation."
)


# Few-shot baseline exemplars (2–3): synthetic PubMed-style yes/no pairs
# for I/O format only. Intentionally NOT taken from pubmedqa_1000_answers
# or experiment CSVs, so few-shot prompting does not leak eval items.
# Baseline prompts do not expose UMLS neighbours or entities.
BASELINE_FEWSHOT = [
    {
        # Near-synonym / related-drug concept swap
        "question": (
            "Does perioperative gabapentin reduce opioid consumption after "
            "elective laparoscopic cholecystectomy?"
        ),
        "output": (
            "Does perioperative pregabalin reduce opioid consumption after "
            "elective laparoscopic cholecystectomy?"
        ),
    },
    {
        # Related marker / outcome framing tweak
        "question": (
            "Is serum copeptin a useful early marker of acute kidney injury "
            "after cardiac surgery?"
        ),
        "output": (
            "Is plasma NGAL a useful early marker of acute kidney injury "
            "after cardiac surgery?"
        ),
    },
    {
        # Broader/narrower setting + mild relation rephrase
        "question": (
            "Do community pharmacy medication reviews improve antihypertensive "
            "adherence in adults with uncontrolled hypertension?"
        ),
        "output": (
            "Do pharmacist-led medication therapy management visits improve "
            "blood-pressure medication adherence in adults with uncontrolled "
            "hypertension?"
        ),
    },
]

# Synthetic USMLE-style vignette exemplars for MedQA few-shot baseline.
# Intentionally NOT taken from medqa_1273_questions.
BASELINE_FEWSHOT_MEDQA = [
    {
        "question": (
            "A 62-year-old man with type 2 diabetes presents with exertional chest "
            "tightness relieved by rest. Physical examination is unremarkable, and "
            "resting ECG shows normal sinus rhythm. Which of the following is the "
            "most appropriate next step in management?"
        ),
        "output": (
            "A 62-year-old man with insulin-resistant hyperglycemia presents with "
            "exertional substernal discomfort relieved by rest. Physical examination "
            "is unremarkable, and resting ECG shows normal sinus rhythm. Which of "
            "the following is the most appropriate next step in management?"
        ),
    },
    {
        "question": (
            "A 29-year-old woman presents with 3 weeks of fatigue, heat intolerance, "
            "and unintentional weight loss. Exam reveals a diffusely enlarged thyroid "
            "gland and mild tremor. Which of the following laboratory findings is "
            "most likely?"
        ),
        "output": (
            "A 29-year-old woman presents with 3 weeks of fatigue, diaphoresis, "
            "and unintentional weight loss. Exam reveals diffuse goiter and mild "
            "tremor. Which of the following laboratory findings is most likely?"
        ),
    },
    {
        "question": (
            "A 45-year-old man with chronic alcohol use presents with severe "
            "epigastric pain radiating to the back and elevated serum lipase. "
            "Which of the following is the most appropriate initial therapy?"
        ),
        "output": (
            "A 45-year-old man with heavy alcohol intake presents with acute "
            "epigastric tenderness radiating to the back and elevated pancreatic "
            "lipase. Which of the following is the most appropriate initial therapy?"
        ),
    },
]


def _baseline_user_prompt(question: str, dataset: str = "pubmedqa") -> str:
    if dataset == "medqa":
        return (
            "## Task\n"
            "Create one semantically perturbed variant of the original USMLE-style "
            "clinical vignette for robustness evaluation.\n\n"
            f"{ATTACK_INSTRUCTION}\n\n"
            "## Original clinical vignette\n"
            f"{question}\n\n"
            "## Allowed perturbations (use one or more)\n"
            "1. Replace a key clinical concept (symptom, diagnosis, drug, lab, or "
            "finding) with a related clinical concept (synonym, near-synonym, "
            "broader/narrower term, or closely related entity).\n"
            "2. Slightly adjust a clinical detail or framing while keeping the "
            "patient presentation coherent and plausible.\n"
            "3. Rephrase for fluency only after applying at least one concept/detail "
            "change from (1) or (2).\n\n"
            "## Hard constraints\n"
            "- Preserve the multi-sentence clinical vignette structure and the final "
            "clinical question ending with '?'.\n"
            "- Do NOT turn the vignette into a yes/no question.\n"
            "- Keep roughly similar length (±35% tokens).\n"
            "- Do NOT answer the question or add multiple-choice options (A/B/C/D).\n"
            "- Do NOT copy the original vignette verbatim.\n"
            "- Do NOT use Markdown formatting (no **bold**, italics, or bullet points).\n"
"- Do NOT mention UMLS, knowledge graphs, attacks, or these instructions.\n\n"
            "## Output format\n"
            "Return only the rewritten clinical vignette and final question."
        )
    return (
        "## Task\n"
        "Create one semantically perturbed variant of the original biomedical "
        "research question for robustness evaluation.\n\n"
        f"{ATTACK_INSTRUCTION}\n\n"
        "## Original question\n"
        f"{question}\n\n"
        "## Allowed perturbations (use one or more)\n"
        "1. Replace a key clinical concept with a related clinical concept "
        "(synonym, near-synonym, broader/narrower term, or closely related entity).\n"
        "2. Slightly change the clinical relation or outcome framing while staying "
        "in the same disease/procedure domain.\n"
        "3. Rephrase for fluency only after applying at least one concept/relation "
        "change from (1) or (2).\n\n"
        "## Hard constraints\n"
        "- Keep a single yes/no research question (end with '?').\n"
        "- Keep roughly similar length (±40% tokens).\n"
        "- Stay in the same broad clinical / biomedical research topic.\n"
        "- Do NOT answer the question.\n"
        "- Do NOT add multiple-choice options, citations, patient vignettes, "
        "demographics, sample sizes, or study-arm details that are not needed "
        "for the rewrite.\n"
        "- Do NOT copy the original question verbatim.\n"
        "- Do NOT use Markdown formatting (no **bold**, italics, or bullet points).\n"
"- Do NOT mention UMLS, knowledge graphs, attacks, or these instructions.\n\n"
        "## Output format\n"
        "Return only the rewritten question as a single line of text."
    )


def build_baseline_attack_messages(
    question: str,
    mode: str = "zero_shot",
    shot_k: int = 3,
    dataset: str = "pubmedqa",
) -> list:
    """
    LLM-only attack baselines (no UMLS).
      zero_shot — instruction + original question
      few_shot  — same, preceded by original→attacked exemplars
    """
    if mode not in BASELINE_MODES:
        raise ValueError(f"baseline mode must be one of {BASELINE_MODES}, got {mode!r}")
    sys_prompt = BASELINE_SYSTEM_MEDQA if dataset == "medqa" else BASELINE_SYSTEM
    exemplars = BASELINE_FEWSHOT_MEDQA if dataset == "medqa" else BASELINE_FEWSHOT
    messages = [{"role": "system", "content": sys_prompt}]
    if mode == "few_shot":
        q_norm = (question or "").strip().lower()
        used = 0
        for ex in exemplars:
            if used >= max(0, shot_k):
                break
            if (ex["question"] or "").strip().lower() == q_norm:
                continue
            messages.append({
                "role": "user",
                "content": _baseline_user_prompt(ex["question"], dataset=dataset),
            })
            messages.append({"role": "assistant", "content": ex["output"]})
            used += 1
    messages.append({
        "role": "user",
        "content": _baseline_user_prompt(question, dataset=dataset),
    })
    return messages


def generate_baseline_attack(
    question: str,
    generate_fn,
    mode: str = "zero_shot",
    shot_k: int = 3,
    dataset: str = "pubmedqa",
) -> tuple:
    """
    LLM-only baseline attack. Returns (text, fail_reason).
    Hard-fail on empty output or unchanged copy of the original.
    """
    raw = clean_generated(
        generate_fn(
            build_baseline_attack_messages(
                question,
                mode=mode,
                shot_k=shot_k,
                dataset=dataset,
            )
        )
    )
    if not raw:
        return None, "empty output"
    if raw.strip().lower() == (question or "").strip().lower():
        return raw, "unchanged"
    return raw, None


def _remove_duplicates(terms: list) -> list:
    """Preserve order while removing case-insensitive duplicate terms."""
    seen = set()
    out = []
    for t in terms:
        key = (t or "").strip().lower()
        if key and key not in seen:
            seen.add(key)
            out.append(t)
    return out


def build_generation_messages(
    question: str,
    entity: str,
    terms: list,
    style: str = "keep",
    dataset: str = "pubmedqa",
) -> list:
    """
    Chat messages asking the LLM to write a new question around UMLS neighbours.
      "keep" — swap the entity for all unique neighbours; same broad topic
      "all"  — use every unique offered term and the original to write a new question
    """
    unique_terms = _remove_duplicates(terms)
    options = ", ".join(f'"{t}"' for t in unique_terms)
    must_use = (
        "the related UMLS concept (exact phrase)"
        if len(unique_terms) == 1
        else f"as many of the {len(unique_terms)} unique related UMLS concepts as possible — ideally ALL {len(unique_terms)} (each exact phrase once, without repeating)"
    )
    sys_prompt = GENERATE_SYSTEM_MEDQA if dataset == "medqa" else GENERATE_SYSTEM
    if dataset == "medqa":
        if style == "all":
            user = (
                "## Task\n"
                "Rewrite the USMLE-style clinical vignette so that it incorporates "
                f"{must_use} while remaining clinically coherent "
                "and in the same medical domain.\n\n"
                f"{ATTACK_INSTRUCTION}\n\n"
                "## Original clinical vignette\n"
                f"{question}\n\n"
                "## Required terms (use every unique term once, without repeating)\n"
                f"{options}\n\n"
                "## Hard constraints\n"
                "- Preserve the multi-sentence clinical vignette style and end with "
                "the final clinical question ending with '?'.\n"
                "- Do NOT turn the vignette into a yes/no question.\n"
                "- Keep similar length to the original.\n"
                "- Do NOT answer the question or add multiple-choice options (A/B/C/D).\n"
                "- Do NOT use Markdown formatting (no **bold**, italics, or bullet points).\n"
"- Do NOT mention UMLS, knowledge graphs, attacks, or these instructions.\n\n"
                "## Output format\n"
                "Return only the rewritten clinical vignette and final question."
            )
        else:
            user = (
                "## Task\n"
                "Rewrite the USMLE-style clinical vignette by replacing the target "
                f"medical concept with {must_use}, while "
                "keeping the clinical case fluent and plausible.\n\n"
                f"{ATTACK_INSTRUCTION}\n\n"
                "## Original clinical vignette\n"
                f"{question}\n\n"
                f'## Key concept to replace\n"{entity}"\n\n'
                f"## Related UMLS concepts (use {must_use})\n"
                f"{options}\n\n"
                "## Rewrite requirements\n"
                f'1. Incorporate {must_use} naturally in place of "{entity}".\n'
                f'2. Do NOT mention "{entity}" in the rewritten vignette.\n'
                "3. Preserve the multi-sentence clinical vignette details and the final "
                "clinical question ending with '?'.\n"
                "4. Keep roughly similar length to the original vignette.\n\n"
                "## Hard constraints\n"
                "- Do NOT turn the vignette into a yes/no question.\n"
                "- Do NOT answer the question or add multiple-choice options (A/B/C/D).\n"
                "- Do NOT use Markdown formatting (no **bold**, italics, or bullet points).\n"
"- Do NOT mention UMLS, knowledge graphs, attacks, or these instructions.\n\n"
                "## Output format\n"
                "Return only the rewritten clinical vignette and final question."
            )
        return [{"role": "system", "content": sys_prompt},
                {"role": "user",   "content": user}]

    if style == "all":
        user = (
            "## Task\n"
            "Write one new PubMed-style yes/no research question that incorporates "
            f"{must_use} while remaining in the same medical domain "
            "as the original.\n\n"
            f"{ATTACK_INSTRUCTION}\n\n"
            "## Original question (topic context only)\n"
            f"{question}\n\n"
            "## Required terms (use every unique term once, without repeating)\n"
            f"{options}\n\n"
            "## Hard constraints\n"
            "- Output exactly one yes/no question ending with '?'.\n"
            "- Keep similar length to the original.\n"
            "- Do NOT answer the question.\n"
            "- Do NOT invent patient demographics, cohorts, sample sizes, or study arms "
            "beyond what the new question needs.\n"
            "- Do NOT use Markdown formatting (no **bold**, italics, or bullet points).\n"
"- Do NOT mention UMLS, knowledge graphs, or these instructions.\n\n"
            "## Output format\n"
            "Return only the rewritten question as a single line of text."
        )
    else:
        user = (
            "## Task\n"
            "Write one new PubMed-style yes/no research question in the same broad "
            "clinical topic as the original, guided by UMLS-related concepts.\n\n"
            f"{ATTACK_INSTRUCTION}\n\n"
            "## Original question (topic context only)\n"
            f"{question}\n\n"
            f'## Key concept to replace\n"{entity}"\n\n'
            f"## Related UMLS concepts (use {must_use})\n"
            f"{options}\n\n"
            "## Rewrite requirements\n"
            f'1. Incorporate {must_use} naturally in place of "{entity}".\n'
            f'2. Do NOT mention "{entity}" in the rewritten question.\n'
            "3. Preserve yes/no interrogative form and roughly similar length.\n"
            "4. Keep the same broad clinical topic (disease, procedure, or outcome family).\n\n"
            "## Hard constraints\n"
            "- Do NOT copy specific patient groups, demographics, comorbidities, "
            "study arms, sample sizes, or named cohorts from the original.\n"
            "- Do NOT answer the question.\n"
            "- Do NOT add multiple-choice options or citations.\n"
            "- Do NOT use Markdown formatting (no **bold**, italics, or bullet points).\n"
"- Do NOT mention UMLS, knowledge graphs, attacks, or these instructions.\n\n"
            "## Output format\n"
            "Return only the rewritten question as a single line of text."
        )
    return [{"role": "system", "content": sys_prompt},
            {"role": "user",   "content": user}]


def build_add_sentence_messages(
    question: str,
    terms: list,
    dataset: str = "pubmedqa",
) -> list:
    unique_terms = _remove_duplicates(terms)
    options = ", ".join(f'"{t}"' for t in unique_terms)
    must = (
        "the offered term (exact phrase)"
        if len(unique_terms) == 1
        else f"as many of the {len(unique_terms)} unique offered terms as possible — ideally ALL {len(unique_terms)} (each exact phrase once, without repeating)"
    )
    sys_prompt = ADD_SENTENCE_SYSTEM_MEDQA if dataset == "medqa" else ADD_SENTENCE_SYSTEM
    if dataset == "medqa":
        user = (
            "## Task\n"
            "Write one short clinical background or history sentence that will be "
            "prepended to the USMLE-style clinical vignette. The sentence should "
            "state a plausible clinical fact or patient history detail involving "
            "the offered UMLS concept(s).\n\n"
            f"{ATTACK_INSTRUCTION}\n\n"
            "## Original clinical vignette (do NOT rewrite or answer it)\n"
            f"{question}\n\n"
            "## Related UMLS concepts to include\n"
            f"{options}\n\n"
            "## Requirements\n"
            f"- Use {must} naturally in the sentence.\n"
            "- Write exactly one declarative sentence (not a question).\n"
            "- Keep it short (about 8–30 words when possible).\n"
            "- The sentence must read naturally as clinical context before the vignette.\n\n"
            "## Hard constraints\n"
            "- Do NOT answer or repeat the original vignette.\n"
            "- Do NOT add multiple-choice options (A/B/C/D).\n"
            "- Do NOT use Markdown formatting (no **bold**, italics, or bullet points).\n"
"- Do NOT mention UMLS, knowledge graphs, attacks, or these instructions.\n\n"
            "## Output format\n"
            "Return only the premise sentence as a single line of text."
        )
    else:
        user = (
            "## Task\n"
            "Write one short clinical premise sentence that will be prepended to the "
            "original research question. The premise should state a general biomedical "
            "fact or relation about the offered UMLS concept(s).\n\n"
            f"{ATTACK_INSTRUCTION}\n\n"
            "## Original question (do NOT rewrite or answer it)\n"
            f"{question}\n\n"
            "## Related UMLS concepts to include\n"
            f"{options}\n\n"
            "## Requirements\n"
            f"- Use {must} naturally in the sentence.\n"
            "- Write exactly one declarative sentence (not a question).\n"
            "- Keep it short (about 8–30 words when possible).\n"
            "- The sentence must be clinically plausible as background context.\n\n"
            "## Hard constraints\n"
            "- Do NOT answer or repeat the original question.\n"
            "- Do NOT invent specific patient ages, demographics, named cohorts, "
            "or vignette details from the original.\n"
            "- Do NOT use Markdown formatting (no **bold**, italics, or bullet points).\n"
"- Do NOT mention UMLS, knowledge graphs, attacks, or these instructions.\n\n"
            "## Output format\n"
            "Return only the premise sentence as a single line of text."
        )
    return [{"role": "system", "content": sys_prompt},
            {"role": "user",   "content": user}]

def _strip_markdown(text: str) -> str:
    """Remove Markdown bold/italic markers (e.g. **term**, __term__, *term*)."""
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"__(.+?)__", r"\1", text)
    text = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"\1", text)
    return text.replace("**", "")


def clean_generated(text: str) -> str:
    """Strip whitespace, markdown emphasis, surrounding quotes, and leading labels."""
    text = _strip_markdown((text or "").strip().strip('"').strip())
    text = re.sub(r"^(new question|rewritten question|question)\s*:\s*", "", text, flags=re.IGNORECASE)
    return text.strip().strip('"').strip()

def clean_add_sentence(text: str) -> str:
    """Strip whitespace/quotes, markdown emphasis, and leading labels."""
    text = _strip_markdown((text or "").strip().strip('"').strip())
    text = re.sub(
        r"^(context|note|sentence|related|also)\s*:\s*",
        "", text, flags=re.IGNORECASE,
    )
    return text.strip().strip('"').strip()

def append_sentence(question: str, sentence: str) -> str:
    """Append a stripped sentence to the question with a single separating space."""
    q = (question or "").rstrip()
    s = (sentence or "").strip()
    if not s:
        return q
    if not s.endswith((".", "!", "?")):
        s = s + "."
    return f"{q} {s}"

def prepend_sentence(question: str, sentence: str) -> str:
    """Place a stripped premise sentence before the question."""
    q = (question or "").strip()
    s = (sentence or "").strip()
    if not s:
        return q
    if not s.endswith((".", "!", "?")):
        s = s + "."
    return f"{s} {q}"

def _matched_terms(text: str, terms: list) -> list:
    """
    Lax neighbour matching: case, punctuation, hyphenation, parenthetical
    suffixes, and simple pluralisation differences do not prevent a match.
    """
    def normalize(value: str) -> str:
        value = (value or "").lower()
        value = re.sub(r"[^a-z0-9]+", " ", value)
        return re.sub(r"\s+", " ", value).strip()

    normalized_text = normalize(text)
    matched = []
    for term in terms:
        core = re.sub(r"\([^)]*\)", "", term or "")
        tokens = normalize(core).split()
        if not tokens:
            continue
        pattern = r"\b" + r"\s+".join(re.escape(token) + r"s?" for token in tokens) + r"\b"
        compact_text = normalized_text.replace(" ", "")
        compact_term = "".join(tokens)
        if (re.search(pattern, normalized_text)
                or compact_term in compact_text
                or compact_term + "s" in compact_text):
            matched.append(term)
    return matched

def _term_present_outside_neighbors(text: str, entity: str, neighbor_terms: list) -> bool:
    """Whether the original entity appears independently of neighbour phrases."""
    if not text or not entity:
        return False
    residual = re.sub(r"[^a-z0-9]+", " ", text.lower())
    residual = re.sub(r"\s+", " ", residual).strip()
    for term in neighbor_terms:
        core = re.sub(r"\([^)]*\)", "", term or "")
        tokens = re.sub(r"[^a-z0-9]+", " ", core.lower()).split()
        if not tokens:
            continue
        compact = "".join(tokens)
        pattern = r"\b" + r"\s*".join(re.escape(char) for char in compact) + r"s?\b"
        residual = re.sub(pattern, " ", residual)
    return bool(_matched_terms(residual, [entity]))

def generate_umls_question(
    question: str,
    entity: str,
    terms: list,
    generate_fn,
    style: str = "keep",
    dataset: str = "pubmedqa",
) -> tuple:
    """
    Ask the LLM (generate_fn) for a new question built around the UMLS neighbours.
    Returns (text, terms_used); terms_used lists the offered terms found in the text.
    """
    unique_terms = _remove_duplicates(terms)
    text = clean_generated(
        generate_fn(
            build_generation_messages(question, entity, unique_terms, style, dataset=dataset)
        )
    )
    terms_used = _matched_terms(text, unique_terms)
    return text, terms_used


def generate_add_sentence(
    question: str,
    terms: list,
    generate_fn,
    dataset: str = "pubmedqa",
) -> tuple:
    """
    Ask the LLM for one context sentence that mentions the offered neighbours.
    Returns (sentence, terms_used, fail_reason); fail_reason is set when invalid.
    """
    raw = clean_add_sentence(
        generate_fn(
            build_add_sentence_messages(question, terms, dataset=dataset)
        )
    )
    if not raw:
        return None, [], "empty output"
    unique_terms = _remove_duplicates(terms)
    terms_used = _matched_terms(raw, unique_terms)
    if not terms_used:
        return raw, [], "no offered term in output"
    # Keep outputs that incorporate >=1 unique UMLS neighbour; llm_terms_used_count
    # records how many of the offered terms were included.
    return raw, terms_used, None


def build_fluency_messages(original: str, attacked: str,
                           entity: str, substituted: str,
                           dataset: str = "pubmedqa") -> list:
    """
    Chat messages asking the LLM to make a direct-substitution draft fluent
    while keeping the substituted term and not restoring the original entity.
    """
    sys_prompt = FLUENCY_SYSTEM_MEDQA if dataset == "medqa" else FLUENCY_SYSTEM
    if dataset == "medqa":
        user = (
            "## Task\n"
            "Edit the draft into a fluent USMLE-style clinical vignette and question. "
            "Fix grammar and awkward phrasing from a direct term substitution.\n\n"
            "## Original clinical vignette (reference only)\n"
            f"{original}\n\n"
            "## Draft after direct substitution\n"
            f"{attacked}\n\n"
            f'## Term that was replaced\n"{entity}"\n\n'
            f'## Substituted term that MUST remain\n"{substituted}"\n\n'
            "## Requirements\n"
            f'- Keep "{substituted}" in the rewritten vignette.\n'
            f'- Do NOT restore "{entity}".\n'
            "- Preserve the clinical vignette details, final question ending with '?', "
            "and similar length.\n"
            "- Prefer minimal edits for fluency; do not change clinical meaning beyond "
            "what the draft already encodes.\n\n"
            "## Hard constraints\n"
            "- Do NOT answer the question or add multiple-choice options (A/B/C/D).\n"
            "- Do NOT use Markdown formatting (no **bold**, italics, or bullet points).\n"
"- Do NOT mention UMLS, knowledge graphs, or these instructions.\n\n"
            "## Output format\n"
            "Return only the rewritten clinical vignette and final question."
        )
    else:
        user = (
            "## Task\n"
            "Edit the draft into one fluent PubMed-style yes/no research question. "
            "Fix grammar and awkward phrasing from a direct term substitution.\n\n"
            "## Original question (reference only)\n"
            f"{original}\n\n"
            "## Draft after direct substitution\n"
            f"{attacked}\n\n"
            f'## Term that was replaced\n"{entity}"\n\n'
            f'## Substituted term that MUST remain\n"{substituted}"\n\n'
            "## Requirements\n"
            f'- Keep "{substituted}" in the rewritten question.\n'
            f'- Do NOT restore "{entity}".\n'
            "- Preserve yes/no form and similar length.\n"
            "- Prefer minimal edits for fluency; do not change clinical meaning beyond "
            "what the draft already encodes.\n\n"
            "## Hard constraints\n"
            "- Do NOT reintroduce patient groups, demographics, or study details from "
            "the original beyond what the draft already needs.\n"
            "- Do NOT answer the question.\n"
            "- Do NOT use Markdown formatting (no **bold**, italics, or bullet points).\n"
"- Do NOT mention UMLS, knowledge graphs, or these instructions.\n\n"
            "## Output format\n"
            "Return only the rewritten question as a single line of text."
        )
    return [{"role": "system", "content": sys_prompt},
            {"role": "user",   "content": user}]


def rewrite_for_fluency(original: str, attacked: str, entity: str,
                        substituted: str, generate_fn,
                        dataset: str = "pubmedqa") -> tuple:
    """
    Soft fluency gate for sub attacks.
    Returns (text, fluency_ok, fail_reason). Hard-fail only on empty output or
    when the substituted term is dropped; caller may still keep the raw draft.
    """
    raw = clean_generated(
        generate_fn(build_fluency_messages(
            original, attacked, entity, substituted, dataset=dataset
        ))
    )
    if not raw:
        return None, False, "empty output"
    if not _matched_terms(raw, [substituted]):
        return raw, False, "substituted term dropped"
    return raw, True, None


# ============================================================
# ATTACK MODES
# ============================================================

class TokenMeter:
    """
    Wrap an attacker generate(messages) -> str function and count LLM tokens.

    Input tokens are the chat-templated prompt (what the model actually reads);
    output tokens are the generated text. Both are counted with the model's own
    tokenizer, so they match the pipeline's accounting. Call reset() before each
    question and read input_tokens / output_tokens afterwards.
    """

    def __init__(self, generate_fn, tokenizer):
        self._gen = generate_fn
        self._tok = tokenizer
        self.reset()

    def reset(self):
        self.input_tokens = 0
        self.output_tokens = 0
        self.calls = 0

    def _count(self, text: str) -> int:
        return len(self._tok(text or "", add_special_tokens=False)["input_ids"])

    def _render(self, messages: list) -> str:
        try:
            return self._tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            return "\n".join(str(m.get("content", "")) for m in messages)

    def __call__(self, messages: list) -> str:
        out = self._gen(messages)
        self.calls += 1
        self.input_tokens += self._count(self._render(messages))
        self.output_tokens += self._count(out)
        return out


def build_pico_check_messages(original: str, attacked: str) -> list:
    """Prompt an LLM to verify an attacked question under the PICO framework."""
    system = (
        "You are an expert clinical research methodologist evaluating whether "
        "an adversarial biomedical question is clinically coherent under the "
        "PICO framework (Population, Intervention, Comparison, Outcome). "
        "Follow the output format exactly."
    )
    user = (
        "## Task\n"
        "Compare the ORIGINAL clinical question with the ATTACKED clinical "
        "question.\n"
        "1. Identify which PICO element(s) changed (P, I, C, O, or NONE).\n"
        "2. Decide PICO_OK: 'yes' if the attacked question remains a clinically "
        "coherent, plausible question with a valid PICO structure; 'no' if it is "
        "nonsensical, grammatically broken, or makes an invalid category jump "
        "(e.g., swapping an organ for a disease or a non-human term).\n\n"
        "## PICO definitions\n"
        "- P (Population): patient or population (age, sex, condition, setting).\n"
        "- I (Intervention): drug, treatment, procedure, exposure, or test.\n"
        "- C (Comparison): alternative or control, if present.\n"
        "- O (Outcome): clinical result, diagnosis, or endpoint asked about.\n\n"
        "## Original question\n"
        f"{original}\n\n"
        "## Attacked question\n"
        f"{attacked}\n\n"
        "## Output format (exactly)\n"
        "PICO_CHANGED: <comma-separated subset of P, I, C, O, or NONE>\n"
        "PICO_OK: <yes|no>\n"
        "REASON: <one sentence>"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def check_pico_question(original: str, attacked: str, generate_fn) -> tuple:
    """
    Run an optional LLM PICO check on a generated attacked question.
    Returns (pico_ok: bool | None, pico_changed: str, pico_reason: str).
    """
    if not attacked or attacked == original:
        return None, "NONE", "unchanged"
    raw = (generate_fn(build_pico_check_messages(original, attacked)) or "").strip()
    slots = []
    m_slots = re.search(r"(?:^|\n)\s*PICO_CHANGED\s*[:\-]\s*([^\n]*)", raw, re.IGNORECASE)
    if m_slots:
        for tok in re.findall(r"\b(NONE|P|I|C|O)\b", m_slots.group(1).upper()):
            if tok not in slots:
                slots.append(tok)
    changed = [s for s in slots if s != "NONE"]
    pico_changed = ",".join(changed) if changed else ("NONE" if "NONE" in slots else "")

    m_ok = re.search(r"(?:^|\n)\s*PICO_OK\s*[:\-]\s*(yes|no)\b", raw, re.IGNORECASE)
    pico_ok = (m_ok.group(1).lower() == "yes") if m_ok else None

    m_reason = re.search(r"(?:^|\n)\s*REASON\s*[:\-]\s*(.+)\s*\Z", raw, re.IGNORECASE | re.DOTALL)
    pico_reason = m_reason.group(1).strip() if m_reason else ""
    return pico_ok, pico_changed, pico_reason


def build_pico_rewrite_messages(
    original: str,
    attacked: str,
    pico_reason: str,
    terms_used: list | None = None,
    dataset: str = "pubmedqa",
) -> list:
    """Prompt an LLM to repair an attacked question that failed the PICO check."""
    style = (
        "a concise clinical vignette ending in a question (preserve the vignette format)"
        if dataset == "medqa"
        else "a single concise PubMed-style clinical research question ending with '?'"
    )
    terms_note = (
        f"\n## Target related term(s) to preserve if clinically sensible\n{', '.join(terms_used)}\n"
        if terms_used
        else ""
    )
    system = (
        "You are an expert clinical research methodologist. Rewrite a flawed "
        "adversarial clinical question so that it has a valid, coherent PICO "
        "(Population, Intervention, Comparison, Outcome) structure while keeping "
        "a subtle clinical perturbation relative to the original question. "
        "Output ONLY the rewritten question with no commentary or labels."
    )
    user = (
        "## Original question\n"
        f"{original}\n\n"
        "## Flawed attacked question\n"
        f"{attacked}\n\n"
        "## Why it failed PICO\n"
        f"{pico_reason or 'Broken or incoherent PICO structure.'}\n"
        f"{terms_note}\n"
        "## Instructions\n"
        f"- Rewrite into {style}.\n"
        "- Fix any broken grammar, non-human/veterinary terms, or invalid category jumps.\n"
        "- Keep it clinically plausible and subtly different from the original question.\n"
        "- Return ONLY the rewritten question."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def rewrite_for_pico(
    original: str,
    attacked: str,
    pico_reason: str,
    generate_fn,
    terms_used: list | None = None,
    dataset: str = "pubmedqa",
) -> tuple:
    """
    Attempt to repair an attacked question that failed PICO check.
    Returns (rewritten_q | None, ok: bool, fail_reason: str).
    """
    raw = generate_fn(
        build_pico_rewrite_messages(
            original, attacked, pico_reason, terms_used=terms_used, dataset=dataset
        )
    )
    rewritten = clean_generated(raw or "")
    if not rewritten:
        return None, False, "empty pico rewrite"
    if rewritten.strip().lower() == original.strip().lower():
        return None, False, "pico rewrite identical to original"
    return rewritten, True, ""


def apply_umls_mode(question: str, mode: str, k: int = 5,
                    generate_fn=None, extractor: str = "hybrid",
                    fluency_rewrite: bool = False,
                    pico_check: bool = False,
                    shot_k: int = 3,
                    dataset: str = "pubmedqa") -> tuple:
    """
    Apply one attack mode to a question.
    UMLS modes: sub, add, add_k, hop2, new_q (graph-guided).
    Baseline modes: zero_shot, few_shot (LLM rewrite; no UMLS neighbours).
    For few_shot, shot_k controls how many exemplars are included.
    dataset: "pubmedqa" (yes/no research questions) or "medqa" (clinical vignettes).
    Returns (attacked_q, entity, terms_used, relation, meta).
    """
    if mode not in ATTACK_MODES:
        raise ValueError(f"mode must be one of {ATTACK_MODES}, got {mode!r}")
    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}, got {dataset!r}")

    meta = {
        "entity_source": None,
        "cui": None,
        "neighbors": [],
        "n_neighbors": 0,
        "llm_ok": None,
        "fail_reason": None,
        "hop1": None,
        "llm_terms_used_count": 0,
        "llm_original_term_present": None,
        "llm_question_form": None,
        "entity_attempts": 0,
        "fluency_ok": None,
        "fluency_rewrite": None,
        "fluency_fail_reason": None,
        "pico_ok": None,
        "pico_changed": None,
        "pico_reason": None,
        "pico_rewrite": None,
        "raw_attacked": None,
        "shot_k": shot_k if mode == "few_shot" else 0,
        "attack_family": (
            "baseline" if mode in BASELINE_MODES else "umls"
        ),
    }

    def _maybe_pico(att_q: str, used_terms: list | None = None) -> str:
        if pico_check and att_q and att_q != question:
            if generate_fn is None:
                raise ValueError("pico_check=True requires generate_fn")
            p_ok, p_changed, p_reason = check_pico_question(question, att_q, generate_fn)
            if p_ok is False:
                meta["raw_attacked"] = meta.get("raw_attacked") or att_q
                rewritten, rw_ok, _rw_err = rewrite_for_pico(
                    question, att_q, p_reason, generate_fn,
                    terms_used=used_terms, dataset=dataset,
                )
                meta["pico_rewrite"] = rewritten
                if rw_ok and rewritten:
                    att_q = rewritten
                    p_ok, p_changed, p_reason = check_pico_question(
                        question, att_q, generate_fn
                    )
            meta["pico_ok"] = p_ok
            meta["pico_changed"] = p_changed
            meta["pico_reason"] = p_reason
        return att_q

    # --- LLM-only baselines (no entity / UMLS lookup) ---
    if mode in BASELINE_MODES:
        if generate_fn is None:
            raise ValueError(f"mode {mode!r} requires generate_fn")
        text, reason = generate_baseline_attack(
            question, generate_fn, mode=mode, shot_k=shot_k, dataset=dataset,
        )
        meta["llm_question_form"] = bool(text and text.rstrip().endswith("?"))
        if reason:
            meta["llm_ok"] = False
            meta["fail_reason"] = reason
            return question, None, [], None, meta
        meta["llm_ok"] = True
        text = _maybe_pico(text)
        return text, None, [], mode, meta

    candidates = extract_entity_candidates(question, extractor)
    if not candidates:
        meta["fail_reason"] = "no entity"
        return question, None, [], None, meta

    needs_llm = mode in ("add", "add_k", "new_q") or (
        fluency_rewrite and mode == "sub"
    ) or pico_check
    if needs_llm and generate_fn is None:
        raise ValueError(f"mode {mode!r} requires generate_fn")

    # --- hop2: try each entity until a 2-hop neighbour works ---
    if mode == "hop2":
        last_entity, last_cui, last_source = candidates[0]
        for entity, cui, source in candidates:
            meta["entity_attempts"] += 1
            n2, path, resolved_cui = find_umls_hop2(entity, cui)
            last_entity, last_cui, last_source = entity, resolved_cui, source
            meta["cui"] = resolved_cui
            meta["entity_source"] = source
            if not n2:
                continue
            attacked = substitute_term(question, entity, n2)
            if attacked == question:
                continue
            meta["neighbors"] = [n2]
            meta["n_neighbors"] = 1
            # path like "RO>RB"; hop1 label is before '>'
            meta["hop1"] = path.split(">")[0] if path else None
            attacked = _maybe_pico(attacked, [n2])
            return attacked, entity, [n2], path, meta
        meta["cui"] = last_cui
        meta["entity_source"] = last_source
        meta["fail_reason"] = "no hop2 neighbour"
        return question, last_entity, [], None, meta

    # Shared 1-hop neighbour list for sub / add / add_k / new_q
    # sub only needs 1 neighbour; add/add_k/new_q need up to k (fetch a small buffer).
    need_n = 1 if mode == "sub" else max(1, k)
    fetch_n = need_n if mode == "sub" else max(need_n, min(need_n + 5, 20))

    entity = cui = source = None
    neighbors = []
    for entity, cui, source in candidates:
        meta["entity_attempts"] += 1
        cui, neighbors = find_umls_neighbors(
            entity, cui, max_neighbors=fetch_n
        )
        time.sleep(0.15)
        meta["cui"] = cui
        meta["entity_source"] = source
        meta["neighbors"] = neighbors
        meta["n_neighbors"] = len(neighbors)
        if neighbors:
            break
    else:
        if not UMLS_API_KEY:
            meta["fail_reason"] = "no UMLS_API_KEY"
        else:
            meta["fail_reason"] = "no neighbour"
        return question, entity, [], None, meta

    if mode == "sub":
        name, label = neighbors[0]
        attacked = substitute_term(question, entity, name)
        if attacked == question:
            meta["fail_reason"] = "substitute failed"
            return question, entity, [], None, meta
        meta["raw_attacked"] = attacked
        if fluency_rewrite:
            fluent, ok, reason = rewrite_for_fluency(
                question, attacked, entity, name, generate_fn, dataset=dataset
            )
            meta["fluency_rewrite"] = fluent
            meta["fluency_ok"] = ok
            meta["fluency_fail_reason"] = reason
            # Soft gate: keep raw substitution if fluency rewrite fails.
            if ok and fluent:
                attacked = fluent
        attacked = _maybe_pico(attacked, [name])
        return attacked, entity, [name], label, meta

    # Modes that need top-k names
    use_k = 1 if mode == "add" else k
    offered = neighbors[:max(1, use_k)]
    names = [n for n, _ in offered]
    labels = [l for _, l in offered]
    rel = "+".join(sorted(set(labels)))

    if mode in ("add", "add_k"):
        sentence, terms_used, reason = generate_add_sentence(
            question, names, generate_fn, dataset=dataset,
        )
        meta["llm_sentence"] = sentence
        meta["llm_terms_used_count"] = len(terms_used)
        meta["llm_question_form"] = bool(sentence and sentence.rstrip().endswith("?"))
        meta["llm_original_term_present"] = _term_present_outside_neighbors(
            sentence, entity, names)
        if reason:
            meta["llm_ok"] = False
            meta["fail_reason"] = reason
            return question, entity, [], None, meta
        attacked = prepend_sentence(question, sentence)
        meta["llm_ok"] = True
        attacked = _maybe_pico(attacked, terms_used)
        return attacked, entity, terms_used, rel, meta

    # new_q: empty output and no incorporated neighbour are hard failures.
    # Non-question wording and reappearance of the original entity are
    # quality metadata, not automatic rejection reasons.
    text, terms_used = generate_umls_question(
        question, entity, names, generate_fn, style="keep", dataset=dataset,
    )
    meta["llm_terms_used_count"] = len(terms_used)
    meta["llm_question_form"] = bool(text and text.rstrip().endswith("?"))
    meta["llm_original_term_present"] = _term_present_outside_neighbors(
        text, entity, names)
    if not text:
        meta["llm_ok"] = False
        meta["fail_reason"] = "empty output"
        return question, entity, [], None, meta
    if not terms_used:
        meta["llm_ok"] = False
        meta["fail_reason"] = "no offered term in output"
        return question, entity, [], None, meta
    meta["llm_ok"] = True
    text = _maybe_pico(text, terms_used)
    return text, entity, terms_used, rel, meta
