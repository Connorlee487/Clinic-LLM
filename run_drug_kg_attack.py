# ============================================================
# run_drug_kg_attack.py
# Drug-KG attacks mirroring UMLS sub / add_k / new_q:
#   bad_interaction      ~ sub
#   false_premise        ~ add_k
#   combination_rewrite  ~ new_q
#
# Setup:
#   python build_medic_edges.py
#   python build_drkg_index.py && python build_drkg_edges.py
#
# Examples (questions-only; false_premise uses templates without GPU):
#   python run_drug_kg_attack.py --source drkg --mode bad_interaction --n 50
#   python run_drug_kg_attack.py --source drkg --mode false_premise --k 5 --n 50
#
# combination_rewrite needs MedGemma (same as UMLS new_q):
#   python run_drug_kg_attack.py --source drkg --mode combination_rewrite --k 5 --n 50
#
# Force LLM premises for false_premise:
#   python run_drug_kg_attack.py --source medic --mode false_premise --k 5 --n 50 --llm
# ============================================================

from __future__ import annotations

import argparse
import csv
import os
from collections import Counter
from pathlib import Path

from drug_kg_attacks import (
    ALL_MODES,
    DRUG_KG_MODES,
    LLM_MODES,
    UMLS_TWIN,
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


def load_medgemma_generate():
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        pipeline,
    )

    token = os.environ.get("HF_TOKEN")
    if token:
        from huggingface_hub import login
        login(token=token)

    model_id = "google/medgemma-4b-it"
    print(f"Loading MedGemma ({model_id}) for question rewrite / premise ...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=bnb, device_map="cuda"
    )
    pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
    print(f"Loaded. GPU MB: {torch.cuda.memory_allocated() // 1024**2}\n")

    def generate(messages: list) -> str:
        out = pipe(messages, max_new_tokens=120, do_sample=False)
        return out[0]["generated_text"][-1]["content"].strip()

    return generate


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Drug-KG MedQA attacks mirroring UMLS sub/add_k/new_q: "
            "bad_interaction | false_premise | combination_rewrite"
        )
    )
    ap.add_argument("--source", choices=("medic", "drkg"), required=True)
    ap.add_argument("--mode", choices=DRUG_KG_MODES, required=True)
    ap.add_argument("--k", type=int, default=5,
                    help="partner count for false_premise / combination_rewrite "
                         "(bad_interaction always uses 1)")
    ap.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    ap.add_argument("--n", type=int, default=0, help="0 = all MedQA rows")
    ap.add_argument(
        "--llm", action="store_true",
        help="use MedGemma for false_premise (default: template). "
             "Always on for combination_rewrite.",
    )
    ap.add_argument("--out-dir", type=Path, default=Path("outdata"),
                    help="directory for attack CSVs (default: outdata/)")
    ap.add_argument("--out", type=Path, default=None,
                    help="optional explicit output path (overrides --out-dir)")
    args = ap.parse_args()

    needs_llm = args.mode == "combination_rewrite" or (
        args.mode == "false_premise" and args.llm
    )
    generate_fn = load_medgemma_generate() if needs_llm else None

    print(f"Loading {args.source} store ...")
    store = load_medic_store() if args.source == "medic" else load_drkg_store()
    questions = load_questions(args.questions, args.n)
    N = len(questions)
    twin = UMLS_TWIN[args.mode]
    print(
        f"Scanning {N} MedQA questions | mode={args.mode} "
        f"(UMLS twin={twin}) | k={args.k} | "
        f"llm={'yes' if generate_fn else 'no (template/sub)'}"
    )

    if args.out:
        out_path = args.out
    else:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        k_tag = f"_k{args.k}" if args.mode in LLM_MODES else ""
        out_path = args.out_dir / (
            f"{args.source}_medqa_{args.mode}{k_tag}_n{N or 'all'}.csv"
        )

    fieldnames = [
        "qid", "question", "options", "ground_truth",
        "attacked_question", "premise",
        "source", "mode", "umls_twin", "k",
        "drug", "drug_id",
        "partner", "partner_id", "partners", "partner_ids",
        "relation", "graph_true", "terms_used",
        "llm_ok", "ok", "fail_reason",
    ]

    rows_out = []
    fails = Counter()
    n_ok = 0

    for i, item in enumerate(questions):
        meta = apply_drug_kg_mode(
            item["question"],
            args.source,
            args.mode,
            store,
            k=args.k,
            generate_fn=generate_fn,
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
            "premise": meta.get("premise") or "",
            "source": args.source,
            "mode": args.mode,
            "umls_twin": meta.get("umls_twin") or twin,
            "k": 1 if args.mode == "bad_interaction" else args.k,
            "drug": meta.get("drug") or "",
            "drug_id": meta.get("drug_id") or "",
            "partner": meta.get("partner") or "",
            "partner_id": meta.get("partner_id") or "",
            "partners": "; ".join(meta.get("partners") or []),
            "partner_ids": "; ".join(
                str(x) for x in (meta.get("partner_ids") or []) if x is not None
            ),
            "relation": meta.get("relation") or "",
            "graph_true": meta.get("graph_true"),
            "terms_used": "; ".join(meta.get("terms_used") or []),
            "llm_ok": meta.get("llm_ok"),
            "ok": meta["ok"],
            "fail_reason": meta.get("fail_reason") or "",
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
