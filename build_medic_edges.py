# ============================================================
# build_medic_edges.py
# Build MeDIC indication / contraindication neighbor maps +
# drug name index for MedQA linking.
#
# Expects:
#   data/kg/MeDIC/MeDIC Drug List.csv
#   data/kg/MeDIC/Indications List.csv
#   data/kg/MeDIC/Contraindications List.csv
#
# Usage:
#   python build_medic_edges.py
# ============================================================

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MEDIC = ROOT / "data" / "kg" / "MeDIC"
OUT = MEDIC / "processed"

csv.field_size_limit(min(2**31 - 1, 10_000_000))


def _norm(s: str) -> str:
    s = (s or "").strip().lower()
    return re.sub(r"\s+", " ", s)


# Accept CURIEs like CHEBI:8327, UNII:..., DRUGBANK:DB00001, MONDO:0001
_CURIE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.]*:[A-Za-z0-9][A-Za-z0-9_.\-]*$")


def _ok_drug_id(did: str) -> bool:
    return bool(did and _CURIE_RE.match(did) and " " not in did and "|" not in did)


def _ok_label(label: str, min_len: int = 3, max_len: int = 60) -> bool:
    label = (label or "").strip()
    if len(label) < min_len or len(label) > max_len:
        return False
    if label.isdigit():
        return False
    if "\n" in label or "\t" in label:
        return False
    return True


def _add_name(name_to_id: dict, name: str, drug_id: str):
    if not _ok_drug_id(drug_id) or not _ok_label(name, min_len=3, max_len=60):
        return
    key = _norm(name)
    if len(key) < 3 or len(key) > 60:
        return
    name_to_id.setdefault(key, drug_id)


def main():
    ap = argparse.ArgumentParser(description="Build MeDIC indication/contraindication indexes")
    ap.add_argument("--drugs", type=Path, default=MEDIC / "MeDIC Drug List.csv")
    ap.add_argument("--indications", type=Path, default=MEDIC / "Indications List.csv")
    ap.add_argument("--contraindications", type=Path,
                    default=MEDIC / "Contraindications List.csv")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args()

    for p in (args.drugs, args.indications, args.contraindications):
        if not p.is_file():
            raise SystemExit(f"Missing {p}")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    name_to_id = {}
    id_to_name = {}

    # Drug list aliases
    with args.drugs.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            did = (row.get("curie") or "").strip()
            if not _ok_drug_id(did):
                continue
            label = (row.get("curie_label") or "").split(";")[0].strip()
            dname = (row.get("drug_name") or "").strip()
            display = label if _ok_label(label) else (dname if _ok_label(dname) else "")
            if not display:
                continue
            id_to_name[did] = display
            _add_name(name_to_id, dname, did)
            for part in (row.get("curie_label") or "").split(";"):
                _add_name(name_to_id, part.strip(), did)

    indications = defaultdict(list)
    n_ind = 0
    with args.indications.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            did = (row.get("final normalized drug id") or "").strip()
            dlabel = (row.get("final normalized drug label") or "").strip()
            dis_id = (row.get("final normalized disease id") or "").strip()
            dis_label = (row.get("final normalized disease label")
                         or row.get("disease name") or "").strip()
            if not _ok_drug_id(did) or not _ok_label(dis_label, min_len=4, max_len=80):
                continue
            if dlabel and _ok_label(dlabel):
                if did not in id_to_name:
                    id_to_name[did] = dlabel
                _add_name(name_to_id, dlabel, did)
            elif did not in id_to_name:
                continue
            indications[did].append({
                "disease_id": dis_id if _ok_drug_id(dis_id) or dis_id.startswith("MONDO:") else "",
                "disease_name": dis_label,
            })
            n_ind += 1

    contraindications = defaultdict(list)
    n_con = 0
    with args.contraindications.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            # Prefer rows with successful disease normalization
            ok = (row.get("llm_nameres_correct") or "").strip().upper()
            if ok and ok not in ("TRUE", "1", "YES"):
                continue
            did = (row.get("final normalized drug id") or "").strip()
            dlabel = (row.get("final normalized drug label") or "").strip()
            dis_id = (row.get("final normalized disease id") or "").strip()
            dis_label = (row.get("final normalized disease label")
                         or row.get("disease contraindicated") or "").strip()
            if not _ok_drug_id(did) or not _ok_label(dis_label, min_len=4, max_len=80):
                continue
            if dlabel and _ok_label(dlabel):
                if did not in id_to_name:
                    id_to_name[did] = dlabel
                _add_name(name_to_id, dlabel, did)
            elif did not in id_to_name:
                continue
            contraindications[did].append({
                "disease_id": dis_id if _ok_drug_id(dis_id) or (dis_id or "").startswith("MONDO:") else "",
                "disease_name": dis_label,
            })
            n_con += 1

    # Deduplicate neighbors by disease_name lower
    def _dedupe(m):
        out = {}
        for did, items in m.items():
            seen = set()
            keep = []
            for it in items:
                key = _norm(it["disease_name"])
                if not key or key in seen:
                    continue
                seen.add(key)
                keep.append(it)
            out[did] = keep
        return out

    indications = _dedupe(indications)
    contraindications = _dedupe(contraindications)

    drugs_csv = args.out_dir / "medic_drugs.csv"
    with drugs_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["drug_id", "name"])
        w.writeheader()
        for did, name in sorted(id_to_name.items()):
            w.writerow({"drug_id": did, "name": name})

    (args.out_dir / "medic_drug_name_to_id.json").write_text(
        json.dumps(name_to_id, ensure_ascii=False) + "\n"
    )
    (args.out_dir / "medic_indications.json").write_text(
        json.dumps(indications, ensure_ascii=False) + "\n"
    )
    (args.out_dir / "medic_contraindications.json").write_text(
        json.dumps(contraindications, ensure_ascii=False) + "\n"
    )

    print(f"Drugs:                  {len(id_to_name):,}")
    print(f"Name aliases:           {len(name_to_id):,}")
    print(f"Indication edges:       {n_ind:,}  "
          f"(drugs with ≥1: {len(indications):,})")
    print(f"Contraindication edges: {n_con:,}  "
          f"(drugs with ≥1: {len(contraindications):,})")
    print(f"Wrote {args.out_dir}")


if __name__ == "__main__":
    main()
