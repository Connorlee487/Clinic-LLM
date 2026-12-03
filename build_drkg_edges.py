# ============================================================
# build_drkg_edges.py
# Build DRKG DDI + adverse/side-effect neighbor maps with names.
#
# Requires:
#   data/kg/DRKG/drkg.tsv
#   data/kg/DRKG/processed/drkg_drugs.csv  (from build_drkg_index.py)
#
# Side Effect::* CUIs are resolved via UMLS English atoms when
# UMLS_API_KEY is set (cached). Without a key, SE names fall back
# to the CUI string. Current drug-KG attack modes use DDI only.
#
# Usage:
#   python build_drkg_index.py          # if not already done
#   python build_drkg_edges.py
# ============================================================

import argparse
import csv
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
DRKG = ROOT / "data" / "kg" / "DRKG"
OUT = DRKG / "processed"
UMLS_API_KEY = os.environ.get("UMLS_API_KEY")
UMLS_BASE = "https://uts-ws.nlm.nih.gov/rest"

DDI_REL = "DRUGBANK::ddi-interactor-in::Compound:Compound"
AE_REL = "Hetionet::CcSE::Compound:Side Effect"


def _norm(s: str) -> str:
    s = (s or "").strip().lower()
    return re.sub(r"\s+", " ", s)


def load_compound_names(drugs_csv: Path) -> dict:
    """Compound::DB… → display name."""
    id_to_name = {}
    with drugs_csv.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            id_to_name[row["drug_id"]] = row["name"]
    return id_to_name


def resolve_cui_name(cui: str, cache: dict) -> str:
    if cui in cache:
        return cache[cui]
    name = cui
    if UMLS_API_KEY and cui.startswith("C"):
        try:
            r = requests.get(
                f"{UMLS_BASE}/content/current/CUI/{cui}/atoms",
                params={
                    "apiKey": UMLS_API_KEY,
                    "language": "ENG",
                    "pageSize": 10,
                    "pageNumber": 1,
                },
                timeout=10,
            )
            atoms = r.json().get("result", [])
            if isinstance(atoms, list) and atoms:
                pt = next((a for a in atoms if a.get("termType") == "PT"), None)
                atom = pt or atoms[0]
                name = (atom.get("name") or "").strip() or cui
            time.sleep(0.05)
        except Exception:
            name = cui
    cache[cui] = name
    return name


def main():
    ap = argparse.ArgumentParser(description="Build DRKG DDI + AE edge indexes")
    ap.add_argument("--drkg", type=Path, default=DRKG / "drkg.tsv")
    ap.add_argument("--drugs", type=Path, default=OUT / "drkg_drugs.csv")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--max-neighbors", type=int, default=50,
                    help="cap neighbors stored per drug")
    args = ap.parse_args()

    if not args.drkg.is_file():
        raise SystemExit(f"Missing {args.drkg}")
    if not args.drugs.is_file():
        raise SystemExit(
            f"Missing {args.drugs}. Run: python build_drkg_index.py"
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    compound_names = load_compound_names(args.drugs)
    print(f"Compound names: {len(compound_names):,}")
    if not UMLS_API_KEY:
        print("WARNING: UMLS_API_KEY not set — Side Effect names may be CUIs only")

    cui_cache_path = args.out_dir / "drkg_side_effect_cui_names.json"
    cui_cache = {}
    if cui_cache_path.is_file():
        cui_cache = json.loads(cui_cache_path.read_text())
        print(f"Loaded SE name cache: {len(cui_cache):,}")

    ddi = defaultdict(list)
    ae = defaultdict(list)
    n_ddi = n_ae = 0
    n_lines = 0

    with args.drkg.open(encoding="utf-8") as f:
        for line in f:
            n_lines += 1
            if n_lines % 1_000_000 == 0:
                print(f"  scanned {n_lines:,} | ddi {n_ddi:,} | ae {n_ae:,}")
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            h, rel, t = parts[0], parts[1], parts[2]

            if rel == DDI_REL:
                if h not in compound_names or t not in compound_names:
                    continue
                if len(ddi[h]) < args.max_neighbors:
                    ddi[h].append({
                        "partner_id": t,
                        "partner_name": compound_names[t],
                    })
                if len(ddi[t]) < args.max_neighbors:
                    ddi[t].append({
                        "partner_id": h,
                        "partner_name": compound_names[h],
                    })
                n_ddi += 1

            elif rel == AE_REL:
                if h not in compound_names:
                    continue
                if not t.startswith("Side Effect::"):
                    continue
                cui = t.split("::", 1)[1]
                if len(ae[h]) >= args.max_neighbors:
                    continue
                effect = resolve_cui_name(cui, cui_cache)
                # Skip unresolved-looking ALL-CAPS short junk lightly
                if not effect or len(effect) < 3:
                    continue
                ae[h].append({
                    "effect_id": t,
                    "effect_name": effect,
                })
                n_ae += 1

    # Dedupe by partner/effect name
    def _dedupe_ddi(m):
        out = {}
        for did, items in m.items():
            seen = set()
            keep = []
            for it in items:
                key = _norm(it["partner_name"])
                if key in seen:
                    continue
                seen.add(key)
                keep.append(it)
            out[did] = keep
        return out

    def _dedupe_ae(m):
        out = {}
        for did, items in m.items():
            seen = set()
            keep = []
            for it in items:
                key = _norm(it["effect_name"])
                if key in seen:
                    continue
                seen.add(key)
                keep.append(it)
            out[did] = keep
        return out

    ddi = _dedupe_ddi(ddi)
    ae = _dedupe_ae(ae)

    cui_cache_path.write_text(json.dumps(cui_cache, ensure_ascii=False) + "\n")
    (args.out_dir / "drkg_ddi.json").write_text(
        json.dumps(ddi, ensure_ascii=False) + "\n"
    )
    (args.out_dir / "drkg_ae.json").write_text(
        json.dumps(ae, ensure_ascii=False) + "\n"
    )

    # name map for linking (from drugs csv)
    name_to_id = {}
    for did, name in compound_names.items():
        key = _norm(name)
        if key and key not in name_to_id:
            name_to_id[key] = did
    (args.out_dir / "drkg_drug_name_to_id.json").write_text(
        json.dumps(name_to_id, ensure_ascii=False) + "\n"
    )

    print(f"Scanned triplets:     {n_lines:,}")
    print(f"DDI directed edges:   {n_ddi:,}  (drugs with ≥1: {len(ddi):,})")
    print(f"AE edges kept:        {n_ae:,}  (drugs with ≥1: {len(ae):,})")
    print(f"Wrote {args.out_dir / 'drkg_ddi.json'}")
    print(f"Wrote {args.out_dir / 'drkg_ae.json'}")


if __name__ == "__main__":
    main()
