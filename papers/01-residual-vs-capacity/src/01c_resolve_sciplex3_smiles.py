"""Resolve 100% real canonical SMILES for all 188 SciPlex 3 compounds via Tahoe metadata + PubChem + ChEMBL wrappers."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import h5py
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features_and_priors import parse_smiles_graph
from h5ad_reader import read_h5ad_table

ROOT = Path(__file__).resolve().parents[3]
CACHE_DIR = ROOT / "shared" / "data_cache"
DATA_OUT = Path(__file__).resolve().parents[1] / "data"
DATA_OUT.mkdir(parents=True, exist_ok=True)

UV_EXE = os.environ.get("UV_EXE", "uv")
PUBCHEM_SCRIPT = os.environ.get("PUBCHEM_CLI", "pubchem_api.py")
CHEMBL_SCRIPT = os.environ.get("CHEMBL_CLI", "chembl_api.py")

SALT_SUFFIX_RE = re.compile(
    r"\b(hydrochloride|dihydrochloride|trihydrate|mesylate|tosylate|maleate|sulfate|citrate|isethionate|lactate|"
    r"sodium|disodium|potassium|tartrate|fumarate|succinate|phosphate|acetate|monohydrate|dihydrate|hydrate|"
    r"2hcl|hcl|hbr|monosodium|hemisulfate|besylate)\b",
    flags=re.IGNORECASE,
)


def candidate_queries(name: str) -> list[str]:
    """Generate ordered chemical lookup strings from raw SciPlex 3 compound name."""
    raw = re.sub(r"\s+", " ", name.strip())
    qlist: list[str] = [raw]

    # Pre-parenthesis primary name
    no_paren = re.sub(r"\s*\([^)]*\)\s*", " ", raw)
    no_paren = re.sub(r"\s+", " ", no_paren).strip()
    if no_paren and no_paren not in qlist:
        qlist.append(no_paren)

    # Synonym(s) inside parentheses
    for m in re.finditer(r"\(([^)]+)\)", raw):
        inner = m.group(1).strip()
        if len(inner) >= 3 and inner not in qlist:
            qlist.append(inner)

    # Salt-stripped parent names
    for base in list(qlist):
        stripped = SALT_SUFFIX_RE.sub("", base)
        stripped = re.sub(r"\s+", " ", stripped).strip(" ,;-")
        if stripped and len(stripped) >= 3 and stripped not in qlist:
            qlist.append(stripped)

    return qlist


def query_pubchem(name: str, tmp_json: Path) -> tuple[str, str]:
    """Call official pubchem_api.py wrapper and return (cid_str, canonical_smiles) or ('', '')."""
    cmd = [UV_EXE, "run", "--no-project", PUBCHEM_SCRIPT, "resolve", "--name", name, "--output", str(tmp_json)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if res.returncode != 0 or not tmp_json.exists():
        return "", ""
    try:
        data = json.loads(tmp_json.read_text(encoding="utf-8"))
        props = ((data.get("properties") or {}).get("PropertyTable") or {}).get("Properties") or []
        if not props:
            return "", ""
        p0 = props[0]
        smi = p0.get("CanonicalSMILES") or p0.get("ConnectivitySMILES") or p0.get("SMILES") or p0.get("IsomericSMILES") or ""
        cid = str(p0.get("CID", ""))
        if smi:
            atoms, _ = parse_smiles_graph(smi)
            if len(atoms) > 0:
                return cid, str(smi).strip()
    except Exception:
        pass
    return "", ""


def query_chembl(name: str, tmp_json: Path) -> tuple[str, str]:
    """Call official chembl_api.py wrapper and return (chembl_id, canonical_smiles) or ('', '')."""
    cmd = [UV_EXE, "run", "--no-project", CHEMBL_SCRIPT, "molecule", "--search", name, "--limit", "5", "--output", str(tmp_json)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if res.returncode != 0 or not tmp_json.exists():
        return "", ""
    try:
        data = json.loads(tmp_json.read_text(encoding="utf-8"))
        mols = data.get("molecules") or []
        # Prefer exact pref_name or synonym match if available, otherwise first with valid SMILES
        q_low = name.lower().strip()
        ranked = []
        for m in mols:
            ms = m.get("molecule_structures") or {}
            smi = ms.get("canonical_smiles") or ""
            if not smi:
                continue
            atoms, _ = parse_smiles_graph(smi)
            if not atoms:
                continue
            pref = str(m.get("pref_name") or "").lower().strip()
            syns = {str(s.get("molecule_synonym") or "").lower().strip() for s in (m.get("molecule_synonyms") or [])}
            score = 2 if (pref == q_low or q_low in syns) else 1
            ranked.append((score, str(m.get("molecule_chembl_id", "")), str(smi).strip()))
        if ranked:
            ranked.sort(key=lambda x: x[0], reverse=True)
            return ranked[0][1], ranked[0][2]
    except Exception:
        pass
    return "", ""


def main() -> None:
    out_csv = DATA_OUT / "sciplex3_compound_smiles.csv"
    existing: dict[str, dict[str, str]] = {}
    if out_csv.exists():
        df_ex = pd.read_csv(out_csv)
        for _, r in df_ex.iterrows():
            smi = str(r.get("canonical_smiles", "")).strip()
            if smi and smi != "nan":
                atoms, _ = parse_smiles_graph(smi)
                if atoms:
                    existing[str(r["perturbation"]).strip()] = {k: str(v) for k, v in r.items()}

    p_sci = CACHE_DIR / "srivatsan_2020_sciplex3.h5ad"
    with h5py.File(p_sci, "r") as f:
        obs = read_h5ad_table(f["obs"], parent=f, name="obs")
    drugs = sorted(set(obs["perturbation"].astype(str).str.strip()) - {"Vehicle", "control", "DMSO", "S0000", ""})

    tahoe_pq = CACHE_DIR / "tahoe_metadata" / "metadata" / "drug_metadata.parquet"
    tmap: dict[str, str] = {}
    if tahoe_pq.exists():
        tdf = pd.read_parquet(tahoe_pq)
        for _, r_t in tdf.iterrows():
            dn = str(r_t.get("drug", "")).strip().lower()
            cs = str(r_t.get("canonical_smiles", "")).strip()
            if dn and cs and cs not in {"nan", "None"}:
                tmap[dn] = cs

    tmp_dir = Path(tempfile.mkdtemp(prefix="sciplex_smiles_"))
    tmp_json = tmp_dir / "resp.json"
    rows: list[dict[str, str]] = []

    try:
        for idx, drug in enumerate(drugs, start=1):
            if drug in existing:
                rows.append(existing[drug])
                continue

            q_cands = candidate_queries(drug)
            found = False

            # 1) Tahoe parquet
            for q in q_cands:
                smi = tmap.get(q.lower(), "")
                if smi and len(parse_smiles_graph(smi)[0]) > 0:
                    rows.append(
                        {
                            "perturbation": drug,
                            "query_matched": q,
                            "source_db": "Tahoe-100M_metadata",
                            "cid_or_chembl_id": q,
                            "canonical_smiles": smi,
                        }
                    )
                    found = True
                    break

            # 2) PubChem wrapper
            if not found:
                for q in q_cands:
                    cid, smi = query_pubchem(q, tmp_json)
                    if smi:
                        rows.append(
                            {
                                "perturbation": drug,
                                "query_matched": q,
                                "source_db": "PubChem",
                                "cid_or_chembl_id": f"CID:{cid}",
                                "canonical_smiles": smi,
                            }
                        )
                        found = True
                        break

            # 3) ChEMBL wrapper fallback
            if not found:
                for q in q_cands:
                    cid, smi = query_chembl(q, tmp_json)
                    if smi:
                        rows.append(
                            {
                                "perturbation": drug,
                                "query_matched": q,
                                "source_db": "ChEMBL",
                                "cid_or_chembl_id": cid,
                                "canonical_smiles": smi,
                            }
                        )
                        found = True
                        break

            if not found:
                rows.append(
                    {
                        "perturbation": drug,
                        "query_matched": "",
                        "source_db": "UNRESOLVED",
                        "cid_or_chembl_id": "",
                        "canonical_smiles": "",
                    }
                )
            if idx % 20 == 0 or not found:
                status = rows[-1]["source_db"]
                print(f"[{idx:3d}/{len(drugs)}] {drug:40s} -> {status}", flush=True)
            # Incremental save every 25 rows
            if idx % 25 == 0:
                pd.DataFrame(rows).to_csv(out_csv, index=False)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_csv, index=False)
    unres = df_out[df_out["source_db"] == "UNRESOLVED"]["perturbation"].tolist()
    print(f"\n[DONE] Saved {len(df_out)} compounds to {out_csv}. Unresolved={len(unres)}: {unres}", flush=True)


if __name__ == "__main__":
    main()
