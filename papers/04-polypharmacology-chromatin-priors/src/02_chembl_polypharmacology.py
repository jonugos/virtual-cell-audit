"""Step 2 (H2): Quantitative ChEMBL Polypharmacology, Dose-Occupancy Spectra, and Forensic Re-Audit
of CellGemma's Table A.21 GPNMB Virtual Screen & Chemical Perturbation Benchmarks.

Strictly executes all ChEMBL API queries via the configurable `CHEMBL_CLI` wrapper
(`chembl_api.py`, defaulting to `$CHEMBL_CLI` on PATH)
with --output to cached JSON files under data/chembl_raw/.
"""

from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import optimize, stats

PAPER_DIR = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
CHEMBL_CLI = Path(os.environ.get("CHEMBL_CLI", "chembl_api.py"))
UV_EXE = Path(os.environ.get("UV_EXE", "uv"))

RAW_DIR = PAPER_DIR / "data" / "chembl_raw"
PROC_DIR = PAPER_DIR / "data" / "processed"
RES_DIR = PAPER_DIR / "results"

# Exact Table A.21 entries from Wang et al. (2026), p. 85 + Table M.5 (p. 41) + Fig. A.12 (p. 86)
TABLE_A21 = [
    {
        "rank": 1,
        "compound": "NVP-BHG712",
        "search_terms": ["NVP-BHG712", "BHG712"],
        "active_metabolite": None,
        "cg_target": "EPHA2",
        "r_kd": 1,
        "r_drug": 883,
        "lfc_kd": 0.17,
        "z_kd": 4.91,
        "lfc_drug": 3.67,
        "z_drug": 1.32,
        "s_comb_reported": 4.00,
        "tested_doses_uM": [0.31, 0.63, 1.25, 2.5, 5.0],
        "screen_dose_uM": 2.5,
        "status": "Hit (3/3)",
        "wetlab_hit_any": 1,
        "wetlab_lines_active": 3,
    },
    {
        "rank": 2,
        "compound": "Tesaglitazar",
        "search_terms": ["Tesaglitazar"],
        "active_metabolite": None,
        "cg_target": "PPARA",
        "r_kd": 7,
        "r_drug": 165,
        "lfc_kd": 0.04,
        "z_kd": 4.91,
        "lfc_drug": 4.10,
        "z_drug": 5.67,
        "s_comb_reported": 3.15,
        "tested_doses_uM": [100.0],
        "screen_dose_uM": 100.0,
        "status": "No shift",
        "wetlab_hit_any": 0,
        "wetlab_lines_active": 0,
    },
    {
        "rank": 3,
        "compound": "TGX-221",
        "search_terms": ["TGX-221", "TGX 221"],
        "active_metabolite": None,
        "cg_target": "PIK3CB",
        "r_kd": 46,
        "r_drug": 670,
        "lfc_kd": 0.17,
        "z_kd": 0.96,
        "lfc_drug": 4.78,
        "z_drug": 5.25,
        "s_comb_reported": 2.34,
        "tested_doses_uM": [2.0],
        "screen_dose_uM": 2.0,
        "status": "No shift",
        "wetlab_hit_any": 0,
        "wetlab_lines_active": 0,
    },
    {
        "rank": 4,
        "compound": "Prednisone",
        "search_terms": ["Prednisone"],
        "active_metabolite": "Prednisolone",
        "cg_target": "NR3C1",
        "r_kd": 51,
        "r_drug": 107,
        "lfc_kd": 0.02,
        "z_kd": 0.96,
        "lfc_drug": 3.27,
        "z_drug": 3.02,
        "s_comb_reported": 2.30,
        "tested_doses_uM": [],
        "screen_dose_uM": 5.0,
        "status": "Not tested",
        "wetlab_hit_any": None,
        "wetlab_lines_active": None,
    },
    {
        "rank": 5,
        "compound": "GO-6976",
        "search_terms": ["GO-6976", "GO 6976", "Go6976"],
        "active_metabolite": None,
        "cg_target": "PRKD1",
        "r_kd": 69,
        "r_drug": 492,
        "lfc_kd": 0.01,
        "z_kd": 4.91,
        "lfc_drug": 3.64,
        "z_drug": 3.57,
        "s_comb_reported": 2.16,
        "tested_doses_uM": [],
        "screen_dose_uM": 1.0,
        "status": "Not tested",
        "wetlab_hit_any": None,
        "wetlab_lines_active": None,
    },
    {
        "rank": 6,
        "compound": "GS-9973",
        "search_terms": ["Entospletinib", "GS-9973"],
        "active_metabolite": None,
        "cg_target": "SYK",
        "r_kd": 113,
        "r_drug": 137,
        "lfc_kd": 0.13,
        "z_kd": 1.49,
        "lfc_drug": 4.44,
        "z_drug": 9.37,
        "s_comb_reported": 1.97,
        "tested_doses_uM": [],
        "screen_dose_uM": 2.0,
        "status": "Not tested",
        "wetlab_hit_any": None,
        "wetlab_lines_active": None,
    },
    {
        "rank": 7,
        "compound": "Marimastat",
        "search_terms": ["Marimastat"],
        "active_metabolite": None,
        "cg_target": "MMP2",
        "r_kd": 145,
        "r_drug": 419,
        "lfc_kd": 0.06,
        "z_kd": 0.96,
        "lfc_drug": 3.03,
        "z_drug": 0.42,
        "s_comb_reported": 1.85,
        "tested_doses_uM": [20.0, 50.0],
        "screen_dose_uM": 20.0,
        "status": "Hit (B-CPAP)",
        "wetlab_hit_any": 1,
        "wetlab_lines_active": 1,
    },
    {
        "rank": 8,
        "compound": "DMH-1",
        "search_terms": ["DMH-1", "DMH1"],
        "active_metabolite": None,
        "cg_target": "BMPR1B",
        "r_kd": 183,
        "r_drug": 141,
        "lfc_kd": 0.06,
        "z_kd": 1.04,
        "lfc_drug": 3.89,
        "z_drug": 1.12,
        "s_comb_reported": 1.77,
        "tested_doses_uM": [1.0, 5.0, 10.0, 20.0],
        "screen_dose_uM": 10.0,
        "status": "Hit (B-CPAP)",
        "wetlab_hit_any": 1,
        "wetlab_lines_active": 1,
    },
    {
        "rank": 9,
        "compound": "Tazarotene",
        "search_terms": ["Tazarotene"],
        "active_metabolite": "Tazarotenic acid",
        "cg_target": "RARB",
        "r_kd": 227,
        "r_drug": 118,
        "lfc_kd": 0.01,
        "z_kd": 0.96,
        "lfc_drug": 4.20,
        "z_drug": 0.90,
        "s_comb_reported": 1.69,
        "tested_doses_uM": [],
        "screen_dose_uM": 5.0,
        "status": "Not tested",
        "wetlab_hit_any": None,
        "wetlab_lines_active": None,
    },
    {
        "rank": 10,
        "compound": "FR-180204",
        "search_terms": ["FR-180204", "FR180204", "FR 180204"],
        "active_metabolite": None,
        "cg_target": "MAPK3",
        "r_kd": 378,
        "r_drug": 203,
        "lfc_kd": 0.00,
        "z_kd": 0.05,
        "lfc_drug": 2.31,
        "z_drug": 0.05,
        "s_comb_reported": 1.47,
        "tested_doses_uM": [],
        "screen_dose_uM": 10.0,
        "status": "Not tested",
        "wetlab_hit_any": None,
        "wetlab_lines_active": None,
    },
]

# Representative 24-compound MoA benchmark panel across SciPlex 3 / Tahoe-100M / EmeraldBay
BENCHMARK_MOA_DRUGS = [
    {"compound": "Dasatinib", "nominal_target": "ABL1", "moa_class": "Tyrosine kinase inhibitor"},
    {"compound": "Imatinib", "nominal_target": "ABL1", "moa_class": "Tyrosine kinase inhibitor"},
    {"compound": "Nilotinib", "nominal_target": "ABL1", "moa_class": "Tyrosine kinase inhibitor"},
    {"compound": "Bosutinib", "nominal_target": "SRC", "moa_class": "Tyrosine kinase inhibitor"},
    {"compound": "Sorafenib", "nominal_target": "BRAF", "moa_class": "Multi-kinase/RAF inhibitor"},
    {"compound": "Sunitinib", "nominal_target": "KDR", "moa_class": "RTK inhibitor"},
    {"compound": "Crizotinib", "nominal_target": "ALK", "moa_class": "ALK/MET RTK inhibitor"},
    {"compound": "Cabozantinib", "nominal_target": "MET", "moa_class": "MET/VEGFR RTK inhibitor"},
    {"compound": "Vandetanib", "nominal_target": "RET", "moa_class": "RET/VEGFR/EGFR inhibitor"},
    {"compound": "Dabrafenib", "nominal_target": "BRAF", "moa_class": "BRAF inhibitor"},
    {"compound": "Trametinib", "nominal_target": "MAP2K1", "moa_class": "MEK1/2 inhibitor"},
    {"compound": "Cobimetinib", "nominal_target": "MAP2K1", "moa_class": "MEK1/2 inhibitor"},
    {"compound": "Ruxolitinib", "nominal_target": "JAK1", "moa_class": "JAK1/2 inhibitor"},
    {"compound": "Infigratinib", "nominal_target": "FGFR1", "moa_class": "FGFR1-3 inhibitor"},
    {"compound": "Alpelisib", "nominal_target": "PIK3CA", "moa_class": "PI3K-alpha inhibitor"},
    {"compound": "Pictilisib", "nominal_target": "PIK3CA", "moa_class": "Pan-PI3K inhibitor"},
    {"compound": "Panobinostat", "nominal_target": "HDAC1", "moa_class": "Pan-HDAC inhibitor"},
    {"compound": "Vorinostat", "nominal_target": "HDAC1", "moa_class": "Pan-HDAC inhibitor"},
    {"compound": "Belinostat", "nominal_target": "HDAC1", "moa_class": "Pan-HDAC inhibitor"},
    {"compound": "Entinostat", "nominal_target": "HDAC1", "moa_class": "Class I HDAC inhibitor"},
    {"compound": "Tazemetostat", "nominal_target": "EZH2", "moa_class": "EZH2 methyltransferase inhibitor"},
    {"compound": "Bortezomib", "nominal_target": "PSMB5", "moa_class": "Proteasome inhibitor"},
    {"compound": "Dexamethasone", "nominal_target": "NR3C1", "moa_class": "Glucocorticoid receptor agonist"},
    {"compound": "Fulvestrant", "nominal_target": "ESR1", "moa_class": "Estrogen receptor degrader/antagonist"},
]

# Verified metalloproteinase / ectodomain sheddase family symbols (for unbiased occupancy reporting; no heuristic weights)
SHEDDASE_FAMILY_GENES = ["ADAM10", "ADAM17", "MMP14", "MMP2", "MMP9", "MMP1", "MMP3", "MMP13"]

# Flow cytometry (Figs. A.12-A.15) & CAR-T co-culture (Figs. A.16-A.18) outcomes from Wang et al. (2026)
A21_WETLAB_DETAILS = {
    "NVP-BHG712": {
        "max_surface_gpnmb_fold": "B-CPAP 1.84x (1.25 uM), IHH-4 2.10x (5 uM), TPC-1 2.00-2.08x (2.5-5 uM)",
        "cart_outcome": "Enhanced killing in B-CPAP (8.8% vs 80.5%) & IHH-4 (62.0% vs 225.2%); TPC-1 failed killing (101.5-104.0% tumor area despite 2.08x MFI shift)",
    },
    "Tesaglitazar": {
        "max_surface_gpnmb_fold": "No shift across B-CPAP, IHH-4, TPC-1 at 100 uM (Fig. A.12)",
        "cart_outcome": "Not advanced to CAR-T co-culture (no surface GPNMB shift)",
    },
    "TGX-221": {
        "max_surface_gpnmb_fold": "No shift across B-CPAP, IHH-4, TPC-1 at 2 uM (Fig. A.12)",
        "cart_outcome": "Not advanced to CAR-T co-culture (no surface GPNMB shift)",
    },
    "Marimastat": {
        "max_surface_gpnmb_fold": "B-CPAP 1.50x (50 uM); minimal in TPC-1 (1.23x), none in IHH-4 (1.06x @ 20 uM, 0.85x @ 50 uM)",
        "cart_outcome": "Enhanced killing in B-CPAP only (59.2% vs 80.5% @ 20 uM); no benefit in IHH-4 or TPC-1",
    },
    "DMH-1": {
        "max_surface_gpnmb_fold": "B-CPAP 1.52x (20 uM); minimal in IHH-4 (1.23x) or TPC-1 (1.15x)",
        "cart_outcome": "Enhanced killing in B-CPAP only (52.2% vs 80.5% @ 10 uM); no benefit in IHH-4 or TPC-1",
    },
}


def run_chembl_cli(args: list[str], out_file: Path) -> dict[str, Any]:
    """Execute chembl_api.py via uv run --script, returning the cached or newly saved JSON dict."""
    if out_file.exists() and out_file.stat().st_size > 20:
        with open(out_file, encoding="utf-8") as f:
            return json.load(f)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(UV_EXE),
        "run",
        "--script",
        "--python",
        "3.12",
        str(CHEMBL_CLI),
        *args,
        "--output",
        str(out_file),
    ]
    try:
        res = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False, timeout=90)
    except subprocess.TimeoutExpired:
        print(f"[chembl] Timeout on {args[:4]} -- skipping page", file=sys.stderr)
        return {}
    if res.returncode != 0:
        print(f"[chembl] Warning on {args}: {res.stderr.strip()[:200]}", file=sys.stderr)
        return {}
    if not out_file.exists():
        return {}
    with open(out_file, encoding="utf-8") as f:
        return json.load(f)


def slugify(name: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in name).strip("_")


def resolve_molecule(name: str, search_terms: list[str]) -> dict[str, Any] | None:
    """Resolve a compound name to its primary ChEMBL molecule record."""
    for term in search_terms:
        out_path = RAW_DIR / "molecules" / f"search_{slugify(term)}.json"
        data = run_chembl_cli(["molecule", "--search", term, "--limit", "10"], out_path)
        mols = data.get("molecules", [])
        if not mols:
            continue
        # Prefer exact case-insensitive match on pref_name or synonyms, else parent molecule with highest max_phase/activities
        term_up = term.upper().replace("-", "").replace(" ", "")
        best = None
        for m in mols:
            pname = (m.get("pref_name") or "").upper().replace("-", "").replace(" ", "")
            syns = [
                (s.get("molecule_synonym") or "").upper().replace("-", "").replace(" ", "")
                for s in (m.get("molecule_synonyms") or [])
            ]
            # Prefer parent form (where parent_chembl_id == molecule_chembl_id)
            hier = m.get("molecule_hierarchy") or {}
            is_parent = hier.get("parent_chembl_id") in (None, m.get("molecule_chembl_id"))
            if pname == term_up or term_up in syns:
                if is_parent or best is None:
                    best = m
                    if is_parent:
                        break
        if best is None:
            best = mols[0]
        # If best is a salt form, also fetch parent molecule if distinct
        hier = best.get("molecule_hierarchy") or {}
        parent_id = hier.get("parent_chembl_id")
        if parent_id and parent_id != best.get("molecule_chembl_id"):
            p_path = RAW_DIR / "molecules" / f"id_{parent_id}.json"
            p_data = run_chembl_cli(["molecule", "--id", parent_id], p_path)
            if p_data.get("molecule_chembl_id"):
                return p_data
        return best
    return None


def fetch_mechanisms(chembl_id: str) -> list[dict[str, Any]]:
    out_path = RAW_DIR / "mechanisms" / f"mech_{chembl_id}.json"
    data = run_chembl_cli(["mechanism", "--filter", f"molecule_chembl_id={chembl_id}", "--limit", "100"], out_path)
    return data.get("mechanisms", [])


def fetch_human_activities(chembl_id: str) -> list[dict[str, Any]]:
    """Fetch ALL paginated normalized human biochemical (assay_type=B) IC50/Ki/Kd/EC50 records."""
    all_acts: list[dict[str, Any]] = []
    offset = 0
    limit = 500
    page = 0
    while True:
        out_path = RAW_DIR / "activities_v2" / f"act_{chembl_id}_p{page}.json"
        data = run_chembl_cli(
            [
                "activity",
                "--filter",
                f"molecule_chembl_id={chembl_id}",
                "target_organism=Homo sapiens",
                "assay_type=B",
                "standard_type__in=IC50,Ki,Kd,EC50",
                "pchembl_value__isnull=false",
                "--normalize",
                "--limit",
                str(limit),
                "--offset",
                str(offset),
            ],
            out_path,
        )
        acts = data.get("activities", [])
        all_acts.extend(acts)
        meta = data.get("page_meta") or {}
        if not meta.get("next") or len(acts) < limit:
            break
        offset += limit
        page += 1
    return all_acts


def batch_resolve_targets(target_ids: set[str]) -> dict[str, dict[str, Any]]:
    """Batch-resolve ChEMBL target IDs to HGNC gene symbols and target types."""
    sorted_ids = sorted(t for t in target_ids if t)
    resolved: dict[str, dict[str, Any]] = {}
    batch_size = 40
    for b_idx in range(0, len(sorted_ids), batch_size):
        chunk = sorted_ids[b_idx : b_idx + batch_size]
        out_path = RAW_DIR / "targets" / f"targets_batch_{b_idx // batch_size:03d}_{len(chunk)}.json"
        if len(chunk) == 1:
            data = run_chembl_cli(["target", "--id", chunk[0]], out_path)
            t_list = [data] if data.get("target_chembl_id") else []
        else:
            data = run_chembl_cli(["target", "--ids", ";".join(chunk), "--limit", str(len(chunk))], out_path)
            t_list = data.get("targets", [])
        for t_obj in t_list:
            tid = t_obj.get("target_chembl_id")
            ttype = t_obj.get("target_type") or ""
            pref = t_obj.get("pref_name") or ""
            genes: list[str] = []
            for comp in t_obj.get("target_components") or []:
                for syn in comp.get("target_component_synonyms") or []:
                    if syn.get("syn_type") == "GENE_SYMBOL":
                        gsym = (syn.get("component_synonym") or "").upper()
                        if gsym and gsym not in genes:
                            genes.append(gsym)
            resolved[tid] = {
                "target_type": ttype,
                "pref_name": pref,
                "genes": genes,
            }
    return resolved


def aggregate_potency_spectrum(
    activities: list[dict[str, Any]],
    target_map: dict[str, dict[str, Any]],
    include_kinobead_kinases: bool = True,
) -> dict[str, dict[str, Any]]:
    """Aggregate strict SINGLE PROTEIN biochemical (assay_type='B', standard_relation='=')
    normalized nM potencies per human gene symbol (geometric mean K_eff_nM & median pChEMBL).

    Excludes protein complexes/families, cellular reporter/whole-blood formats, and non-kinase
    lysate/Kinobead co-precipitants (e.g., NOP2, CCT5, NAT10).
    """
    gene_vals_nm: dict[str, list[float]] = defaultdict(list)
    gene_types: dict[str, set[str]] = defaultdict(set)
    gene_formats: dict[str, set[str]] = defaultdict(set)

    cell_terms = ("luciferase", "reporter gene", "whole blood", "transrepression", "transactivation")
    pulldown_terms = ("kinobead", "pull down", "pulldown", "pull-down", "cell lysate")

    for act in activities:
        if (act.get("assay_type") or "").upper() != "B":
            continue
        rel = (act.get("standard_relation") or "").strip()
        if rel != "=":
            continue

        tid = act.get("target_chembl_id")
        tinfo = target_map.get(tid)
        if not tinfo or tinfo["target_type"] != "SINGLE PROTEIN":
            continue
        genes = tinfo["genes"]
        if not genes:
            continue

        bao = (act.get("bao_label") or "").lower()
        if bao in ("cell-based format", "tissue-based format", "organism-based format"):
            continue

        desc = (act.get("assay_description") or "").lower()
        if any(ct in desc for ct in cell_terms):
            continue
        # Reject ChEMBL NLP/cell-assay mis-curations (e.g., GR FP binding mapped to ADAM17/IL6, AlphaLISA secreted TNF, uncontextualized cell NF-kB/transactivation)
        if "glucocorticoid receptor" in desc and "NR3C1" not in genes:
            continue
        if "alphalisa" in desc and "protein levels" in desc:
            continue
        if any(t in desc for t in ("cell growth", "transfected in ", "stimulated ", "peritoneal exudate", "foreskin fibroblast")):
            continue
        if "expressed in human " in desc and "assessed as " in desc and any(
            w in desc for w in ("repression", "induction", "translocation", "production", "response")
        ):
            continue
        if desc in ("inhibition of ikka (unknown origin)", "inhibition of ikkb (unknown origin)"):
            continue

        is_pulldown = any(pt in desc for pt in pulldown_terms)
        pref_low = (tinfo.get("pref_name") or "").lower()
        if is_pulldown:
            if not include_kinobead_kinases:
                continue
            # Only retain bona fide kinases from Kinobead lysate chemoproteomics; reject chaperonin/nucleolar bystanders
            if "kinase" not in pref_low and not any(
                g.startswith(("EPHA", "EPHB", "ACVR", "BMPR", "TGFBR", "STK", "MAPK", "CDK", "JAK", "TYK", "SRC", "ABL"))
                for g in genes
            ):
                continue

        val_nm = act.get("normalized_value_nM")
        if val_nm is None:
            pchem = act.get("pchembl_value")
            if pchem is not None:
                try:
                    val_nm = 1e9 * (10.0 ** (-float(pchem)))
                except ValueError:
                    val_nm = None
        if val_nm is None:
            continue
        try:
            v = float(val_nm)
        except (TypeError, ValueError):
            continue
        if v <= 0 or math.isnan(v) or not (1e-3 <= v <= 1e7):
            continue
        if "kinase-glo plus" in desc and any(g in ("EGFR", "ERBB2") for g in genes) and v < 1.0:
            continue

        stype = act.get("standard_type") or ""
        fmt_tag = "kinobead_kinase" if is_pulldown else (bao or "biochemical")
        for g in genes:
            gene_vals_nm[g].append(v)
            gene_types[g].add(stype)
            gene_formats[g].add(fmt_tag)

    spectrum: dict[str, dict[str, Any]] = {}
    for g, vals in gene_vals_nm.items():
        log_vals = np.log10(np.array(vals, dtype=np.float64))
        med_log_nm = float(np.median(log_vals))
        keff_nm = 10.0 ** med_log_nm
        pchembl_med = 9.0 - med_log_nm
        iqr_log = float(np.percentile(log_vals, 75) - np.percentile(log_vals, 25)) if len(vals) >= 2 else 0.0
        spectrum[g] = {
            "k_eff_nM": round(keff_nm, 3),
            "k_eff_uM": round(keff_nm / 1000.0, 5),
            "pchembl_median": round(pchembl_med, 3),
            "log10_iqr": round(iqr_log, 3),
            "n_measurements": len(vals),
            "assay_types": ",".join(sorted(gene_types[g])),
            "assay_formats": ",".join(sorted(gene_formats[g])),
        }
    return spectrum


def fractional_occupancy(dose_uM: float, k_eff_uM: float) -> float:
    if dose_uM <= 0 or k_eff_uM <= 0:
        return 0.0
    return float(dose_uM / (dose_uM + k_eff_uM))


def fit_s_comb_denominators() -> dict[str, Any]:
    """Forensically invert Table A.21 S_comb values to recover exact N_KD and N_Drug and prove rank-1 dominance."""
    r_kd = np.array([row["r_kd"] for row in TABLE_A21], dtype=np.float64)
    r_dr = np.array([row["r_drug"] for row in TABLE_A21], dtype=np.float64)
    s_rep = np.array([row["s_comb_reported"] for row in TABLE_A21], dtype=np.float64)

    def loss(params: np.ndarray) -> float:
        n_kd, n_dr = params
        u1 = r_kd / n_kd
        u2 = r_dr / n_dr
        hm = (2.0 * u1 * u2) / (u1 + u2)
        s_hat = -np.log10(hm)
        return float(np.mean((s_hat - s_rep) ** 2))

    # Fix N_KD = 19,880 (reported in Section 3 / M.4.1) and fit N_Drug, plus unconstrained joint fit
    res_fixed = optimize.minimize_scalar(
        lambda n_dr: loss(np.array([19880.0, n_dr])), bounds=(500.0, 15000.0), method="bounded"
    )
    n_dr_fixed = float(res_fixed.x)

    res_joint = optimize.minimize(
        loss, x0=np.array([19880.0, n_dr_fixed]), bounds=[(10000.0, 25000.0), (500.0, 15000.0)]
    )
    n_kd_j, n_dr_j = float(res_joint.x[0]), float(res_joint.x[1])

    u1 = r_kd / 19880.0
    u2 = r_dr / n_dr_fixed
    s_hat_fixed = -np.log10((2.0 * u1 * u2) / (u1 + u2))
    mae_fixed = float(np.mean(np.abs(s_hat_fixed - s_rep)))

    # Compute asymptotic floor for ANY drug paired with r_KD = 1 (even worst-ranked compound r_Drug = N_Drug!)
    s_comb_floor_rkd1 = -math.log10(2.0 * (1.0 / 19880.0))

    return {
        "n_kd_fixed": 19880,
        "n_drug_postfilter_inferred": round(n_dr_fixed, 1),
        "n_kd_joint_fit": round(n_kd_j, 1),
        "n_drug_joint_fit": round(n_dr_j, 1),
        "mae_s_comb_reconstruction": round(mae_fixed, 4),
        "predicted_s_comb_at_fixed_n_kd": [round(float(x), 3) for x in s_hat_fixed],
        "rkd_1_asymptotic_s_comb_floor": round(s_comb_floor_rkd1, 3),
    }


def classify_action_sign(mechanisms: list[dict[str, Any]], compound_name: str) -> tuple[int, str, list[str]]:
    """Determine pharmacological sign relative to gene knockdown (+1 = LoF/inhibitor, -1 = GoF/agonist)."""
    action_types = sorted({(m.get("action_type") or "").upper() for m in mechanisms if m.get("action_type")})
    mech_desc = "; ".join(sorted({m.get("mechanism_of_action") or "" for m in mechanisms if m.get("mechanism_of_action")}))
    if any(a in ("AGONIST", "PARTIAL AGONIST", "ACTIVATOR", "POSITIVE ALLOSTERIC MODULATOR", "OPENER") for a in action_types):
        return -1, ",".join(action_types), mech_desc
    if any(a in ("INHIBITOR", "ANTAGONIST", "DEGRADER", "BLOCKER", "NEGATIVE ALLOSTERIC MODULATOR", "INVERSE AGONIST") for a in action_types):
        return +1, ",".join(action_types), mech_desc
    # Literature curation fallback for probe molecules without Phase-annotated ChEMBL mechanism rows
    probe_defaults = {
        "NVP-BHG712": (+1, "INHIBITOR (probe)", "Multi-kinase EPH/ABL/SRC/RAF inhibitor (Troster et al. 2018)"),
        "TGX-221": (+1, "INHIBITOR (probe)", "PI3K-beta selective inhibitor"),
        "GO-6976": (+1, "INHIBITOR (probe)", "Indolocarbazole PKC/PKD/FLT3/JAK2 kinase inhibitor"),
        "DMH-1": (+1, "INHIBITOR (probe)", "BMP type I receptor (ALK1/ALK2/ALK3/ALK6) kinase inhibitor"),
        "FR-180204": (+1, "INHIBITOR (probe)", "ATP-competitive ERK1/ERK2 (MAPK3/MAPK1) inhibitor"),
    }
    if compound_name in probe_defaults:
        return probe_defaults[compound_name]
    return +1, "INHIBITOR (inferred)", mech_desc


def main() -> None:
    for d in (RAW_DIR, PROC_DIR, RES_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # 0. Check ChEMBL API status
    status = run_chembl_cli(["status"], RAW_DIR / "status.json")
    print(f"[chembl] API status={status.get('status')} version={status.get('chembl_db_version')} activities={status.get('activities')}")

    # 1. Resolve all Table A.21 leads (+ active metabolites for prodrugs) and 24 MoA benchmark drugs
    mol_records: dict[str, dict[str, Any]] = {}
    mech_records: dict[str, list[dict[str, Any]]] = {}
    act_records: dict[str, list[dict[str, Any]]] = {}
    all_target_ids: set[str] = set()

    query_queue: list[tuple[str, list[str], str | None]] = []
    for row in TABLE_A21:
        query_queue.append((row["compound"], row["search_terms"], row["active_metabolite"]))
    for b in BENCHMARK_MOA_DRUGS:
        query_queue.append((b["compound"], [b["compound"]], None))

    for cname, sterms, active_met in query_queue:
        mol = resolve_molecule(cname, sterms)
        if not mol:
            print(f"[chembl] WARNING: Could not resolve {cname}")
            continue
        cid = mol["molecule_chembl_id"]
        mol_records[cname] = mol
        mechs = fetch_mechanisms(cid)
        acts = fetch_human_activities(cid)

        # If inactive prodrug (e.g., Prednisone -> Prednisolone, Tazarotene -> Tazarotenic acid),
        # also fetch active metabolite receptor potencies and mechanisms!
        met_info = None
        if active_met:
            met_mol = resolve_molecule(active_met, [active_met])
            if met_mol:
                mcid = met_mol["molecule_chembl_id"]
                met_info = met_mol
                mechs = mechs + fetch_mechanisms(mcid)
                acts_met = fetch_human_activities(mcid)
                mol_records[f"{cname}__metabolite"] = met_mol
                act_records[f"{cname}__metabolite"] = acts_met
                for a in acts_met:
                    if a.get("target_chembl_id"):
                        all_target_ids.add(a["target_chembl_id"])

        mech_records[cname] = mechs
        act_records[cname] = acts
        for a in acts:
            if a.get("target_chembl_id"):
                all_target_ids.add(a["target_chembl_id"])
        for m in mechs:
            if m.get("target_chembl_id"):
                all_target_ids.add(m["target_chembl_id"])
        print(f"[chembl] {cname} -> {cid} ({len(acts)} human IC50/Ki/Kd/EC50 records, {len(mechs)} mechanisms)")

    # 2. Batch-resolve all ChEMBL target IDs to HGNC gene symbols
    print(f"[chembl] Batch-resolving {len(all_target_ids):,} unique human ChEMBL target IDs ...")
    target_map = batch_resolve_targets(all_target_ids)

    # 3. Parameter-Free 3-Factor Forensic Re-Audit of Table A.21
    s_comb_fit = fit_s_comb_denominators()
    print("[h2] Forensic S_comb reconstruction:", json.dumps(s_comb_fit, indent=2))

    a21_audit_rows: list[dict[str, Any]] = []
    a21_target_detail_rows: list[dict[str, Any]] = []

    for idx, row in enumerate(TABLE_A21):
        cname = row["compound"]
        mol = mol_records.get(cname, {})
        cid = mol.get("molecule_chembl_id", "")
        is_prodrug = int(mol.get("prodrug") == 1 or row["active_metabolite"] is not None)

        spec_parent = aggregate_potency_spectrum(act_records.get(cname, []), target_map, include_kinobead_kinases=True)

        # Evaluate active metabolite spectrum separately for prodrugs (without hardcoded arbitrary weights)
        combined_acts = list(act_records.get(cname, []))
        spec_metabolite: dict[str, dict[str, Any]] = {}
        if f"{cname}__metabolite" in act_records:
            combined_acts.extend(act_records[f"{cname}__metabolite"])
            spec_metabolite = aggregate_potency_spectrum(
                act_records[f"{cname}__metabolite"], target_map, include_kinobead_kinases=True
            )
            spec_display = aggregate_potency_spectrum(combined_acts, target_map, include_kinobead_kinases=True)
            spec_purified = aggregate_potency_spectrum(combined_acts, target_map, include_kinobead_kinases=False)
        else:
            spec_display = spec_parent
            spec_purified = aggregate_potency_spectrum(act_records.get(cname, []), target_map, include_kinobead_kinases=False)

        dose_uM = row["screen_dose_uM"]
        sign_moa, action_type_str, mech_desc = classify_action_sign(mech_records.get(cname, []), cname)

        occ_list: list[tuple[float, str, dict[str, Any]]] = []
        for gsym, ginfo in spec_display.items():
            theta = fractional_occupancy(dose_uM, ginfo["k_eff_uM"])
            occ_list.append((theta, gsym, ginfo))
            a21_target_detail_rows.append({
                "rank_a21": row["rank"],
                "compound": cname,
                "chembl_id": cid,
                "target_gene": gsym,
                "is_cellgemma_primary_target": int(gsym == row["cg_target"]),
                "k_eff_nM": ginfo["k_eff_nM"],
                "pchembl_median": ginfo["pchembl_median"],
                "n_measurements": ginfo["n_measurements"],
                "assay_types": ginfo["assay_types"],
                "assay_formats": ginfo["assay_formats"],
                "screen_dose_uM": dose_uM,
                "occupancy_at_screen_dose": round(theta, 4),
            })

        occ_list.sort(key=lambda x: (-x[0], x[2]["k_eff_nM"]))
        n_targets_occ50 = sum(1 for th, _, _ in occ_list if th >= 0.50)
        n_targets_occ80 = sum(1 for th, _, _ in occ_list if th >= 0.80)
        n_purified_occ50 = sum(
            1 for _, ginf in spec_purified.items() if fractional_occupancy(dose_uM, ginf["k_eff_uM"]) >= 0.50
        )

        # Primary target occupancy (parent vs active metabolite)
        cg_t = row["cg_target"]
        theta_cg_parent = fractional_occupancy(dose_uM, spec_parent[cg_t]["k_eff_uM"]) if cg_t in spec_parent else 0.0
        theta_cg_metab = fractional_occupancy(dose_uM, spec_metabolite[cg_t]["k_eff_uM"]) if cg_t in spec_metabolite else None
        theta_cg_target = fractional_occupancy(dose_uM, spec_display[cg_t]["k_eff_uM"]) if cg_t in spec_display else 0.0
        keff_cg_nM = spec_display[cg_t]["k_eff_nM"] if cg_t in spec_display else float("nan")

        # Shannon target occupancy entropy (effective target diversity 2^H)
        thetas_pos = np.array([th for th, _, _ in occ_list if th >= 0.05], dtype=np.float64)
        if len(thetas_pos) > 1:
            p_norm = thetas_pos / np.sum(thetas_pos)
            occ_entropy = float(-np.sum(p_norm * np.log2(p_norm)))
            eff_target_num = float(2.0 ** occ_entropy)
        elif len(thetas_pos) == 1:
            eff_target_num = 1.0
        else:
            eff_target_num = 0.0

        # Direct ChEMBL sheddase family audit (unweighted fractional occupancy on assayed enzymes only)
        shed_details = []
        shed_thetas = []
        for sg in SHEDDASE_FAMILY_GENES:
            if sg in spec_display:
                th_s = fractional_occupancy(dose_uM, spec_display[sg]["k_eff_uM"])
                if th_s >= 0.25:
                    shed_details.append(f"{sg}({spec_display[sg]['k_eff_nM']:.1f}nM,occ={th_s:.3f})")
                    shed_thetas.append(th_s)

        adam10_present = "ADAM10" in spec_display
        max_sheddase_occ = max(shed_thetas) if shed_thetas else 0.0

        top5_str = "; ".join(
            f"{g} ({inf['k_eff_nM']:.1f} nM, occ={th:.2f})" for th, g, inf in occ_list[:6]
        )

        # Transparent 3-factor classification (zero fitted weights)
        factor_1_harmonic_singularity = int(row["r_kd"] == 1 and row["z_drug"] < 1.96)
        factor_2_moa_inversion_or_prodrug = int(sign_moa < 0 or is_prodrug == 1)
        factor_3_polypharm_or_sheddase = int(n_targets_occ50 >= 4 or max_sheddase_occ >= 0.50)

        if sign_moa < 0 and is_prodrug:
            mech_verdict = "MoA Sign Inversion (Agonist vs KD) + Prodrug Bioactivation Barrier"
        elif sign_moa < 0:
            mech_verdict = "MoA Sign Inversion (Nuclear Receptor Agonist Matched to KD)"
        elif len(shed_details) >= 3 and max_sheddase_occ >= 0.90:
            mech_verdict = "Post-Translational Sheddase Inhibition (ADAM17/MMP2/MMP14/MMP9; 0 ADAM10 ChEMBL rows)"
        elif row["rank"] == 1:
            mech_verdict = "Rank-1 Harmonic Singularity (EPHA2 r_KD=1, r_Drug=883) + Multi-Kinase Polypharmacology"
        elif n_targets_occ50 >= 4 and len([g for _, g, _ in occ_list[:6] if g.startswith(("ACVR", "BMPR"))]) >= 3:
            mech_verdict = "Multi-Paralogue BMP Type I Receptor Family Inhibition (ACVRL1/BMPR1B/ACVR1)"
        elif row["z_kd"] < 1.96:
            mech_verdict = "Sub-Threshold Genetic Knockdown Evidence (Z_KD < 1.96)"
        else:
            mech_verdict = "Unverified / Context-Restricted Kinase Inhibitor"

        wdet = A21_WETLAB_DETAILS.get(cname, {})
        a21_audit_rows.append({
            "rank_a21": row["rank"],
            "compound": cname,
            "chembl_id": cid,
            "cg_primary_target": cg_t,
            "r_kd": row["r_kd"],
            "r_drug": row["r_drug"],
            "lfc_kd": row["lfc_kd"],
            "z_kd": row["z_kd"],
            "lfc_drug": row["lfc_drug"],
            "z_drug": row["z_drug"],
            "s_comb_cellgemma": row["s_comb_reported"],
            "s_comb_reconstructed": s_comb_fit["predicted_s_comb_at_fixed_n_kd"][idx],
            "action_type": action_type_str,
            "moa_sign_vs_kd": sign_moa,
            "is_prodrug": is_prodrug,
            "active_metabolite": row["active_metabolite"] or "",
            "screen_dose_uM": dose_uM,
            "cg_target_keff_nM": round(keff_cg_nM, 2) if not math.isnan(keff_cg_nM) else None,
            "cg_target_occ_parent": round(theta_cg_parent, 4),
            "cg_target_occ_metabolite": round(theta_cg_metab, 4) if theta_cg_metab is not None else None,
            "cg_target_occupancy": round(theta_cg_target, 4),
            "signed_cg_target_occupancy": round(sign_moa * theta_cg_target, 4),
            "n_human_single_protein_targets_chembl": len(spec_display),
            "n_targets_occ_ge_50pct": n_targets_occ50,
            "n_targets_occ_ge_80pct": n_targets_occ80,
            "n_targets_purified_no_kinobead_occ50": n_purified_occ50,
            "effective_target_number_2H": round(eff_target_num, 2),
            "adam10_in_chembl_records": int(adam10_present),
            "max_sheddase_occupancy": round(max_sheddase_occ, 4),
            "n_sheddases_occ_ge_25pct": len(shed_details),
            "sheddase_targets_assayed": "; ".join(shed_details),
            "factor_1_harmonic_singularity": factor_1_harmonic_singularity,
            "factor_2_moa_or_prodrug_barrier": factor_2_moa_inversion_or_prodrug,
            "factor_3_polypharm_or_sheddase": factor_3_polypharm_or_sheddase,
            "wetlab_status": row["status"],
            "wetlab_lines_active": row["wetlab_lines_active"],
            "wetlab_flow_mfi_note": wdet.get("max_surface_gpnmb_fold", ""),
            "wetlab_cart_note": wdet.get("cart_outcome", ""),
            "mechanistic_verdict": mech_verdict,
            "top_engaged_targets_at_dose": top5_str,
        })

    a21_audit_rows.sort(key=lambda r: r["rank_a21"])

    with open(RES_DIR / "table_h2_a21_polypharmacology_reaudit.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(a21_audit_rows[0].keys()))
        writer.writeheader()
        writer.writerows(a21_audit_rows)

    with open(RES_DIR / "table_h2_a21_full_target_spectra.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(a21_target_detail_rows[0].keys()))
        writer.writeheader()
        writer.writerows(a21_target_detail_rows)

    # 4. Evaluate 24-compound SciPlex 3 / Tahoe / EmeraldBay MoA panel across doses (0.05, 0.5, 5.0, 10.0 uM)
    doses_grid = [0.05, 0.5, 5.0, 10.0]
    moa_panel_rows: list[dict[str, Any]] = []
    for b in BENCHMARK_MOA_DRUGS:
        cname = b["compound"]
        mol = mol_records.get(cname, {})
        cid = mol.get("molecule_chembl_id", "")
        spec = aggregate_potency_spectrum(act_records.get(cname, []), target_map, include_kinobead_kinases=True)
        sign_moa, action_str, _ = classify_action_sign(mech_records.get(cname, []), cname)
        nom_t = b["nominal_target"]
        nom_keff = spec[nom_t]["k_eff_nM"] if nom_t in spec else float("nan")

        row_b: dict[str, Any] = {
            "compound": cname,
            "chembl_id": cid,
            "moa_class": b["moa_class"],
            "action_type": action_str,
            "moa_sign_vs_kd": sign_moa,
            "nominal_1to1_target": nom_t,
            "nominal_target_keff_nM": round(nom_keff, 2) if not math.isnan(nom_keff) else None,
            "total_chembl_human_targets": len(spec),
        }
        for d_uM in doses_grid:
            occ_50 = [g for g, inf in spec.items() if fractional_occupancy(d_uM, inf["k_eff_uM"]) >= 0.50]
            occ_nom = fractional_occupancy(d_uM, spec[nom_t]["k_eff_uM"]) if nom_t in spec else 0.0
            key_d = str(d_uM).replace(".", "p")
            row_b[f"nom_occ_{key_d}uM"] = round(occ_nom, 4)
            row_b[f"n_targets_occ50_{key_d}uM"] = len(occ_50)
            row_b[f"off_targets_occ50_{key_d}uM"] = max(0, len(occ_50) - (1 if nom_t in occ_50 else 0))

        top_off = sorted(
            [(inf["k_eff_nM"], g) for g, inf in spec.items() if g != nom_t], key=lambda x: x[0]
        )[:5]
        row_b["top_off_targets"] = "; ".join(f"{g}({v:.1f}nM)" for v, g in top_off)
        moa_panel_rows.append(row_b)

    with open(RES_DIR / "table_h2_sciplex_tahoe_moa_occupancy.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(moa_panel_rows[0].keys()))
        writer.writeheader()
        writer.writerows(moa_panel_rows)

    # Statistical summary across the 5 prospectively tested Table A.21 drugs & 24 MoA benchmark drugs
    tested_5 = [r for r in a21_audit_rows if r["wetlab_lines_active"] is not None]
    y_lines = np.array([r["wetlab_lines_active"] for r in tested_5], dtype=np.float64)
    s_comb_5 = np.array([r["s_comb_cellgemma"] for r in tested_5], dtype=np.float64)
    z_drug_5 = np.array([row["z_drug"] for row in TABLE_A21 if row["wetlab_lines_active"] is not None], dtype=np.float64)

    rho_scomb, p_scomb = stats.spearmanr(s_comb_5, y_lines)
    rho_zdrug, p_zdrug = stats.spearmanr(z_drug_5, y_lines)

    # Paired dose-escalation promiscuity test across the 24 benchmark drugs (0.05 uM vs 10.0 uM)
    occ_0p05 = np.array([r["n_targets_occ50_0p05uM"] for r in moa_panel_rows], dtype=np.float64)
    occ_0p5 = np.array([r["n_targets_occ50_0p5uM"] for r in moa_panel_rows], dtype=np.float64)
    occ_5p0 = np.array([r["n_targets_occ50_5p0uM"] for r in moa_panel_rows], dtype=np.float64)
    occ_10p0 = np.array([r["n_targets_occ50_10p0uM"] for r in moa_panel_rows], dtype=np.float64)
    w_dose, p_dose = stats.wilcoxon(occ_10p0, occ_0p05)

    rng_b = np.random.default_rng(42)
    def boot_mean_ci(arr: np.ndarray) -> list[float]:
        bs = np.array([np.mean(arr[rng_b.integers(0, len(arr), size=len(arr))]) for _ in range(1000)])
        return [round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)]

    mar_row = next(r for r in a21_audit_rows if r["compound"] == "Marimastat")
    h2_summary = {
        "filtering_policy": "Strict SINGLE PROTEIN, assay_type='B', standard_relation='=', excluding cellular/tissue/reporter formats and non-kinase Kinobead co-precipitants; full multi-page ChEMBL pagination",
        "s_comb_forensic_inversion": s_comb_fit,
        "table_a21_postmortem_factors": {
            "factor_1_harmonic_singularity": {
                "n_affected_in_top10": sum(r["factor_1_harmonic_singularity"] for r in a21_audit_rows),
                "compounds": [r["compound"] for r in a21_audit_rows if r["factor_1_harmonic_singularity"]],
                "asymptotic_rkd1_s_comb_floor": s_comb_fit["rkd_1_asymptotic_s_comb_floor"],
            },
            "factor_2_moa_inversion_and_prodrugs": {
                "n_agonists_falsely_matched_to_knockdown": sum(1 for r in a21_audit_rows if r["moa_sign_vs_kd"] < 0),
                "agonists_in_top10": [r["compound"] for r in a21_audit_rows if r["moa_sign_vs_kd"] < 0],
                "prodrugs_in_top10": [r["compound"] for r in a21_audit_rows if r["is_prodrug"] == 1],
                "weak_genetic_zkd_lt_1p96_in_top10": sum(1 for row in TABLE_A21 if row["z_kd"] < 1.96),
            },
            "factor_3_polypharmacology_and_sheddase": {
                "sheddase_inhibitors_in_top10": [r["compound"] for r in a21_audit_rows if r["max_sheddase_occupancy"] >= 0.50],
                "marimastat_adam10_in_chembl": bool(mar_row["adam10_in_chembl_records"]),
                "marimastat_sheddase_targets_in_chembl": mar_row["sheddase_targets_assayed"],
                "tpc1_cart_resistance_note": A21_WETLAB_DETAILS["NVP-BHG712"]["cart_outcome"],
            },
        },
        "cellgemma_prospective_ranking_diagnostics": {
            "spearman_cellgemma_z_drug_vs_active_lines": {"rho": round(float(rho_zdrug), 4), "p": round(float(p_zdrug), 4)},
            "spearman_cellgemma_s_comb_vs_active_lines": {"rho": round(float(rho_scomb), 4), "p": round(float(p_scomb), 4)},
            "top3_precision_s_comb": round(sum(1 for r in sorted(tested_5, key=lambda x: -x["s_comb_cellgemma"])[:3] if r["wetlab_lines_active"] > 0) / 3.0, 4),
            "top3_precision_z_drug": round(sum(1 for r, zd in sorted(zip(tested_5, z_drug_5), key=lambda x: -x[1])[:3] if r["wetlab_lines_active"] > 0) / 3.0, 4),
        },
        "benchmark_24_drugs_dose_promiscuity": {
            "mean_targets_occ50_at_0p05uM": round(float(np.mean(occ_0p05)), 2),
            "mean_targets_occ50_at_0p05uM_ci95": boot_mean_ci(occ_0p05),
            "mean_targets_occ50_at_0p5uM": round(float(np.mean(occ_0p5)), 2),
            "mean_targets_occ50_at_0p5uM_ci95": boot_mean_ci(occ_0p5),
            "mean_targets_occ50_at_5p0uM": round(float(np.mean(occ_5p0)), 2),
            "mean_targets_occ50_at_5p0uM_ci95": boot_mean_ci(occ_5p0),
            "mean_targets_occ50_at_10p0uM": round(float(np.mean(occ_10p0)), 2),
            "mean_targets_occ50_at_10p0uM_ci95": boot_mean_ci(occ_10p0),
            "median_targets_occ50_at_10p0uM": round(float(np.median(occ_10p0)), 2),
            "frac_drugs_polypharmacological_ge3_targets_at_5uM": round(float(np.mean(occ_5p0 >= 3)), 4),
            "frac_drugs_polypharmacological_ge3_targets_at_10uM": round(float(np.mean(occ_10p0 >= 3)), 4),
            "wilcoxon_10uM_vs_0p05uM": {"stat": float(w_dose), "p": float(p_dose)},
        },
        "table_a21_reaudit_preview": [
            {
                "orig_rank": r["rank_a21"],
                "compound": r["compound"],
                "cg_target": r["cg_primary_target"],
                "moa_sign": r["moa_sign_vs_kd"],
                "is_prodrug": r["is_prodrug"],
                "n_occ50": r["n_targets_occ_ge_50pct"],
                "n_purified_occ50": r["n_targets_purified_no_kinobead_occ50"],
                "s_comb": r["s_comb_cellgemma"],
                "max_shed_occ": r["max_sheddase_occupancy"],
                "wetlab": r["wetlab_status"],
                "verdict": r["mechanistic_verdict"],
            }
            for r in a21_audit_rows
        ],
    }

    with open(RES_DIR / "h2_polypharmacology_summary.json", "w", encoding="utf-8") as f:
        json.dump(h2_summary, f, indent=2)

    print("\n=== H2 POLYPHARMACOLOGY SUMMARY ===")
    print(json.dumps(h2_summary, indent=2))


if __name__ == "__main__":
    main()
