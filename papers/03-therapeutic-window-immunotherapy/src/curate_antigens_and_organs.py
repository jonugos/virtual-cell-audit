"""Curate 14 solid-tumor CAR-T/ADC antigens and healthy vital-organ risk profiles via OpenTargets, ClinicalTrials.gov (Essie-scoped), GTEx v10, and HPA v24 (IHC + Single-Cell Consensus)."""

from __future__ import annotations

import io
import json
import math
import os
import runpy
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polite_http.http_client as _polite_hc
import requests

# Disable Windows msvcrt 0-byte file lock spin while preserving polite_http's per-host QPS rate limiter
_polite_hc._HAS_FILE_LOCK = False

from constants import (
    ANTIGEN_SYMBOLS,
    SOLID_TUMOR_ANTIGENS,
    VITAL_ORGAN_SYSTEMS,
)

ROOT_DIR = Path(__file__).resolve().parents[3]
PAPER_DIR = Path(__file__).resolve().parents[1]
RAW_API_DIR = PAPER_DIR / "data" / "raw_api"
DATA_DIR = PAPER_DIR / "data"
RESULTS_DIR = PAPER_DIR / "results"
SHARED_CACHE = ROOT_DIR / "shared" / "data_cache"

CLI_ROOT = Path(os.environ.get("BIO_CLI_ROOT", "."))
HPA_CLI = Path(os.environ.get("HPA_CLI", str(CLI_ROOT / "hpa_cli.py")))
GTEX_CLI = Path(os.environ.get("GTEX_CLI", str(CLI_ROOT / "gtex_cli.py")))
OT_CLI = Path(os.environ.get("OT_CLI", str(CLI_ROOT / "query_opentargets.py")))
CT_CLI = Path(os.environ.get("CT_CLI", str(CLI_ROOT / "clinical_trials_api.py")))

IHC_SCORE_MAP = {
    "not detected": 0.0,
    "low": 1.0,
    "medium": 2.0,
    "high": 3.0,
}

# Fallback subcellular membrane annotation from UniProt/OpenTargets when HPA IF is not assayed (e.g., GPNMB, FOLR1)
SUBCELL_FALLBACK: dict[str, str] = {
    "GPNMB": "Plasma membrane; Melanosome; Endosome (UniProt Q14956)",
    "FOLR1": "Cell membrane; GPI-anchored (UniProt P15328)",
}

# Essie field-scoped clinical trial search terms targeting InterventionName/BriefTitle/OfficialTitle (never matching English words in eligibility prose)
def _scoped(terms: str) -> str:
    return f"(AREA[InterventionName]({terms}) OR AREA[BriefTitle]({terms}) OR AREA[OfficialTitle]({terms}))"


_CAR_MODALITY = '(AREA[InterventionName]("CAR" OR "chimeric antigen receptor" OR "CAR-T" OR "CAR-NK") OR AREA[BriefTitle]("CAR" OR "CAR-T" OR "CAR-NK" OR "chimeric antigen receptor") OR AREA[OfficialTitle]("chimeric antigen receptor" OR "CAR-T" OR "CAR T"))'

ANTIGEN_TRIAL_QUERIES: dict[str, dict[str, str]] = {
    "GPNMB": {
        "any_targeted": _scoped('"GPNMB" OR "glembatumumab vedotin" OR "CR011" OR "CDX-011"'),
        "cart": f'{_scoped(""" "GPNMB" OR "CR011" """)} AND {_CAR_MODALITY}',
        "adc": _scoped('"glembatumumab vedotin" OR "CDX-011"') + ' OR (' + _scoped('"GPNMB"') + ' AND AREA[InterventionName]("conjugate" OR "ADC"))',
    },
    "MSLN": {
        "any_targeted": _scoped('"mesothelin" OR "anetumab ravtansine" OR "gavo-cel" OR "amatuximab" OR "SS1P" OR "LMB-100"'),
        "cart": f'{_scoped(""" "mesothelin" OR "MSLN" """)} AND {_CAR_MODALITY}',
        "adc": _scoped('"anetumab ravtansine" OR "BMS-986148" OR "DMOT4039A"') + ' OR (' + _scoped('"mesothelin"') + ' AND AREA[InterventionName]("conjugate" OR "ADC"))',
    },
    "ERBB2": {
        "any_targeted": _scoped('"trastuzumab deruxtecan" OR "T-DXd" OR "trastuzumab emtansine" OR "T-DM1" OR "disitamab vedotin" OR "HER2 CAR" OR "ERBB2 CAR"'),
        "cart": f'{_scoped(""" "HER2" OR "ERBB2" """)} AND {_CAR_MODALITY}',
        "adc": _scoped('"trastuzumab deruxtecan" OR "T-DXd" OR "trastuzumab emtansine" OR "T-DM1" OR "disitamab vedotin" OR "trastuzumab duocarmazine"'),
    },
    "TACSTD2": {
        "any_targeted": _scoped('"TROP2" OR "TROP-2" OR "TACSTD2" OR "sacituzumab govitecan" OR "datopotamab deruxtecan" OR "sacituzumab tirumotecan"'),
        "cart": f'{_scoped(""" "TROP2" OR "TROP-2" OR "TACSTD2" """)} AND {_CAR_MODALITY}',
        "adc": _scoped('"sacituzumab govitecan" OR "datopotamab deruxtecan" OR "sacituzumab tirumotecan" OR "SKB264" OR "ESG401"'),
    },
    "CD276": {
        "any_targeted": _scoped('"B7-H3" OR "B7H3" OR "CD276" OR "ifinatamab deruxtecan" OR "vobramitamab duocarmazine" OR "HS-20093"'),
        "cart": f'{_scoped(""" "B7-H3" OR "B7H3" OR "CD276" """)} AND {_CAR_MODALITY}',
        "adc": _scoped('"ifinatamab deruxtecan" OR "vobramitamab duocarmazine" OR "HS-20093" OR "MGC018" OR "DS-7300"'),
    },
    "CLDN18": {
        "any_targeted": _scoped('"CLDN18.2" OR "CLDN18" OR "Claudin 18.2" OR "zolbetuximab" OR "CT041" OR "satricabtagene" OR "IBI343"'),
        "cart": f'{_scoped(""" "CLDN18.2" OR "Claudin 18.2" OR "CLDN18" OR "CT041" OR "satricabtagene" """)} AND {_CAR_MODALITY}',
        "adc": _scoped('"IBI343" OR "CMG901" OR "LM-302" OR "SYSA1801"') + ' OR (' + _scoped('"CLDN18.2" OR "Claudin 18.2"') + ' AND AREA[InterventionName]("conjugate" OR "ADC"))',
    },
    "DLL3": {
        "any_targeted": _scoped('"DLL3" OR "tarlatamab" OR "rovalpituzumab tesirine" OR "AMG 119" OR "LB2102" OR "ZL-1310"'),
        "cart": f'{_scoped(""" "DLL3" OR "AMG 119" OR "LB2102" """)} AND {_CAR_MODALITY}',
        "adc": _scoped('"rovalpituzumab tesirine" OR "Rova-T" OR "ZL-1310"') + ' OR (' + _scoped('"DLL3"') + ' AND AREA[InterventionName]("conjugate" OR "ADC"))',
    },
    "GPC3": {
        "any_targeted": _scoped('"GPC3" OR "Glypican-3" OR "Glypican 3" OR "C-CAR031" OR "codrituzumab"'),
        "cart": f'{_scoped(""" "GPC3" OR "Glypican-3" OR "Glypican 3" OR "C-CAR031" """)} AND {_CAR_MODALITY}',
        "adc": _scoped('"GPC3"') + ' AND AREA[InterventionName]("conjugate" OR "ADC")',
    },
    "FOLR1": {
        "any_targeted": _scoped('"mirvetuximab soravtansine" OR "luveltamab tazevibulin" OR "farletuzumab ecteribulin" OR "rinatabart sesutecan" OR "FOLR1 CAR"'),
        "cart": f'{_scoped(""" "folate receptor alpha" OR "FOLR1" OR "FRalpha" OR "FR-alpha" """)} AND {_CAR_MODALITY}',
        "adc": _scoped('"mirvetuximab soravtansine" OR "luveltamab tazevibulin" OR "farletuzumab ecteribulin" OR "rinatabart sesutecan" OR "IMGN853"'),
    },
    "CEACAM5": {
        "any_targeted": _scoped('"CEACAM5" OR "carcinoembryonic antigen" OR "tusamitamab ravtansine" OR "labetuzumab govitecan" OR "precemtabart tocentecan" OR "CEA CAR"'),
        "cart": f'{_scoped(""" "CEACAM5" OR "carcinoembryonic antigen" OR "CEA CAR" OR "CEA-CAR" OR "CEA-targeted" OR "CEA-directed" """)} AND {_CAR_MODALITY}',
        "adc": _scoped('"tusamitamab ravtansine" OR "labetuzumab govitecan" OR "precemtabart tocentecan" OR "SAR408701" OR "M9140"'),
    },
    "EGFR": {
        "any_targeted": _scoped('"depatuxizumab mafodotin" OR "BL-B01D1" OR "MRG003" OR "EGFR CAR" OR "EGFRvIII CAR"'),
        "cart": f'{_scoped(""" "EGFR" OR "EGFRvIII" """)} AND {_CAR_MODALITY}',
        "adc": _scoped('"depatuxizumab mafodotin" OR "ABT-414" OR "BL-B01D1" OR "MRG003"'),
    },
    "MET": {
        "any_targeted": _scoped('"c-Met" OR "c-MET" OR "MET proto-oncogene" OR "HGFR" OR "MET-directed" OR "MET CAR" OR "telisotuzumab vedotin" OR "Teliso-V" OR "ABBV-399" OR "ABBV-400" OR "REGN5093-M114" OR "RC108" OR "MYTX-011"'),
        "cart": f'{_scoped(""" "c-Met" OR "c-MET" OR "MET proto-oncogene" OR "HGFR" OR "MET-directed" OR "MET CAR" OR "MET-CAR" """)} AND {_CAR_MODALITY}',
        "adc": _scoped('"telisotuzumab" OR "ABBV-399" OR "ABBV-400" OR "REGN5093-M114" OR "SHR-A1403" OR "RC108" OR "MYTX-011"') + ' OR (' + _scoped('"c-Met" OR "c-MET" OR "HGFR"') + ' AND AREA[InterventionName]("conjugate" OR "ADC"))',
    },
    "NECTIN4": {
        "any_targeted": _scoped('"enfortumab vedotin" OR "Nectin-4" OR "NECTIN4" OR "zelenectide pevedotin" OR "9MW2821" OR "CRB-701"'),
        "cart": f'{_scoped(""" "Nectin-4" OR "NECTIN4" """)} AND {_CAR_MODALITY}',
        "adc": _scoped('"enfortumab vedotin" OR "zelenectide pevedotin" OR "9MW2821" OR "CRB-701" OR "BT8009"'),
    },
    "MUC16": {
        "any_targeted": _scoped('"MUC16" OR "MUC16ecto" OR "ubamatamab" OR "sofituzumab vedotin" OR "DMUC4064A" OR "4H11"'),
        "cart": f'{_scoped(""" "MUC16" OR "MUC16ecto" OR "CA-125" """)} AND {_CAR_MODALITY}',
        "adc": _scoped('"sofituzumab vedotin" OR "DMUC4064A" OR "DMUC5754A"') + ' OR (' + _scoped('"MUC16"') + ' AND AREA[InterventionName]("conjugate" OR "ADC"))',
    },
}


def run_cli_cached(script: Path, args: list[str], out_path: Path) -> Any:
    """Execute external database CLI helper in-process if not cached."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 2:
        with open(out_path, encoding="utf-8") as f:
            return json.load(f)
    old_argv = sys.argv[:]
    try:
        sys.argv = [script.name] + args
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as exc:
        if exc.code not in (0, None):
            raise RuntimeError(f"CLI exited with code {exc.code}: {script.name} {args}") from exc
    finally:
        sys.argv = old_argv
    if not out_path.exists():
        raise RuntimeError(f"CLI did not produce {out_path}: {script.name} {args}")
    with open(out_path, encoding="utf-8") as f:
        return json.load(f)


def fetch_hpa_v24_single_cell_table() -> pd.DataFrame:
    """Download and parse Human Protein Atlas v24 Single-Cell Type consensus transcriptomes (`rna_single_cell_type.tsv.zip`)."""
    SHARED_CACHE.mkdir(parents=True, exist_ok=True)
    zip_path = SHARED_CACHE / "hpa_v24_rna_single_cell_type.tsv.zip"
    if not zip_path.exists() or zip_path.stat().st_size < 1_000_000:
        r = requests.get("https://www.proteinatlas.org/download/tsv/rna_single_cell_type.tsv.zip", timeout=90)
        r.raise_for_status()
        zip_path.write_bytes(r.content)
    with zipfile.ZipFile(zip_path) as zf:
        inner = [n for n in zf.namelist() if n.endswith(".tsv")][0]
        with zf.open(inner) as f:
            df = pd.read_csv(f, sep="\t")
    # Standardize value column name (`nCPM` in HPA v24, previously `nTPM`)
    val_col = "nCPM" if "nCPM" in df.columns else "nTPM"
    df = df.rename(columns={"Gene": "ensembl_id", "Gene name": "gene_symbol", "Cell type": "cell_type", val_col: "ncpm"})
    df["cell_type_lower"] = df["cell_type"].astype(str).str.strip().str.lower()
    return df


def compute_tau_specificity(vals: list[float]) -> float:
    """Compute Yanai et al. tissue-specificity index tau on log2(TPM + 1)."""
    arr = np.log2(np.maximum(0.0, np.asarray(vals, dtype=np.float64)) + 1.0)
    mx = float(arr.max())
    if mx <= 1e-8 or arr.size <= 1:
        return 0.0
    return float(np.sum(1.0 - (arr / mx)) / (arr.size - 1))


def main() -> None:
    RAW_API_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    pinned_ens = {str(a["symbol"]): str(a["ensembl_id"]) for a in SOLID_TUMOR_ANTIGENS}
    extra_genes = ["ADAM10", "ADAM17", "MMP14", "ICAM1", "FAS", "TNFRSF10B", "BCL2L1", "MCL1", "CFLAR", "CD274"]
    all_query_genes = ANTIGEN_SYMBOLS + extra_genes

    print(f"[1/5] Resolving Ensembl & GENCODE IDs and querying GTEx v10 across 54 tissues for {len(all_query_genes)} genes...")
    gene_ids: dict[str, dict[str, str]] = {}
    gtex_rows: list[dict[str, Any]] = []

    for sym in all_query_genes:
        hpa_id_data = run_cli_cached(
            HPA_CLI,
            ["resolve-ensembl-id", sym, "--output", str(RAW_API_DIR / "hpa" / f"{sym}_id.json")],
            RAW_API_DIR / "hpa" / f"{sym}_id.json",
        )
        gtex_id_data = run_cli_cached(
            GTEX_CLI,
            ["resolve-gencode-id", sym, "--output", str(RAW_API_DIR / "gtex" / f"{sym}_id.json")],
            RAW_API_DIR / "gtex" / f"{sym}_id.json",
        )
        ens_id = pinned_ens.get(sym, hpa_id_data["ensembl_id"])
        gencode_id = gtex_id_data["gencode_id"]
        gene_ids[sym] = {"ensembl_id": ens_id, "gencode_id": gencode_id}

        gtex_expr = run_cli_cached(
            GTEX_CLI,
            ["get-median-expression", gencode_id, "--output", str(RAW_API_DIR / "gtex" / f"{sym}_median_tpm.json")],
            RAW_API_DIR / "gtex" / f"{sym}_median_tpm.json",
        )
        for rec in gtex_expr:
            gtex_rows.append(
                {
                    "gene_symbol": sym,
                    "ensembl_id": ens_id,
                    "gencode_id": gencode_id,
                    "tissue_id": rec.get("tissueSiteDetailId", ""),
                    "median_tpm": float(rec.get("median", 0.0)),
                }
            )

    gtex_df = pd.DataFrame(gtex_rows)
    gtex_df.to_csv(DATA_DIR / "gtex_54tissues_panel.csv", index=False)
    print(f"   Saved GTEx 54-tissue matrix ({len(gtex_df)} gene-tissue pairs).")

    print("[2/5] Loading HPA v24 Single-Cell Consensus (`rna_single_cell_type.tsv.zip`), full gene JSONs, & IHC...")
    hpa_sc_df = fetch_hpa_v24_single_cell_table()
    target_ens_set = {gene_ids[s]["ensembl_id"] for s in all_query_genes}
    sc_sub = hpa_sc_df[hpa_sc_df["ensembl_id"].isin(target_ens_set)].copy()
    sc_lookup: dict[tuple[str, str], float] = {
        (str(r["ensembl_id"]), str(r["cell_type_lower"])): float(r["ncpm"])
        for _, r in sc_sub.iterrows()
    }
    sc_export: dict[str, dict[str, float]] = {}
    for sym in ANTIGEN_SYMBOLS + ["ADAM10", "ADAM17", "MMP14", "TIMP3", "PVR", "BCL2L1", "RET"]:
        ens_id = gene_ids.get(sym, {}).get("ensembl_id")
        if not ens_id:
            continue
        sc_export[sym] = {
            org_k: round(float(sc_lookup.get((ens_id, str(org_cfg["hpa_sc_cell_type"])), 0.0)), 3)
            for org_k, org_cfg in VITAL_ORGAN_SYSTEMS.items()
        }
    (DATA_DIR / "hpa_v24_sc_organ_ncpm.json").write_text(json.dumps(sc_export, indent=2), encoding="utf-8")

    hpa_summary: dict[str, dict[str, Any]] = {}
    hpa_ihc_rows: list[dict[str, Any]] = []
    for sym in ANTIGEN_SYMBOLS + ["ADAM10", "ADAM17", "MMP14"]:
        ens_id = gene_ids[sym]["ensembl_id"]
        entry = run_cli_cached(
            HPA_CLI,
            ["get-atlas-entry", ens_id, "--output", str(RAW_API_DIR / "hpa" / f"{sym}_entry.json")],
            RAW_API_DIR / "hpa" / f"{sym}_entry.json",
        )
        ihc_list = run_cli_cached(
            HPA_CLI,
            ["get-tissue-expression", ens_id, "--output", str(RAW_API_DIR / "hpa" / f"{sym}_ihc.json")],
            RAW_API_DIR / "hpa" / f"{sym}_ihc.json",
        )
        full_p = RAW_API_DIR / "hpa" / f"{sym}_full_v24.json"
        if not full_p.exists():
            rj = requests.get(f"https://www.proteinatlas.org/{ens_id}.json", timeout=30)
            rj.raise_for_status()
            full_p.write_text(rj.text, encoding="utf-8")
        full_entry = json.loads(full_p.read_text(encoding="utf-8"))

        subcell_main = full_entry.get("Subcellular main location") or entry.get("Subcellular main location") or []
        subcell_all = full_entry.get("Subcellular location") or entry.get("Subcellular location") or []
        if isinstance(subcell_main, str):
            subcell_main = [subcell_main]
        if isinstance(subcell_all, str):
            subcell_all = [subcell_all]
        subcell_str = "; ".join(subcell_main) if subcell_main else ("; ".join(subcell_all) if subcell_all else SUBCELL_FALLBACK.get(sym, "Membrane (UniProt curated)"))

        ihc_assayed = len(ihc_list) > 0
        rel_ihc = full_entry.get("Reliability (IH)") or (entry.get("RNA_protein_agreement") or {}).get("reliability")
        if not rel_ihc:
            rel_ihc = "Not assayed in HPA v24" if not ihc_assayed else "Assayed"

        hpa_summary[sym] = {
            "subcell_main": subcell_str,
            "ihc_assayed": ihc_assayed,
            "n_ihc_tissues": len(ihc_list),
            "ihc_reliability": str(rel_ihc),
        }
        for rec in ihc_list:
            lvl_str = str(rec.get("level", "")).strip().lower()
            hpa_ihc_rows.append(
                {
                    "gene_symbol": sym,
                    "ensembl_id": ens_id,
                    "tissue": str(rec.get("tissue", "")).strip().lower(),
                    "organ": str(rec.get("organ", "")),
                    "level": str(rec.get("level", "")),
                    "ihc_score": IHC_SCORE_MAP.get(lvl_str, np.nan),
                }
            )
    hpa_ihc_df = pd.DataFrame(hpa_ihc_rows)
    hpa_ihc_df.to_csv(DATA_DIR / "hpa_ihc_normal_tissues.csv", index=False)

    print("[3/5] Querying Open Targets Platform (tractability, known drugs, safety liabilities)...")
    ot_summary: dict[str, dict[str, Any]] = {}
    stage_to_int = {"PHASE_0": 0, "PHASE_1": 1, "PHASE_2": 2, "PHASE_3": 3, "APPROVAL": 4}
    ot_gql = """
    query targetDrugsSafety($id: String!) {
      target(ensemblId: $id) {
        id
        approvedSymbol
        approvedName
        safetyLiabilities {
          event
          effects { direction }
          biosamples { tissueLabel }
        }
        drugAndClinicalCandidates {
          count
          rows {
            maxClinicalStage
            drug {
              id
              name
              drugType
              maximumClinicalStage
            }
          }
        }
      }
    }
    """
    for sym in ANTIGEN_SYMBOLS:
        ens_id = gene_ids[sym]["ensembl_id"]
        drug_data = run_cli_cached(
            OT_CLI,
            ["--output", str(RAW_API_DIR / "opentargets" / f"{sym}_druggability.json"), "get-target-druggability", ens_id],
            RAW_API_DIR / "opentargets" / f"{sym}_druggability.json",
        )
        kd_data = run_cli_cached(
            OT_CLI,
            [
                "--limit",
                "100",
                "--output",
                str(RAW_API_DIR / "opentargets" / f"{sym}_knowndrugs.json"),
                "custom-query",
                ot_gql,
                "--variables",
                json.dumps({"id": ens_id}),
            ],
            RAW_API_DIR / "opentargets" / f"{sym}_knowndrugs.json",
        )
        tgt = kd_data.get("target") or {}
        kd_block = tgt.get("drugAndClinicalCandidates") or {}
        kd_rows = [r for r in (kd_block.get("rows") or []) if isinstance(r, dict) and "_truncated" not in r]
        unique_drugs = {r["drug"]["id"]: r for r in kd_rows if r.get("drug")}
        max_phase = max(
            [stage_to_int.get(str(r.get("maxClinicalStage") or ""), 0) for r in kd_rows]
            + [stage_to_int.get(str((r.get("drug") or {}).get("maximumClinicalStage") or ""), 0) for r in kd_rows],
            default=0,
        )
        safety_events = sorted({str(s.get("event")) for s in (tgt.get("safetyLiabilities") or []) if isinstance(s, dict) and s.get("event")})
        ot_summary[sym] = {
            "ot_unique_drugs": len(unique_drugs),
            "ot_max_clinical_phase": max_phase,
            "ot_safety_liabilities": "; ".join(safety_events[:5]) if safety_events else "None curated in OT",
        }

    print("[4/5] Querying Essie-scoped ClinicalTrials.gov interventional CAR-T & ADC trials (eliminating 'MET' English matches)...")
    ct_dir = RAW_API_DIR / "clinicaltrials_v2"
    ct_dir.mkdir(parents=True, exist_ok=True)
    ct_summary: dict[str, dict[str, Any]] = {}
    for sym in ANTIGEN_SYMBOLS:
        q_map = ANTIGEN_TRIAL_QUERIES[sym]
        counts: dict[str, Any] = {}
        for q_key, q_expr in q_map.items():
            out_f = ct_dir / f"{sym}_{q_key}.json"
            res = run_cli_cached(
                CT_CLI,
                [
                    "search",
                    "--condition",
                    "cancer OR carcinoma OR tumor OR mesothelioma OR glioma OR sarcoma",
                    "--study-type",
                    "INTERVENTIONAL",
                    "--term",
                    q_expr,
                    "--fields",
                    "NCTId,BriefTitle,OverallStatus,Phase",
                    "--limit",
                    "10",
                    "--count-total",
                    "--output",
                    str(out_f),
                ],
                out_f,
            )
            counts[q_key] = int(res.get("totalCount") or len(res.get("studies") or []))
            if q_key == "cart":
                ncts = [
                    f"{s['protocolSection']['identificationModule']['nctId']} ({s['protocolSection']['identificationModule']['briefTitle'][:55]})"
                    for s in (res.get("studies") or [])[:2]
                ]
                counts["sample_cart_ncts"] = "; ".join(ncts)
            if q_key == "any_targeted":
                ncts = [
                    s.get("protocolSection", {}).get("identificationModule", {}).get("nctId", "")
                    for s in (res.get("studies") or [])[:4]
                ]
                counts["sample_ncts"] = ", ".join([n for n in ncts if n])
        ct_summary[sym] = counts
        print(f"   {sym:8s}: total={counts['any_targeted']:4d} | CAR-T={counts['cart']:3d} | ADC={counts['adc']:3d} | ex: {counts.get('sample_cart_ncts','')[:90]}")

    print("[5/5] Assembling 14-antigen × 6-vital-organ Basal Hazard Matrix (missing IHC preserved as NaN, never 0.0)...")
    gtex_tissues_available = sorted(gtex_df["tissue_id"].unique())
    organ_gtex_map = {
        "lung_alveolar": [t for t in gtex_tissues_available if t.lower() == "lung"],
        "heart_cardiomyocyte": [t for t in gtex_tissues_available if t.lower().startswith("heart_") or t.lower() == "artery_coronary"],
        "liver_hepatocyte": [t for t in gtex_tissues_available if t.lower() == "liver"],
        "kidney_renal": [t for t in gtex_tissues_available if t.lower().startswith("kidney_")],
        "brain_cns": [t for t in gtex_tissues_available if t.lower().startswith("brain_")],
        "mucosal_barrier_myeloid": [
            t
            for t in gtex_tissues_available
            if any(t.lower().startswith(p) for p in ("stomach", "colon_", "small_intestine", "esophagus_mucosa", "skin_not_sun", "whole_blood", "spleen"))
        ],
    }

    atlas_rows: list[dict[str, Any]] = []
    organ_basal_matrix: dict[str, dict[str, float]] = {}

    for ant_meta in SOLID_TUMOR_ANTIGENS:
        sym = str(ant_meta["symbol"])
        ens_id = gene_ids[sym]["ensembl_id"]
        sub_gtex = gtex_df[gtex_df["gene_symbol"] == sym]
        tau = compute_tau_specificity(sub_gtex["median_tpm"].tolist())
        peak_row = sub_gtex.sort_values("median_tpm", ascending=False).iloc[0]

        sub_ihc = hpa_ihc_df[hpa_ihc_df["gene_symbol"] == sym]
        ihc_assayed = bool(hpa_summary[sym]["ihc_assayed"])
        organ_basal_matrix[sym] = {}
        row_dict: dict[str, Any] = {
            "antigen": sym,
            "ensembl_id": ens_id,
            "name": ant_meta["name"],
            "modalities": "; ".join(ant_meta["modalities"]),  # type: ignore[arg-type]
            "primary_indications": "; ".join(ant_meta["primary_indications"]),  # type: ignore[arg-type]
            "primary_sheddases": "; ".join(ant_meta["primary_sheddases"]),  # type: ignore[arg-type]
            "hpa_subcell_main": hpa_summary[sym]["subcell_main"],
            "hpa_ihc_assayed": ihc_assayed,
            "hpa_ihc_reliability": hpa_summary[sym]["ihc_reliability"],
            "gtex_tau_specificity": round(tau, 4),
            "gtex_peak_tissue": str(peak_row["tissue_id"]),
            "gtex_peak_tpm": round(float(peak_row["median_tpm"]), 2),
            "ot_max_phase": ot_summary[sym]["ot_max_clinical_phase"],
            "ot_unique_drugs": ot_summary[sym]["ot_unique_drugs"],
            "ct_total_trials": ct_summary[sym]["any_targeted"],
            "ct_cart_trials": ct_summary[sym]["cart"],
            "ct_adc_trials": ct_summary[sym]["adc"],
            "ct_sample_ncts": ct_summary[sym]["sample_ncts"],
            "known_off_tumor_risks": "; ".join(ant_meta["known_off_tumor_risks"]),  # type: ignore[arg-type]
        }

        for org_key, org_cfg in VITAL_ORGAN_SYSTEMS.items():
            tids = organ_gtex_map[org_key]
            org_tpm = float(sub_gtex[sub_gtex["tissue_id"].isin(tids)]["median_tpm"].max()) if tids else 0.0
            sc_ct = str(org_cfg["hpa_sc_cell_type"])
            org_ncpm = float(sc_lookup.get((ens_id, sc_ct), 0.0))

            hpa_tlist = [t.lower() for t in org_cfg["hpa_tissues"]]  # type: ignore[union-attr]
            matched_ihc = sub_ihc[sub_ihc["tissue"].isin(hpa_tlist)]["ihc_score"].dropna()
            org_ihc = float(matched_ihc.max()) if (ihc_assayed and len(matched_ihc) > 0) else float("nan")

            rna_bulk_scaled = math.log1p(org_tpm * 0.025)
            rna_sc_scaled = math.log1p(org_ncpm * 0.015)
            rna_comp = 0.55 * rna_bulk_scaled + 0.45 * rna_sc_scaled

            if not math.isnan(org_ihc):
                ihc_scaled = (org_ihc / 3.0) * 0.90
                composite_basal = round(0.65 * rna_comp + 0.35 * ihc_scaled, 4)
            else:
                # Never penalize or zero-impute unassayed IHC genes (GPNMB, FOLR1, DLL3, GPC3); re-normalize over RNA modalities
                composite_basal = round(rna_comp, 4)

            row_dict[f"tpm_{org_key}"] = round(org_tpm, 2)
            row_dict[f"hpa_sc_ncpm_{org_key}"] = round(org_ncpm, 2)
            row_dict[f"ihc_{org_key}"] = np.nan if math.isnan(org_ihc) else org_ihc
            row_dict[f"basal_{org_key}"] = composite_basal
            organ_basal_matrix[sym][org_key] = composite_basal

        max_org = max(organ_basal_matrix[sym].items(), key=lambda kv: kv[1])
        row_dict["highest_risk_vital_organ"] = max_org[0]
        row_dict["max_vital_basal_hazard"] = max_org[1]
        atlas_rows.append(row_dict)

    atlas_df = pd.DataFrame(atlas_rows)
    atlas_df.to_csv(DATA_DIR / "antigen_organ_risk_atlas.csv", index=False)
    atlas_df.to_csv(RESULTS_DIR / "table1_antigen_risk_atlas.csv", index=False)
    (DATA_DIR / "organ_basal_hazard_matrix.json").write_text(json.dumps(organ_basal_matrix, indent=2), encoding="utf-8")

    # Explicit data integrity assertions
    assert atlas_df.loc[atlas_df["antigen"] == "MET", "ct_cart_trials"].iloc[0] < 35
    for unassayed in ("GPNMB", "FOLR1", "DLL3", "GPC3"):
        row_u = atlas_df[atlas_df["antigen"] == unassayed].iloc[0]
        assert bool(row_u["hpa_ihc_assayed"]) is False
        assert math.isnan(float(row_u["ihc_lung_alveolar"]))

    print("\n=== Completed Rescued Antigen × Vital-Organ Risk Atlas (14 Targets) ===")
    print(
        atlas_df[
            [
                "antigen",
                "hpa_ihc_assayed",
                "ct_cart_trials",
                "ct_adc_trials",
                "gtex_peak_tissue",
                "gtex_peak_tpm",
                "highest_risk_vital_organ",
                "max_vital_basal_hazard",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
