"""Curate empirical human cis-eQTL architecture (GTEx V10) and population allele-frequency
differentiation F_ST + LOEUF constraint (gnomAD v4) across 30 canonical immune perturbation,
sex-dimorphic cytokine, and clinical checkpoint response genes using public GTEx and gnomAD API helpers.
"""
from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import time
from pathlib import Path

GTEX_CLI = os.environ.get("GTEX_CLI", "gtex_cli.py")
GNOMAD_CONSTR = os.environ.get("GNOMAD_CONSTR", "get_gene_constraint.py")
GNOMAD_VAR = os.environ.get("GNOMAD_VAR", "get_variant_frequency.py")
UV_EXE = os.environ.get("UV_EXE", "uv")

SQ_DIR = Path(os.environ.get("API_CACHE_DIR", str(Path(__file__).resolve().parents[1] / "data" / "api_queries")))
OUT_DIR = Path(__file__).resolve().parents[3] / "papers" / "05-donor-ancestry-clinical-generalization" / "results"
SQ_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

GENES_30 = [
    # Top parse/dong ISGs & antiviral effectors
    ("OAS1", "ISG_Antiviral"),
    ("OAS3", "ISG_Antiviral"),
    ("IFI44L", "ISG_Antiviral"),
    ("MX1", "ISG_Antiviral"),
    ("ISG15", "ISG_Antiviral"),
    ("IFITM1", "ISG_Antiviral"),
    ("IFI6", "ISG_Antiviral"),
    ("RSAD2", "ISG_Antiviral"),
    ("IFIT3", "ISG_Antiviral"),
    ("IFI44", "ISG_Antiviral"),
    ("LY6E", "ISG_Antiviral"),
    ("CXCL10", "ISG_Chemokine"),
    ("APOL1", "Ancestry_Innate"),
    ("BST2", "ISG_Antiviral"),
    # Sex-dimorphic & pro-inflammatory cytokine / signaling regulators
    ("TLR7", "SexDimorphic_Sensor"),
    ("IL6", "Cytokine_Inflammatory"),
    ("TNF", "Cytokine_Inflammatory"),
    ("IL1B", "Cytokine_Inflammatory"),
    ("CCL2", "Cytokine_Inflammatory"),
    ("SOCS3", "Signaling_Core"),
    ("STAT1", "Signaling_Core"),
    ("STAT3", "Signaling_Core"),
    ("IRF1", "Signaling_Core"),
    ("IRF7", "Signaling_Core"),
    ("JAK1", "Signaling_Core"),
    ("NFKBIA", "Signaling_Core"),
    # Clinical TISCH2 cytolytic / MHC / housekeeping anchors
    ("GNLY", "Clinical_Cytolytic"),
    ("HLA-C", "Clinical_MHC"),
    ("B2M", "Housekeeping_MHC"),
    ("GAPDH", "Housekeeping_Glycolytic"),
]


def run_uv(args: list[str], timeout: int = 180) -> bool:
    env = os.environ.copy()
    env["PATH"] = str(Path.home() / ".local" / "bin") + os.pathsep + env.get("PATH", "")
    try:
        res = subprocess.run([UV_EXE, "run", *args], capture_output=True, text=True, env=env, timeout=timeout)
        return res.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def hudson_fst(p1: float, n1: int, p2: float, n2: int) -> float:
    """Unbiased Hudson estimator of pairwise F_ST (Bhatia et al., Genome Res 2013)."""
    if n1 <= 1 or n2 <= 1:
        return 0.0
    num = (p1 - p2) ** 2 - (p1 * (1.0 - p1)) / (n1 - 1) - (p2 * (1.0 - p2)) / (n2 - 1)
    den = p1 * (1.0 - p2) + p2 * (1.0 - p1)
    if den <= 1e-12:
        return 0.0
    return max(0.0, float(num / den))


def main() -> None:
    rows = []
    for idx, (gene, pathway_group) in enumerate(GENES_30, 1):
        # 1. Resolve GENCODE ID via GTEx CLI
        id_file = SQ_DIR / f"gtex_id_{gene}.json"
        if not id_file.exists():
            run_uv([GTEX_CLI, "resolve-gencode-id", gene, "--output", str(id_file)])
        gencode_id = ""
        if id_file.exists():
            id_data = json.loads(id_file.read_text(encoding="utf-8"))
            if isinstance(id_data, dict):
                gencode_id = id_data.get("gencode_id", "")
            elif isinstance(id_data, list) and id_data:
                gencode_id = id_data[0].get("gencodeId", "") or id_data[0].get("gencode_id", "")

        # 2. Median expression in Whole_Blood & EBV lymphocytes via GTEx CLI
        wb_tpm, lcl_tpm = None, None
        if gencode_id:
            expr_file = SQ_DIR / f"gtex_expr_{gene}.json"
            if not expr_file.exists():
                run_uv([GTEX_CLI, "get-median-expression", gencode_id, "--tissues", "Whole_Blood,Cells_EBV-transformed_lymphocytes", "--output", str(expr_file)])
            if expr_file.exists():
                ed = json.loads(expr_file.read_text(encoding="utf-8"))
                elist = ed if isinstance(ed, list) else ed.get("data", [])
                for item in elist:
                    tid = item.get("tissueSiteDetailId", "")
                    if tid == "Whole_Blood":
                        wb_tpm = item.get("median")
                    elif tid == "Cells_EBV-transformed_lymphocytes":
                        lcl_tpm = item.get("median")

        # 3. Cis-eQTLs in Whole_Blood (fallback to EBV lymphocytes if 0 in Whole_Blood)
        n_wb_eqtls = 0
        lead_var_gtex = ""
        lead_rsid = ""
        lead_nes = None
        lead_pval = None
        eqtl_tissue = "None"
        if gencode_id:
            eq_file = SQ_DIR / f"gtex_eqtl_wb_{gene}.json"
            if not eq_file.exists():
                run_uv([GTEX_CLI, "get-gene-eqtls", gencode_id, "--tissues", "Whole_Blood", "--output", str(eq_file)])
            eqs = json.loads(eq_file.read_text(encoding="utf-8")) if eq_file.exists() else []
            if not isinstance(eqs, list):
                eqs = eqs.get("data", [])
            n_wb_eqtls = len(eqs)
            if eqs:
                eqtl_tissue = "Whole_Blood"
            else:
                eq_lcl_file = SQ_DIR / f"gtex_eqtl_lcl_{gene}.json"
                if not eq_lcl_file.exists():
                    run_uv([GTEX_CLI, "get-gene-eqtls", gencode_id, "--tissues", "Cells_EBV-transformed_lymphocytes", "--output", str(eq_lcl_file)])
                eqs = json.loads(eq_lcl_file.read_text(encoding="utf-8")) if eq_lcl_file.exists() else []
                if not isinstance(eqs, list):
                    eqs = eqs.get("data", [])
                if eqs:
                    eqtl_tissue = "Cells_EBV-transformed_lymphocytes"

            if eqs:
                lead = min(eqs, key=lambda x: float(x.get("pValue", 1.0)))
                lead_var_gtex = lead.get("variantId", "")
                lead_rsid = lead.get("snpId", "")
                lead_nes = float(lead.get("nes", 0.0))
                lead_pval = float(lead.get("pValue", 1.0))

        # 4. gnomAD gene constraint (LOEUF & pLI)
        c_file = SQ_DIR / f"gnomad_constr_{gene}.json"
        if not c_file.exists():
            run_uv([GNOMAD_CONSTR, "--gene", gene, "--output", str(c_file)])
            time.sleep(1.2)
        loeuf, pli = None, None
        if c_file.exists():
            cd = json.loads(c_file.read_text(encoding="utf-8"))
            gc = (((cd.get("data") or {}).get("gene") or {}).get("gnomad_constraint") or {})
            loeuf = gc.get("oe_lof_upper")
            pli = gc.get("pli")

        # 5. gnomAD v4 population allele frequencies on lead cis-eQTL variant (None/NaN if untested!)
        af_afr, af_nfe, af_eas, af_amr, af_sas = None, None, None, None, None
        fst_afr_eur = None
        delta_af_afr_eur = None
        gnomad_vid = ""
        if lead_var_gtex:
            parts = lead_var_gtex.split("_")
            if len(parts) >= 4:
                chrom = parts[0].replace("chr", "")
                gnomad_vid = f"{chrom}-{parts[1]}-{parts[2]}-{parts[3]}"
                v_file = SQ_DIR / f"gnomad_var_{gene}.json"
                if not v_file.exists():
                    run_uv([GNOMAD_VAR, "--variant_id", gnomad_vid, "--output", str(v_file)])
                    time.sleep(1.5)
                if v_file.exists():
                    vd = json.loads(v_file.read_text(encoding="utf-8"))
                    var_obj = ((vd.get("data") or {}).get("variant") or {})
                    src_block = var_obj.get("genome") or var_obj.get("exome") or {}
                    pops = {p["id"]: p for p in src_block.get("populations", []) if p.get("an", 0) > 0}
                    def get_af_an(pid: str) -> tuple[float | None, int]:
                        if pid in pops and pops[pid]["an"] > 0:
                            return pops[pid]["ac"] / pops[pid]["an"], int(pops[pid]["an"])
                        return None, 0
                    af_afr, an_afr = get_af_an("afr")
                    af_nfe, an_nfe = get_af_an("nfe")
                    af_eas, _ = get_af_an("eas")
                    af_amr, _ = get_af_an("amr")
                    af_sas, _ = get_af_an("sas")
                    if af_afr is not None and af_nfe is not None:
                        delta_af_afr_eur = abs(af_afr - af_nfe)
                        fst_afr_eur = hudson_fst(af_afr, an_afr, af_nfe, an_nfe)

        # Compute quantitative cis-eQTL genetic variance term (None/NaN when no GTEx lead eQTL exists)
        if lead_var_gtex and lead_nes is not None and fst_afr_eur is not None and af_afr is not None and af_nfe is not None:
            p_bar = 0.5 * (af_afr + af_nfe)
            sigma2_eqtl_gen = 2.0 * p_bar * (1.0 - p_bar) * (lead_nes ** 2) * (1.0 + fst_afr_eur)
            cis_disp_index = abs(lead_nes) * math.sqrt(max(fst_afr_eur, 1e-6))
        else:
            sigma2_eqtl_gen = None
            cis_disp_index = None

        rec = {
            "gene": gene,
            "pathway_group": pathway_group,
            "gencode_id": gencode_id,
            "whole_blood_median_tpm": round(wb_tpm, 3) if wb_tpm is not None else None,
            "ebv_lcl_median_tpm": round(lcl_tpm, 3) if lcl_tpm is not None else None,
            "eqtl_tissue": eqtl_tissue,
            "n_whole_blood_cis_eqtls": n_wb_eqtls,
            "lead_eqtl_variant": gnomad_vid,
            "lead_eqtl_rsid": lead_rsid,
            "lead_eqtl_nes": round(lead_nes, 4) if lead_nes is not None else None,
            "lead_eqtl_pval": lead_pval,
            "gnomad_loeuf": round(loeuf, 4) if loeuf is not None else None,
            "gnomad_pli": round(pli, 5) if pli is not None else None,
            "af_AFR": round(af_afr, 4) if af_afr is not None else None,
            "af_EUR_nfe": round(af_nfe, 4) if af_nfe is not None else None,
            "af_EAS": round(af_eas, 4) if af_eas is not None else None,
            "af_AMR": round(af_amr, 4) if af_amr is not None else None,
            "af_SAS": round(af_sas, 4) if af_sas is not None else None,
            "abs_delta_af_AFR_EUR": round(delta_af_afr_eur, 4) if delta_af_afr_eur is not None else None,
            "hudson_fst_AFR_EUR": round(fst_afr_eur, 5) if fst_afr_eur is not None else None,
            "sigma2_eqtl_genetic": round(sigma2_eqtl_gen, 5) if sigma2_eqtl_gen is not None else None,
            "ancestry_eqtl_divergence_score": round(cis_disp_index, 5) if cis_disp_index is not None else None,
        }
        rows.append(rec)
        fst_disp = f"{fst_afr_eur:.4f}" if fst_afr_eur is not None else "NaN   "
        nes_disp = f"{lead_nes:+.3f}" if lead_nes is not None else "NaN   "
        print(
            f"[{idx:02d}/30] {gene:8s} | wb_eQTLs={n_wb_eqtls:4d} | lead={gnomad_vid:18s} "
            f"| nes={nes_disp} | AF(AFR/EUR)={str(rec['af_AFR']):6s}/{str(rec['af_EUR_nfe']):6s} "
            f"| Fst={fst_disp} | LOEUF={rec['gnomad_loeuf']}"
        )

    out_csv = OUT_DIR / "table_s3_gtex_gnomad_eqtl_fst_panel.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (OUT_DIR / "gtex_gnomad_eqtl_fst_panel.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved 30-gene GTEx V10 + gnomAD v4 cis-eQTL & F_ST table -> {out_csv.name}")


if __name__ == "__main__":
    main()
