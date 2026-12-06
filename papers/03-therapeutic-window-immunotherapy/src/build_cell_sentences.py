"""Construct clean, verified malignant and HPA v24 single-cell vital-organ cell sentences on CellGemma's Tahoe scale."""

from __future__ import annotations

import json
import re
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cellgemma_shared.modeling import load_hf_asset_json, top_genes
from constants import ALL_MECHANISTIC_GENES, VITAL_ORGAN_SYSTEMS

ROOT_DIR = Path(__file__).resolve().parents[3]
PAPER_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PAPER_DIR / "data"
RESULTS_DIR = PAPER_DIR / "results"
SHARED_CACHE = ROOT_DIR / "shared" / "data_cache"

TAHOE_DEPTH = 1543.0

# Explicit mitochondrial protein-coding symbol mapping (NCBI gene_info uses COX1..CYTB while Tahoe HGNC uses MT-CO1..MT-CYB)
MT_SYMBOL_MAP: dict[str, str] = {
    "COX1": "MT-CO1",
    "COX2": "MT-CO2",
    "COX3": "MT-CO3",
    "ND1": "MT-ND1",
    "ND2": "MT-ND2",
    "ND3": "MT-ND3",
    "ND4": "MT-ND4",
    "ND4L": "MT-ND4L",
    "ND5": "MT-ND5",
    "ND6": "MT-ND6",
    "ATP6": "MT-ATP6",
    "ATP8": "MT-ATP8",
    "CYTB": "MT-CYB",
}

# Verified pure parental / vehicle-control solid-tumor GSMs present in NCBI harmonized GRCh38.p13 TPM matrices
SOLID_TUMOR_GEO_MODELS: list[dict[str, Any]] = [
    {
        "context_id": "NSCLC_NCIH1975",
        "gse": "GSE272162",
        "explicit_gsms": ["GSM8394819", "GSM8394820"],
        "label": "NCI-H1975 Parental NSCLC Adenocarcinoma (n=2)",
    },
    {
        "context_id": "BRCA_MDAMB231",
        "gse": "GSE211143",
        "explicit_gsms": ["GSM6454166", "GSM6454167", "GSM6454168"],
        "label": "MDA-MB-231 Triple-Negative Breast Cancer (DMSO, n=3)",
    },
    {
        "context_id": "BRCA_MCF7",
        "gse": "GSE272061",
        "explicit_gsms": ["GSM8392268", "GSM8392274"],
        "label": "MCF7 HR+ / HER2-Low Breast Cancer (Neg Ctrl, n=2)",
    },
    {
        "context_id": "STAD_AGS",
        "gse": "GSE201418",
        "explicit_gsms": ["GSM6063427", "GSM6063429"],
        "label": "AGS Gastric Adenocarcinoma (siCtrl, n=2)",
    },
    {
        "context_id": "PAAD_PANC1",
        "gse": "GSE229230",
        "explicit_gsms": ["GSM7157241", "GSM7157242", "GSM7157243"],
        "label": "PANC-1 Pancreatic Ductal Adenocarcinoma (NC, n=3)",
    },
    {
        "context_id": "OV_OVCAR3",
        "gse": "GSE235099",
        "explicit_gsms": ["GSM7495002", "GSM7495003"],
        "label": "OVCAR-3 High-Grade Serous Ovarian Carcinoma (2D Mono, n=2)",
    },
    {
        "context_id": "SCLC_NCIH82",
        "gse": "GSE246354",
        "explicit_gsms": ["GSM7867573", "GSM7867575"],
        "label": "NCI-H82 Neuroendocrine Small-Cell Lung Cancer (DMSO, n=2)",
    },
    {
        "context_id": "LIHC_HUH7",
        "gse": "GSE241802",
        "explicit_gsms": ["GSM7743949"],
        "label": "Huh-7 Hepatocellular Carcinoma (shNC, n=1)",
    },
    {
        "context_id": "COAD_HT29",
        "gse": "GSE225822",
        "explicit_gsms": ["GSM7057151"],
        "label": "HT-29 Colorectal Adenocarcinoma (shControl, n=1)",
    },
    {
        "context_id": "SKCM_A375",
        "gse": "GSE254326",
        "explicit_gsms": ["GSM8037777"],
        "label": "A375 BRAF-V600E Cutaneous Melanoma (DMSO, n=1)",
    },
]


def download_cached(url: str, dest: Path, timeout: int = 90, require_gzip: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100:
        if not require_gzip or dest.read_bytes()[:2] == b"\x1f\x8b":
            return dest
        dest.unlink(missing_ok=True)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                raw = resp.read()
            if require_gzip and raw[:2] != b"\x1f\x8b":
                raise IOError(f"Non-gzip response ({raw[:16]!r}) from {url}")
            dest.write_bytes(raw)
            time.sleep(0.5)
            return dest
        except Exception:
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    return dest


def normalize_to_tahoe_log1p(tpm_by_symbol: dict[str, float], tahoe_genes: list[str]) -> np.ndarray:
    """Map gene abundance vector onto exact 19,720 Tahoe gene order and normalize to depth=1,543.0 + log1p."""
    vec = np.array([max(0.0, float(tpm_by_symbol.get(g, 0.0))) for g in tahoe_genes], dtype=np.float64)
    total = float(vec.sum())
    if total <= 0:
        return np.zeros(len(tahoe_genes), dtype=np.float32)
    scaled = vec * (TAHOE_DEPTH / total)
    return np.log1p(scaled).astype(np.float32)


def build_strict_protein_coding_gene_maps(tahoe_set: set[str]) -> tuple[dict[str, str], dict[str, str]]:
    """Map Entrez GeneIDs and Ensembl ENSG IDs strictly via NCBI protein-coding annotations (zero ncRNA/tRNA synonym hijacking)."""
    annot_path = SHARED_CACHE / "Homo_sapiens.gene_info.gz"
    download_cached(
        "https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz",
        annot_path,
        timeout=90,
    )
    annot_df = pd.read_csv(
        annot_path,
        sep="\t",
        usecols=["GeneID", "Symbol", "Synonyms", "dbXrefs", "type_of_gene", "Symbol_from_nomenclature_authority"],
        low_memory=False,
    )
    pc_df = annot_df[annot_df["type_of_gene"] == "protein-coding"].copy()

    entrez_to_sym: dict[str, str] = {}
    ens_to_sym: dict[str, str] = {}
    claimed_primary_syms: set[str] = set()

    # Pass 1: Official primary protein-coding symbols + explicit 13 mitochondrial symbols
    pending_rows: list[tuple[str, str, list[str]]] = []
    for _, row in pc_df.iterrows():
        gid = str(row["GeneID"]).strip()
        auth_sym = str(row.get("Symbol_from_nomenclature_authority") or "").strip().upper()
        raw_sym = str(row["Symbol"]).strip().upper()
        cand_raw = auth_sym if (auth_sym and auth_sym != "-") else raw_sym
        mapped_sym = MT_SYMBOL_MAP.get(cand_raw, MT_SYMBOL_MAP.get(raw_sym, cand_raw))
        xrefs = str(row.get("dbXrefs") or "")
        ens_list = re.findall(r"Ensembl:(ENSG\d+)", xrefs)

        if mapped_sym in tahoe_set:
            entrez_to_sym[gid] = mapped_sym
            claimed_primary_syms.add(mapped_sym)
            for ens_id in ens_list:
                ens_to_sym[ens_id] = mapped_sym
        else:
            syns = [s.strip().upper() for s in str(row.get("Synonyms") or "").split("|") if s.strip() and s.strip() != "-"]
            pending_rows.append((gid, syns[0] if syns else "", ens_list + ["|" + "|".join(syns)]))

    # Pass 2: Safe protein-coding-only synonym resolution (never overwrites an owned official primary symbol)
    for _, row in pc_df.iterrows():
        gid = str(row["GeneID"]).strip()
        if gid in entrez_to_sym:
            continue
        syns = [s.strip().upper() for s in str(row.get("Synonyms") or "").split("|") if s.strip() and s.strip() != "-"]
        match_syn = next((MT_SYMBOL_MAP.get(s, s) for s in syns if MT_SYMBOL_MAP.get(s, s) in tahoe_set and MT_SYMBOL_MAP.get(s, s) not in claimed_primary_syms), None)
        if not match_syn:
            continue
        entrez_to_sym[gid] = match_syn
        xrefs = str(row.get("dbXrefs") or "")
        for ens_id in re.findall(r"Ensembl:(ENSG\d+)", xrefs):
            ens_to_sym.setdefault(ens_id, match_syn)

    # Hard regression assertions against v1 Entrez bugs (RMRP=6023->NME1, TRNP=4571->MTTP) and MT-* completeness
    assert "6023" not in entrez_to_sym, "RMRP (ncRNA) must never map into Entrez gene table!"
    assert "4571" not in entrez_to_sym, "TRNP (tRNA) must never map into Entrez gene table!"
    for mt_target in MT_SYMBOL_MAP.values():
        assert mt_target in set(entrez_to_sym.values()), f"Missing mitochondrial mapping for {mt_target}"

    return entrez_to_sym, ens_to_sym


def fetch_geo_explicit_tpm(
    gse: str,
    explicit_gsms: list[str],
    entrez_to_sym: dict[str, str],
    subdir: str = "geo_solid_tumors",
) -> tuple[dict[str, float], list[str]]:
    """Download NCBI harmonized GRCh38.p13 TPM table for a GEO series and average strictly pinned GSMs."""
    tpm_url = f"https://www.ncbi.nlm.nih.gov/geo/download/?type=rnaseq_counts&acc={gse}&format=file&file={gse}_norm_counts_TPM_GRCh38.p13_NCBI.tsv.gz"
    tpm_file = DATA_DIR / subdir / f"{gse}_TPM.tsv.gz"
    download_cached(tpm_url, tpm_file, timeout=90, require_gzip=True)

    meta_file = DATA_DIR / subdir / f"{gse}_gsm_brief.txt"
    if not meta_file.exists():
        with urllib.request.urlopen(
            f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gse}&targ=gsm&form=text&view=brief",
            timeout=30,
        ) as resp:
            meta_file.write_text(resp.read().decode("utf-8"), encoding="utf-8")
    gsm_titles: dict[str, str] = {}
    cur_gsm = ""
    for line in meta_file.read_text(encoding="utf-8").splitlines():
        if line.startswith("^SAMPLE = "):
            cur_gsm = line.split("=", 1)[1].strip()
        elif line.startswith("!Sample_title = ") and cur_gsm:
            gsm_titles[cur_gsm] = line.split("=", 1)[1].strip()

    df = pd.read_csv(tpm_file, sep="\t")
    gene_col = df.columns[0]
    missing = [g for g in explicit_gsms if g not in df.columns]
    if missing:
        raise ValueError(f"Pinned GSMs {missing} missing from {gse} TPM columns: {list(df.columns[:10])}")

    mean_vals = df[explicit_gsms].astype(float).mean(axis=1).to_numpy()
    gene_ids = df[gene_col].astype(str).tolist()
    sym_tpm: dict[str, float] = {}
    for gid, val in zip(gene_ids, mean_vals):
        sym = entrez_to_sym.get(gid)
        if sym:
            sym_tpm[sym] = sym_tpm.get(sym, 0.0) + float(val)
    chosen_labels = [f"{c} ({gsm_titles.get(c, '')})" for c in explicit_gsms]
    return sym_tpm, chosen_labels


def load_hpa_v24_single_cell_profiles(
    ens_to_sym: dict[str, str],
    tahoe_set: set[str],
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Load HPA v24 Single-Cell Type consensus transcriptomes for primary human vital-organ cell types."""
    zip_path = SHARED_CACHE / "hpa_v24_rna_single_cell_type.tsv.zip"
    download_cached("https://www.proteinatlas.org/download/tsv/rna_single_cell_type.tsv.zip", zip_path, timeout=90)
    with zipfile.ZipFile(zip_path) as zf:
        inner = [n for n in zf.namelist() if n.endswith(".tsv")][0]
        with zf.open(inner) as f:
            sc_df = pd.read_csv(f, sep="\t")
    val_col = "nCPM" if "nCPM" in sc_df.columns else "nTPM"
    sc_df["ct_low"] = sc_df["Cell type"].astype(str).str.strip().str.lower()

    # Map strictly via ENSG -> ens_to_sym, falling back only to primary protein-coding Tahoe HGNC match
    sc_df["sym"] = sc_df["Gene"].astype(str).map(ens_to_sym)
    miss_mask = sc_df["sym"].isna()
    sc_df.loc[miss_mask, "sym"] = sc_df.loc[miss_mask, "Gene name"].astype(str).str.upper().where(
        sc_df.loc[miss_mask, "Gene name"].astype(str).str.upper().isin(tahoe_set)
    )
    sc_df = sc_df.dropna(subset=["sym"])

    profiles: dict[str, dict[str, float]] = {}
    podocyte_extra: dict[str, float] = {}
    target_cts = {str(cfg["hpa_sc_cell_type"]).lower(): org_k for org_k, cfg in VITAL_ORGAN_SYSTEMS.items()}

    for ct_low, org_k in target_cts.items():
        sub = sc_df[sc_df["ct_low"] == ct_low]
        assert not sub.empty, f"HPA single-cell type '{ct_low}' not found!"
        grouped = sub.groupby("sym")[val_col].sum()
        profiles[org_k] = {str(k): float(v) for k, v in grouped.items()}

    sub_podo = sc_df[sc_df["ct_low"] == "podocytes"]
    if not sub_podo.empty:
        podocyte_extra = {str(k): float(v) for k, v in sub_podo.groupby("sym")[val_col].sum().items()}

    return profiles, {"podocytes": podocyte_extra}


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SHARED_CACHE.mkdir(parents=True, exist_ok=True)

    # 1. Permanently purge contaminated GEO vital-organ profiles and old TKI-resistant H1975 cache
    contam_vital_dir = DATA_DIR / "geo_vital_organs"
    if contam_vital_dir.exists():
        shutil.rmtree(contam_vital_dir)
        print("   Purged contaminated `data/geo_vital_organs/` directory.")
    for stale_pat in ("GSE247584*", "GSE246354*"):
        for fp in (DATA_DIR / "geo_solid_tumors").glob(stale_pat):
            fp.unlink(missing_ok=True)

    controls_all = load_hf_asset_json("controls_sample.json")
    tahoe_genes = [g.upper() for g in controls_all["tahoe"]["genes"]]
    tahoe_set = set(tahoe_genes)
    mean_deltas_raw = load_hf_asset_json("decoders/tahoe/mean_delta_global.json")
    mean_deltas = {k.upper(): float(v) for k, v in mean_deltas_raw.items()}
    mean_delta_vec = np.array([mean_deltas.get(g, 0.0) for g in tahoe_genes], dtype=np.float32)

    print("[1/5] Building strict protein-coding NCBI Entrez/Ensembl -> Tahoe HGNC gene maps (+13 MT-* genes)...")
    entrez_to_sym, ens_to_sym = build_strict_protein_coding_gene_maps(tahoe_set)
    print(f"   Mapped {len(ens_to_sym)} Ensembl IDs and {len(entrez_to_sym)} Entrez IDs cleanly into {len(tahoe_set)} Tahoe genes.")

    print("[2/5] Auditing UPenn Baker Lab GSE346114 RSEM TPMs (B-CPAP, IHH-4, TPC-1, FTC-133; n=3 reps/line)...")
    gse346_df = pd.read_csv(DATA_DIR / "GSE346114_RSEM_gene_TPM.csv.gz")
    gse346_df["ens_clean"] = gse346_df["gene_id"].astype(str).map(lambda x: x.split(".")[0].split("_")[0])
    gse346_df["symbol"] = gse346_df["ens_clean"].map(ens_to_sym)
    gse346_mapped = gse346_df.dropna(subset=["symbol"]).groupby("symbol", as_index=False)[
        ["BCPAPR1", "BCPAPR2", "BCPAPR3", "FTC133R1", "FTC133R2", "FTC133R3", "IHH4R1", "IHH4R2", "IHH4R3", "TPC1R1", "TPC1R2", "TPC1R3"]
    ].sum()

    thyroid_audit_df = gse346_mapped[gse346_mapped["symbol"].isin(ALL_MECHANISTIC_GENES)].copy()
    for line_tag, cols in [
        ("BCPAP", ["BCPAPR1", "BCPAPR2", "BCPAPR3"]),
        ("IHH4", ["IHH4R1", "IHH4R2", "IHH4R3"]),
        ("TPC1", ["TPC1R1", "TPC1R2", "TPC1R3"]),
        ("FTC133", ["FTC133R1", "FTC133R2", "FTC133R3"]),
    ]:
        thyroid_audit_df[f"{line_tag}_mean_TPM"] = thyroid_audit_df[cols].mean(axis=1).round(3)
        thyroid_audit_df[f"{line_tag}_sd_TPM"] = thyroid_audit_df[cols].std(axis=1).round(3)
    thyroid_audit_df["TPC1_vs_BCPAP_log2FC"] = np.log2((thyroid_audit_df["TPC1_mean_TPM"] + 0.5) / (thyroid_audit_df["BCPAP_mean_TPM"] + 0.5)).round(3)
    thyroid_audit_df["TPC1_vs_IHH4_log2FC"] = np.log2((thyroid_audit_df["TPC1_mean_TPM"] + 0.5) / (thyroid_audit_df["IHH4_mean_TPM"] + 0.5)).round(3)
    thyroid_audit_df = thyroid_audit_df.sort_values("symbol").reset_index(drop=True)
    thyroid_audit_df.to_csv(RESULTS_DIR / "table2a_upenn_gse346114_thyroid_baseline_audit.csv", index=False)

    contexts_meta: list[dict[str, Any]] = []
    ctrl_matrix: list[np.ndarray] = []
    base_matrix: list[np.ndarray] = []

    def add_context(cid: str, role: str, label: str, source_acc: str, tpm_dict: dict[str, float] | None = None, direct_ctrl_vec: np.ndarray | None = None) -> None:
        if direct_ctrl_vec is not None:
            c_vec = direct_ctrl_vec.astype(np.float32)
        else:
            assert tpm_dict is not None
            c_vec = normalize_to_tahoe_log1p(tpm_dict, tahoe_genes)
        b_vec = np.maximum(0.0, c_vec + mean_delta_vec).astype(np.float32)
        ctrl_matrix.append(c_vec)
        base_matrix.append(b_vec)
        contexts_meta.append(
            {
                "context_id": cid,
                "role": role,
                "label": label,
                "source_accession": source_acc,
                "nonzero_genes": int((c_vec > 0).sum()),
                "expm1_depth": round(float(np.expm1(c_vec).sum()), 1),
                "top15_genes": top_genes(c_vec, tahoe_genes, k=15),
            }
        )

    for cid, label, cols in [
        ("THCA_BCPAP", "B-CPAP Thyroid Carcinoma (BRAF V600E, GPNMB-Low)", ["BCPAPR1", "BCPAPR2", "BCPAPR3"]),
        ("THCA_IHH4", "IHH-4 Thyroid Carcinoma (BRAF V600E, GPNMB-Neg)", ["IHH4R1", "IHH4R2", "IHH4R3"]),
        ("THCA_TPC1", "TPC-1 Thyroid Carcinoma (CCDC6-RET, CAR-T Refractory)", ["TPC1R1", "TPC1R2", "TPC1R3"]),
        ("THCA_FTC133", "FTC-133 Follicular Thyroid Carcinoma (GPNMB-High Positive Control)", ["FTC133R1", "FTC133R2", "FTC133R3"]),
    ]:
        tdict = dict(zip(gse346_mapped["symbol"], gse346_mapped[cols].mean(axis=1)))
        add_context(cid, "tumor_thyroid", label, "GSE346114 / PRJNA1523101 (UPenn Baker Lab, n=3)", tpm_dict=tdict)

    tahoe_c0 = np.array(controls_all["tahoe"]["cells"][0]["expression"], dtype=np.float32)
    add_context("NSCLC_TAHOE_A549", "tumor_solid_panel", "Tahoe Native A549 NSCLC Control", "Tahoe-100M controls_sample[0]", direct_ctrl_vec=tahoe_c0)

    print("[3/5] Downloading & normalizing 10 clean parental Solid-Tumor GEO models (strict explicit GSM lists)...")
    for m_spec in SOLID_TUMOR_GEO_MODELS:
        cid = m_spec["context_id"]
        tdict, chosen_samples = fetch_geo_explicit_tpm(m_spec["gse"], m_spec["explicit_gsms"], entrez_to_sym, subdir="geo_solid_tumors")
        print(f"   {cid:18s} ({m_spec['gse']}): {len(chosen_samples)} pinned ctrl reps -> {chosen_samples[0]}")
        add_context(cid, "tumor_solid_panel", m_spec["label"], f"{m_spec['gse']} ({len(chosen_samples)} pinned reps)", tpm_dict=tdict)

    print("[4/5] Building 6 Primary Human Healthy Vital-Organ profiles from HPA v24 Single-Cell Consensus (`rna_single_cell_type.tsv.zip`)...")
    hpa_profiles, hpa_extra = load_hpa_v24_single_cell_profiles(ens_to_sym, tahoe_set)
    for org_key, cfg in VITAL_ORGAN_SYSTEMS.items():
        sc_ct_name = str(cfg["primary_cell_type"])
        tdict = hpa_profiles[org_key]
        cid = f"HEALTHY_{org_key.upper()}"
        add_context(cid, "healthy_vital_organ", str(cfg["label"]), f"HPA v24 Single-Cell Consensus ({sc_ct_name})", tpm_dict=tdict)
        print(f"   {cid:32s} <- HPA '{sc_ct_name}' | top15: {contexts_meta[-1]['top15_genes'][:90]}")

    meta_df = pd.DataFrame(contexts_meta)
    meta_df.to_csv(DATA_DIR / "baseline_cell_metadata.csv", index=False)
    np.savez_compressed(
        DATA_DIR / "baseline_cell_contexts.npz",
        genes=np.array(tahoe_genes),
        context_ids=np.array([m["context_id"] for m in contexts_meta]),
        ctrl_expr=np.stack(ctrl_matrix, axis=0),
        baseline_expr=np.stack(base_matrix, axis=0),
    )

    # Verify top-15 genes contain zero MTTP/NME1 synonym-hijack contamination
    for m in contexts_meta:
        t15 = m["top15_genes"].split()
        assert not (m["role"] == "healthy_vital_organ" and ("MTTP" in t15 or "NME1" in t15)), f"Suspicious top15 in {m['context_id']}: {t15}"

    print(f"[5/5] Exporting clean cross-paper synthesis module (`results/gse346114_hpa_verified_module.json`)...")
    by_sym = thyroid_audit_df.set_index("symbol")
    atlas_df = pd.read_csv(DATA_DIR / "antigen_organ_risk_atlas.csv")
    sc_vital_full = {
        g: {org_k: round(float(hpa_profiles[org_k].get(g, 0.0)), 3) for org_k in VITAL_ORGAN_SYSTEMS}
        for g in sorted(set(ALL_MECHANISTIC_GENES))
    }

    verified_module = {
        "provenance": {
            "thyroid_rnaseq": "GSE346114 / PRJNA1523101 (Baker Lab, University of Pennsylvania, Sep 2026; n=3 replicates/line)",
            "healthy_vital_organs": "Human Protein Atlas v24 Single-Cell Type Consensus (rna_single_cell_type.tsv.zip, nCPM)",
            "reference_report": "Wang, E. et al., CellGemma Technical Report (Dec 1, 2026)",
        },
        "gse346114_key_genes_mean_tpm": {
            gene: {
                "FTC133": float(by_sym.loc[gene, "FTC133_mean_TPM"]),
                "BCPAP": float(by_sym.loc[gene, "BCPAP_mean_TPM"]),
                "IHH4": float(by_sym.loc[gene, "IHH4_mean_TPM"]),
                "TPC1": float(by_sym.loc[gene, "TPC1_mean_TPM"]),
            }
            for gene in ["GPNMB", "TIMP3", "ADAM10", "ADAM17", "MMP14", "PVR", "BCL2L1", "BIRC3", "MCL1", "CD274", "RET", "CCDC6", "EPHA2", "FAS", "ICAM1", "PPARA", "PIK3CB", "BMPR1B"]
            if gene in by_sym.index
        },
        "gse346114_timp3_to_adam10_ratio": {
            line: round(float(by_sym.loc["TIMP3", f"{line}_mean_TPM"]) / max(float(by_sym.loc["ADAM10", f"{line}_mean_TPM"]), 1e-6), 4)
            for line in ("FTC133", "BCPAP", "IHH4", "TPC1")
        },
        "hpa_v24_single_cell_vital_ncpm": sc_vital_full,
        "hpa_v24_podocytes_ncpm": {
            ant: round(float(hpa_extra["podocytes"].get(ant, 0.0)), 3)
            for ant in ["GPNMB", "MSLN", "ERBB2", "TACSTD2", "CD276", "FOLR1", "EGFR", "MET"]
        },
        "hpa_ihc_assayed_status": {
            str(r["antigen"]): {
                "ihc_assayed": bool(r["hpa_ihc_assayed"]),
                "ihc_reliability": str(r["hpa_ihc_reliability"]),
                "max_vital_basal_hazard": float(r["max_vital_basal_hazard"]),
                "highest_risk_vital_organ": str(r["highest_risk_vital_organ"]),
            }
            for _, r in atlas_df.iterrows()
        },
    }
    (RESULTS_DIR / "gse346114_hpa_verified_module.json").write_text(json.dumps(verified_module, indent=2), encoding="utf-8")
    print(f"=== Saved {len(contexts_meta)} clean verified contexts to `data/baseline_cell_contexts.npz` & `results/gse346114_hpa_verified_module.json` ===")


if __name__ == "__main__":
    main()
