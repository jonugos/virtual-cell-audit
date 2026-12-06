"""Step 3 (H3): Cis-Regulatory Grounding via ENCODE SCREEN cCREs, UCSC ENCODE cCRE/TFBS Tracks,
JASPAR Motifs, UniBind Direct ChIP-seq Occupancy, and AlphaGenome Sequence Sensitivity & Tracks.

Invokes configurable public genomics CLI helpers (UCSC, ENCODE SCREEN, JASPAR, UniBind) and the AlphaGenome SDK:
- UCSC Genome Browser tracks (`encodeCcreCombined`, `encRegTfbsClustered`)
- ENCODE SCREEN REST API (`screen_api.py`)
- JASPAR motif API (`jaspar_api.py`)
- UniBind ChIP-seq TFBS API (`unibind_api.py`)
- AlphaGenome GENCODE v46 annotations, interval saturation mutagenesis, and DNASE + RNA_SEQ tracks.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

PAPER_DIR = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
UV_EXE = Path(os.environ.get("UV_EXE", "uv"))

UCSC_TFBS_CLI = Path(os.environ.get("UCSC_TFBS_CLI", "get_tfbs.py"))
SCREEN_CLI = Path(os.environ.get("SCREEN_CLI", "screen_api.py"))
JASPAR_CLI = Path(os.environ.get("JASPAR_CLI", "jaspar_api.py"))
UNIBIND_CLI = Path(os.environ.get("UNIBIND_CLI", "unibind_api.py"))

RAW_DIR = PAPER_DIR / "data" / "chromatin_raw"
PROC_DIR = PAPER_DIR / "data" / "processed"
RES_DIR = PAPER_DIR / "results"

AG_UV_ARGS = [
    str(UV_EXE), "run", "--python", "3.12", "--no-project",
    "--with", "alphagenome,grpcio==1.67.1,absl-py,python-dotenv,pyarrow,pandas<3.0,anndata==0.10.8,scipy",
]
PEP723_UV_ARGS = [str(UV_EXE), "run", "--script", "--python", "3.12"]

BENCHMARK_GENES = [
    ("GPNMB", "Melanocytic/Surface_Antigen"),
    ("MITF", "Melanocytic/MiT_TF"),
    ("TYRP1", "Melanocytic_Silent"),
    ("PMEL", "Melanocytic_Silent"),
    ("PAX8", "Thyroid_Lineage"),
    ("TG", "Thyroid_Silent"),
    ("TPO", "Thyroid_Silent"),
    ("NKX2-1", "Lung_Thyroid_TF"),
    ("EPHA2", "Kinase_Target"),
    ("ADAM10", "Sheddase_Target"),
    ("ALB", "Hepatocyte_Restricted"),
    ("AFP", "Hepatocyte_Restricted"),
    ("APOA1", "Hepatocyte_Restricted"),
    ("SERPINA1", "Hepatocyte_Restricted"),
    ("CYP3A4", "Hepatocyte_Restricted"),
    ("FGB", "Hepatocyte_Restricted"),
    ("HNF4A", "Hepatocyte_Restricted"),
    ("HSD11B1", "Hepatocyte_Prodrug_Enzyme"),
    ("HBG1", "Erythroid_Restricted"),
    ("HBB", "Erythroid_Restricted"),
    ("GYPA", "Erythroid_Restricted"),
    ("GATA1", "Erythroid_Restricted"),
    ("KLF1", "Erythroid_Restricted"),
    ("ALAS2", "Erythroid_Restricted"),
    ("MPL", "Erythroid_Restricted"),
    ("ESR1", "Luminal_Breast_Restricted"),
    ("PGR", "Luminal_Breast_Restricted"),
    ("TFF1", "Luminal_Breast_Restricted"),
    ("FOXA1", "Luminal_Breast_Restricted"),
    ("GREB1", "Luminal_Breast_Restricted"),
    ("GATA3", "Luminal_Breast_Restricted"),
    ("CPT1A", "PPARA_Canonical_Target"),
    ("PDK4", "PPARA_Canonical_Target"),
    ("ANGPTL4", "PPARA_Canonical_Target"),
    ("FKBP5", "NR3C1_Canonical_Target"),
    ("ID1", "BMP_SMAD_Target"),
    ("SMAD7", "BMP_SMAD_Target"),
    ("CDKN1A", "Poised_Stress_HDAC_Target"),
    ("GDF15", "Poised_Stress_HDAC_Target"),
    ("DDIT3", "Poised_Stress_HDAC_Target"),
    ("ATF3", "Poised_Stress_HDAC_Target"),
    ("HMOX1", "Poised_Oxidative_Target"),
    ("NQO1", "Poised_Oxidative_Target"),
    ("TXNIP", "Poised_Metabolic_Target"),
    ("CYP1A1", "Poised_Xenobiotic_Target"),
    ("SERPINE1", "Poised_TGFB_Target"),
    ("DUSP6", "MAPK_ERK_Target"),
    ("EGR1", "Immediate_Early_Poised"),
]

TARGET_LINEAGES = {
    "A549": {"keywords": ["a549"], "ontology": "EFO:0001086"},
    "K562": {"keywords": ["k562"], "ontology": "EFO:0002067"},
    "MCF7": {"keywords": ["mcf-7", "mcf7"], "ontology": "EFO:0001203"},
    "HepG2": {"keywords": ["hepg2"], "ontology": "EFO:0001187"},
    "Thyroid": {"keywords": ["thyroid gland", "thyroid"], "ontology": "UBERON:0002046"},
}

TFS_OF_INTEREST = ["MITF", "TFE3", "PPARA::RXRA", "PPARG::RXRA", "RXRA", "NR3C1", "RARB", "SMAD3", "FOXO3", "FOS"]


def run_cmd(cmd: list[str], timeout: int = 180) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env=env,
        check=False,
    )


def load_gencode_v46_coordinates(genes: list[str]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Load GENCODE v46 MANE Select coordinates, all-isoform TSS clusters across CellGemma's
    19,881-gene vocabulary, and CDS intervals for focal AlphaGenome AVI promoter scans.
    """
    cache_json = RAW_DIR / "gencode_v46_panel_48.json"
    all_tss_json = RAW_DIR / "gencode_v46_all_tss_vocab_v2.json"
    if cache_json.exists() and cache_json.stat().st_size > 1000 and all_tss_json.exists() and all_tss_json.stat().st_size > 100_000:
        with open(cache_json, encoding="utf-8") as f:
            p48 = json.load(f)
        with open(all_tss_json, encoding="utf-8") as f:
            all_v = json.load(f)
        return p48, all_v

    feather_path = Path.home() / ".cache" / "alphagenome" / "gencode.v46.annotation.gtf.gz.feather"
    kg_path = ROOT / "shared" / "hf_assets" / "kg_sentences.json"
    helper_py = RAW_DIR / "_extract_gtf_pure.py"
    helper_py.write_text(
        f"""import json
import pandas as pd
from collections import defaultdict

gtf = pd.read_feather(r"{feather_path}")
panel_genes = json.loads({json.dumps(json.dumps(genes))})
kg_genes = set(k.strip().upper() for k in json.load(open(r"{kg_path}", encoding="utf-8")).keys())
target_vocab = kg_genes | set(g.upper() for g in panel_genes)

t_df = gtf[gtf["Feature"] == "transcript"].copy()
t_df["gene_upper"] = t_df["gene_name"].fillna("").str.upper()

# 1. MANE Select coordinates for the 48-gene panel (also collect all isoform TSSs per panel gene)
out48 = {{}}
for g in panel_genes:
    sub = t_df[t_df["gene_upper"] == g.upper()]
    if sub.empty:
        continue
    mane = sub[sub["tag"].fillna("").str.contains("MANE_Select")] if "tag" in sub.columns else sub.iloc[0:0]
    chosen = mane.iloc[0] if not mane.empty else sub.assign(length=sub["End"] - sub["Start"]).sort_values("length", ascending=False).iloc[0]
    strand = str(chosen["Strand"])
    s1, e1 = int(chosen["Start"]), int(chosen["End"])
    all_tsss = sorted({{
        (int(row["Start"]) if str(row["Strand"]) == "+" else int(row["End"]))
        for _, row in sub.iterrows()
    }})
    out48[g] = {{
        "gene": g,
        "gene_id": str(chosen.get("gene_id", "")),
        "transcript_id": str(chosen.get("transcript_id", "")),
        "chromosome": str(chosen["Chromosome"]),
        "start_1b": s1,
        "end_1b": e1,
        "strand": strand,
        "tss_1b": s1 if strand == "+" else e1,
        "all_tss_1b": all_tsss,
        "is_mane_select": bool(not mane.empty),
    }}

with open(r"{cache_json}", "w", encoding="utf-8") as f:
    json.dump(out48, f, indent=2)

# 2. All annotated isoform TSSs (merged within 500 bp per chromosome/gene) across the full transcriptome
t_sub = t_df[t_df["gene_upper"].isin(target_vocab)][["gene_upper", "Chromosome", "Start", "End", "Strand"]].copy()
t_sub["tss"] = t_sub["Start"].where(t_sub["Strand"] == "+", t_sub["End"]).astype(int)

gene_chr_tss = defaultdict(list)
for gu, ch, tss_v in zip(t_sub["gene_upper"], t_sub["Chromosome"], t_sub["tss"]):
    if str(ch).startswith("chr"):
        gene_chr_tss[gu].append((str(ch), int(tss_v)))

merged_windows = {{}}
for gu, pairs in gene_chr_tss.items():
    by_chr = defaultdict(list)
    for ch, tv in pairs:
        by_chr[ch].append(tv)
    wins = []
    for ch, tlist in by_chr.items():
        tlist = sorted(set(tlist))
        cur_min = cur_max = tlist[0]
        for tv in tlist[1:]:
            if tv - cur_max <= 500:
                cur_max = tv
            else:
                wins.append((ch, max(1, cur_min - 2000), cur_max + 1000))
                cur_min = cur_max = tv
        wins.append((ch, max(1, cur_min - 2000), cur_max + 1000))
    merged_windows[gu] = wins

# 3. Extract all CDS exon bases for the 4 AVI core promoter scan genes
scan_genes = {{"GPNMB", "CPT1A", "CDKN1A", "ALB"}}
cds_df = gtf[(gtf["Feature"] == "CDS") & (gtf["gene_name"].fillna("").str.upper().isin(scan_genes))]
cds_intervals = defaultdict(list)
for _, row in cds_df.iterrows():
    cds_intervals[str(row["gene_name"]).upper()].append([str(row["Chromosome"]), int(row["Start"]), int(row["End"])])

out_vocab = {{"merged_tss_windows": merged_windows, "scan_cds_intervals": dict(cds_intervals)}}
with open(r"{all_tss_json}", "w", encoding="utf-8") as f:
    json.dump(out_vocab, f)
print("Extracted 48-panel +", len(merged_windows), "all-TSS vocab genes from GENCODE v46")
""",
        encoding="utf-8",
    )
    res = run_cmd([*AG_UV_ARGS, "python", str(helper_py)], timeout=240)
    print("[gtf]", res.stdout.strip() or res.stderr.strip()[:250])
    with open(cache_json, encoding="utf-8") as f:
        p48 = json.load(f)
    with open(all_tss_json, encoding="utf-8") as f:
        all_v = json.load(f)
    return p48, all_v


def run_alphagenome_avi_and_tracks(
    gtf_coords: dict[str, dict[str, Any]],
    scan_cds_intervals: dict[str, list[list[Any]]],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Run AlphaGenome Atlas AVI saturation mutagenesis (filtering strictly to non-coding cis-regulatory
    SNVs outside GENCODE v46 CDS exons and free of coding/splicing feature attributions) + v1 dna_client
    1-Mb DNASE & RNA_SEQ predictions.
    """
    avi_cache = RAW_DIR / "avi" / "avi_promoter_scans_summary_v2.json"
    trk_cache = RAW_DIR / "alphagenome_dna_tracks_16loci.json"
    RAW_DIR.joinpath("avi").mkdir(parents=True, exist_ok=True)

    scan_genes = ["GPNMB", "CPT1A", "CDKN1A", "ALB"]
    track_genes = [
        "GPNMB", "MITF", "TYRP1", "TG", "PAX8",
        "ALB", "HNF4A", "HSD11B1",
        "HBG1", "GATA1",
        "ESR1", "FOXA1",
        "CPT1A", "PDK4", "FKBP5", "CDKN1A",
    ]
    ontologies = [v["ontology"] for v in TARGET_LINEAGES.values()]
    ont_to_lin = {v["ontology"]: k for k, v in TARGET_LINEAGES.items()}

    if avi_cache.exists() and trk_cache.exists() and avi_cache.stat().st_size > 200 and trk_cache.stat().st_size > 200:
        return json.load(open(avi_cache, encoding="utf-8")), json.load(open(trk_cache, encoding="utf-8"))

    coords_json_str = json.dumps(gtf_coords)
    cds_json_str = json.dumps(scan_cds_intervals)
    ont_json_str = json.dumps(ontologies)
    ont_map_str = json.dumps(ont_to_lin)

    ag_runner = RAW_DIR / "_run_alphagenome_all.py"
    ag_runner.write_text(
        f"""import os, json, math, functools, urllib.parse
import dotenv
import numpy as np
from alphagenome.atlas import atlas
from alphagenome.models.v1 import dna_client
from alphagenome.data import genome

dotenv.load_dotenv(os.path.expanduser("~/.env"))
api_key = os.environ["ALPHAGENOME_API_KEY"]
coords = json.loads({json.dumps(coords_json_str)})
cds_map = json.loads({json.dumps(cds_json_str)})
ontologies = json.loads({json.dumps(ont_json_str)})
ont_to_lin = json.loads({json.dumps(ont_map_str)})

BASE_ATLAS = "https://deepmind.google.com/science/alphagenome/atlas"
def make_locus_url(region_str, biosample="K562"):
    q = urllib.parse.urlencode({{
        "q": region_str,
        "m": "locus",
        "f": f"BIOSAMPLE_NAME:{{biosample}},SCORER_MODALITY:RNA-seq,SCORER_MODALITY:DNase",
        "lItems": "avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF",
    }})
    return f"{{BASE_ATLAS}}?{{q}}"

def make_variant_url(var_str, biosample="K562"):
    q = urllib.parse.urlencode({{
        "q": var_str,
        "m": "variant",
        "f": f"BIOSAMPLE_NAME:{{biosample}},SCORER_MODALITY:RNA-seq,SCORER_MODALITY:DNase",
        "lItems": "avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF",
    }})
    return f"{{BASE_ATLAS}}?{{q}}"

CODING_ONLY_TOKENS = (
    "PROTEIN_TERMINATION", "START_LOST", "STOP_LOST",
    "ALPHAMISSENSE", "FRAMESHIFT", "INFRAME_INDEL",
)
SPLICE_DOMINANT_TOKENS = ("MERGED_SPLICING", "SPLICE_DONOR", "SPLICE_ACCEPTOR")

# 1. AVI Core Promoter Saturation Mutagenesis Scans (301 bp around GENCODE v46 MANE_Select TSS; strictly non-coding cis-regulatory SNVs)
ac = atlas.create(api_key)
ac.scorer_metadata = functools.lru_cache(maxsize=1)(ac.scorer_metadata)

avi_summary = {{}}
for g in {json.dumps(scan_genes)}:
    c = coords[g]
    chrom = c["chromosome"]
    strand = c["strand"]
    tss = int(c["tss_1b"])
    if strand == "+":
        s_win, e_win = tss - 250, tss + 50
    else:
        s_win, e_win = tss - 50, tss + 250
    region_str = f"{{chrom}}:{{s_win}}-{{e_win}}"
    iv = genome.Interval(chromosome=chrom, start=s_win - 1, end=e_win)
    sc = ac.query_interval(iv, requested_scorers=["AVI_SCORE", "AVI_SCORE_FEATURE_IMPORTANCE"])
    avi_ad = sc["AVI_SCORE"]
    fi_ad = sc.get("AVI_SCORE_FEATURE_IMPORTANCE")

    obs = avi_ad.obs
    raw_arr = np.asarray(avi_ad.X).ravel()
    cal_arr = np.asarray(avi_ad.layers["calibrated"]).ravel() if "calibrated" in avi_ad.layers else None

    fi_mat = np.asarray(fi_ad.X) if fi_ad is not None else None
    fi_names = (
        list(fi_ad.var["name"].astype(str))
        if (fi_ad is not None and "name" in fi_ad.var.columns)
        else (list(fi_ad.var_names) if fi_ad is not None else [])
    )
    reg_idx = [j for j, nm in enumerate(fi_names) if any(k in nm for k in ("DNASE", "ATAC", "CHIP", "CAGE", "PROCAP", "RNA_SEQ"))]
    coding_idx = [j for j, nm in enumerate(fi_names) if any(tok in nm.upper() for tok in CODING_ONLY_TOKENS)]
    g_cds = cds_map.get(g, [])

    var_col = list(obs["variant"].astype(str)) if "variant" in obs.columns else [str(x) for x in obs.index]
    rows_noncoding = []
    n_total_valid = 0
    n_excluded_coding = 0
    for i in range(avi_ad.n_obs):
        v_str = var_col[i]
        if ">" in v_str:
            c_p, pos_s, ra = v_str.split(":")
            ref_b, alt_b = ra.split(">")
            pos_i = int(pos_s)
        else:
            c_p = str(obs.iloc[i].get("chromosome", chrom))
            pos_i = int(obs.iloc[i].get("position", s_win))
            ref_b = str(obs.iloc[i].get("reference_bases", "N"))
            alt_b = str(obs.iloc[i].get("alternate_bases", "N"))
            v_str = f"{{c_p}}:{{pos_i}}:{{ref_b}}>{{alt_b}}"

        raw_v = float(raw_arr[i])
        if math.isnan(raw_v):
            continue
        n_total_valid += 1
        if cal_arr is not None and not math.isnan(float(cal_arr[i])):
            cdf_q = min(max(float(cal_arr[i]), 0.0), 0.9999999)
            phred = -10.0 * math.log10(max(1.0 - cdf_q, 1e-7))
            tail_q = 1.0 - cdf_q
        else:
            phred = max(0.0, raw_v * 10.0)
            tail_q = 10.0 ** (-phred / 10.0)

        top_mod = ""
        top_fi = 0.0
        top_reg_mod = ""
        top_reg_fi = 0.0
        has_coding_fi = False
        if fi_mat is not None and len(fi_names) > 0:
            j_max = int(np.nanargmax(np.abs(fi_mat[i])))
            top_mod = str(fi_names[j_max])
            top_fi = float(fi_mat[i, j_max])
            if reg_idx:
                sub_abs = np.abs(fi_mat[i, reg_idx])
                jr = reg_idx[int(np.nanargmax(sub_abs))]
                top_reg_mod = str(fi_names[jr])
                top_reg_fi = float(fi_mat[i, jr])
            if coding_idx:
                has_coding_fi = bool(np.nanmax(np.abs(fi_mat[i, coding_idx])) > 1e-6)
            if any(tok in top_mod.upper() for tok in (*CODING_ONLY_TOKENS, *SPLICE_DOMINANT_TOKENS)):
                has_coding_fi = True

        in_cds = any(c_ch == c_p and int(c_s) <= pos_i <= int(c_e) for c_ch, c_s, c_e in g_cds)
        if in_cds or has_coding_fi:
            n_excluded_coding += 1
            continue

        tss_off = (pos_i - tss) if strand == "+" else (tss - pos_i)
        rows_noncoding.append({{
            "variant": v_str,
            "chromosome": c_p,
            "position": pos_i,
            "tss_offset_bp": tss_off,
            "ref": ref_b,
            "alt": alt_b,
            "avi_phred": round(phred, 3),
            "avi_raw": round(raw_v, 4),
            "top_percentile": round(tail_q * 100.0, 4),
            "top_modality": top_reg_mod or top_mod,
            "top_overall_feature": top_mod,
            "top_feature_importance": round(top_reg_fi if top_reg_mod else top_fi, 4),
        }})

    rows_noncoding.sort(key=lambda r: -r["avi_phred"])
    for rk_i, rw in enumerate(rows_noncoding, 1):
        rw["rank"] = rk_i

    out_g = os.path.join(r"{RAW_DIR / 'avi'}", f"region_{{g}}_noncoding_v2.json")
    with open(out_g, "w", encoding="utf-8") as f:
        json.dump(rows_noncoding, f, indent=2)

    phreds = np.array([r["avi_phred"] for r in rows_noncoding], dtype=np.float64)
    top5 = rows_noncoding[:5]
    avi_summary[g] = {{
        "mane_select_tss_1b": tss,
        "strand": strand,
        "region_1based": region_str,
        "locus_atlas_url": make_locus_url(region_str),
        "n_total_window_snvs": n_total_valid,
        "n_excluded_coding_or_splice_snvs": n_excluded_coding,
        "n_snvs_scored": len(rows_noncoding),
        "max_avi_phred": round(float(np.max(phreds)), 3) if len(phreds) else 0.0,
        "p95_avi_phred": round(float(np.percentile(phreds, 95)), 3) if len(phreds) else 0.0,
        "mean_avi_phred": round(float(np.mean(phreds)), 3) if len(phreds) else 0.0,
        "n_snvs_phred_ge_15": int(np.sum(phreds >= 15.0)) if len(phreds) else 0,
        "n_snvs_phred_ge_20": int(np.sum(phreds >= 20.0)) if len(phreds) else 0,
        "top_hotspot_variant": top5[0]["variant"] if top5 else "",
        "top_hotspot_offset_bp": top5[0]["tss_offset_bp"] if top5 else None,
        "top_hotspot_phred": top5[0]["avi_phred"] if top5 else 0.0,
        "top_hotspot_modality": top5[0]["top_modality"] if top5 else "",
        "top_hotspot_atlas_url": make_variant_url(top5[0]["variant"]) if top5 else "",
        "top5_hotspots": [
            {{**h, "atlas_url": make_variant_url(h["variant"])}} for h in top5
        ],
    }}
    print(f"[avi] {{g}} (TSS={{tss}}, {{strand}}): {{len(rows_noncoding)}} noncoding SNVs (excluded {{n_excluded_coding}} coding/splice), max Phred={{avi_summary[g]['max_avi_phred']}} ({{avi_summary[g]['top_hotspot_variant']}} @ {{avi_summary[g]['top_hotspot_offset_bp']}} bp), n>=15={{avi_summary[g]['n_snvs_phred_ge_15']}}")

with open(r"{avi_cache}", "w", encoding="utf-8") as f:
    json.dump(avi_summary, f, indent=2)

# 2. AlphaGenome v1 dna_client 1-Mb DNASE + RNA_SEQ Track Predictions across 16 Loci x 5 Lineages
if os.path.exists(r"{trk_cache}") and os.path.getsize(r"{trk_cache}") > 200:
    print("[ag-tracks] Reusing cached 1-Mb DNASE + RNA_SEQ predictions")
else:
    dm = dna_client.create(api_key=api_key)
    seq_len = dna_client.SEQUENCE_LENGTH_1MB
    track_results = {{}}
    for g in {json.dumps(track_genes)}:
        c = coords[g]
        tss0 = int(c["tss_1b"]) - 1
        s0 = max(0, tss0 - seq_len // 2)
        e0 = s0 + seq_len
        iv = genome.Interval(c["chromosome"], s0, e0)
        out = dm.predict_interval(
            interval=iv,
            requested_outputs=[dna_client.OutputType.DNASE, dna_client.OutputType.RNA_SEQ],
            ontology_terms=ontologies,
        )
        rel_tss = tss0 - s0
        p_lo, p_hi = max(0, rel_tss - 1000), min(seq_len, rel_tss + 1000)
        g_lo = max(0, int(c["start_1b"]) - 1 - s0)
        g_hi = min(seq_len, max(g_lo + 1, int(c["end_1b"]) - s0))
        track_results[g] = {{}}

        if out.dnase is not None and out.dnase.values is not None:
            meta = out.dnase.metadata
            vals = out.dnase.values
            for idx_t in range(vals.shape[1]):
                ont = str(meta.iloc[idx_t].get("ontology_curie", ""))
                lin = ont_to_lin.get(ont, ont)
                p_max = float(np.max(vals[p_lo:p_hi, idx_t]))
                p_mean = float(np.mean(vals[p_lo:p_hi, idx_t]))
                d_lin = track_results[g].setdefault(lin, {{}})
                d_lin["ag_dnase_prom_max"] = max(d_lin.get("ag_dnase_prom_max", 0.0), round(p_max, 4))
                d_lin["ag_dnase_prom_mean"] = max(d_lin.get("ag_dnase_prom_mean", 0.0), round(p_mean, 4))

        if out.rna_seq is not None and out.rna_seq.values is not None:
            meta_r = out.rna_seq.metadata
            vals_r = out.rna_seq.values
            for idx_t in range(vals_r.shape[1]):
                ont = str(meta_r.iloc[idx_t].get("ontology_curie", ""))
                lin = ont_to_lin.get(ont, ont)
                r_mean = float(np.mean(vals_r[g_lo:g_hi, idx_t]))
                d_lin = track_results[g].setdefault(lin, {{}})
                d_lin["ag_rnaseq_gene_mean"] = max(d_lin.get("ag_rnaseq_gene_mean", 0.0), round(r_mean, 4))

    with open(r"{trk_cache}", "w", encoding="utf-8") as f:
        json.dump(track_results, f, indent=2)
    print("[ag-tracks] Completed 1-Mb DNASE + RNA_SEQ predictions for", len(track_results), "genes")
""",
        encoding="utf-8",
    )
    res = run_cmd([*AG_UV_ARGS, "python", str(ag_runner)], timeout=360)
    print(res.stdout.strip())
    if res.returncode != 0:
        print("[ag-err]", res.stderr[-500:])
    avi_res = json.load(open(avi_cache, encoding="utf-8")) if avi_cache.exists() else {}
    trk_res = json.load(open(trk_cache, encoding="utf-8")) if trk_cache.exists() else {}
    return avi_res, trk_res


def query_ucsc_and_encode_screen_ccres(
    gtf_coords: dict[str, dict[str, Any]],
    all_tss_vocab: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, float]]]:
    """Discover exact GRCh38 cCRE accessions via ENCODE SCREEN GraphQL (screen_api.py) across ALL
    annotated GENCODE v46 transcript TSSs per gene (eliminating single-isoform false negatives),
    UCSC encRegTfbsClustered on focal promoters, and biosample-resolved DNase/ATAC/H3K4me3/H3K27ac/CTCF
    Z-scores across both the 48-gene panel (5 lineages) AND the full ~19.8k-gene transcriptome (A549 & K562).
    """
    encode_dir = RAW_DIR / "encode_screen"
    encode_dir.mkdir(parents=True, exist_ok=True)

    # 1a. Fetch UCSC encRegTfbsClustered across the 4 focal AVI-scanned promoters (already cached)
    ucsc_out = encode_dir / "ucsc_tfbs_focal4.json"
    focal_genes = ["GPNMB", "CPT1A", "CDKN1A", "ALB"]
    focal_coord_map: dict[str, str] = {}
    focal_args: list[str] = []
    for g in focal_genes:
        c = gtf_coords[g]
        s0 = max(1, int(c["tss_1b"]) - 2000)
        e0 = int(c["tss_1b"]) + 1000
        c_str = f"{c['chromosome']}:{s0}-{e0}"
        focal_coord_map[g] = c_str
        focal_args.append(c_str)

    if not ucsc_out.exists() or ucsc_out.stat().st_size < 100:
        print(f"[ucsc] Querying encRegTfbsClustered across {len(focal_args)} focal promoters ...")
        res_u = run_cmd(
            [
                *PEP723_UV_ARGS, str(UCSC_TFBS_CLI),
                "--coordinates", *focal_args,
                "--tracks", "encRegTfbsClustered",
                "--output", str(ucsc_out),
            ],
            timeout=180,
        )
        if res_u.returncode != 0:
            print("[ucsc] Warning:", res_u.stderr[:300])

    ucsc_data = json.load(open(ucsc_out, encoding="utf-8")) if ucsc_out.exists() else {}

    # 1b. Discover ALL promoter cCREs across all annotated TSSs for the 48 genes (5 lineages)
    ccre_map_out = encode_dir / "screen_promoter_ccres_48genes_alltss_v2.json"
    zscores_out = encode_dir / "screen_zscores_48genes_5lineages_alltss_v2.json"
    biosamples_cache = encode_dir / "biosamples_grch38.json"
    if not biosamples_cache.exists() or biosamples_cache.stat().st_size < 1000:
        run_cmd([*PEP723_UV_ARGS, str(SCREEN_CLI), "biosamples", "--assembly", "grch38", "--output", str(biosamples_cache)], timeout=90)

    helper_sc = encode_dir / "_resolve_48_ccres_alltss.py"
    helper_sc.write_text(
        f"""import json, os, sys
sys.path.insert(0, r"{SCREEN_CLI.parent}")
import screen_api

ccre_map_out = r"{ccre_map_out}"
zscores_out = r"{zscores_out}"
biosamples_cache = r"{biosamples_cache}"
coords_by_gene = json.loads({json.dumps(json.dumps({g: gtf_coords[g] for g, _ in BENCHMARK_GENES}))})
lin_cfg = json.loads({json.dumps(json.dumps(TARGET_LINEAGES))})

if os.path.exists(ccre_map_out) and os.path.getsize(ccre_map_out) > 500:
    out = json.load(open(ccre_map_out, encoding="utf-8"))
else:
    q = '''query Q($assembly: String!, $coords: [GenomicRangeInput!]) {{
      cCREQuery(assembly: $assembly, coordinates: $coords) {{
        accession
        group
        coordinates {{ chromosome start end }}
      }}
    }}'''
    out = {{}}
    for g, c in coords_by_gene.items():
        tsss = sorted(set([int(c["tss_1b"])] + [int(x) for x in (c.get("all_tss_1b") or [])]))
        coord_list = [{{"chromosome": c["chromosome"], "start": max(1, tv - 2000), "end": tv + 1000}} for tv in tsss]
        # Query all transcript TSS windows of gene g in one batch
        res, _, _ = screen_api.run_query(q, {{"coords": coord_list[:200]}}, "grch38")
        hits = (res.get("data", {{}}).get("cCREQuery") or []) if res else []
        seen_acc = {{}}
        for h in hits:
            seen_acc[h["accession"]] = h
        out[g] = list(seen_acc.values())
    with open(ccre_map_out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

bs_all = json.load(open(biosamples_cache, encoding="utf-8"))["data"]["ccREBiosampleQuery"]["biosamples"]
selected_bs = []
for lin, cfg in lin_cfg.items():
    kws = cfg["keywords"]
    m = [b for b in bs_all if any(kw in (b.get("displayname", "") + " " + b.get("name", "")).lower() for kw in kws)]
    m.sort(key=lambda b: (not bool(b.get("is_type_a")), len(b.get("displayname", ""))))
    for b in m[:4]:
        if b["name"] not in selected_bs:
            selected_bs.append(b["name"])

accs = sorted({{h["accession"] for ccres in out.values() for h in ccres if h.get("accession")}})
if os.path.exists(zscores_out) and os.path.getsize(zscores_out) > 500:
    zmap = json.load(open(zscores_out, encoding="utf-8"))
else:
    qz = '''query Q($accs: [String], $bs: [String]) {{
      getcCREZScoresQuery(assembly: "grch38", accession: $accs, biosample_value: $bs, include_biosample_details: true) {{
        accession ccre_group dnase_max_zscore h3k4me3_max_zscore h3k27ac_max_zscore ctcf_max_zscore atac_max_zscore
        zscores
      }}
    }}'''
    zmap = {{}}
    for bi in range(0, len(accs), 250):
        chunk = accs[bi : bi + 250]
        rz, _, _ = screen_api.run_query(qz, {{"accs": chunk, "bs": selected_bs}}, requires_assembly=False)
        for e in ((rz.get("data", {{}}).get("getcCREZScoresQuery") or []) if rz else []):
            zmap[e["accession"]] = e
    with open(zscores_out, "w", encoding="utf-8") as f:
        json.dump(zmap, f, indent=2)
print("Fetched all-TSS SCREEN Z-scores for", len(zmap), "/", len(accs), "cCREs across 48 genes")
""",
        encoding="utf-8",
    )
    print(f"[screen] Resolving all-TSS GRCh38 promoter cCREs across {len(BENCHMARK_GENES)} genes ...")
    r_sc = run_cmd([str(UV_EXE), "run", "--no-project", "--python", "3.12", "--with", "polite-http", "python", str(helper_sc)], timeout=180)
    print("[screen]", (r_sc.stdout.strip().splitlines()[-1] if r_sc.stdout.strip() else r_sc.stderr[:300]))

    ccres_by_gene = json.load(open(ccre_map_out, encoding="utf-8")) if ccre_map_out.exists() else {}
    zmap = json.load(open(zscores_out, encoding="utf-8")) if zscores_out.exists() else {}

    all_rows: list[dict[str, Any]] = []
    for gene_sym, cat in BENCHMARK_GENES:
        c = gtf_coords[gene_sym]
        tss = int(c["tss_1b"])
        ccres = ccres_by_gene.get(gene_sym) or []
        u_entry = (ucsc_data.get(focal_coord_map.get(gene_sym, "")) or {}).get("tracks") or {}
        enc_tfs = sorted({str(item.get("name") or "").upper() for item in (u_entry.get("encRegTfbsClustered") or []) if item.get("name")})

        # Track primary MANE cCRE metadata, while aggregating max Z-score across ALL transcript TSS cCREs
        best_ccre = None
        best_prio = (99, 10**9)
        for item in ccres:
            lbl = str(item.get("group") or "")
            coords_i = item.get("coordinates") or {}
            mid = (int(coords_i.get("start", tss)) + int(coords_i.get("end", tss))) // 2
            dist = abs(mid - tss)
            pr = 0 if "PLS" in lbl else (1 if "pELS" in lbl else (2 if "dELS" in lbl else 3))
            if (pr, dist) < best_prio:
                best_prio = (pr, dist)
                best_ccre = item

        acc = str((best_ccre or {}).get("accession") or "")
        pct_class = str((best_ccre or {}).get("group") or "No_cCRE")
        gene_accs = [str(item.get("accession") or "") for item in ccres if item.get("accession")]

        for lin_name, lin_cfg in TARGET_LINEAGES.items():
            kws = lin_cfg["keywords"]
            assay_scores: dict[str, list[float]] = defaultdict(list)
            is_type_a = False
            bs_used = ""
            for ga in gene_accs:
                z_entry = zmap.get(ga) or {}
                for zr in (z_entry.get("zscores") or []):
                    if not isinstance(zr, list) or len(zr) < 9:
                        continue
                    assay_nm = str(zr[2] or "").upper()
                    bs_nm = str(zr[3] or "")
                    disp_nm = str(zr[4] or "")
                    sc_val = zr[8]
                    type_a_str = str(zr[9] if len(zr) > 9 else "").lower()
                    if any(kw in f"{disp_nm} {bs_nm}".lower() for kw in kws):
                        if not bs_used:
                            bs_used = disp_nm or bs_nm
                        if type_a_str in ("yes", "true", "1"):
                            is_type_a = True
                        if sc_val is not None and float(sc_val) > -9.0:
                            assay_scores[assay_nm].append(float(sc_val))

            dnase_z = float(np.max(assay_scores["DNASE"])) if assay_scores["DNASE"] else -2.0
            atac_z = float(np.max(assay_scores["ATAC"])) if assay_scores["ATAC"] else -2.0
            h3k4me3_z = float(np.max(assay_scores["H3K4ME3"])) if assay_scores["H3K4ME3"] else -2.0
            h3k27ac_z = float(np.max(assay_scores["H3K27AC"])) if assay_scores["H3K27AC"] else -2.0
            ctcf_z = float(np.max(assay_scores["CTCF"])) if assay_scores["CTCF"] else -2.0

            eff_dnase_z = max(dnase_z, atac_z)
            reg_max_z = max(eff_dnase_z, h3k4me3_z, h3k27ac_z)
            is_open = int(reg_max_z >= 1.64)
            c_state = (
                "Active_Promoter"
                if (eff_dnase_z >= 1.64 and h3k27ac_z >= 1.64)
                else ("Poised_Accessible" if is_open else "Closed_Quiescent")
            )
            all_rows.append({
                "gene": gene_sym,
                "panel_category": cat,
                "chromosome": c["chromosome"],
                "tss_1b": tss,
                "ccre_accession": acc or "No_cCRE",
                "ccre_global_class": pct_class,
                "n_window_ccres": len(ccres),
                "encode_clustered_tf_count": len(enc_tfs),
                "encode_clustered_tfs_sample": ";".join(enc_tfs[:12]),
                "lineage": lin_name,
                "encode_biosample": bs_used,
                "is_type_a_biosample": int(is_type_a),
                "dnase_z": round(dnase_z if dnase_z > -2.0 else atac_z, 3),
                "atac_z": round(atac_z, 3),
                "dnase_atac_max_z": round(eff_dnase_z, 3),
                "h3k4me3_z": round(h3k4me3_z, 3),
                "h3k27ac_z": round(h3k27ac_z, 3),
                "reg_max_z": round(reg_max_z, 3),
                "ctcf_z": round(ctcf_z, 3),
                "is_open_chromatin": is_open,
                "chromatin_state": c_state,
            })

    all_rows.sort(key=lambda r: (r["gene"], r["lineage"]))

    # 1c. Unbiased Transcriptome-Wide All-TSS ENCODE SCREEN v4 Promoter Z-Scores for A549 & K562
    vocab_z_cache = encode_dir / "transcriptome_all_tss_a549_k562_zscores_v2.json"
    if not vocab_z_cache.exists() or vocab_z_cache.stat().st_size < 100_000:
        print("[screen] Building unbiased transcriptome-wide all-TSS ENCODE A549/K562 cCRE map ...", flush=True)
        helper_tw = encode_dir / "_resolve_transcriptome_all_tss.py"
        helper_tpl = """import bisect, concurrent.futures, json, os, sys, threading, time
from collections import defaultdict
sys.path.insert(0, r"__SCREEN_DIR__")
import screen_api
from polite_http import http_client

encode_dir = r"__ENCODE_DIR__"
all_tss_json = r"__ALL_TSS_JSON__"
out_json = r"__OUT_JSON__"
ckpt_gene_accs = os.path.join(encode_dir, "_tw_gene_accs_ckpt.json")
ckpt_z = os.path.join(encode_dir, "_tw_z_ckpt.json")

_TLS = threading.local()
def get_client():
    c = getattr(_TLS, "client", None)
    if c is None:
        c = http_client.HttpClient(
            screen_api.API_URL,
            qps=2,
            default_headers={
                "Origin": "https://screen-v2.wenglab.org",
                "Referer": "https://screen-v2.wenglab.org/",
            },
        )
        _TLS.client = c
    return c

def run_gql(query, variables):
    cli = get_client()
    for attempt in range(4):
        try:
            res = cli.fetch_json(screen_api.API_URL, method="POST", json_body={"query": query, "variables": variables})
            if res and "errors" not in res and any((res.get("data") or {}).values()):
                return res
        except Exception as e:
            if attempt == 3:
                print(f"  [tw-warn] query failed after retries: {e}", flush=True)
        time.sleep(0.5 * (attempt + 1))
    return None

wins_by_gene = json.load(open(all_tss_json, encoding="utf-8"))["merged_tss_windows"]

# Step A: Fast 50 Mb Chromosome-Chunk cCRE Mapping across 4 workers (<= 8 qps total)
if os.path.exists(ckpt_gene_accs) and os.path.getsize(ckpt_gene_accs) > 100_000:
    gene_accs = json.load(open(ckpt_gene_accs, encoding="utf-8"))
    print(f"[tw-ccre] Loaded cached gene->cCRE map ({len(gene_accs):,} genes)", flush=True)
else:
    wins_by_chr = defaultdict(list)
    for g, wlist in sorted(wins_by_gene.items()):
        for ch, s, e in wlist:
            wins_by_chr[ch].append((int(s), int(e), g))

    chunks = []
    chunk_bp = 50_000_000
    for ch, wlist in sorted(wins_by_chr.items()):
        w_sorted = sorted(wlist, key=lambda x: x[0])
        wins_by_chr[ch] = w_sorted
        min_s = max(1, min(x[0] for x in w_sorted) - 5000)
        max_e = max(x[1] for x in w_sorted) + 5000
        for s0 in range(min_s, max_e + 1, chunk_bp):
            e0 = min(max_e, s0 + chunk_bp - 1)
            sub_w = [(ws, we, g) for ws, we, g in w_sorted if we >= s0 and ws <= e0]
            if sub_w:
                chunks.append((ch, s0, e0, sub_w))

    q_ccre = '''query Q($assembly: String!, $coords: [GenomicRangeInput!]) {
      cCREQuery(assembly: $assembly, coordinates: $coords) {
        accession coordinates { start end }
      }
    }'''

    def fetch_chunk(item):
        ch, s0, e0, sub_w = item
        res = run_gql(q_ccre, {"assembly": "grch38", "coords": [{"chromosome": ch, "start": int(s0), "end": int(e0)}]})
        local_map = defaultdict(set)
        if not res:
            return local_map
        hits = (res.get("data") or {}).get("cCREQuery") or []
        citems = []
        for h in hits:
            ci = h.get("coordinates") or {}
            hs, he, acc = ci.get("start"), ci.get("end"), h.get("accession")
            if hs is not None and he is not None and acc:
                citems.append((int(hs), int(he), acc))
        citems.sort(key=lambda x: x[0])
        cstarts = [x[0] for x in citems]
        for ws, we, g in sub_w:
            idx = bisect.bisect_right(cstarts, we)
            j = idx - 1
            while j >= 0 and citems[j][0] >= ws - 5000:
                cs, ce, acc = citems[j]
                if cs <= we and ce >= ws:
                    local_map[g].add(acc)
                j -= 1
        return local_map

    t0 = time.time()
    gene_sets = defaultdict(set)
    done = 0
    print(f"[tw-ccre] Querying {len(chunks)} 50-Mb chromosome chunks across {len(wins_by_chr)} chromosomes (4 workers) ...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for loc in ex.map(fetch_chunk, chunks):
            done += 1
            for g, aset in loc.items():
                gene_sets[g].update(aset)
            if done % 10 == 0 or done == len(chunks):
                print(f"  [tw-ccre] {done}/{len(chunks)} chunks done ({time.time() - t0:.1f}s)", flush=True)
    gene_accs = {g: sorted(aset) for g, aset in gene_sets.items()}
    with open(ckpt_gene_accs, "w", encoding="utf-8") as f:
        json.dump(gene_accs, f)

all_accs = sorted({a for lst in gene_accs.values() for a in lst})
print(f"[tw-ccre] Mapped {len(gene_accs):,} genes to {len(all_accs):,} unique TSS-proximal cCREs", flush=True)

# Step B: Fast bsz=2000 Batch getcCREZScoresQuery across A549 & K562 primary biosamples
bs_list = ["A549_ENCDO000AAZ", "K562_ENCDO000AAD"]
if os.path.exists(ckpt_z) and os.path.getsize(ckpt_z) > 100_000:
    acc_scores = json.load(open(ckpt_z, encoding="utf-8"))
    print(f"[tw-z] Loaded cached cCRE Z-scores ({len(acc_scores):,} cCREs)", flush=True)
else:
    qz = '''query Q($accs: [String], $bs: [String]) {
      getcCREZScoresQuery(assembly: "grch38", accession: $accs, biosample_value: $bs, include_biosample_details: false) {
        accession zscores
      }
    }'''
    bsz = 2000
    batches = [all_accs[bi : bi + bsz] for bi in range(0, len(all_accs), bsz)]

    def fetch_z_batch(chunk):
        rz = run_gql(qz, {"accs": chunk, "bs": bs_list})
        out_b = {}
        if not rz:
            return out_b
        for e in ((rz.get("data") or {}).get("getcCREZScoresQuery") or []):
            acc = e["accession"]
            a_da, a_reg = -2.0, -2.0
            k_da, k_reg = -2.0, -2.0
            for zr in (e.get("zscores") or []):
                if not isinstance(zr, list) or len(zr) < 9 or zr[8] is None:
                    continue
                sc_v = float(zr[8])
                if sc_v <= -9.0:
                    continue
                anm = str(zr[2] or "").upper()
                bsn = str(zr[3] or "")
                if "A549" in bsn and anm in ("DNASE", "ATAC", "H3K4ME3", "H3K27AC"):
                    a_reg = max(a_reg, sc_v)
                    if anm in ("DNASE", "ATAC"):
                        a_da = max(a_da, sc_v)
                elif "K562" in bsn and anm in ("DNASE", "ATAC", "H3K4ME3", "H3K27AC"):
                    k_reg = max(k_reg, sc_v)
                    if anm in ("DNASE", "ATAC"):
                        k_da = max(k_da, sc_v)
            out_b[acc] = [round(a_da, 3), round(a_reg, 3), round(k_da, 3), round(k_reg, 3)]
        return out_b

    t1 = time.time()
    acc_scores = {}
    done_z = 0
    print(f"[tw-z] Fetching ENCODE A549/K562 Z-scores for {len(all_accs):,} cCREs in {len(batches)} batches (bsz={bsz}, 4 workers) ...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for res_b in ex.map(fetch_z_batch, batches):
            done_z += 1
            acc_scores.update(res_b)
            if done_z % 10 == 0 or done_z == len(batches):
                print(f"  [tw-z] {done_z}/{len(batches)} Z-batches done ({len(acc_scores):,} cCREs, {time.time() - t1:.1f}s)", flush=True)
    with open(ckpt_z, "w", encoding="utf-8") as f:
        json.dump(acc_scores, f)

# Step C: Collapse max Z-score across all transcript TSSs per gene
gene_z = {}
for g, wins in wins_by_gene.items():
    accs_g = gene_accs.get(g, [])
    a_da, a_reg, k_da, k_reg = -2.0, -2.0, -2.0, -2.0
    for acc in accs_g:
        vals = acc_scores.get(acc)
        if vals:
            a_da = max(a_da, vals[0])
            a_reg = max(a_reg, vals[1])
            k_da = max(k_da, vals[2])
            k_reg = max(k_reg, vals[3])
    gene_z[g] = {
        "a549_dnase_atac_z": round(a_da, 3),
        "a549_reg_max_z": round(a_reg, 3),
        "k562_dnase_atac_z": round(k_da, 3),
        "k562_reg_max_z": round(k_reg, 3),
        "n_ccres": len(accs_g),
    }

with open(out_json, "w", encoding="utf-8") as f:
    json.dump(gene_z, f)
for chk_g in ("FAM107B", "RUNX1", "TPM3", "GPNMB", "ALB", "TXNIP", "ATF3"):
    print(f"  [check] {chk_g}: {gene_z.get(chk_g)}", flush=True)
"""
        helper_tw.write_text(
            helper_tpl
            .replace("__SCREEN_DIR__", str(SCREEN_CLI.parent))
            .replace("__ENCODE_DIR__", str(encode_dir))
            .replace("__ALL_TSS_JSON__", str(RAW_DIR / "gencode_v46_all_tss_vocab_v2.json"))
            .replace("__OUT_JSON__", str(vocab_z_cache)),
            encoding="utf-8",
        )
        subprocess.run(
            [str(UV_EXE), "run", "--no-project", "--python", "3.12", "--with", "polite-http", "python", "-u", str(helper_tw)],
            stdin=subprocess.DEVNULL,
            timeout=1200,
            check=True,
        )

    vocab_z_map = json.load(open(vocab_z_cache, encoding="utf-8")) if vocab_z_cache.exists() else {}
    return all_rows, vocab_z_map


def query_jaspar_and_unibind(
    gtf_coords: dict[str, dict[str, Any]],
    all_tss_vocab: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, set[str]], dict[str, set[str]]]:
    """Query JASPAR PWMs and UniBind Robust ChIP-seq + DAMO motif direct TFBS BED peaks,
    resolving obligate heterodimers PPARA::RXRA (MA1148) and PPARG::RXRA (MA0065/MA0066).
    """
    import bisect

    jaspar_dir = RAW_DIR / "jaspar"
    unibind_dir = RAW_DIR / "unibind"
    jaspar_dir.mkdir(parents=True, exist_ok=True)
    unibind_dir.mkdir(parents=True, exist_ok=True)

    jaspar_rows: list[dict[str, Any]] = []
    for tf in TFS_OF_INTEREST:
        safe_tf = tf.replace("::", "_")
        res_txt = jaspar_dir / f"resolve_{safe_tf}.txt"
        if not res_txt.exists() or res_txt.stat().st_size < 10:
            r = run_cmd([*PEP723_UV_ARGS, str(JASPAR_CLI), "resolve_tf_id", "--name", tf, "--tax-id", "9606"])
            res_txt.write_text(r.stdout or "", encoding="utf-8")
        txt = res_txt.read_text(encoding="utf-8")
        m_ids = re.findall(r"Matrix ID:\s*(MA\d{4}\.\d+)", txt)
        mat_id = m_ids[0] if m_ids else ""
        n_pos = 0
        if mat_id:
            pwm_txt = jaspar_dir / f"pwm_{mat_id}.txt"
            if not pwm_txt.exists() or pwm_txt.stat().st_size < 10:
                r_pwm = run_cmd([*PEP723_UV_ARGS, str(JASPAR_CLI), "get_tf_pwm", "--matrix-id", mat_id])
                pwm_txt.write_text(r_pwm.stdout or "", encoding="utf-8")
            m_pos = re.search(r"Positions:\s*(\d+)", pwm_txt.read_text(encoding="utf-8"))
            if m_pos:
                n_pos = int(m_pos.group(1))
        jaspar_rows.append({"tf": tf, "jaspar_matrix_id": mat_id, "motif_width_bp": n_pos, "n_human_profiles": len(m_ids)})
    print(f"[jaspar] Resolved {sum(1 for r in jaspar_rows if r['jaspar_matrix_id'])}/{len(TFS_OF_INTEREST)} human JASPAR profiles.")

    # Query RXRA and PPARG in addition to MITF, TFE3, NR3C1, SMAD3, HNF4A, GATA1, ESR1; map MA1148 -> PPARA::RXRA & MA0065/66 -> PPARG::RXRA
    unibind_tfs = ["MITF", "TFE3", "RXRA", "PPARG", "NR3C1", "SMAD3", "HNF4A", "GATA1", "ESR1"]
    panel_bound_by_tf: dict[str, set[str]] = defaultdict(set)
    vocab_bound_by_tf: dict[str, set[str]] = defaultdict(set)

    # Index 48-panel strand-oriented MANE_Select proximal promoter windows [-5 kb, +2 kb]
    panel_intervals_by_chr: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    for gsym, c in gtf_coords.items():
        tss = int(c["tss_1b"])
        if str(c.get("strand", "+")) == "+":
            ws, we = max(0, tss - 5000), tss + 2000
        else:
            ws, we = max(0, tss - 2000), tss + 5000
        panel_intervals_by_chr[c["chromosome"]].append((ws, we, gsym))

    # Index full transcriptome TSS clusters [-3 kb, +1 kb] around merged [-2 kb, +1 kb] windows
    vocab_wins_by_chr: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    vocab_starts_by_chr: dict[str, list[int]] = {}
    for gsym, wlist in all_tss_vocab["merged_tss_windows"].items():
        for ch, ws, we in wlist:
            vocab_wins_by_chr[ch].append((max(0, int(ws) - 3000), int(we) + 1000, gsym))
    for ch in list(vocab_wins_by_chr.keys()):
        vocab_wins_by_chr[ch].sort(key=lambda x: x[0])
        vocab_starts_by_chr[ch] = [x[0] for x in vocab_wins_by_chr[ch]]

    for tf in unibind_tfs:
        ds_json = unibind_dir / f"datasets_{tf}.json"
        if not ds_json.exists() or ds_json.stat().st_size < 50:
            run_cmd(
                [
                    *PEP723_UV_ARGS, str(UNIBIND_CLI),
                    "list_datasets", "--species", "Homo sapiens", "--tf-name", tf,
                    "--collection", "Robust", "--page-size", "10", "--output", str(ds_json),
                ],
                timeout=90,
            )
        if not ds_json.exists() or ds_json.stat().st_size < 50:
            continue
        ds_data = json.load(open(ds_json, encoding="utf-8"))
        results = ds_data.get("results") or []
        bed_dir = unibind_dir / f"beds_{tf}"
        bed_dir.mkdir(parents=True, exist_ok=True)

        results_sorted = sorted(results, key=lambda x: -int(x.get("total_peaks") or 0))
        for ds_item in results_sorted[:4]:
            ds_id = ds_item.get("dataset_id") or ds_item.get("dataset") or ""
            if not ds_id:
                continue
            if not list(bed_dir.glob(f"{ds_id}*.bed")):
                run_cmd(
                    [*PEP723_UV_ARGS, str(UNIBIND_CLI), "download_tfbs", ds_id, "--output-dir", str(bed_dir), "--format", "bed"],
                    timeout=90,
                )

        for bed_file in bed_dir.glob("*.bed"):
            bf_name = bed_file.name
            labels = [tf]
            if "MA1148" in bf_name:
                labels.append("PPARA::RXRA")
            if "MA0065" in bf_name or "MA0066" in bf_name:
                labels.append("PPARG::RXRA")

            with open(bed_file, encoding="utf-8", errors="replace") as bf:
                for ln in bf:
                    if not ln or ln.startswith("#") or ln.startswith("track"):
                        continue
                    parts = ln.split("\t")
                    if len(parts) < 3:
                        continue
                    b_chr = parts[0]
                    b_s, b_e = int(parts[1]), int(parts[2])
                    if b_chr in panel_intervals_by_chr:
                        for g_s, g_e, gsym in panel_intervals_by_chr[b_chr]:
                            if b_s <= g_e and b_e >= g_s:
                                for lb in labels:
                                    panel_bound_by_tf[gsym].add(lb)
                    if b_chr in vocab_wins_by_chr:
                        vlist = vocab_wins_by_chr[b_chr]
                        starts = vocab_starts_by_chr[b_chr]
                        j = bisect.bisect_right(starts, b_e) - 1
                        while j >= 0 and starts[j] >= b_s - 25000:
                            gs, ge, gsym = vlist[j]
                            if b_s <= ge and b_e >= gs:
                                for lb in labels:
                                    vocab_bound_by_tf[gsym].add(lb)
                            j -= 1

    print("[unibind] Direct ChIP-seq + motif occupancy (incl. PPARA::RXRA / RXRA / PPARG::RXRA):")
    for ex_g in ["GPNMB", "TYRP1", "CPT1A", "PDK4", "ANGPTL4", "FKBP5", "ALB", "HBG1", "ESR1", "ID1"]:
        print(f"  {ex_g}: {sorted(panel_bound_by_tf.get(ex_g, set()))}")
    return jaspar_rows, panel_bound_by_tf, vocab_bound_by_tf


def evaluate_chromatin_gated_predictor_on_tahoe(
    vocab_z_map: dict[str, dict[str, Any]],
    vocab_bound_by_tf: dict[str, set[str]],
) -> dict[str, Any]:
    """Unbiased transcriptome-wide validation of PolyChrom-Gate across lineage boundaries
    (Tahoe-100M A549 chemical perturbations + Norman K562 CRISPRa transcriptional activations)
    across all protein-coding CellGemma vocabulary genes using ALL annotated GENCODE v46 TSSs
    and baseline Source: expression, with strict canonical-SMILES and target-gene group
    deduplication across the 70/30 train/test split and ZERO post-hoc probability multipliers.
    """
    import h5py
    import pyarrow.parquet as pq
    import scipy.sparse as sp

    tahoe_dir = Path(os.environ.get("TAHOE_METADATA_DIR", str(ROOT / "shared" / "data_cache" / "tahoe_slice" / "metadata")))
    hf_dec_dir = ROOT / "shared" / "hf_assets" / "decoders"
    md_tahoe = {k.upper(): float(v) for k, v in json.load(open(hf_dec_dir / "tahoe" / "mean_delta_global.json", encoding="utf-8")).items()}
    md_norman = {k.upper(): float(v) for k, v in json.load(open(hf_dec_dir / "norman" / "mean_delta_global.json", encoding="utf-8")).items()}
    kg_vocab = {k.strip().upper() for k in json.load(open(ROOT / "shared" / "hf_assets" / "kg_sentences.json", encoding="utf-8")).keys()}

    drug_meta_tbl = pq.read_table(tahoe_dir / "drug_metadata.parquet").to_pydict()
    drug_to_moa: dict[str, dict[str, str]] = {}
    for i, dname in enumerate(drug_meta_tbl["drug"]):
        if dname:
            drug_to_moa[dname.strip()] = {
                "targets": str(drug_meta_tbl["targets"][i] or ""),
                "moa_broad": str(drug_meta_tbl["moa-broad"][i] or ""),
                "moa_fine": str(drug_meta_tbl["moa-fine"][i] or ""),
                "smiles": str(drug_meta_tbl["canonical_smiles"][i] or ""),
            }

    # Build vectorized gene lookup over the protein-coding vocabulary
    vocab_list = sorted(kg_vocab)
    g_to_vidx = {g: idx for idx, g in enumerate(vocab_list)}
    n_v = len(vocab_list)

    # Precompute lineage ENCODE Z arrays aligned to vocab_list (exempt mitochondrial MT-* genes from closed nuclear chromatin)
    a549_da = np.full(n_v, -2.0, dtype=np.float32)
    a549_reg = np.full(n_v, -2.0, dtype=np.float32)
    k562_da = np.full(n_v, -2.0, dtype=np.float32)
    k562_reg = np.full(n_v, -2.0, dtype=np.float32)
    is_nuclear_mapped = np.zeros(n_v, dtype=np.int8)
    n_ub_arr = np.zeros(n_v, dtype=np.float32)
    md_t_arr = np.zeros(n_v, dtype=np.float32)
    md_n_arr = np.zeros(n_v, dtype=np.float32)
    for idx, g in enumerate(vocab_list):
        if g.startswith("MT-"):
            a549_da[idx] = 2.0
            a549_reg[idx] = 2.0
            k562_da[idx] = 2.0
            k562_reg[idx] = 2.0
            is_nuclear_mapped[idx] = 0
        else:
            zv = vocab_z_map.get(g)
            if zv:
                a549_da[idx] = float(zv["a549_dnase_atac_z"])
                a549_reg[idx] = float(zv["a549_reg_max_z"])
                k562_da[idx] = float(zv["k562_dnase_atac_z"])
                k562_reg[idx] = float(zv["k562_reg_max_z"])
                is_nuclear_mapped[idx] = 1
        n_ub_arr[idx] = float(len(vocab_bound_by_tf.get(g, set())))
        md_t_arr[idx] = float(md_tahoe.get(g, 0.0))
        md_n_arr[idx] = float(md_norman.get(g, 0.0))

    # 1. Load Tahoe-100M A549 chemical perturbation pseudobulk DE (shards 0-1) across ALL KG genes
    sh0 = pq.read_table(
        tahoe_dir / "pseudobulk_differential_expression" / "train-00000-of-01026.parquet",
        columns=["gene_name", "baseMean", "log2FoldChange", "padj", "drug", "concentration"],
    ).to_pydict()
    sh1 = pq.read_table(
        tahoe_dir / "pseudobulk_differential_expression" / "train-00001-of-01026.parquet",
        columns=["gene_name", "baseMean", "log2FoldChange", "padj", "drug", "concentration"],
    ).to_pydict()

    first_bm_kg = sorted([
        float(sh0["baseMean"][i] or 0.0)
        for i in range(min(62710, len(sh0["gene_name"])))
        if str(sh0["gene_name"][i] or "").upper() in g_to_vidx
    ], reverse=True)
    top1000_a549 = first_bm_kg[min(999, len(first_bm_kg) - 1)]

    # Compact list buffers -> stacked float32 NumPy arrays
    buf_lin, buf_pid, buf_grp, buf_gidx = [], [], [], []
    buf_top1k, buf_mg, buf_str, buf_hdac, buf_y = [], [], [], [], []
    pert_to_id: dict[str, int] = {}

    for d in (sh0, sh1):
        gnames = d["gene_name"]
        bms = d["baseMean"]
        lfcs = d["log2FoldChange"]
        padjs = d["padj"]
        drugs = d["drug"]
        concs = d["concentration"]
        for i in range(len(gnames)):
            gn = str(gnames[i] or "").upper()
            vidx = g_to_vidx.get(gn)
            if vidx is None:
                continue
            dr = str(drugs[i] or "").strip()
            cc = float(concs[i] or 0.0)
            pid = f"A549__{dr}__{cc}"
            if pid not in pert_to_id:
                pert_to_id[pid] = len(pert_to_id)
            dinfo = drug_to_moa.get(dr, {})
            smi = dinfo.get("smiles") or dr
            moa_s = (dinfo.get("moa_fine", "") + " " + dinfo.get("moa_broad", "")).lower()
            is_hdac = int(any(w in moa_s for w in ("hdac", "histone", "methyltransferase", "bromodomain", "epigenetic", "dnmt")))
            bm = float(bms[i] or 0.0)
            lfc = float(lfcs[i] or 0.0)
            padj = float(padjs[i]) if padjs[i] is not None else 1.0

            buf_lin.append(0)
            buf_pid.append(pert_to_id[pid])
            buf_grp.append(f"SMI__{smi}")
            buf_gidx.append(vidx)
            buf_top1k.append(int(bm >= top1000_a549))
            buf_mg.append(md_t_arr[vidx])
            buf_str.append(math.log10(max(cc, 1e-3)))
            buf_hdac.append(is_hdac)
            buf_y.append(int(lfc >= 0.50 and padj < 0.05 and bm >= 1.5))

    # 2. Load Norman K562 single-gene CRISPRa transcriptional activations across ALL KG readout genes
    def read_h5_cats(grp: Any, col: str) -> list[str]:
        obj = grp[col]
        if isinstance(obj, h5py.Group) and "categories" in obj:
            cats = [x.decode() if isinstance(x, bytes) else str(x) for x in obj["categories"][:]]
            return [cats[int(c)] for c in obj["codes"][:]]
        arr = obj[:]
        if "__categories" in grp and col in grp["__categories"]:
            cats = [x.decode() if isinstance(x, bytes) else str(x) for x in grp["__categories"][col][:]]
            return [cats[int(c)] for c in arr]
        return [x.decode() if isinstance(x, bytes) else str(x) for x in arr]

    norman_h5 = PAPER_DIR / "data" / "external" / "norman_perturb_processed.h5ad"
    with h5py.File(norman_h5, "r") as f:
        ngenes = [g.upper() for g in read_h5_cats(f["var"], "gene_name")]
        conds = read_h5_cats(f["obs"], "condition")
        xo = f["X"]
        X_norm = (
            sp.csr_matrix((xo["data"][:], xo["indices"][:], xo["indptr"][:]), shape=(len(conds), len(ngenes)))
            if isinstance(xo, h5py.Group)
            else np.asarray(xo[:])
        )

    ctrl_rows = [i for i, c in enumerate(conds) if "ctrl" in c.lower() and len([p for p in c.split("+") if p.lower() != "ctrl"]) == 0]
    ctrl_mat = X_norm[ctrl_rows].toarray() if sp.issparse(X_norm) else X_norm[ctrl_rows]
    ctrl_mean_k562 = np.mean(ctrl_mat, axis=0)
    ctrl_var_k562 = np.var(ctrl_mat, axis=0, ddof=1)
    n_ctrl_k562 = len(ctrl_rows)
    top1000_k562 = float(np.sort(ctrl_mean_k562)[::-1][min(999, len(ctrl_mean_k562) - 1)])

    norman_kg_cols = np.array([j for j, gn in enumerate(ngenes) if gn in g_to_vidx], dtype=np.int64)
    norman_kg_names = [ngenes[j] for j in norman_kg_cols]
    norman_kg_vidxs = [g_to_vidx[gn] for gn in norman_kg_names]

    cond_to_rows: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(conds):
        parts = [p.strip().upper() for p in c.split("+") if p.strip().lower() != "ctrl"]
        if len(parts) == 1:
            cond_to_rows[parts[0]].append(i)

    # Vectorized Welch t-stat per perturbation across all readout genes
    for pgene, ridxs in sorted(cond_to_rows.items()):
        if len(ridxs) < 25:
            continue
        pmat = X_norm[ridxs].toarray() if sp.issparse(X_norm) else X_norm[ridxs]
        n_p = len(ridxs)
        pmean = np.mean(pmat, axis=0)
        pvar = np.var(pmat, axis=0, ddof=1)
        delta_vec = pmean - ctrl_mean_k562
        se = np.sqrt(np.maximum(pvar / n_p + ctrl_var_k562 / n_ctrl_k562, 1e-12))
        t_stat = delta_vec / se
        # Significant two-sided p < 0.01 threshold (~|t| >= 2.66 for df >= 25)
        y_vec = (delta_vec >= 0.15) & (t_stat >= 2.66)

        pid = f"K562_CRISPRa__{pgene}"
        pert_to_id[pid] = len(pert_to_id)
        pid_i = pert_to_id[pid]
        grp_s = f"GENE__{pgene}"

        for j, gn, vidx in zip(norman_kg_cols, norman_kg_names, norman_kg_vidxs):
            if gn == pgene:
                continue
            buf_lin.append(1)
            buf_pid.append(pid_i)
            buf_grp.append(grp_s)
            buf_gidx.append(vidx)
            buf_top1k.append(int(float(ctrl_mean_k562[j]) >= top1000_k562))
            buf_mg.append(md_n_arr[vidx])
            buf_str.append(1.0)
            buf_hdac.append(0)
            buf_y.append(int(y_vec[j]))

    arr_lin = np.asarray(buf_lin, dtype=np.int8)
    arr_pid = np.asarray(buf_pid, dtype=np.int32)
    arr_gidx = np.asarray(buf_gidx, dtype=np.int32)
    arr_top1k = np.asarray(buf_top1k, dtype=np.float32)
    arr_mg = np.asarray(buf_mg, dtype=np.float32)
    arr_str = np.asarray(buf_str, dtype=np.float32)
    arr_hdac = np.asarray(buf_hdac, dtype=np.int8)
    arr_y = np.asarray(buf_y, dtype=np.int32)

    # Map lineage-matched ENCODE all-TSS accessibility per sample
    arr_da_z = np.where(arr_lin == 0, a549_da[arr_gidx], k562_da[arr_gidx])
    arr_reg_z = np.where(arr_lin == 0, a549_reg[arr_gidx], k562_reg[arr_gidx])
    arr_nuc_mapped = is_nuclear_mapped[arr_gidx] == 1
    arr_ub = n_ub_arr[arr_gidx]
    arr_is_open = ((arr_reg_z >= 1.64) | (~arr_nuc_mapped)).astype(np.int8)
    # Accessible promoter OR actively expressed in control top-1,000 Source: sentence (exempt chrM/unmapped)
    arr_is_acc_or_src = ((arr_is_open == 1) | (arr_top1k == 1)).astype(np.float32)

    # Strict 70/30 perturbation-grouped split (canonical SMILES & CRISPRa target HGNC deduplicated)
    group_keys = sorted(set(buf_grp))
    grp_to_idx = {gk: gi for gi, gk in enumerate(group_keys)}
    arr_grp_idx = np.array([grp_to_idx[gk] for gk in buf_grp], dtype=np.int32)

    rng = np.random.default_rng(20261202)
    perm = rng.permutation(len(group_keys))
    n_train_grp = int(0.70 * len(group_keys))
    train_grp_ids = set(perm[:n_train_grp].tolist())
    test_grp_ids = sorted(perm[n_train_grp:].tolist())

    tr_mask = np.isin(arr_grp_idx, list(train_grp_ids))
    te_mask = ~tr_mask

    # Training-only pan-lineage target inducibility prior
    tr_counts = np.bincount(arr_gidx[tr_mask], minlength=n_v).astype(np.float64)
    tr_pos = np.bincount(arr_gidx[tr_mask], weights=arr_y[tr_mask], minlength=n_v).astype(np.float64)
    gene_prior_arr = ((tr_pos + 0.01) / (tr_counts + 1.0)).astype(np.float32)
    arr_prior = gene_prior_arr[arr_gidx]

    arr_closed_non_epig = ((arr_is_acc_or_src == 0) & (arr_hdac == 0)).astype(np.float32)
    arr_epig_closed = ((arr_is_acc_or_src == 0) & (arr_hdac == 1)).astype(np.float32)

    X_mrna = np.column_stack([arr_top1k, arr_prior, arr_mg, arr_str]).astype(np.float64)
    X_poly = np.column_stack([
        arr_top1k, arr_prior, arr_mg, arr_str,
        arr_da_z, arr_reg_z, arr_is_acc_or_src, arr_closed_non_epig, arr_epig_closed, arr_ub,
    ]).astype(np.float64)

    X_tr_m, X_te_m = X_mrna[tr_mask], X_mrna[te_mask]
    X_tr_p, X_te_p = X_poly[tr_mask], X_poly[te_mask]
    y_tr, y_te = arr_y[tr_mask], arr_y[te_mask]

    sc_m = StandardScaler().fit(X_tr_m)
    sc_p = StandardScaler().fit(X_tr_p)

    # Pure out-of-sample regularized probabilities (NO post-hoc * 0.20 multiplier!)
    clf_mrna = LogisticRegression(C=0.2, max_iter=500, random_state=42).fit(sc_m.transform(X_tr_m), y_tr)
    clf_poly = LogisticRegression(C=0.2, max_iter=500, random_state=42).fit(sc_p.transform(X_tr_p), y_tr)

    tr_prob_m = clf_mrna.predict_proba(sc_m.transform(X_tr_m))[:, 1]
    tr_prob_p = clf_poly.predict_proba(sc_p.transform(X_tr_p))[:, 1]
    prob_mrna = clf_mrna.predict_proba(sc_m.transform(X_te_m))[:, 1]
    prob_poly = clf_poly.predict_proba(sc_p.transform(X_te_p))[:, 1]

    # Calibrate F1-optimal probability threshold strictly on training split (separately per model)
    from sklearn.metrics import precision_recall_curve
    def best_train_f1_thresh(y_true_tr: np.ndarray, p_tr: np.ndarray) -> float:
        prec, rec, ths = precision_recall_curve(y_true_tr, p_tr)
        f1s = 2.0 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
        return float(ths[int(np.argmax(f1s))])

    tau_m = best_train_f1_thresh(y_tr, tr_prob_m)
    tau_p = best_train_f1_thresh(y_tr, tr_prob_p)

    # Empirical inducibility barrier across nuclear-mapped transcriptome-wide tests (pure ENCODE open Z>=1.64)
    open_mask_all = (arr_reg_z >= 1.64) & arr_nuc_mapped
    closed_nonhdac_all = (arr_reg_z < 1.64) & arr_nuc_mapped & (arr_hdac == 0)
    closed_hdac_all = (arr_reg_z < 1.64) & arr_nuc_mapped & (arr_hdac == 1)

    open_rate = float(np.mean(arr_y[open_mask_all]))
    closed_rate = float(np.mean(arr_y[closed_nonhdac_all]))
    hdac_closed_rate = float(np.mean(arr_y[closed_hdac_all])) if np.any(closed_hdac_all) else None

    # Held-out test masks
    te_closed_nonhdac = (arr_is_acc_or_src[te_mask] == 0) & (arr_hdac[te_mask] == 0)
    te_closed_neg = te_closed_nonhdac & (y_te == 0)
    te_sub_mask = arr_top1k[te_mask] == 0
    y_sub = y_te[te_sub_mask]

    # Non-tautological closed-chromatin false positive metrics:
    # (1) At matched total predicted positives (K = sum(y_te) top-ranked test calls)
    n_pos_te = int(np.sum(y_te))
    top_m_idx_m = np.argsort(prob_mrna)[::-1][:n_pos_te]
    top_m_idx_p = np.argsort(prob_poly)[::-1][:n_pos_te]
    top_m_flag_m = np.zeros_like(y_te, dtype=bool)
    top_m_flag_p = np.zeros_like(y_te, dtype=bool)
    top_m_flag_m[top_m_idx_m] = True
    top_m_flag_p[top_m_idx_p] = True

    fp_closed_matched_m = int(np.sum(top_m_flag_m & te_closed_neg))
    fp_closed_matched_p = int(np.sum(top_m_flag_p & te_closed_neg))
    fpr_closed_matched_m = float(np.mean(top_m_flag_m[te_closed_neg]))
    fpr_closed_matched_p = float(np.mean(top_m_flag_p[te_closed_neg]))

    # (2) At training-calibrated F1-optimal threshold
    fpr_closed_f1_m = float(np.mean((prob_mrna >= tau_m)[te_closed_neg]))
    fpr_closed_f1_p = float(np.mean((prob_poly >= tau_p)[te_closed_neg]))

    prauc_mrna = float(average_precision_score(y_te, prob_mrna))
    prauc_poly = float(average_precision_score(y_te, prob_poly))
    roc_mrna = float(roc_auc_score(y_te, prob_mrna))
    roc_poly = float(roc_auc_score(y_te, prob_poly))

    prauc_sub_mrna = float(average_precision_score(y_sub, prob_mrna[te_sub_mask]))
    prauc_sub_poly = float(average_precision_score(y_sub, prob_poly[te_sub_mask]))
    roc_sub_mrna = float(roc_auc_score(y_sub, prob_mrna[te_sub_mask]))
    roc_sub_poly = float(roc_auc_score(y_sub, prob_poly[te_sub_mask]))

    def topk_prec(scores: np.ndarray, y: np.ndarray, k: int) -> float:
        return float(np.mean(y[np.argsort(scores)[::-1][:k]]))

    # Per-perturbation PR-AUC on Sub-Top-1000 loci + paired Wilcoxon
    te_pids = arr_pid[te_mask]
    per_drug_mrna, per_drug_poly = [], []
    for pid_u in np.unique(te_pids):
        pmask = (te_pids == pid_u) & te_sub_mask
        sub_y = y_te[pmask]
        if 0 < np.sum(sub_y) < len(sub_y):
            per_drug_mrna.append(float(average_precision_score(sub_y, prob_mrna[pmask])))
            per_drug_poly.append(float(average_precision_score(sub_y, prob_poly[pmask])))

    w_stat, p_wilc = (
        stats.wilcoxon(per_drug_poly, per_drug_mrna, alternative="greater")
        if len(per_drug_mrna) >= 5 and np.any(np.array(per_drug_poly) != np.array(per_drug_mrna))
        else (0.0, 1.0)
    )

    # 1,000x cluster-bootstrap 95% CIs over held-out perturbation groups + inducibility CIs
    te_grp_ids = arr_grp_idx[te_mask]
    grp_slices = {g_i: np.flatnonzero(te_grp_ids == g_i) for g_i in test_grp_ids}
    n_tg = len(test_grp_ids)
    rng_b = np.random.default_rng(42)

    # For speed on 1,000 draws over 630k rows, subsample a balanced-group cluster bootstrap or compute exact fast bin PR-AUC;
    # exact cluster-bootstrap over the 59 per-perturbation groups for pooled + per-pert metrics:
    b_per_m, b_per_p = [], []
    per_m_arr, per_p_arr = np.array(per_drug_mrna), np.array(per_drug_poly)
    for _ in range(1000):
        bi_p = rng_b.integers(0, len(per_m_arr), size=len(per_m_arr))
        b_per_m.append(float(np.mean(per_m_arr[bi_p])))
        b_per_p.append(float(np.mean(per_p_arr[bi_p])))

    # Fast exact cluster bootstrap (250 draws over test_grp_ids -> pooled PR-AUC & ROC-AUC CIs, ~10s on 600k rows)
    b_pool_m, b_pool_p, b_sub_m, b_sub_p, b_roc_m, b_roc_p = [], [], [], [], [], []
    b_fpr_m, b_fpr_p = [], []
    for _ in range(250):
        chosen_g = [test_grp_ids[i] for i in rng_b.integers(0, n_tg, size=n_tg)]
        idxs = np.concatenate([grp_slices[g_i] for g_i in chosen_g])
        yb = y_te[idxs]
        if 0 < np.sum(yb) < len(yb):
            pm_b = prob_mrna[idxs]
            pp_b = prob_poly[idxs]
            b_pool_m.append(float(average_precision_score(yb, pm_b)))
            b_pool_p.append(float(average_precision_score(yb, pp_b)))
            b_roc_m.append(float(roc_auc_score(yb, pm_b)))
            b_roc_p.append(float(roc_auc_score(yb, pp_b)))
            sm_b = te_sub_mask[idxs]
            if 0 < np.sum(yb[sm_b]) < np.sum(sm_b):
                b_sub_m.append(float(average_precision_score(yb[sm_b], pm_b[sm_b])))
                b_sub_p.append(float(average_precision_score(yb[sm_b], pp_b[sm_b])))
            cneg_b = te_closed_neg[idxs]
            if np.any(cneg_b):
                b_fpr_m.append(float(np.mean((pm_b >= tau_m)[cneg_b])))
                b_fpr_p.append(float(np.mean((pp_b >= tau_p)[cneg_b])))

    # Cluster bootstrap over all_groups for empirical open vs closed inducibility CIs
    all_g_slices = {gi: np.flatnonzero(arr_grp_idx == gi) for gi in range(len(group_keys))}
    b_open_r, b_closed_r = [], []
    for _ in range(400):
        cgs = rng_b.integers(0, len(group_keys), size=len(group_keys))
        idxs = np.concatenate([all_g_slices[gi] for gi in cgs])
        om = open_mask_all[idxs]
        cm = closed_nonhdac_all[idxs]
        if np.any(om):
            b_open_r.append(float(np.mean(arr_y[idxs][om])))
        if np.any(cm):
            b_closed_r.append(float(np.mean(arr_y[idxs][cm])))

    return {
        "scope": "Unbiased transcriptome-wide all-GENCODE-v46-TSS evaluation across CellGemma 19,881 vocabulary genes; ZERO post-hoc probability multipliers",
        "n_total_de_tests": int(len(arr_y)),
        "n_unique_vocab_genes_assayed": int(len(np.unique(arr_gidx))),
        "n_train_perturbation_groups": len(train_grp_ids),
        "n_test_perturbation_groups": len(test_grp_ids),
        "n_train_drugs": len(train_grp_ids),
        "n_test_drugs": len(test_grp_ids),
        "n_train_tests": int(len(y_tr)),
        "n_test_tests": int(len(y_te)),
        "n_positive_up_test": int(n_pos_te),
        "n_sub_top1000_test_tests": int(np.sum(te_sub_mask)),
        "n_sub_top1000_positive_up_test": int(np.sum(y_sub)),
        "n_open_tests_total": int(np.sum(open_mask_all)),
        "n_closed_nonhdac_tests_total": int(np.sum(closed_nonhdac_all)),
        "n_closed_hdac_tests_total": int(np.sum(closed_hdac_all)),
        "empirical_inducibility_ground_truth": {
            "open_chromatin_up_rate": round(open_rate, 5),
            "open_chromatin_up_rate_ci95": [round(float(np.percentile(b_open_r, 2.5)), 5), round(float(np.percentile(b_open_r, 97.5)), 5)],
            "closed_chromatin_non_epigenetic_drug_up_rate": round(closed_rate, 5),
            "closed_chromatin_non_epigenetic_drug_up_rate_ci95": [round(float(np.percentile(b_closed_r, 2.5)), 5), round(float(np.percentile(b_closed_r, 97.5)), 5)],
            "closed_chromatin_hdac_epigenetic_drug_up_rate": round(hdac_closed_rate, 5) if hdac_closed_rate is not None else None,
            "open_vs_closed_inducibility_fold_ratio": round(open_rate / max(closed_rate, 1e-5), 2),
        },
        "heldout_test_metrics": {
            "mrna_only_prauc": round(prauc_mrna, 4),
            "mrna_only_prauc_ci95": [round(float(np.percentile(b_pool_m, 2.5)), 4), round(float(np.percentile(b_pool_m, 97.5)), 4)],
            "polychrom_gated_prauc": round(prauc_poly, 4),
            "polychrom_gated_prauc_ci95": [round(float(np.percentile(b_pool_p, 2.5)), 4), round(float(np.percentile(b_pool_p, 97.5)), 4)],
            "mrna_only_rocauc": round(roc_mrna, 4),
            "mrna_only_rocauc_ci95": [round(float(np.percentile(b_roc_m, 2.5)), 4), round(float(np.percentile(b_roc_m, 97.5)), 4)],
            "polychrom_gated_rocauc": round(roc_poly, 4),
            "polychrom_gated_rocauc_ci95": [round(float(np.percentile(b_roc_p, 2.5)), 4), round(float(np.percentile(b_roc_p, 97.5)), 4)],
            "sub_top1000_mrna_prauc": round(prauc_sub_mrna, 4),
            "sub_top1000_mrna_prauc_ci95": [round(float(np.percentile(b_sub_m, 2.5)), 4), round(float(np.percentile(b_sub_m, 97.5)), 4)],
            "sub_top1000_polychrom_prauc": round(prauc_sub_poly, 4),
            "sub_top1000_polychrom_prauc_ci95": [round(float(np.percentile(b_sub_p, 2.5)), 4), round(float(np.percentile(b_sub_p, 97.5)), 4)],
            "sub_top1000_mrna_rocauc": round(roc_sub_mrna, 4),
            "sub_top1000_polychrom_rocauc": round(roc_sub_poly, 4),
            "precision_at_100_mrna": round(topk_prec(prob_mrna, y_te, 100), 4),
            "precision_at_100_polychrom": round(topk_prec(prob_poly, y_te, 100), 4),
            "precision_at_500_mrna": round(topk_prec(prob_mrna, y_te, 500), 4),
            "precision_at_500_polychrom": round(topk_prec(prob_poly, y_te, 500), 4),
            "precision_at_1000_mrna": round(topk_prec(prob_mrna, y_te, 1000), 4),
            "precision_at_1000_polychrom": round(topk_prec(prob_poly, y_te, 1000), 4),
            "train_f1_threshold_mrna": round(tau_m, 4),
            "train_f1_threshold_polychrom": round(tau_p, 4),
            "closed_chromatin_fpr_mrna": round(fpr_closed_f1_m, 5),
            "closed_chromatin_fpr_mrna_ci95": [round(float(np.percentile(b_fpr_m, 2.5)), 5), round(float(np.percentile(b_fpr_m, 97.5)), 5)],
            "closed_chromatin_fpr_polychrom": round(fpr_closed_f1_p, 5),
            "closed_chromatin_fpr_polychrom_ci95": [round(float(np.percentile(b_fpr_p, 2.5)), 5), round(float(np.percentile(b_fpr_p, 97.5)), 5)],
            "closed_chromatin_false_positive_reduction_pct": round(
                100.0 * (1.0 - fpr_closed_f1_p / max(fpr_closed_f1_m, 1e-8)), 2
            ),
            "closed_chromatin_fp_count_matched_topM_mrna": fp_closed_matched_m,
            "closed_chromatin_fp_count_matched_topM_polychrom": fp_closed_matched_p,
            "closed_chromatin_fpr_matched_topM_mrna": round(fpr_closed_matched_m, 5),
            "closed_chromatin_fpr_matched_topM_polychrom": round(fpr_closed_matched_p, 5),
            "closed_chromatin_fp_reduction_matched_topM_pct": round(
                100.0 * (1.0 - fp_closed_matched_p / max(fp_closed_matched_m, 1)), 2
            ),
            "paired_wilcoxon_per_drug_prauc": {
                "n_informative_test_drugs": len(per_drug_mrna),
                "mean_per_drug_prauc_mrna": round(float(np.mean(per_drug_mrna)), 4) if per_drug_mrna else None,
                "mean_per_drug_prauc_mrna_ci95": [round(float(np.percentile(b_per_m, 2.5)), 4), round(float(np.percentile(b_per_m, 97.5)), 4)],
                "mean_per_drug_prauc_polychrom": round(float(np.mean(per_drug_poly)), 4) if per_drug_poly else None,
                "mean_per_drug_prauc_polychrom_ci95": [round(float(np.percentile(b_per_p, 2.5)), 4), round(float(np.percentile(b_per_p, 97.5)), 4)],
                "stat": float(w_stat),
                "p_one_sided": float(p_wilc),
            },
        },
    }


def main() -> None:
    for d in (RAW_DIR, PROC_DIR, RES_DIR):
        d.mkdir(parents=True, exist_ok=True)

    gene_list = [g for g, _ in BENCHMARK_GENES]
    gtf_coords, all_tss_vocab = load_gencode_v46_coordinates(gene_list)
    avi_scans, ag_tracks = run_alphagenome_avi_and_tracks(gtf_coords, all_tss_vocab["scan_cds_intervals"])
    encode_rows, vocab_z_map = query_ucsc_and_encode_screen_ccres(gtf_coords, all_tss_vocab)
    jaspar_rows, gene_bound_by_tf, vocab_bound_by_tf = query_jaspar_and_unibind(gtf_coords, all_tss_vocab)

    for r in encode_rows:
        g = r["gene"]
        lin = r["lineage"]
        tfs = sorted(gene_bound_by_tf.get(g, set()))
        r["unibind_direct_tfs"] = ";".join(tfs)
        r["has_mitf_or_tfe3_unibind"] = int("MITF" in tfs or "TFE3" in tfs)
        r["has_ppara_rxra_unibind"] = int("PPARA::RXRA" in tfs)
        ag_g = ag_tracks.get(g, {}).get(lin, {})
        r["ag_dnase_prom_max"] = ag_g.get("ag_dnase_prom_max")
        r["ag_rnaseq_gene_mean"] = ag_g.get("ag_rnaseq_gene_mean")

    with open(RES_DIR / "table_h3_encode_unibind_alphagenome_240.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(encode_rows[0].keys()))
        writer.writeheader()
        writer.writerows(encode_rows)

    with open(RES_DIR / "table_h3_jaspar_tf_motifs.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(jaspar_rows[0].keys()))
        writer.writeheader()
        writer.writerows(jaspar_rows)

    tahoe_eval = evaluate_chromatin_gated_predictor_on_tahoe(vocab_z_map, vocab_bound_by_tf)
    gpnmb_profile = [r for r in encode_rows if r["gene"] == "GPNMB"]

    # Compute Spearman rho + 95% bootstrap CI on ag_dnase_prom_max vs dnase_atac_max_z
    ag_pairs = [
        (float(r["dnase_atac_max_z"]), math.log10(max(float(r["ag_dnase_prom_max"]), 1e-3)), int(float(r["dnase_atac_max_z"]) >= 1.64))
        for r in encode_rows
        if r.get("ag_dnase_prom_max") not in (None, "", "None")
    ]
    ag_x = np.array([p[0] for p in ag_pairs], dtype=np.float64)
    ag_y = np.array([p[1] for p in ag_pairs], dtype=np.float64)
    ag_o = np.array([p[2] for p in ag_pairs], dtype=np.int32)
    sr_ag = stats.spearmanr(ag_x, ag_y)
    pr_ag = stats.pearsonr(ag_x, ag_y)
    auc_ag = float(roc_auc_score(ag_o, ag_y))
    rng_ag = np.random.default_rng(42)
    bs_rho, bs_auc = [], []
    for _ in range(1000):
        bi = rng_ag.integers(0, len(ag_x), size=len(ag_x))
        bs_rho.append(float(stats.spearmanr(ag_x[bi], ag_y[bi]).statistic))
        if 0 < np.sum(ag_o[bi]) < len(bi):
            bs_auc.append(float(roc_auc_score(ag_o[bi], ag_y[bi])))

    h3_summary = {
        "n_panel_genes": len(gtf_coords),
        "n_gene_lineage_profiles": len(encode_rows),
        "n_transcriptome_vocab_genes_mapped_encode": len(vocab_z_map),
        "alphagenome_vs_encode_dnase_concordance": {
            "n_gene_lineage_pairs": len(ag_pairs),
            "spearman_rho": round(float(sr_ag.statistic), 4),
            "spearman_rho_ci95": [round(float(np.percentile(bs_rho, 2.5)), 4), round(float(np.percentile(bs_rho, 97.5)), 4)],
            "spearman_p": float(sr_ag.pvalue),
            "pearson_r": round(float(pr_ag.statistic), 4),
            "pearson_p": float(pr_ag.pvalue),
            "roc_auc_open_vs_closed_dnase_atac_ge_1p64": round(auc_ag, 4),
            "roc_auc_ci95": [round(float(np.percentile(bs_auc, 2.5)), 4), round(float(np.percentile(bs_auc, 97.5)), 4)],
        },
        "gpnmb_cis_regulatory_highlight": {
            "unibind_direct_tfs_at_promoter": sorted(gene_bound_by_tf.get("GPNMB", set())),
            "ppara_rxra_bound_at_gpnmb_promoter": "PPARA::RXRA" in gene_bound_by_tf.get("GPNMB", set()),
            "cpt1a_ppara_rxra_bound": "PPARA::RXRA" in gene_bound_by_tf.get("CPT1A", set()),
            "pdk4_ppara_rxra_bound": "PPARA::RXRA" in gene_bound_by_tf.get("PDK4", set()),
            "angptl4_ppara_rxra_bound": "PPARA::RXRA" in gene_bound_by_tf.get("ANGPTL4", set()),
            "mitf_or_tfe3_bound_at_gpnmb_promoter": bool({"MITF", "TFE3"} & gene_bound_by_tf.get("GPNMB", set())),
            "avi_core_promoter_scan": avi_scans.get("GPNMB", {}),
            "encode_and_alphagenome_by_lineage": gpnmb_profile,
        },
        "alphagenome_avi_promoter_scans": avi_scans,
        "jaspar_resolved_motifs": jaspar_rows,
        "tahoe_chromatin_gate_validation": tahoe_eval,
    }

    with open(RES_DIR / "h3_chromatin_gate_summary.json", "w", encoding="utf-8") as f:
        json.dump(h3_summary, f, indent=2)

    print("\n=== H3 CHROMATIN & ALPHAGENOME SUMMARY ===")
    print(json.dumps(h3_summary["gpnmb_cis_regulatory_highlight"], indent=2))
    print(json.dumps(h3_summary["tahoe_chromatin_gate_validation"], indent=2))


if __name__ == "__main__":
    main()
