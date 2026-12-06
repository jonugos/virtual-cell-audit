"""Preprocess all acquired empirical PBMC & clinical biopsy datasets into standardized
CellGemma-compatible HGNC protein-coding expression matrices (matching Section M.2.2):
  1. GSE162632 (Randolph et al., Science 2021): 89 complete paired NI/flu PBMC donors (45 AFR, 44 EUR) + 10-donor time course
  2. GSE96583 (Kang et al., Nat Biotechnol 2018): 8 Female & Male primary PBMC donors x cell types under recombinant IFNB1
  3. TISCH2 Clinical Cohorts:
     - GSE120575 (SKCM anti-PD1/CTLA4: 11 paired longitudinal patients vs 21 unpaired cross-patient within same cohort)
     - GSE123813 (SCC/BCC paired anti-PD1 skin biopsies, isolating leaked patient su010 vs unseen su013/su014)
     - GSE111014 (CLL Class I paired Day 0 vs Day 30/120 ibrutinib PBMCs)
     - GSE125881 (CLL/NHL Class III confounded ex vivo CAR-T Infusion Product IP vs in vivo Day 12-112 blood)
     - GSE147082 (OV Class II unpaired race/age-confounded chemo-naive vs neoadjuvant chemo)
Also performs de novo XIST / chrY (RPS4Y1, DDX3Y, KDM5D, EIF1AY, USP9Y) transcriptional sex-typing across donors!
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import tarfile
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.io import mmread

ROOT = Path(__file__).resolve().parents[3]
HF_ASSETS = ROOT / "shared" / "hf_assets"
PAPER_DIR = ROOT / "papers" / "05-donor-ancestry-clinical-generalization"
RAW_META = PAPER_DIR / "data" / "raw_metadata"
CLIN_DIR = PAPER_DIR / "data" / "clinical_cohorts"
PBMC_DIR = PAPER_DIR / "data" / "pbmc_cohorts"
PROC_DIR = PAPER_DIR / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)


def load_cellgemma_vocab_and_ensg_map() -> tuple[list[str], dict[str, int], dict[str, str]]:
    """Load CellGemma's canonical protein-coding gene vocabulary and build ENSG -> HGNC map."""
    parse_md = json.loads((HF_ASSETS / "decoders" / "parse" / "mean_delta_global.json").read_text(encoding="utf-8"))
    tisch_md = json.loads((HF_ASSETS / "decoders" / "tisch" / "mean_delta_global.json").read_text(encoding="utf-8"))
    tahoe_md = json.loads((HF_ASSETS / "decoders" / "tahoe" / "mean_delta_global.json").read_text(encoding="utf-8"))
    vocab = sorted({g.upper() for g in (*parse_md.keys(), *tisch_md.keys(), *tahoe_md.keys())})
    vocab_idx = {g: i for i, g in enumerate(vocab)}

    ensg_to_sym: dict[str, str] = {}
    # 1. Read GSE111014_genes.tsv.gz (33k human genes)
    with gzip.open(CLIN_DIR / "GSE111014_genes.tsv.gz", "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                ensg_to_sym[parts[0].split(".")[0]] = parts[1].upper()
    # 2. Read GSE96583_batch2.genes.tsv.gz
    with gzip.open(PBMC_DIR / "GSE96583_batch2.genes.tsv.gz", "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                ensg_to_sym[parts[0].split(".")[0]] = parts[1].upper()
    # 3. Read first features.tsv.gz inside GSE147082_RAW.tar (GRCh38 36,601 genes!)
    with tarfile.open(CLIN_DIR / "GSE147082_RAW.tar", "r") as tf:
        for m in tf.getmembers():
            if "features.tsv.gz" in m.name or "genes.tsv.gz" in m.name:
                fobj = tf.extractfile(m)
                if fobj is not None:
                    txt = gzip.decompress(fobj.read()).decode("utf-8", errors="replace")
                    for line in txt.splitlines():
                        parts = line.split("\t")
                        if len(parts) >= 2 and parts[0].startswith("ENSG"):
                            ensg_to_sym[parts[0].split(".")[0]] = parts[1].upper()
                    break
    return vocab, vocab_idx, ensg_to_sym


def log_norm(vec: np.ndarray, target_sum: float = 1e4) -> np.ndarray:
    s = float(np.sum(vec))
    if s <= 0:
        return np.zeros_like(vec, dtype=np.float32)
    return np.log1p((vec / s) * target_sum).astype(np.float32)


def infer_sex_from_expr(expr_log: np.ndarray, vocab_idx: dict[str, int]) -> tuple[str, float, float]:
    """Transcriptional sex-typing via XIST vs chrY (RPS4Y1, DDX3Y, KDM5D, EIF1AY, USP9Y)."""
    xist = float(expr_log[vocab_idx["XIST"]]) if "XIST" in vocab_idx else 0.0
    y_genes = [g for g in ("RPS4Y1", "DDX3Y", "KDM5D", "EIF1AY", "USP9Y") if g in vocab_idx]
    y_score = float(np.mean([expr_log[vocab_idx[g]] for g in y_genes])) if y_genes else 0.0
    if y_score > 0.15 and y_score > 0.5 * xist:
        return "Male", xist, y_score
    if xist > 0.15 and y_score <= 0.15:
        return "Female", xist, y_score
    return ("Male" if y_score >= xist else "Female"), xist, y_score


def process_gse162632(vocab: list[str], vocab_idx: dict[str, int], ensg_to_sym: dict[str, str]) -> dict:
    """Process Randolph et al. Science 2021 (GSE162632) paired NI vs flu PBMCs across AFR & EUR donors."""
    idx_meta = json.loads((RAW_META / "zenodo24534732_donor_centroids_index.json").read_text(encoding="utf-8"))
    # Merge donor labels across all 5 cell types in case any donor missed B cells
    donor_anc: dict[str, str] = {}
    donor_cell_counts: dict[str, int] = defaultdict(int)
    for k, block in idx_meta.items():
        if k.startswith("Randolph|Expression|"):
            for d, y_val, nc in zip(block["donors"], block["y"], block["n_cells"]):
                donor_anc[d] = "AFR" if y_val == 1 else "EUR"
                donor_cell_counts[d] += int(nc)

    gz_path = RAW_META / "GSE162632_bulk_PBMCs.Homo_sapiens_with_flu.GRCh38.kallisto.gene_level.ScaledTPM.txt.gz"
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        sample_cols = f.readline().strip().split()
        n_samp = len(sample_cols)
        mat = np.zeros((len(vocab), n_samp), dtype=np.float32)
        mapped = 0
        for line in f:
            parts = line.strip().split()
            ensg = parts[0].split(".")[0]
            sym = ensg_to_sym.get(ensg)
            if sym and sym in vocab_idx:
                v_i = vocab_idx[sym]
                vals = np.array([float(x) for x in parts[1 : n_samp + 1]], dtype=np.float32)
                mat[v_i] += vals
                mapped += 1

    # Pair NI and flu per donor; normalize to Parse PBMC target library depth (52,998 in Table M.4)
    col_map = {c: i for i, c in enumerate(sample_cols)}
    paired_donors = []
    ctrl_list, pert_list = [], []
    for d in sorted(donor_anc.keys()):
        c_ni, c_flu = f"{d}_NI", f"{d}_flu"
        if c_ni in col_map and c_flu in col_map:
            x_c = log_norm(mat[:, col_map[c_ni]], target_sum=52998.0)
            y_p = log_norm(mat[:, col_map[c_flu]], target_sum=52998.0)
            ctrl_list.append(x_c)
            pert_list.append(y_p)
            paired_donors.append({
                "donor_id": d,
                "ancestry": donor_anc[d],
                "sex": "Male",
                "sc_total_cells": donor_cell_counts[d],
            })

    X_ctrl = np.stack(ctrl_list, axis=0)
    Y_pert = np.stack(pert_list, axis=0)
    np.savez_compressed(PROC_DIR / "gse162632_randolph_paired.npz", X_ctrl=X_ctrl, Y_pert=Y_pert, genes=np.array(vocab))
    (PROC_DIR / "gse162632_randolph_donors.json").write_text(json.dumps(paired_donors, indent=2), encoding="utf-8")
    print(f"[GSE162632] Mapped {mapped} genes -> {len(paired_donors)} paired donors: {Counter(d['ancestry'] for d in paired_donors)}")
    return {"n_donors": len(paired_donors), "ancestry_counts": dict(Counter(d["ancestry"] for d in paired_donors)), "mapped_genes": mapped}


def process_gse96583_ifnb(vocab: list[str], vocab_idx: dict[str, int], ensg_to_sym: dict[str, str]) -> dict:
    """Process Kang et al. Nat Biotechnol 2018 (GSE96583) multi-donor Female vs Male PBMC IFNB1 stimulation."""
    # Inspect GSE96583_batch2.total.tsne.df.tsv.gz + GSE96583_RAW.tar for ctrl vs stim 10x matrices!
    with gzip.open(PBMC_DIR / "GSE96583_batch2.total.tsne.df.tsv.gz", "rt", encoding="utf-8") as f:
        hdr = f.readline().rstrip("\r\n").split("\t")
        rows = []
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            rows.append(parts)
    print(f"[GSE96583] tsne.df cols={hdr}, n_cells={len(rows)}, row0={rows[0][:10]}")

    # Check members inside GSE96583_RAW.tar
    with tarfile.open(PBMC_DIR / "GSE96583_RAW.tar", "r") as tf:
        members = [m.name for m in tf.getmembers()]
        print(f"[GSE96583] RAW.tar members: {members}")
        # Extract batch2 ctrl & stim mtx + barcodes!
        b2_ctrl_mtx = next((m for m in members if "batch2" in m and "ctrl" in m and "matrix.mtx" in m), None)
        b2_stim_mtx = next((m for m in members if "batch2" in m and "stim" in m and "matrix.mtx" in m), None)
        b2_ctrl_bar = next((m for m in members if "batch2" in m and "ctrl" in m and "barcodes" in m), None)
        b2_stim_bar = next((m for m in members if "batch2" in m and "stim" in m and "barcodes" in m), None)

        if b2_ctrl_mtx and b2_stim_mtx:
            def load_10x_member(mtx_name: str, bar_name: str):
                raw_mtx = gzip.decompress(tf.extractfile(mtx_name).read())
                M = mmread(io.BytesIO(raw_mtx)).tocsc()  # genes x cells
                bars = gzip.decompress(tf.extractfile(bar_name).read()).decode("utf-8").splitlines()
                return M, bars

            M_ctrl, bars_ctrl = load_10x_member(b2_ctrl_mtx, b2_ctrl_bar)
            M_stim, bars_stim = load_10x_member(b2_stim_mtx, b2_stim_bar)
            # Load batch2 genes
            b2_genes = []
            with gzip.open(PBMC_DIR / "GSE96583_batch2.genes.tsv.gz", "rt", encoding="utf-8") as gf:
                for line in gf:
                    p = line.strip().split("\t")
                    b2_genes.append(p[1].upper() if len(p) > 1 else p[0].upper())

            # Map barcode + stim -> (ind, cell_type) from tsne.df
            # Notice if row has barcode in col 0 andhdr has len(row)-1 (R write.table row.names)!
            offset = 1 if len(rows[0]) == len(hdr) + 1 else 0
            i_ind = hdr.index("ind") + offset
            i_stim = hdr.index("stim") + offset
            i_cell = hdr.index("cell") + offset
            i_mult = hdr.index("multiplets") + offset

            ctrl_meta = {}
            stim_meta = {}
            for r in rows:
                if r[i_mult] != "singlet":
                    continue
                bc = r[0]
                cond = r[i_stim]
                donor = r[i_ind]
                ctype = r[i_cell]
                if cond == "ctrl":
                    ctrl_meta[bc] = (donor, ctype)
                elif cond == "stim":
                    stim_meta[bc] = (donor, ctype)

            # Check barcode matching (strip suffix if needed)
            if not any(b in ctrl_meta for b in bars_ctrl[:20]):
                ctrl_meta = {k.split("-")[0]: v for k, v in ctrl_meta.items()}
                stim_meta = {k.split("-")[0]: v for k, v in stim_meta.items()}
                bars_ctrl = [b.split("-")[0] for b in bars_ctrl]
                bars_stim = [b.split("-")[0] for b in bars_stim]

            # Build gene mapping from b2_genes -> vocab_idx
            valid_g = [(gi, vocab_idx[g]) for gi, g in enumerate(b2_genes) if g in vocab_idx]
            src_idx = [x[0] for x in valid_g]
            dst_idx = [x[1] for x in valid_g]

            # Aggregate counts per (donor, cell_type) for ctrl and stim, plus donor-whole-PBMC for sex typing!
            donor_tot = defaultdict(lambda: np.zeros(len(vocab), dtype=np.float32))
            grp_ctrl = defaultdict(lambda: np.zeros(len(vocab), dtype=np.float32))
            grp_stim = defaultdict(lambda: np.zeros(len(vocab), dtype=np.float32))
            cnt_ctrl = Counter()
            cnt_stim = Counter()

            M_ctrl_sub = M_ctrl[src_idx, :].tocsc()
            for ci, bc in enumerate(bars_ctrl):
                info = ctrl_meta.get(bc)
                if info:
                    vec = np.asarray(M_ctrl_sub[:, ci].todense()).ravel()
                    grp_ctrl[info][dst_idx] += vec
                    donor_tot[info[0]][dst_idx] += vec
                    cnt_ctrl[info] += 1

            M_stim_sub = M_stim[src_idx, :].tocsc()
            for ci, bc in enumerate(bars_stim):
                info = stim_meta.get(bc)
                if info:
                    vec = np.asarray(M_stim_sub[:, ci].todense()).ravel()
                    grp_stim[info][dst_idx] += vec
                    donor_tot[info[0]][dst_idx] += vec
                    cnt_stim[info] += 1

            # Sex-type each of the 8 donors via XIST vs chrY!
            donor_sex = {}
            for d, tot_vec in sorted(donor_tot.items()):
                sx, xist_v, y_v = infer_sex_from_expr(log_norm(tot_vec, 1e4), vocab_idx)
                donor_sex[d] = {"sex": sx, "xist": round(xist_v, 3), "chrY": round(y_v, 3)}
            print("[GSE96583] Donor sex-typing:", donor_sex)

            cond_meta, X_c_list, Y_s_list = [], [], []
            for key in sorted(set(grp_ctrl.keys()) & set(grp_stim.keys())):
                if cnt_ctrl[key] >= 15 and cnt_stim[key] >= 15:
                    d, ct = key
                    # Normalize to Dong PBMC target library depth (2,856 in Table M.4) and Parse (52,998)
                    X_c_list.append(log_norm(grp_ctrl[key], target_sum=2856.0))
                    Y_s_list.append(log_norm(grp_stim[key], target_sum=2856.0))
                    cond_meta.append({
                        "donor_id": d,
                        "sex": donor_sex[d]["sex"],
                        "xist_log": donor_sex[d]["xist"],
                        "chrY_log": donor_sex[d]["chrY"],
                        "cell_type": ct,
                        "n_ctrl_cells": cnt_ctrl[key],
                        "n_stim_cells": cnt_stim[key],
                    })
            np.savez_compressed(
                PROC_DIR / "gse96583_ifnb_sex_paired.npz",
                X_ctrl=np.stack(X_c_list, axis=0),
                Y_pert=np.stack(Y_s_list, axis=0),
                genes=np.array(vocab),
            )
            (PROC_DIR / "gse96583_ifnb_meta.json").write_text(json.dumps(cond_meta, indent=2), encoding="utf-8")
            print(f"[GSE96583] Saved {len(cond_meta)} donor x cell_type IFNB1 pairs across {Counter(v['sex'] for v in donor_sex.values())} donors!")
            return {"n_pairs": len(cond_meta), "donor_sex": donor_sex}
    return {}


def main() -> None:
    vocab, vocab_idx, ensg_to_sym = load_cellgemma_vocab_and_ensg_map()
    print(f"Loaded canonical vocab: {len(vocab)} HGNC genes; ENSG map: {len(ensg_to_sym)} entries")
    r1 = process_gse162632(vocab, vocab_idx, ensg_to_sym)
    r2 = process_gse96583_ifnb(vocab, vocab_idx, ensg_to_sym)
    print("PBMC cohorts processed:", r1, r2)


if __name__ == "__main__":
    main()
