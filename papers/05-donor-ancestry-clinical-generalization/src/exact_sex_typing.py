"""Exact biological sex-typing of GSE96583 (8 IFNB1 PBMC donors) and GSE120575 (32 SKCM patients)
directly from unfiltered XIST (lncRNA) + chrY (RPS4Y1, DDX3Y, EIF1AY, KDM5D, USP9Y) rows!
"""
from __future__ import annotations

import gzip
import io
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.io import mmread

ROOT = Path(__file__).resolve().parents[3] / "papers" / "05-donor-ancestry-clinical-generalization" / "data"
PBMC = ROOT / "pbmc_cohorts"
CLIN = ROOT / "clinical_cohorts"
PROC = ROOT / "processed"

SEX_MARKERS = {"XIST", "RPS4Y1", "DDX3Y", "EIF1AY", "KDM5D", "USP9Y"}


def main() -> None:
    # 1. GSE96583 exact XIST + chrY counts per donor
    b2_genes = [ln.strip().split("\t")[1].upper() for ln in gzip.decompress((PBMC / "GSE96583_batch2.genes.tsv.gz").read_bytes()).decode("utf-8").splitlines()]
    sex_gidx = {g: i for i, g in enumerate(b2_genes) if g in SEX_MARKERS}
    print("[GSE96583] Found sex markers in genes.tsv:", sex_gidx)

    with gzip.open(PBMC / "GSE96583_batch2.total.tsne.df.tsv.gz", "rt", encoding="utf-8") as f:
        hdr = f.readline().rstrip("\r\n").split("\t")
        rows = [ln.rstrip("\r\n").split("\t") for ln in f]
    off = 1 if len(rows[0]) == len(hdr) + 1 else 0
    i_ind, i_stim, i_mult = hdr.index("ind") + off, hdr.index("stim") + off, hdr.index("multiplets") + off
    bc_to_donor_ctrl = {r[0].split("-")[0]: r[i_ind] for r in rows if r[i_mult] == "singlet" and r[i_stim] == "ctrl"}

    with tarfile.open(PBMC / "GSE96583_RAW.tar", "r") as tf:
        M_ctrl = mmread(io.BytesIO(gzip.decompress(tf.extractfile("GSM2560248_2.1.mtx.gz").read()))).tocsr()
        bars_ctrl = [b.split("-")[0] for b in gzip.decompress(tf.extractfile("GSM2560248_barcodes.tsv.gz").read()).decode("utf-8").splitlines()]

    donor_counts = Counter(bc_to_donor_ctrl.get(b) for b in bars_ctrl if b in bc_to_donor_ctrl)
    donor_sex_umi = defaultdict(lambda: defaultdict(float))
    for g, gi in sex_gidx.items():
        row_vec = np.asarray(M_ctrl[gi, :].todense()).ravel()
        for ci, b in enumerate(bars_ctrl):
            d = bc_to_donor_ctrl.get(b)
            if d and row_vec[ci] > 0:
                donor_sex_umi[d][g] += float(row_vec[ci])

    donor_sex_96 = {}
    for d in sorted(donor_counts.keys()):
        nc = donor_counts[d]
        xist_cpm = 1000.0 * donor_sex_umi[d]["XIST"] / nc
        y_cpm = 1000.0 * sum(donor_sex_umi[d][g] for g in ("RPS4Y1", "DDX3Y", "EIF1AY", "KDM5D", "USP9Y")) / nc
        sx = "Female" if xist_cpm > y_cpm else "Male"
        donor_sex_96[d] = {"sex": sx, "xist_per_1k_cells": round(xist_cpm, 2), "chrY_per_1k_cells": round(y_cpm, 2)}
        print(f"  GSE96583 Donor {d:5s} (n={nc:4d}): {sx:6s} | XIST={xist_cpm:6.1f} | chrY={y_cpm:6.1f}")

    # Update gse96583_ifnb_meta.json
    meta_96 = json.loads((PROC / "gse96583_ifnb_meta.json").read_text(encoding="utf-8"))
    for m in meta_96:
        d = m["donor_id"]
        m["sex"] = donor_sex_96[d]["sex"]
        m["xist_per_1k_cells"] = donor_sex_96[d]["xist_per_1k_cells"]
        m["chrY_per_1k_cells"] = donor_sex_96[d]["chrY_per_1k_cells"]
    (PROC / "gse96583_ifnb_meta.json").write_text(json.dumps(meta_96, indent=2), encoding="utf-8")
    print("[GSE96583] Updated condition sex counts:", Counter(m["sex"] for m in meta_96))

    # 2. GSE120575 exact XIST + chrY TPM per sample/patient
    with gzip.open(CLIN / "GSE120575_Sade_Feldman_melanoma_single_cells_TPM_GEO.txt.gz", "rt", encoding="utf-8", errors="replace") as f:
        _ = f.readline()
        s_labels = [s.strip() for s in f.readline().rstrip("\r\n").split("\t")[1:]]
        pat_labels = [s.split("_")[1] for s in s_labels]
        uniq_p = sorted(set(pat_labels))
        p2i = {p: i for i, p in enumerate(uniq_p)}
        col_p = np.array([p2i[p] for p in pat_labels], dtype=np.int32)
        p_cnt = Counter(pat_labels)
        p_sex_vals = {g: np.zeros(len(uniq_p), dtype=np.float32) for g in SEX_MARKERS}
        for line in f:
            t0 = line.find("\t")
            if t0 <= 0:
                continue
            g = line[:t0].strip().upper()
            if g in SEX_MARKERS:
                vals = np.fromstring(line[t0 + 1 :], dtype=np.float32, sep="\t")
                if len(vals) == len(col_p):
                    np.add.at(p_sex_vals[g], col_p, vals)

    pat_sex_120 = {}
    for p in uniq_p:
        pi = p2i[p]
        nc = p_cnt[p]
        x_mean = float(p_sex_vals["XIST"][pi]) / nc
        y_mean = sum(float(p_sex_vals[g][pi]) for g in ("RPS4Y1", "DDX3Y", "EIF1AY", "KDM5D", "USP9Y")) / nc
        sx = "Female" if x_mean > y_mean else "Male"
        pat_sex_120[p] = sx
    print("[GSE120575] 32 patients exact sex counts:", Counter(pat_sex_120.values()))
    meta_120 = json.loads((PROC / "gse120575_skcm_meta.json").read_text(encoding="utf-8"))
    for m in meta_120:
        m["sex"] = pat_sex_120[m["patient"]]
    (PROC / "gse120575_skcm_meta.json").write_text(json.dumps(meta_120, indent=2), encoding="utf-8")

    # 3. GSE111014 exact raw XIST + chrY typing per patient (unfiltered 10x matrix)
    bars_111 = gzip.decompress((CLIN / "GSE111014_barcodes.tsv.gz").read_bytes()).decode("utf-8").splitlines()
    genes_111 = [ln.split("\t")[1].upper() for ln in gzip.decompress((CLIN / "GSE111014_genes.tsv.gz").read_bytes()).decode("utf-8").splitlines()]
    sex_111_idx = {g: i for i, g in enumerate(genes_111) if g in SEX_MARKERS}
    M_111 = mmread(io.BytesIO(gzip.decompress((CLIN / "GSE111014_matrix.mtx.gz").read_bytes()))).tocsr()
    col_pat_111 = ["_".join(b.split("_")[1:]).split("_")[0] for b in bars_111]
    pat_cnt_111 = Counter(col_pat_111)
    pats_111 = sorted(pat_cnt_111.keys())
    p2i_111 = {p: i for i, p in enumerate(pats_111)}
    c_idx_111 = np.array([p2i_111[p] for p in col_pat_111], dtype=np.int32)
    pat_sex_sums_111 = {g: np.zeros(len(pats_111), dtype=np.float64) for g in SEX_MARKERS}
    for g, gi in sex_111_idx.items():
        vec = np.asarray(M_111[gi, :].todense()).ravel()
        np.add.at(pat_sex_sums_111[g], c_idx_111, vec)
    cll_pat_sex = {}
    for p in pats_111:
        pi = p2i_111[p]
        xv = float(pat_sex_sums_111["XIST"][pi])
        yv = sum(float(pat_sex_sums_111[g][pi]) for g in ("RPS4Y1", "DDX3Y", "EIF1AY", "KDM5D", "USP9Y"))
        sx = "Female" if xv > yv else "Male"
        cll_pat_sex[p] = sx
        print(f"  GSE111014 Patient {p:5s} (n={pat_cnt_111[p]:5d}): {sx:6s} | XIST={xv:8.1f} | chrY={yv:8.1f}")

    # 4. GSE125881 exact raw XIST + chrY typing per patient (unfiltered CSV)
    id_map_125 = {
        "1": "CLL-1", "2": "CLL-1", "3": "CLL-1", "4": "CLL-1",
        "8": "CLL-2", "9": "CLL-2", "10": "CLL-2", "11": "CLL-2",
        "16": "NHL-6", "5": "NHL-6", "6": "NHL-6", "7": "NHL-6",
        "12": "NHL-7", "13": "NHL-7", "14": "NHL-7", "15": "NHL-7",
    }
    with gzip.open(CLIN / "GSE125881_raw.expMatrix.csv.gz", "rt", encoding="utf-8", errors="replace") as f:
        hdr_125 = [c.strip('"') for c in f.readline().rstrip("\r\n").split(",")[1:]]
        pat_125 = [id_map_125[c.split("-")[1]] for c in hdr_125]
        pats_125 = sorted(set(pat_125))
        p2i_125 = {p: i for i, p in enumerate(pats_125)}
        c_idx_125 = np.array([p2i_125[p] for p in pat_125], dtype=np.int32)
        pat_cnt_125 = Counter(pat_125)
        pat_sex_sums_125 = {g: np.zeros(len(pats_125), dtype=np.float64) for g in SEX_MARKERS}
        for line in f:
            c0 = line.find(",")
            if c0 <= 0:
                continue
            g = line[:c0].strip('"').upper()
            if g in SEX_MARKERS:
                vals = np.fromstring(line[c0 + 1 :], dtype=np.float64, sep=",")
                if len(vals) == len(c_idx_125):
                    np.add.at(pat_sex_sums_125[g], c_idx_125, vals)
    for p in pats_125:
        pi = p2i_125[p]
        xv = float(pat_sex_sums_125["XIST"][pi])
        yv = sum(float(pat_sex_sums_125[g][pi]) for g in ("RPS4Y1", "DDX3Y", "EIF1AY", "KDM5D", "USP9Y"))
        sx = "Female" if xv > yv else "Male"
        cll_pat_sex[p] = sx
        print(f"  GSE125881 Patient {p:5s} (n={pat_cnt_125[p]:5d}): {sx:6s} | XIST={xv:8.1f} | chrY={yv:8.1f}")

    meta_cll = json.loads((PROC / "cll_clean_vs_confounded_meta.json").read_text(encoding="utf-8"))
    for m in meta_cll:
        m["sex"] = cll_pat_sex[m["patient"]]
    (PROC / "cll_clean_vs_confounded_meta.json").write_text(json.dumps(meta_cll, indent=2), encoding="utf-8")
    print("[CLL/NHL] Updated condition sex counts:", Counter(m["sex"] for m in meta_cll))


if __name__ == "__main__":
    main()
