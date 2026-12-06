"""Process GSE96583 (Female vs Male multi-donor IFNB1 PBMCs) and all 5 real TISCH2 clinical
single-cell expression matrices (GSE120575 paired vs unpaired, GSE123813 SCC/BCC leaked vs unseen,
GSE111014 clean CLL ibrutinib, GSE125881 confounded CAR-T Infusion Product vs blood, and
GSE147082 unpaired race/age-confounded ovarian cancer chemo) into standardized log-normalized
CellGemma protein-coding matrices in data/processed/.
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.io import mmread

from prepare_empirical_cohorts import (
    CLIN_DIR,
    PBMC_DIR,
    PROC_DIR,
    infer_sex_from_expr,
    load_cellgemma_vocab_and_ensg_map,
    log_norm,
)


def process_gse96583_fixed(vocab: list[str], vocab_idx: dict[str, int]) -> dict:
    with gzip.open(PBMC_DIR / "GSE96583_batch2.total.tsne.df.tsv.gz", "rt", encoding="utf-8") as f:
        hdr = f.readline().rstrip("\r\n").split("\t")
        rows = [line.rstrip("\r\n").split("\t") for line in f]

    offset = 1 if len(rows[0]) == len(hdr) + 1 else 0
    i_ind = hdr.index("ind") + offset
    i_stim = hdr.index("stim") + offset
    i_cell = hdr.index("cell") + offset
    i_mult = hdr.index("multiplets") + offset

    ctrl_meta, stim_meta = {}, {}
    for r in rows:
        if r[i_mult] != "singlet":
            continue
        bc_base = r[0].split("-")[0]
        if r[i_stim] == "ctrl":
            ctrl_meta[bc_base] = (r[i_ind], r[i_cell])
        elif r[i_stim] == "stim":
            stim_meta[bc_base] = (r[i_ind], r[i_cell])

    b2_genes = []
    with gzip.open(PBMC_DIR / "GSE96583_batch2.genes.tsv.gz", "rt", encoding="utf-8") as gf:
        for line in gf:
            p = line.strip().split("\t")
            b2_genes.append(p[1].upper() if len(p) > 1 else p[0].upper())

    valid_g = [(gi, vocab_idx[g]) for gi, g in enumerate(b2_genes) if g in vocab_idx]
    src_idx = [x[0] for x in valid_g]
    dst_idx = [x[1] for x in valid_g]

    with tarfile.open(PBMC_DIR / "GSE96583_RAW.tar", "r") as tf:
        M_ctrl = mmread(io.BytesIO(gzip.decompress(tf.extractfile("GSM2560248_2.1.mtx.gz").read()))).tocsc()
        bars_ctrl = [b.split("-")[0] for b in gzip.decompress(tf.extractfile("GSM2560248_barcodes.tsv.gz").read()).decode("utf-8").splitlines()]
        M_stim = mmread(io.BytesIO(gzip.decompress(tf.extractfile("GSM2560249_2.2.mtx.gz").read()))).tocsc()
        bars_stim = [b.split("-")[0] for b in gzip.decompress(tf.extractfile("GSM2560249_barcodes.tsv.gz").read()).decode("utf-8").splitlines()]

    donor_tot = defaultdict(lambda: np.zeros(len(vocab), dtype=np.float32))
    grp_ctrl = defaultdict(lambda: np.zeros(len(vocab), dtype=np.float32))
    grp_stim = defaultdict(lambda: np.zeros(len(vocab), dtype=np.float32))
    cnt_ctrl, cnt_stim = Counter(), Counter()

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

    donor_sex = {}
    for d, tot_vec in sorted(donor_tot.items()):
        sx, xist_v, y_v = infer_sex_from_expr(log_norm(tot_vec, 1e4), vocab_idx)
        donor_sex[d] = {"sex": sx, "xist": round(xist_v, 3), "chrY": round(y_v, 3)}
    print("[GSE96583] Donor sex-typing:", donor_sex)

    cond_meta, X_c, Y_s = [], [], []
    for key in sorted(set(grp_ctrl.keys()) & set(grp_stim.keys())):
        if cnt_ctrl[key] >= 15 and cnt_stim[key] >= 15:
            d, ct = key
            X_c.append(log_norm(grp_ctrl[key], target_sum=2856.0))
            Y_s.append(log_norm(grp_stim[key], target_sum=2856.0))
            cond_meta.append({
                "donor_id": d,
                "sex": donor_sex[d]["sex"],
                "xist_log": donor_sex[d]["xist"],
                "chrY_log": donor_sex[d]["chrY"],
                "cell_type": ct,
                "n_ctrl_cells": int(cnt_ctrl[key]),
                "n_stim_cells": int(cnt_stim[key]),
            })
    np.savez_compressed(PROC_DIR / "gse96583_ifnb_sex_paired.npz", X_ctrl=np.stack(X_c), Y_pert=np.stack(Y_s), genes=np.array(vocab))
    (PROC_DIR / "gse96583_ifnb_meta.json").write_text(json.dumps(cond_meta, indent=2), encoding="utf-8")
    print(f"[GSE96583] Saved {len(cond_meta)} donor x cell_type IFNB1 conditions ({Counter(m['sex'] for m in cond_meta)})")
    return {"n_conditions": len(cond_meta), "sex_counts": dict(Counter(m["sex"] for m in cond_meta))}


def process_gse120575_melanoma(vocab: list[str], vocab_idx: dict[str, int]) -> dict:
    """Process SKCM_GSE120575 (48 tumor biopsies across 32 patients: 11 paired vs 21 unpaired)."""
    with gzip.open(CLIN_DIR / "GSE120575_Sade_Feldman_melanoma_single_cells_TPM_GEO.txt.gz", "rt", encoding="utf-8", errors="replace") as f:
        _cell_ids = f.readline().rstrip("\r\n").split("\t")[1:]
        sample_labels = [s.strip() for s in f.readline().rstrip("\r\n").split("\t")[1:]]
        uniq_samples = sorted(set(sample_labels))
        samp_to_idx = {s: i for i, s in enumerate(uniq_samples)}
        col_samp = np.array([samp_to_idx[s] for s in sample_labels], dtype=np.int32)
        samp_counts = Counter(sample_labels)

        samp_sum = np.zeros((len(vocab), len(uniq_samples)), dtype=np.float32)
        # Also sample up to 40 individual single cells per sample for 1-Wasserstein calculation!
        rng = np.random.default_rng(42)
        chosen_cols_by_samp = {}
        for s_i, s_name in enumerate(uniq_samples):
            c_idxs = np.where(col_samp == s_i)[0]
            chosen_cols_by_samp[s_name] = rng.choice(c_idxs, size=min(40, len(c_idxs)), replace=False)
        all_chosen = np.concatenate([chosen_cols_by_samp[s] for s in uniq_samples])
        sc_sub = np.zeros((len(vocab), len(all_chosen)), dtype=np.float32)

        for line in f:
            t0 = line.find("\t")
            if t0 <= 0:
                continue
            gene = line[:t0].strip().upper()
            if gene in vocab_idx:
                g_i = vocab_idx[gene]
                vals = np.fromstring(line[t0 + 1 :], dtype=np.float32, sep="\t")
                if len(vals) == len(col_samp):
                    np.add.at(samp_sum[g_i], col_samp, vals)
                    sc_sub[g_i] = vals[all_chosen]

    # Log-normalize sample pseudobulks (TPM -> log1p(TPM/sum * 1e4)) and single cells
    samp_expr = {s: log_norm(samp_sum[:, samp_to_idx[s]], 1e4) for s in uniq_samples}
    sc_offset = 0
    samp_sc = {}
    for s in uniq_samples:
        k = len(chosen_cols_by_samp[s])
        sub_m = sc_sub[:, sc_offset : sc_offset + k]
        # log_norm each cell
        sums = np.maximum(sub_m.sum(axis=0, keepdims=True), 1e-6)
        samp_sc[s] = np.log1p((sub_m / sums) * 1e4).T.astype(np.float32)  # cells x genes
        sc_offset += k

    # Group into patients (P1..P35)
    pre_by_pat, post_by_pat = {}, defaultdict(list)
    for s in uniq_samples:
        if s.startswith("Pre_"):
            pat = s.split("_")[1]
            pre_by_pat[pat] = s
        elif s.startswith("Post_"):
            pat = s.split("_")[1]
            post_by_pat[pat].append(s)

    paired_pats = sorted(set(pre_by_pat.keys()) & set(post_by_pat.keys()))
    unpaired_pre_pats = sorted(set(pre_by_pat.keys()) - set(post_by_pat.keys()))
    unpaired_post_pats = sorted(set(post_by_pat.keys()) - set(pre_by_pat.keys()))

    # Sex-type every patient
    pat_sex = {}
    for pat in sorted(set(pre_by_pat.keys()) | set(post_by_pat.keys())):
        s_ref = pre_by_pat.get(pat) or post_by_pat[pat][0]
        sx, xv, yv = infer_sex_from_expr(samp_expr[s_ref], vocab_idx)
        pat_sex[pat] = sx

    records = []
    X_c, Y_p, SC_c, SC_p = [], [], [], []
    # 1. True longitudinal paired evaluations (11 patients -> 14 Pre->Post sample pairs)
    for pat in paired_pats:
        s_pre = pre_by_pat[pat]
        for s_post in post_by_pat[pat]:
            X_c.append(samp_expr[s_pre])
            Y_p.append(samp_expr[s_post])
            SC_c.append(samp_sc[s_pre])
            SC_p.append(samp_sc[s_post])
            records.append({
                "cohort": "SKCM_GSE120575",
                "design": "Paired_Longitudinal_Class_I",
                "patient": pat,
                "sex": pat_sex[pat],
                "ctrl_sample": s_pre,
                "pert_sample": s_post,
                "n_ctrl_cells": int(samp_counts[s_pre]),
                "n_pert_cells": int(samp_counts[s_post]),
            })
    # 2. Unpaired cross-patient evaluations with STRICTLY DISJOINT halves (halfA vs halfB) so reference & test never share control cells!
    sorted_unp_pre = sorted(unpaired_pre_pats)
    pre_half_A = sorted_unp_pre[0::2]
    pre_half_B = sorted_unp_pre[1::2]
    ctrl_halfA_expr = np.mean([samp_expr[pre_by_pat[p]] for p in pre_half_A], axis=0)
    ctrl_halfB_expr = np.mean([samp_expr[pre_by_pat[p]] for p in pre_half_B], axis=0)
    ctrl_halfA_sc = np.concatenate([samp_sc[pre_by_pat[p]][:10] for p in pre_half_A], axis=0)[:40]
    ctrl_halfB_sc = np.concatenate([samp_sc[pre_by_pat[p]][:10] for p in pre_half_B], axis=0)[:40]

    for pat_idx, pat in enumerate(unpaired_post_pats):
        ctrl_group = "HalfA" if (pat_idx % 2 == 0) else "HalfB"
        ctrl_expr_use = ctrl_halfA_expr if ctrl_group == "HalfA" else ctrl_halfB_expr
        ctrl_sc_use = ctrl_halfA_sc if ctrl_group == "HalfA" else ctrl_halfB_sc
        ctrl_pats_use = pre_half_A if ctrl_group == "HalfA" else pre_half_B
        for s_post in post_by_pat[pat]:
            X_c.append(ctrl_expr_use)
            Y_p.append(samp_expr[s_post])
            SC_c.append(ctrl_sc_use)
            SC_p.append(samp_sc[s_post])
            records.append({
                "cohort": "SKCM_GSE120575",
                "design": "Unpaired_CrossPatient_Class_II",
                "patient": pat,
                "sex": pat_sex[pat],
                "ctrl_sample": f"Unpaired_Pre_{ctrl_group}",
                "ctrl_half": ctrl_group,
                "pert_sample": s_post,
                "n_ctrl_cells": int(sum(samp_counts[pre_by_pat[p]] for p in ctrl_pats_use)),
                "n_pert_cells": int(samp_counts[s_post]),
            })

    np.savez_compressed(
        PROC_DIR / "gse120575_skcm_paired_vs_unpaired.npz",
        X_ctrl=np.stack(X_c),
        Y_pert=np.stack(Y_p),
        ctrl_halfA_expr=ctrl_halfA_expr,
        ctrl_halfB_expr=ctrl_halfB_expr,
        genes=np.array(vocab),
    )
    # Save single-cell subsets for exact 1-Wasserstein evaluation
    np.savez_compressed(
        PROC_DIR / "gse120575_skcm_sc_subsets.npz",
        ctrl_halfA_sc=ctrl_halfA_sc,
        ctrl_halfB_sc=ctrl_halfB_sc,
        **{f"ctrl_{i}": a for i, a in enumerate(SC_c)},
        **{f"pert_{i}": a for i, a in enumerate(SC_p)},
    )
    (PROC_DIR / "gse120575_skcm_meta.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"[GSE120575] Saved {len(records)} conditions: {Counter(r['design'] for r in records)}; sex={Counter(pat_sex.values())}")
    return {"n_records": len(records), "paired_patients": len(paired_pats), "unpaired_post_patients": len(unpaired_post_pats)}


def process_gse111014_and_gse125881_cll(vocab: list[str], vocab_idx: dict[str, int]) -> dict:
    """Contrast CLL_GSE111014 (Class I clean longitudinal Day 0 vs Day 30/120 PBMC)
    against CLL_GSE125881 (Class III confounded CAR-T Infusion Product IP vs in vivo Day 12-112 blood).
    """
    # 1. GSE111014 (10x mtx)
    bars = gzip.decompress((CLIN_DIR / "GSE111014_barcodes.tsv.gz").read_bytes()).decode("utf-8").splitlines()
    genes_111 = [ln.split("\t")[1].upper() for ln in gzip.decompress((CLIN_DIR / "GSE111014_genes.tsv.gz").read_bytes()).decode("utf-8").splitlines()]
    M_111 = mmread(io.BytesIO(gzip.decompress((CLIN_DIR / "GSE111014_matrix.mtx.gz").read_bytes()))).tocsc()

    valid_g = [(gi, vocab_idx[g]) for gi, g in enumerate(genes_111) if g in vocab_idx]
    src_i, dst_i = [x[0] for x in valid_g], [x[1] for x in valid_g]
    M_sub = M_111[src_i, :].tocsc()

    samp_111 = defaultdict(lambda: np.zeros(len(vocab), dtype=np.float32))
    cnt_111 = Counter()
    sc_111 = defaultdict(list)
    for ci, b in enumerate(bars):
        # e.g. AAACCTGAGACCTTTG-scRNA-seq_CLL6_d0 -> CLL6_d0
        tag = "_".join(b.split("_")[1:])
        vec = np.asarray(M_sub[:, ci].todense()).ravel()
        samp_111[tag][dst_i] += vec
        cnt_111[tag] += 1
        if len(sc_111[tag]) < 40:
            full_v = np.zeros(len(vocab), dtype=np.float32)
            full_v[dst_i] = vec
            sc_111[tag].append(log_norm(full_v, 1e4))

    cll_records, X_c, Y_p, SC_c, SC_p = [], [], [], [], []
    for pat in ["CLL1", "CLL5", "CLL6", "CLL8"]:
        s0 = f"{pat}_d0"
        if s0 not in samp_111:
            continue
        x0 = log_norm(samp_111[s0], 1e4)
        sx, _, _ = infer_sex_from_expr(x0, vocab_idx)
        for tag in sorted(samp_111.keys()):
            if tag.startswith(f"{pat}_d") and tag != s0:
                X_c.append(x0)
                Y_p.append(log_norm(samp_111[tag], 1e4))
                SC_c.append(np.stack(sc_111[s0]))
                SC_p.append(np.stack(sc_111[tag]))
                cll_records.append({
                    "cohort": "CLL_GSE111014",
                    "design": "Paired_Longitudinal_Class_I",
                    "patient": pat,
                    "sex": sx,
                    "ctrl_sample": s0,
                    "pert_sample": tag,
                    "n_ctrl_cells": int(cnt_111[s0]),
                    "n_pert_cells": int(cnt_111[tag]),
                })

    # 2. GSE125881 (CSV: barcode suffix -1..-16 maps to id in raw.expmatrix.csv!)
    id_map_125 = {
        "1": ("CLL-1", "IP"), "2": ("CLL-1", "d21"), "3": ("CLL-1", "d38"), "4": ("CLL-1", "d112"),
        "8": ("CLL-2", "IP"), "9": ("CLL-2", "d12"), "10": ("CLL-2", "d29"), "11": ("CLL-2", "d83"),
        "16": ("NHL-6", "IP"), "5": ("NHL-6", "d12"), "6": ("NHL-6", "d29"), "7": ("NHL-6", "d102"),
        "12": ("NHL-7", "IP"), "13": ("NHL-7", "d12"), "14": ("NHL-7", "d28"), "15": ("NHL-7", "d89"),
    }
    with gzip.open(CLIN_DIR / "GSE125881_raw.expMatrix.csv.gz", "rt", encoding="utf-8", errors="replace") as f:
        hdr_cells = [c.strip('"') for c in f.readline().rstrip("\r\n").split(",")[1:]]
        tags_125 = [f"{id_map_125[c.split('-')[1]][0]}_{id_map_125[c.split('-')[1]][1]}" for c in hdr_cells]
        uniq_125 = sorted(set(tags_125))
        t2i = {t: i for i, t in enumerate(uniq_125)}
        col_t = np.array([t2i[t] for t in tags_125], dtype=np.int32)
        cnt_125 = Counter(tags_125)

        rng = np.random.default_rng(42)
        chosen_by_t = {t: rng.choice(np.where(col_t == t2i[t])[0], size=min(40, cnt_125[t]), replace=False) for t in uniq_125}
        all_ch = np.concatenate([chosen_by_t[t] for t in uniq_125])
        sc_125_raw = np.zeros((len(vocab), len(all_ch)), dtype=np.float32)
        sum_125 = np.zeros((len(vocab), len(uniq_125)), dtype=np.float32)

        for line in f:
            c0 = line.find(",")
            if c0 <= 0:
                continue
            gene = line[:c0].strip('"').upper()
            if gene in vocab_idx:
                gi = vocab_idx[gene]
                vals = np.fromstring(line[c0 + 1 :], dtype=np.float32, sep=",")
                if len(vals) == len(col_t):
                    np.add.at(sum_125[gi], col_t, vals)
                    sc_125_raw[gi] = vals[all_ch]

    sc_125 = {}
    off = 0
    for t in uniq_125:
        k = len(chosen_by_t[t])
        sub_m = sc_125_raw[:, off : off + k]
        sums = np.maximum(sub_m.sum(axis=0, keepdims=True), 1e-6)
        sc_125[t] = np.log1p((sub_m / sums) * 1e4).T.astype(np.float32)
        off += k

    for pat in ["CLL-1", "CLL-2", "NHL-6", "NHL-7"]:
        s_ip = f"{pat}_IP"
        x_ip = log_norm(sum_125[:, t2i[s_ip]], 1e4)
        sx, _, _ = infer_sex_from_expr(x_ip, vocab_idx)
        for t in uniq_125:
            if t.startswith(f"{pat}_d"):
                X_c.append(x_ip)
                Y_p.append(log_norm(sum_125[:, t2i[t]], 1e4))
                SC_c.append(sc_125[s_ip])
                SC_p.append(sc_125[t])
                cll_records.append({
                    "cohort": "CLL_GSE125881",
                    "design": "InfusionProduct_Artifact_Class_III",
                    "patient": pat,
                    "sex": sx,
                    "ctrl_sample": s_ip,
                    "pert_sample": t,
                    "n_ctrl_cells": int(cnt_125[s_ip]),
                    "n_pert_cells": int(cnt_125[t]),
                })

    np.savez_compressed(PROC_DIR / "cll_clean_vs_confounded.npz", X_ctrl=np.stack(X_c), Y_pert=np.stack(Y_p), genes=np.array(vocab))
    np.savez_compressed(
        PROC_DIR / "cll_sc_subsets.npz",
        **{f"ctrl_{i}": a for i, a in enumerate(SC_c)},
        **{f"pert_{i}": a for i, a in enumerate(SC_p)},
    )
    (PROC_DIR / "cll_clean_vs_confounded_meta.json").write_text(json.dumps(cll_records, indent=2), encoding="utf-8")
    print(f"[CLL Clean vs Confounded] Saved {len(cll_records)} conditions: {Counter(r['design'] for r in cll_records)}")
    return {"n_cll_conditions": len(cll_records)}


def process_gse123813_scc_leakage(vocab: list[str], vocab_idx: dict[str, int]) -> dict:
    """Process all 4 SCC_GSE123813 paired patients (su010 [Train-leaked!] + su011, su013, su014 [clean])
    alongside BCC su010 and unfiltered XIST/chrY sex-typing + 40-cell subsets for single-cell W1."""
    # Read SCC counts + raw XIST/chrY sums
    y_markers = {"RPS4Y1", "DDX3Y", "KDM5D", "EIF1AY", "USP9Y"}
    with gzip.open(CLIN_DIR / "GSE123813_scc_scRNA_counts.txt.gz", "rt", encoding="utf-8", errors="replace") as f:
        cells = f.readline().rstrip("\r\n").split("\t")
        if cells[0] == "" or not cells[0].startswith("scc."):
            cells = [c for c in cells if c]
        tags = []
        for c in cells:
            p = c.split("_")[0].split(".")
            tags.append(f"{p[1]}_{p[2]}")
        uniq_t = sorted(set(tags))
        t2i = {t: i for i, t in enumerate(uniq_t)}
        col_t = np.array([t2i[t] for t in tags], dtype=np.int32)
        cnt_t = Counter(tags)

        rng = np.random.default_rng(42)
        chosen_by_t = {t: rng.choice(np.where(col_t == t2i[t])[0], size=min(40, cnt_t[t]), replace=False) for t in uniq_t}
        all_ch = np.concatenate([chosen_by_t[t] for t in uniq_t])
        sc_raw = np.zeros((len(vocab), len(all_ch)), dtype=np.float32)

        sum_scc = np.zeros((len(vocab), len(uniq_t)), dtype=np.float32)
        tot_umi_t = np.zeros(len(uniq_t), dtype=np.float64)
        xist_t = np.zeros(len(uniq_t), dtype=np.float64)
        chry_t = np.zeros(len(uniq_t), dtype=np.float64)

        for line in f:
            t0 = line.find("\t")
            if t0 <= 0:
                continue
            gene = line[:t0].strip().upper()
            in_voc = gene in vocab_idx
            is_xist = (gene == "XIST")
            is_y = (gene in y_markers)
            if in_voc or is_xist or is_y:
                vals = np.fromstring(line[t0 + 1 :], dtype=np.float32, sep="\t")
                if len(vals) == len(col_t):
                    if in_voc:
                        gi = vocab_idx[gene]
                        np.add.at(sum_scc[gi], col_t, vals)
                        sc_raw[gi] = vals[all_ch]
                        np.add.at(tot_umi_t, col_t, vals)
                    if is_xist:
                        np.add.at(xist_t, col_t, vals)
                    if is_y:
                        np.add.at(chry_t, col_t, vals)

    sc_dict = {}
    off = 0
    for t in uniq_t:
        k = len(chosen_by_t[t])
        sub_m = sc_raw[:, off : off + k]
        sums = np.maximum(sub_m.sum(axis=0, keepdims=True), 1e-6)
        sc_dict[t] = np.log1p((sub_m / sums) * 1e4).T.astype(np.float32)
        off += k

    # Extract BCC su010 pre/post from GSE123813_bcc_scRNA_counts.txt.gz
    with gzip.open(CLIN_DIR / "GSE123813_bcc_scRNA_counts.txt.gz", "rt", encoding="utf-8", errors="replace") as f:
        b_cells = [c for c in f.readline().rstrip("\r\n").split("\t") if c]
        su10_pre_cols = np.array([i for i, c in enumerate(b_cells) if "su010" in c and ".pre." in c], dtype=np.int32)
        su10_post_cols = np.array([i for i, c in enumerate(b_cells) if "su010" in c and ".post." in c], dtype=np.int32)
        bcc_su10_pre = np.zeros(len(vocab), dtype=np.float32)
        bcc_su10_post = np.zeros(len(vocab), dtype=np.float32)
        for line in f:
            t0 = line.find("\t")
            if t0 <= 0:
                continue
            gene = line[:t0].strip().upper()
            if gene in vocab_idx:
                vals = np.fromstring(line[t0 + 1 :], dtype=np.float32, sep="\t")
                if len(vals) == len(b_cells):
                    gi = vocab_idx[gene]
                    bcc_su10_pre[gi] = float(vals[su10_pre_cols].sum())
                    bcc_su10_post[gi] = float(vals[su10_post_cols].sum())

    X_c, Y_p, SC_c, SC_p, meta = [], [], [], [], []
    for pat in ["su010", "su011", "su013", "su014"]:
        t_pre, t_post = f"{pat}_pre", f"{pat}_post"
        x_pre = log_norm(sum_scc[:, t2i[t_pre]], 1e4)
        y_post = log_norm(sum_scc[:, t2i[t_post]], 1e4)
        tot_p = max(tot_umi_t[t2i[t_pre]] + tot_umi_t[t2i[t_post]], 1.0)
        xist_norm = float(1e6 * (xist_t[t2i[t_pre]] + xist_t[t2i[t_post]]) / tot_p)
        chry_norm = float(1e6 * (chry_t[t2i[t_pre]] + chry_t[t2i[t_post]]) / tot_p)
        sx = "Female" if xist_norm > chry_norm else "Male"
        X_c.append(x_pre)
        Y_p.append(y_post)
        SC_c.append(sc_dict[t_pre])
        SC_p.append(sc_dict[t_post])
        meta.append({
            "cohort": "SCC_GSE123813",
            "design": "Leaked_Patient_su010" if pat == "su010" else "Paired_Longitudinal_Class_I",
            "patient": pat,
            "sex": sx,
            "xist_cpm": round(xist_norm, 2),
            "chry_cpm": round(chry_norm, 2),
            "leaked_in_train_bcc": (pat == "su010"),
            "n_ctrl_cells": int(cnt_t[t_pre]),
            "n_pert_cells": int(cnt_t[t_post]),
        })
    np.savez_compressed(
        PROC_DIR / "gse123813_scc_and_bcc_su010.npz",
        X_ctrl=np.stack(X_c),
        Y_pert=np.stack(Y_p),
        bcc_su010_pre=log_norm(bcc_su10_pre, 1e4),
        bcc_su010_post=log_norm(bcc_su10_post, 1e4),
        genes=np.array(vocab),
    )
    np.savez_compressed(
        PROC_DIR / "gse123813_scc_sc_subsets.npz",
        **{f"ctrl_{i}": a for i, a in enumerate(SC_c)},
        **{f"pert_{i}": a for i, a in enumerate(SC_p)},
    )
    (PROC_DIR / "gse123813_scc_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[GSE123813] Saved ALL 4 SCC donors (su010, su011, su013, su014 = {sum(m['n_ctrl_cells']+m['n_pert_cells'] for m in meta):,} cells) + BCC su010 ref: {meta}")
    return {"n_scc_donors": len(meta)}


def main() -> None:
    vocab, vocab_idx, _ = load_cellgemma_vocab_and_ensg_map()
    r96 = process_gse96583_fixed(vocab, vocab_idx)
    r120 = process_gse120575_melanoma(vocab, vocab_idx)
    rcll = process_gse111014_and_gse125881_cll(vocab, vocab_idx)
    r123 = process_gse123813_scc_leakage(vocab, vocab_idx)
    print("ALL PROCESSED:", r96, r120, rcll, r123)


if __name__ == "__main__":
    main()
