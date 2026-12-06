"""Process OV_GSE147082 (6 ovarian cancer omental metastasis patients: 2 chemo-naive [Asian 46y, White 56y]
vs 4 neoadjuvant chemo [White 62y, Black 66y, Black 71y, Asian 66y]) from GSE147082_RAW.tar.
"""
from __future__ import annotations

import gzip
import json
import tarfile
from pathlib import Path

import numpy as np

from prepare_empirical_cohorts import CLIN_DIR, PROC_DIR, load_cellgemma_vocab_and_ensg_map, log_norm

OV_META = {
    "PT-3232": {"gsm": "GSM4416534", "neoadj": False, "race": "Asian", "age": 46, "sex": "Female"},
    "PT-3401": {"gsm": "GSM4416538", "neoadj": False, "race": "White", "age": 56, "sex": "Female"},
    "PT-5150": {"gsm": "GSM4416535", "neoadj": True,  "race": "White", "age": 62, "sex": "Female"},
    "PT-6885": {"gsm": "GSM4416536", "neoadj": True,  "race": "Black", "age": 66, "sex": "Female"},
    "PT-4806": {"gsm": "GSM4416537", "neoadj": True,  "race": "Black", "age": 71, "sex": "Female"},
    "PT-2834": {"gsm": "GSM4416539", "neoadj": True,  "race": "Asian", "age": 66, "sex": "Female"},
}


def main() -> None:
    vocab, vocab_idx, ensg_to_sym = load_cellgemma_vocab_and_ensg_map()
    pat_expr = {}
    pat_sc = {}
    pat_ncells = {}
    rng = np.random.default_rng(42)

    with tarfile.open(CLIN_DIR / "GSE147082_RAW.tar", "r") as tf:
        for m in tf.getmembers():
            if not m.name.endswith(".csv.gz"):
                continue
            pt = m.name.split("_")[1].replace(".csv.gz", "")
            with gzip.open(tf.extractfile(m), "rt", encoding="utf-8", errors="replace") as f:
                hdr = f.readline().rstrip("\r\n").split(",")
                # Check whether rows are genes or cells!
                l2 = f.readline().rstrip("\r\n").split(",")
                row_id = l2[0].strip('"')
                f.seek(0)
                hdr = f.readline().rstrip("\r\n").split(",")
                if row_id.upper() in vocab_idx or row_id.startswith("ENSG") or len(hdr) > 300:
                    # Rows = genes, Cols = cells
                    n_cells = len(hdr) - 1
                    pick = rng.choice(n_cells, size=min(40, n_cells), replace=False)
                    sc_m = np.zeros((len(vocab), len(pick)), dtype=np.float32)
                    tot_v = np.zeros(len(vocab), dtype=np.float32)
                    for line in f:
                        c0 = line.find(",")
                        if c0 <= 0:
                            continue
                        g_raw = line[:c0].strip('"').upper()
                        g = ensg_to_sym.get(g_raw.split(".")[0], g_raw)
                        if g in vocab_idx:
                            vals = np.fromstring(line[c0 + 1 :], dtype=np.float32, sep=",")
                            if len(vals) == n_cells:
                                gi = vocab_idx[g]
                                tot_v[gi] += float(vals.sum())
                                sc_m[gi] = vals[pick]
                    pat_expr[pt] = log_norm(tot_v, 1e4)
                    sums = np.maximum(sc_m.sum(axis=0, keepdims=True), 1e-6)
                    pat_sc[pt] = np.log1p((sc_m / sums) * 1e4).T.astype(np.float32)
                    pat_ncells[pt] = n_cells
                else:
                    # Rows = cells, Cols = genes
                    genes_col = [ensg_to_sym.get(g.strip('"').split(".")[0], g.strip('"').upper()) for g in hdr[1:]]
                    valid = [(ci, vocab_idx[g]) for ci, g in enumerate(genes_col) if g in vocab_idx]
                    src_c = np.array([v[0] for v in valid], dtype=np.int32)
                    dst_g = np.array([v[1] for v in valid], dtype=np.int32)
                    tot_v = np.zeros(len(vocab), dtype=np.float32)
                    sc_list = []
                    nc = 0
                    for line in f:
                        c0 = line.find(",")
                        if c0 <= 0:
                            continue
                        vals = np.fromstring(line[c0 + 1 :], dtype=np.float32, sep=",")
                        if len(vals) == len(genes_col):
                            tot_v[dst_g] += vals[src_c]
                            if len(sc_list) < 40:
                                cv = np.zeros(len(vocab), dtype=np.float32)
                                cv[dst_g] = vals[src_c]
                                sc_list.append(log_norm(cv, 1e4))
                            nc += 1
                    pat_expr[pt] = log_norm(tot_v, 1e4)
                    pat_sc[pt] = np.stack(sc_list)
                    pat_ncells[pt] = nc
            print(f"[GSE147082] {pt}: n_cells={pat_ncells[pt]}, meta={OV_META[pt]}")

    ctrl_pts = ["PT-3232", "PT-3401"]
    pert_pts = ["PT-5150", "PT-6885", "PT-4806", "PT-2834"]
    ctrl_pool = np.mean([pat_expr[p] for p in ctrl_pts], axis=0)
    ctrl_sc_pool = np.concatenate([pat_sc[p][:20] for p in ctrl_pts], axis=0)

    # Pair alternate chemo-treated patients to strictly disjoint chemo-naive controls (PT-3232 vs PT-3401)
    # and store both individual controls so cross-patient train vs test never shares control cells!
    X_c, Y_p, SC_c, SC_p, records = [], [], [], [], []
    for idx_p, p in enumerate(pert_pts):
        ctrl_id = ctrl_pts[idx_p % 2]
        X_c.append(pat_expr[ctrl_id])
        Y_p.append(pat_expr[p])
        SC_c.append(pat_sc[ctrl_id])
        SC_p.append(pat_sc[p])
        records.append({
            "cohort": "OV_GSE147082",
            "design": "Unpaired_RaceAgeConfounded_Class_II",
            "patient": p,
            "ctrl_patient": ctrl_id,
            **OV_META[p],
            "n_pert_cells": pat_ncells[p],
            "ctrl_mean_age": float(OV_META[ctrl_id]["age"]),
            "age_gap_vs_ctrl": float(OV_META[p]["age"] - OV_META[ctrl_id]["age"]),
        })

    np.savez_compressed(
        PROC_DIR / "gse147082_ov_unpaired.npz",
        X_ctrl=np.stack(X_c),
        Y_pert=np.stack(Y_p),
        ctrl_pt3232=pat_expr["PT-3232"],
        ctrl_pt3401=pat_expr["PT-3401"],
        genes=np.array(vocab),
    )
    np.savez_compressed(
        PROC_DIR / "gse147082_ov_sc_subsets.npz",
        ctrl_pt3232=pat_sc["PT-3232"],
        ctrl_pt3401=pat_sc["PT-3401"],
        **{f"ctrl_{i}": a for i, a in enumerate(SC_c)},
        **{f"pert_{i}": a for i, a in enumerate(SC_p)},
    )
    (PROC_DIR / "gse147082_ov_meta.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"[GSE147082] Saved {len(records)} unpaired ovarian cancer conditions!")


if __name__ == "__main__":
    main()
