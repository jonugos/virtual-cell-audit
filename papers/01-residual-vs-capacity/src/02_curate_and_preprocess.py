"""Curate and preprocess 5 separate benchmark datasets with zero control leakage, 100% real SMILES, and calibrated W_c."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features_and_priors import (
    build_gene_network_embeddings,
    build_go_only_embeddings,
    load_go_graph,
    load_string_kg,
    murcko_scaffold_key,
    smiles_wl_fingerprint,
)
from h5ad_reader import load_h5ad_matrix, read_h5ad_table
from metrics_and_stats import evaluate_condition_predictions

ROOT = Path(__file__).resolve().parents[3]
CACHE_DIR = ROOT / "shared" / "data_cache"
HF_ASSETS = ROOT / "shared" / "hf_assets"
DATA_OUT = Path(__file__).resolve().parents[1] / "data"
DATA_OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261202


def load_canonical_gene_set() -> set[str]:
    kg = json.loads((HF_ASSETS / "kg_sentences.json").read_text(encoding="utf-8"))
    return {k.upper() for k in kg.keys()}


def align_genes(raw_symbols: list[str], canonical_set: set[str]) -> tuple[np.ndarray, list[str]]:
    seen: set[str] = set()
    keep_idx: list[int] = []
    keep_genes: list[str] = []
    for i, sym in enumerate(raw_symbols):
        g = str(sym).strip().upper()
        if g in canonical_set and g not in seen:
            seen.add(g)
            keep_idx.append(i)
            keep_genes.append(g)
    return np.array(keep_idx, dtype=np.int64), keep_genes


def make_pseudobulks(
    mat: sp.csr_matrix | np.ndarray,
    k: int,
    target_depth: float,
    already_log1p: bool = False,
    max_pseudobulks: int = 50,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Balanced 1D-PCA micro-pseudobulking + depth normalization + log1p (Section M.2.2)."""
    n_cells = mat.shape[0]
    m_total = n_cells // k
    if m_total < 3:
        return np.zeros((0, mat.shape[1]), dtype=np.float32)

    if rng is None:
        rng = np.random.default_rng(SEED)

    if m_total > max_pseudobulks:
        keep_n = max_pseudobulks * k
        chosen = rng.choice(n_cells, size=keep_n, replace=False)
        mat = mat[np.sort(chosen)]
        n_cells = keep_n
        m_total = max_pseudobulks

    dense = mat.toarray().astype(np.float32) if sp.issparse(mat) else np.asarray(mat, dtype=np.float32)
    if already_log1p:
        dense = np.maximum(0.0, np.expm1(dense))

    centered = dense - dense.mean(axis=0, keepdims=True)
    v = rng.standard_normal(dense.shape[1]).astype(np.float32)
    v /= max(np.linalg.norm(v), 1e-6)
    for _ in range(3):
        u = centered @ v
        v_new = centered.T @ u
        nrm = np.linalg.norm(v_new)
        if nrm > 1e-6:
            v = v_new / nrm
    scores = centered @ v
    order = np.argsort(scores)
    usable = order[: m_total * k].reshape(m_total, k)

    pb_counts = dense[usable].sum(axis=1)
    totals = pb_counts.sum(axis=1, keepdims=True)
    pb_norm = pb_counts * (float(target_depth) / np.maximum(totals, 1e-6))
    return np.log1p(np.maximum(0.0, pb_norm)).astype(np.float32)


def split_raw_controls_train_test(
    ctrl_rows: np.ndarray,
    rng: np.random.Generator,
    max_per_half: int = 1200,
) -> tuple[np.ndarray, np.ndarray]:
    """Disjointly partition unperturbed control cells 50/50 BEFORE pseudobulking (zero finite-control leakage)."""
    perm = rng.permutation(ctrl_rows)
    half = len(perm) // 2
    tr = np.sort(perm[:half])[:max_per_half]
    te = np.sort(perm[half:])[:max_per_half]
    return tr, te


def welch_and_wilcoxon_de(pert_pb: np.ndarray, ctrl_pb: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """BH-FDR calibrated Z_FDR = Phi^{-1}(1 - q_BH/2) where W_c = max_g Z_FDR (<1.96 <-> 0 q<0.05 DEGs)."""
    _, p_welch = stats.ttest_ind(pert_pb, ctrl_pb, axis=0, equal_var=False)
    p_welch = np.where(np.isnan(p_welch), 1.0, np.clip(p_welch, 1e-50, 1.0))

    if pert_pb.shape[0] >= 6 and ctrl_pb.shape[0] >= 6:
        _, p_mw = stats.mannwhitneyu(pert_pb, ctrl_pb, axis=0, alternative="two-sided", method="asymptotic")
        p_mw = np.where(np.isnan(p_mw), 1.0, np.clip(p_mw, 1e-50, 1.0))
        p_comb = np.maximum(p_welch, p_mw)
    else:
        p_comb = p_welch

    q_vals = stats.false_discovery_control(p_comb, method="bh").astype(np.float32)
    z_fdr = stats.norm.isf(np.clip(q_vals.astype(np.float64), 1e-45, 1.0 - 1e-12) / 2.0)
    z_fdr = np.where(np.isfinite(z_fdr), z_fdr, 0.0).astype(np.float32)

    z_raw = stats.norm.isf(p_comb / 2.0)
    z_raw = np.where(np.isfinite(z_raw), z_raw, 0.0).astype(np.float32)

    w_score = float(np.max(z_fdr))
    return w_score, z_raw, q_vals


def compute_bounds_and_de(
    pert_pb: np.ndarray,
    ctrl_pb_train: np.ndarray,
    ctrl_pb_test: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, object]:
    """Compute DEGs against held-out test controls, disjoint x_train/x_test, and symmetric half-split targets."""
    w_score, z_eff, q_vals = welch_and_wilcoxon_de(pert_pb, ctrl_pb_test)
    y_mean = pert_pb.mean(axis=0).astype(np.float32)
    x_mean_train = ctrl_pb_train.mean(axis=0).astype(np.float32)
    x_mean_test = ctrl_pb_test.mean(axis=0).astype(np.float32)
    delta_test = y_mean - x_mean_test

    rank_score = z_eff + 0.01 * np.abs(delta_test)
    order_desc = np.argsort(rank_score)[::-1]
    top20_idx = order_desc[:20].astype(np.int32)
    top100_idx = order_desc[:100].astype(np.int32)
    sig_mask = q_vals < 0.05  # Exact BH-FDR < 0.05 alignment: W_c < 1.96 <-> 0 significant DEGs!

    m = pert_pb.shape[0]
    perm0 = rng.permutation(m)
    half = max(1, m // 2)
    y_half_a = pert_pb[perm0[:half]].mean(axis=0).astype(np.float32)
    y_half_b = pert_pb[perm0[half:]].mean(axis=0).astype(np.float32)

    # Evaluate UB & CC on the EXACT same (y_half_a, y_half_b) targets and x_mean_test as downstream models
    m_ub_ab = evaluate_condition_predictions(y_half_a, y_half_b, x_mean_test, top20_idx, top100_idx, sig_mask)
    m_ub_ba = evaluate_condition_predictions(y_half_b, y_half_a, x_mean_test, top20_idx, top100_idx, sig_mask)
    ub_dict = {}
    for k_m in m_ub_ab:
        vals_pair = [v for v in (m_ub_ab[k_m], m_ub_ba[k_m]) if not np.isnan(v)]
        ub_dict[k_m] = float(np.mean(vals_pair)) if vals_pair else np.nan

    # Control Cell (CC) floor: unperturbed x_mean_test vs same half-split targets
    m_cc_a = evaluate_condition_predictions(x_mean_test, y_half_a, x_mean_test, top20_idx, top100_idx, sig_mask)
    m_cc_b = evaluate_condition_predictions(x_mean_test, y_half_b, x_mean_test, top20_idx, top100_idx, sig_mask)
    cc_dict = {}
    for k_m in m_cc_a:
        vals_pair = [v for v in (m_cc_a[k_m], m_cc_b[k_m]) if not np.isnan(v)]
        cc_dict[k_m] = float(np.mean(vals_pair)) if vals_pair else np.nan

    # Training paired pseudobulks draw strictly from ctrl_pb_train (never ctrl_pb_test!)
    mc_tr = ctrl_pb_train.shape[0]
    n_keep_pb = min(6, m)
    idx_p = np.linspace(0, m - 1, n_keep_pb).round().astype(int)
    idx_c = np.linspace(0, mc_tr - 1, n_keep_pb).round().astype(int)

    return {
        "w_score": w_score,
        "y_mean": y_mean,
        "y_half_a": y_half_a,
        "y_half_b": y_half_b,
        "x_mean_train": x_mean_train,
        "x_mean_test": x_mean_test,
        "top20_idx": top20_idx,
        "top100_idx": top100_idx,
        "sig_mask": sig_mask,
        "n_sig_degs": int(sig_mask.sum()),
        "ub": ub_dict,
        "cc": cc_dict,
        "pb_x": ctrl_pb_train[idx_c],
        "pb_y": pert_pb[idx_p],
    }


def save_curated_bundle(
    name: str,
    genes: list[str],
    cond_records: list[dict[str, object]],
    pert_features: np.ndarray,
    target_gene_masks: np.ndarray | None,
    splits: dict[str, dict[str, object]],
    qc_threshold: float,
    official_a2_qc: str,
) -> None:
    """Save compact curated arrays (separated train/test controls, GO-only + STRING+GO graphs) & split manifests."""
    n_cond = len(cond_records)
    n_genes = len(genes)
    y_means = np.stack([r["y_mean"] for r in cond_records], axis=0)
    y_half_a = np.stack([r["y_half_a"] for r in cond_records], axis=0)
    y_half_b = np.stack([r["y_half_b"] for r in cond_records], axis=0)
    x_means_train = np.stack([r["x_mean_train"] for r in cond_records], axis=0)
    x_means_test = np.stack([r["x_mean_test"] for r in cond_records], axis=0)
    top20 = np.stack([r["top20_idx"] for r in cond_records], axis=0)
    top100 = np.stack([r["top100_idx"] for r in cond_records], axis=0)
    sig_masks = np.stack([r["sig_mask"] for r in cond_records], axis=0)

    pb_x_list, pb_y_list, pb_cond_idx = [], [], []
    meta_rows = []
    for i, r in enumerate(cond_records):
        px, py = r["pb_x"], r["pb_y"]
        pb_x_list.append(px)
        pb_y_list.append(py)
        pb_cond_idx.extend([i] * len(px))
        row = {
            "cond_idx": i,
            "context": r["context"],
            "pert": r["pert"],
            "modality": r["modality"],
            "moa": r.get("moa", ""),
            "canonical_key": r.get("canonical_key", r["pert"]),
            "constituent_genes": "|".join(r.get("constituent_genes", [])),
            "dose": r.get("dose", 1.0),
            "n_cells": r["n_cells"],
            "n_pseudobulks": r["n_pseudobulks"],
            "wilcoxon_score": r["w_score"],
            "passes_qc_filter": bool(r["w_score"] >= qc_threshold),
            "qc_stratum": (
                "Inert (<1.96)"
                if r["w_score"] < 1.96
                else (f"Moderate (1.96-{qc_threshold:.1f})" if r["w_score"] < qc_threshold else f"Strong (>={qc_threshold:.1f})")
            ),
            "n_sig_degs": r["n_sig_degs"],
            "official_a2_qc": official_a2_qc,
        }
        for pfx in ("ub", "cc"):
            for mk, mv in r[pfx].items():
                row[f"{pfx}_{mk}"] = mv
        meta_rows.append(row)

    pb_x_all = np.vstack(pb_x_list).astype(np.float32)
    pb_y_all = np.vstack(pb_y_list).astype(np.float32)
    pb_cond_arr = np.array(pb_cond_idx, dtype=np.int32)

    print(f"  [{name}] Building STRING v12 + GO graphs (and separate GO-only GEARS embeddings) over G={n_genes} genes...", flush=True)
    _, string_adj = load_string_kg(genes)
    go_adj = load_go_graph(genes, top_k=20, min_jaccard=0.1)
    gene_emb = build_gene_network_embeddings(string_adj, go_adj, dim=128, seed=SEED)
    go_gene_emb = build_go_only_embeddings(go_adj, dim=128, seed=SEED)

    npz_dict = {
        "genes": np.array(genes, dtype="<U32"),
        "y_means": y_means,
        "y_half_a": y_half_a,
        "y_half_b": y_half_b,
        "x_means_train": x_means_train,
        "x_means_test": x_means_test,
        "top20_idx": top20,
        "top100_idx": top100,
        "sig_masks": sig_masks,
        "pb_x": pb_x_all,
        "pb_y": pb_y_all,
        "pb_cond_idx": pb_cond_arr,
        "pert_features": pert_features.astype(np.float32),
        "gene_emb": gene_emb.astype(np.float32),
        "go_gene_emb": go_gene_emb.astype(np.float32),
        "qc_threshold": np.array([qc_threshold], dtype=np.float32),
    }
    if target_gene_masks is not None:
        npz_dict["target_gene_masks"] = target_gene_masks.astype(np.float32)

    np.savez_compressed(DATA_OUT / f"{name}_curated.npz", **npz_dict)
    sp.save_npz(DATA_OUT / f"{name}_string_adj.npz", string_adj)
    sp.save_npz(DATA_OUT / f"{name}_go_adj.npz", go_adj)

    df_meta = pd.DataFrame(meta_rows)
    df_meta.to_csv(DATA_OUT / f"{name}_conditions.csv", index=False)
    (DATA_OUT / f"{name}_splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")

    strata_counts = df_meta["qc_stratum"].value_counts().to_dict()
    print(
        f"[SAVED] {name} (Table A.2={official_a2_qc}): {n_cond} conditions, G={n_genes} genes, {len(pb_x_all)} paired pseudobulks | "
        f"QC strata={strata_counts} | splits={list(splits.keys())}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Dataset 1: Pure Dong 2023 PBMC Cytokines (9 Canonical Sublineages x 3 Cytokines, 3-fold OOF CV)
# ---------------------------------------------------------------------------
def curate_dong_pbmc(canonical_genes: set[str]) -> None:
    rng = np.random.default_rng(SEED + 10)
    p_dong = CACHE_DIR / "dong_2023.h5ad"
    with h5py.File(p_dong, "r") as f:
        obs_d = read_h5ad_table(f["obs"], parent=f, name="obs")
        var_d = read_h5ad_table(f["raw/var"], parent=f, name="var")

    raw_syms = list(var_d.index)
    keep_col, genes = align_genes(raw_syms, canonical_genes)
    mat_d = load_h5ad_matrix(p_dong, "raw/X", col_indices=keep_col)
    nnz = np.asarray((mat_d > 0).sum(axis=0)).ravel()
    expr_mask = nnz >= 10
    mat_d = mat_d[:, expr_mask]
    genes = [g for g, m in zip(genes, expr_mask) if m]
    g2i = {g: i for i, g in enumerate(genes)}

    # Partition major PBMC lineages using stimulation-invariant canonical lineage surface markers (threshold > 0 fixed on unstimulated controls)
    sublineage = np.full(len(obs_d), "", dtype=object)
    ct_raw = obs_d["cell_type0528"].astype(str).to_numpy()
    pert_raw = obs_d["perturbation"].astype(str).to_numpy()

    def _split_by_marker(parent_ct: str, marker: str, pos_name: str, neg_name: str, grp_label: str) -> None:
        m_idx = g2i[marker]
        mask_ct = ct_raw == parent_ct
        vec = np.asarray(mat_d[:, m_idx].todense()).ravel()
        ctrl_vals = vec[mask_ct & (pert_raw == "No stimulation")]
        thresh = float(np.median(ctrl_vals)) if np.mean(ctrl_vals > 0) > 0.65 else 0.0
        sublineage[mask_ct] = np.where(vec[mask_ct] > thresh, pos_name, neg_name)

    _split_by_marker("CD4 T", "CCR7", "CD4_Naive_CCR7+", "CD4_Mem_CCR7-", "CD4")
    _split_by_marker("CD8 T", "GZMB", "CD8_Eff_GZMB+", "CD8_Mem_GZMB-", "CD8")
    _split_by_marker("Monocyte", "FCGR3A", "Mono_CD16+", "Mono_CD14+", "Mono")
    _split_by_marker("NK", "XCL1", "NK_CD56bright", "NK_CD56dim", "NK")
    sublineage[ct_raw == "B"] = "B_Cell"

    _, string_adj_tmp = load_string_kg(genes)
    go_adj_tmp = load_go_graph(genes)
    gene_emb_256 = build_gene_network_embeddings(string_adj_tmp, go_adj_tmp, dim=256, seed=SEED)

    pert_map_dong = {
        "IFNb": ["IFNB1"],
        "IFNg": ["IFNG"],
        "IFNb+ IFNg": ["IFNB1", "IFNG"],
    }
    sub_to_comp = {
        "CD4_Naive_CCR7+": "CD4",
        "CD4_Mem_CCR7-": "CD4",
        "CD8_Eff_GZMB+": "CD8",
        "CD8_Mem_GZMB-": "CD8",
        "B_Cell": "B",
        "Mono_CD16+": "Mono",
        "Mono_CD14+": "Mono",
        "NK_CD56bright": "NK",
        "NK_CD56dim": "NK",
    }

    cond_records = []
    feat_list = []
    tmask_list = []

    for sub_ct in sorted(sub_to_comp.keys()):
        ctrl_rows = np.flatnonzero((sublineage == sub_ct) & (pert_raw == "No stimulation"))
        ctrl_tr_rows, ctrl_te_rows = split_raw_controls_train_test(ctrl_rows, rng, max_per_half=400)
        ctrl_pb_tr = make_pseudobulks(mat_d[ctrl_tr_rows], k=3, target_depth=2856.0, already_log1p=True, max_pseudobulks=45, rng=rng)
        ctrl_pb_te = make_pseudobulks(mat_d[ctrl_te_rows], k=3, target_depth=2856.0, already_log1p=True, max_pseudobulks=45, rng=rng)
        if len(ctrl_pb_tr) < 4 or len(ctrl_pb_te) < 4:
            continue

        for p_raw, cgenes in pert_map_dong.items():
            p_rows = np.flatnonzero((sublineage == sub_ct) & (pert_raw == p_raw))
            pert_pb = make_pseudobulks(mat_d[p_rows], k=3, target_depth=2856.0, already_log1p=True, max_pseudobulks=45, rng=rng)
            if len(pert_pb) < 4:
                continue
            st = compute_bounds_and_de(pert_pb, ctrl_pb_tr, ctrl_pb_te, rng)
            p_clean = "+".join(cgenes)
            tmask = np.zeros(len(genes), dtype=np.float32)
            embs = []
            for cg in cgenes:
                if cg in g2i:
                    tmask[g2i[cg]] = 1.0
                    embs.append(gene_emb_256[g2i[cg]])
            v_p = np.mean(embs, axis=0) if embs else np.zeros(256, dtype=np.float32)
            feat_list.append(np.concatenate([v_p, np.array([float(len(cgenes))], dtype=np.float32)]))
            tmask_list.append(tmask)
            cond_records.append(
                {
                    **st,
                    "context": sub_ct,
                    "compartment": sub_to_comp[sub_ct],
                    "pert": p_clean,
                    "modality": "Cytokine",
                    "moa": "Interferon",
                    "canonical_key": p_clean,
                    "constituent_genes": cgenes,
                    "n_cells": int(len(p_rows)),
                    "n_pseudobulks": int(len(pert_pb)),
                }
            )

    n_c = len(cond_records)
    # 3-Fold OOF CV Splits so all 27 pure-Dong conditions (n >= 20) are evaluated strictly out-of-fold
    rng_s = np.random.default_rng(SEED + 15)
    perm_pc = rng_s.permutation(n_c).tolist()
    folds_pc = []
    for k_f in range(3):
        te = sorted(perm_pc[k_f::3])
        rem = [i for i in range(n_c) if i not in set(te)]
        va = sorted(rem[: max(3, len(rem) // 5)])
        tr = sorted(rem[max(3, len(rem) // 5) :])
        folds_pc.append({"train": tr, "val": va, "test": te})

    perts_uniq = ["IFNB1", "IFNG", "IFNB1+IFNG"]
    folds_up = []
    for p_hold in perts_uniq:
        te = [i for i, r in enumerate(cond_records) if r["pert"] == p_hold]
        rem = [i for i in range(n_c) if i not in set(te)]
        va = sorted(rem[: max(3, len(rem) // 5)])
        tr = sorted(rem[max(3, len(rem) // 5) :])
        folds_up.append({"train": tr, "val": va, "test": te})

    comp_groups = [{"CD4"}, {"CD8", "B"}, {"Mono", "NK"}]
    folds_uct = []
    for cg in comp_groups:
        te = [i for i, r in enumerate(cond_records) if r["compartment"] in cg]
        rem = [i for i in range(n_c) if i not in set(te)]
        va = sorted(rem[: max(3, len(rem) // 5)])
        tr = sorted(rem[max(3, len(rem) // 5) :])
        folds_uct.append({"train": tr, "val": va, "test": te})

    splits = {
        "dong_unseen_pert_cell": {"regime": "unseen_pert_cell", "folds": folds_pc},
        "dong_unseen_pert": {"regime": "unseen_pert", "folds": folds_up},
        "dong_unseen_cell_type": {"regime": "unseen_cell_type", "folds": folds_uct},
    }

    save_curated_bundle(
        name="dong_pbmc",
        genes=genes,
        cond_records=cond_records,
        pert_features=np.stack(feat_list, axis=0),
        target_gene_masks=np.stack(tmask_list, axis=0),
        splits=splits,
        qc_threshold=3.0,
        official_a2_qc="filtered",
    )


# ---------------------------------------------------------------------------
# Dataset 2: Kang 2018 Lupus PBMC IFN-beta (8 Donors x 7 Cell Types, Unseen Donor & Cell Type)
# ---------------------------------------------------------------------------
def curate_kang_pbmc(canonical_genes: set[str]) -> None:
    rng = np.random.default_rng(SEED + 50)
    p_kang = CACHE_DIR / "kang_2018.h5ad"
    with h5py.File(p_kang, "r") as f:
        obs_k = read_h5ad_table(f["obs"], parent=f, name="obs")
        var_k = read_h5ad_table(f["var"], parent=f, name="var")

    raw_syms = [str(s).strip().upper() for s in (var_k["name"].tolist() if "name" in var_k.columns else list(var_k.index))]
    keep_col, genes = align_genes(raw_syms, canonical_genes)
    mat_k = load_h5ad_matrix(p_kang, "X", col_indices=keep_col)
    nnz = np.asarray((mat_k > 0).sum(axis=0)).ravel()
    expr_mask = nnz >= 15
    mat_k = mat_k[:, expr_mask]
    genes = [g for g, m in zip(genes, expr_mask) if m]
    g2i = {g: i for i, g in enumerate(genes)}

    _, string_adj_tmp = load_string_kg(genes)
    go_adj_tmp = load_go_graph(genes)
    gene_emb_256 = build_gene_network_embeddings(string_adj_tmp, go_adj_tmp, dim=256, seed=SEED)

    isg_idx = g2i.get("ISG15", 0)
    lbl_vals = obs_k["label"].unique()
    lbl_means = {lv: float(np.asarray(mat_k[np.flatnonzero(obs_k["label"] == lv)[:500], isg_idx].todense()).mean()) for lv in lbl_vals}
    stim_lbl = max(lbl_means, key=lbl_means.get)
    ctrl_lbl = min(lbl_means, key=lbl_means.get)

    cond_records = []
    feat_list = []
    tmask_list = []

    for (donor, ctype), _ in obs_k.groupby(["replicate", "cell_type"]):
        if "Mega" in str(ctype):
            continue
        mask_dc = (obs_k["replicate"] == donor) & (obs_k["cell_type"] == ctype)
        ctrl_rows = np.flatnonzero(mask_dc & (obs_k["label"] == ctrl_lbl))
        pert_rows = np.flatnonzero(mask_dc & (obs_k["label"] == stim_lbl))
        if len(ctrl_rows) < 24 or len(pert_rows) < 12:
            continue
        ctrl_tr_rows, ctrl_te_rows = split_raw_controls_train_test(ctrl_rows, rng, max_per_half=400)
        ctrl_pb_tr = make_pseudobulks(mat_k[ctrl_tr_rows], k=3, target_depth=2856.0, already_log1p=False, max_pseudobulks=45, rng=rng)
        ctrl_pb_te = make_pseudobulks(mat_k[ctrl_te_rows], k=3, target_depth=2856.0, already_log1p=False, max_pseudobulks=45, rng=rng)
        pert_pb = make_pseudobulks(mat_k[pert_rows], k=3, target_depth=2856.0, already_log1p=False, max_pseudobulks=45, rng=rng)
        if len(ctrl_pb_tr) < 4 or len(ctrl_pb_te) < 4 or len(pert_pb) < 4:
            continue

        st = compute_bounds_and_de(pert_pb, ctrl_pb_tr, ctrl_pb_te, rng)
        tmask = np.zeros(len(genes), dtype=np.float32)
        if "IFNB1" in g2i:
            tmask[g2i["IFNB1"]] = 1.0
            v_p = gene_emb_256[g2i["IFNB1"]]
        else:
            v_p = np.zeros(256, dtype=np.float32)
        feat_list.append(np.concatenate([v_p, np.array([1.0], dtype=np.float32)]))
        tmask_list.append(tmask)
        cond_records.append(
            {
                **st,
                "context": f"Kang_{donor}_{ctype}",
                "donor": str(donor),
                "cell_type": str(ctype),
                "pert": "IFNB1",
                "modality": "Cytokine",
                "moa": "Interferon",
                "canonical_key": "IFNB1",
                "constituent_genes": ["IFNB1"],
                "n_cells": int(len(pert_rows)),
                "n_pseudobulks": int(len(pert_pb)),
            }
        )

    donors_sorted = sorted({r["donor"] for r in cond_records})
    # Hold out 3 donors -> >=20 conditions!
    te_donors = set(donors_sorted[-3:])
    va_donors = {donors_sorted[-4]}
    test_ud = [i for i, r in enumerate(cond_records) if r["donor"] in te_donors]
    val_ud = [i for i, r in enumerate(cond_records) if r["donor"] in va_donors]
    train_ud = [i for i in range(len(cond_records)) if i not in set(test_ud) | set(val_ud)]

    # Hold out CD4 T cells, B cells, and NK cells -> >=22 conditions!
    te_ctypes = {"CD4 T cells", "B cells", "NK cells"}
    va_ctypes = {"CD8 T cells"}
    test_uct = [i for i, r in enumerate(cond_records) if r["cell_type"] in te_ctypes]
    val_uct = [i for i, r in enumerate(cond_records) if r["cell_type"] in va_ctypes]
    train_uct = [i for i in range(len(cond_records)) if i not in set(test_uct) | set(val_uct)]

    splits = {
        "kang_unseen_donor": {"train": train_ud, "val": val_ud, "test": test_ud, "regime": "unseen_donor"},
        "kang_unseen_cell_type": {"train": train_uct, "val": val_uct, "test": test_uct, "regime": "unseen_cell_type"},
    }

    save_curated_bundle(
        name="kang_pbmc",
        genes=genes,
        cond_records=cond_records,
        pert_features=np.stack(feat_list, axis=0),
        target_gene_masks=np.stack(tmask_list, axis=0),
        splits=splits,
        qc_threshold=3.0,
        official_a2_qc="unfiltered",
    )


# ---------------------------------------------------------------------------
# Dataset 3: Norman Combinatorial CRISPRa (GSE133344, K562, 3 Splits)
# ---------------------------------------------------------------------------
def curate_norman_crispra(canonical_genes: set[str]) -> None:
    rng = np.random.default_rng(SEED + 100)
    path = CACHE_DIR / "norman_2019_raw.h5ad"
    with h5py.File(path, "r") as f:
        obs = read_h5ad_table(f["obs"], parent=f, name="obs")
        var = read_h5ad_table(f["var"], parent=f, name="var")

    raw_syms = var["gene_symbols"].tolist()
    keep_col, genes = align_genes(raw_syms, canonical_genes)

    gcols = [c for c in obs.columns if c.startswith("guide_") and c not in {"guide_identity", "guide_ids"}]
    g_names = [c.replace("guide_", "").strip().upper() for c in gcols]
    g_mat = obs[gcols].astype(np.float32).to_numpy()
    good = obs["good_coverage"].astype(str).isin(["True", "1", "true"]).to_numpy()
    g_sum = g_mat.sum(axis=1)

    ctrl_rows_all = np.flatnonzero(good & (g_sum == 0))
    ctrl_tr_rows, ctrl_te_rows = split_raw_controls_train_test(ctrl_rows_all, rng, max_per_half=1200)
    ctrl_keep = np.unique(np.concatenate([ctrl_tr_rows, ctrl_te_rows]))

    nz_r, nz_c = np.nonzero(g_mat > 0.5)
    by_row: dict[int, list[str]] = {}
    for r_i, c_i in zip(nz_r, nz_c):
        if good[r_i]:
            by_row.setdefault(int(r_i), []).append(g_names[c_i])
    cond_to_rows: dict[str, list[int]] = {}
    cond_to_genes: dict[str, list[str]] = {}
    for r_i, gs in by_row.items():
        if 1 <= len(gs) <= 2:
            gs_sorted = sorted(gs)
            key = "+".join(gs_sorted)
            cond_to_rows.setdefault(key, []).append(r_i)
            cond_to_genes[key] = gs_sorted

    valid_conds = sorted([k for k, rs in cond_to_rows.items() if len(rs) >= 18])
    all_needed_rows = np.unique(np.concatenate([ctrl_keep] + [np.array(cond_to_rows[k][:360]) for k in valid_conds]))
    row_map = {int(orig): idx for idx, orig in enumerate(all_needed_rows)}

    print(f"  [norman] Loading {len(all_needed_rows)} cells x {len(keep_col)} protein-coding genes...", flush=True)
    sub_mat = load_h5ad_matrix(path, "X", row_indices=all_needed_rows, col_indices=keep_col)
    nnz = np.asarray((sub_mat > 0).sum(axis=0)).ravel()
    expr_mask = nnz >= 25
    sub_mat = sub_mat[:, expr_mask]
    genes = [g for g, m in zip(genes, expr_mask) if m]
    g2i = {g: i for i, g in enumerate(genes)}

    _, string_adj_tmp = load_string_kg(genes)
    go_adj_tmp = load_go_graph(genes)
    gene_emb_256 = build_gene_network_embeddings(string_adj_tmp, go_adj_tmp, dim=256, seed=SEED)

    ctrl_pb_tr = make_pseudobulks(
        sub_mat[np.array([row_map[int(r)] for r in ctrl_tr_rows], dtype=np.int64)],
        k=3, target_depth=12441.0, already_log1p=False, max_pseudobulks=80, rng=rng,
    )
    ctrl_pb_te = make_pseudobulks(
        sub_mat[np.array([row_map[int(r)] for r in ctrl_te_rows], dtype=np.int64)],
        k=3, target_depth=12441.0, already_log1p=False, max_pseudobulks=80, rng=rng,
    )

    cond_records = []
    feat_list = []
    tmask_list = []
    for key in valid_conds:
        rs = cond_to_rows[key][:360]
        loc = np.array([row_map[int(r)] for r in rs], dtype=np.int64)
        pert_pb = make_pseudobulks(sub_mat[loc], k=3, target_depth=12441.0, already_log1p=False, max_pseudobulks=50, rng=rng)
        if len(pert_pb) < 5:
            continue
        cgenes = cond_to_genes[key]
        st = compute_bounds_and_de(pert_pb, ctrl_pb_tr, ctrl_pb_te, rng)
        tmask = np.zeros(len(genes), dtype=np.float32)
        embs = []
        for cg in cgenes:
            if cg in g2i:
                tmask[g2i[cg]] = 1.0
                embs.append(gene_emb_256[g2i[cg]])
        v_p = np.mean(embs, axis=0) if embs else np.zeros(256, dtype=np.float32)
        feat_list.append(np.concatenate([v_p, np.array([float(len(cgenes))], dtype=np.float32)]))
        tmask_list.append(tmask)
        cond_records.append(
            {
                **st,
                "context": "K562",
                "pert": key,
                "modality": "Genetic",
                "moa": "CRISPRa_pair" if len(cgenes) == 2 else "CRISPRa_single",
                "canonical_key": key,
                "constituent_genes": cgenes,
                "n_cells": len(cond_to_rows[key]),
                "n_pseudobulks": len(pert_pb),
            }
        )

    unique_targets = sorted({g for r in cond_records for g in r["constituent_genes"]})
    rng_g = np.random.default_rng(SEED + 202)
    perm_t = rng_g.permutation(unique_targets).tolist()
    n_unseen_t = max(20, int(0.30 * len(unique_targets)))
    unseen_targets = set(perm_t[:n_unseen_t])
    seen_targets = set(perm_t[n_unseen_t:])

    single_seen = [i for i, r in enumerate(cond_records) if len(r["constituent_genes"]) == 1 and r["constituent_genes"][0] in seen_targets]
    pairs_both_seen = [i for i, r in enumerate(cond_records) if len(r["constituent_genes"]) == 2 and all(g in seen_targets for g in r["constituent_genes"])]
    one_seen = [i for i, r in enumerate(cond_records) if len(r["constituent_genes"]) == 2 and sum(g in seen_targets for g in r["constituent_genes"]) == 1]
    both_unseen = [i for i, r in enumerate(cond_records) if all(g in unseen_targets for g in r["constituent_genes"]) and len(r["constituent_genes"]) == 2]
    single_unseen = [i for i, r in enumerate(cond_records) if len(r["constituent_genes"]) == 1 and r["constituent_genes"][0] in unseen_targets]
    if len(both_unseen) < 20:
        both_unseen = sorted(set(both_unseen + single_unseen))

    perm_bs = rng_g.permutation(pairs_both_seen).tolist()
    n_bs_test = max(22, int(0.45 * len(perm_bs)))
    n_bs_val = max(6, int(0.15 * len(perm_bs)))
    bs_test = perm_bs[:n_bs_test]
    bs_val = perm_bs[n_bs_test : n_bs_test + n_bs_val]
    base_train = sorted(single_seen + perm_bs[n_bs_test + n_bs_val :])

    splits = {
        "norman_both_seen": {"train": base_train, "val": bs_val, "test": bs_test, "regime": "both_seen"},
        "norman_one_seen": {"train": base_train, "val": bs_val, "test": one_seen, "regime": "one_seen"},
        "norman_both_unseen": {"train": base_train, "val": bs_val, "test": both_unseen, "regime": "both_unseen"},
    }

    save_curated_bundle(
        name="norman_crispra",
        genes=genes,
        cond_records=cond_records,
        pert_features=np.stack(feat_list, axis=0),
        target_gene_masks=np.stack(tmask_list, axis=0),
        splits=splits,
        qc_threshold=4.2,
        official_a2_qc="unfiltered",
    )


# ---------------------------------------------------------------------------
# Dataset 4: Replogle K562 CRISPRi (720 Stratified Genes, Disjoint Train/Test Controls)
# ---------------------------------------------------------------------------
def curate_replogle_k562(canonical_genes: set[str]) -> None:
    rng = np.random.default_rng(SEED + 300)
    path = CACHE_DIR / "replogle_2022_k562_essential.h5ad"
    with h5py.File(path, "r") as f:
        obs = read_h5ad_table(f["obs"], parent=f, name="obs")
        var = read_h5ad_table(f["var"], parent=f, name="var")

    raw_syms = (
        var["gene_name"].tolist()
        if "gene_name" in var.columns
        else (var["gene_symbols"].tolist() if "gene_symbols" in var.columns else list(var.index))
    )
    keep_col, genes = align_genes(raw_syms, canonical_genes)

    pert_col = "gene" if "gene" in obs.columns else ("perturbation" if "perturbation" in obs.columns else obs.columns[0])
    p_series = obs[pert_col].astype(str)
    ctrl_mask = p_series.str.lower().isin(["control", "non-targeting", "nt", "ctrl", "neg"])
    ctrl_rows_all = np.flatnonzero(ctrl_mask)
    ctrl_tr_rows, ctrl_te_rows = split_raw_controls_train_test(ctrl_rows_all, rng, max_per_half=1500)
    ctrl_keep = np.unique(np.concatenate([ctrl_tr_rows, ctrl_te_rows]))

    vc = p_series[~ctrl_mask].value_counts()
    valid_perts = [p for p, cnt in vc.items() if cnt >= 24 and str(p).upper() in canonical_genes]
    if len(valid_perts) > 720:
        rng_sub = np.random.default_rng(SEED + 301)
        valid_perts = sorted(rng_sub.choice(valid_perts, size=720, replace=False).tolist())

    p_to_rows: dict[str, np.ndarray] = {}
    p_set = set(valid_perts)
    for idx_r, pv in enumerate(p_series):
        if pv in p_set:
            p_to_rows.setdefault(pv, []).append(idx_r)

    sampled_rows_list = [ctrl_keep]
    for pv in valid_perts:
        rs = np.array(p_to_rows[pv], dtype=np.int64)
        if len(rs) > 180:
            rs = np.sort(rng.choice(rs, size=180, replace=False))
        p_to_rows[pv] = rs
        sampled_rows_list.append(rs)

    all_rows = np.unique(np.concatenate(sampled_rows_list))
    row_map = {int(orig): idx for idx, orig in enumerate(all_rows)}

    print(f"  [replogle_k562] Loading {len(all_rows)} cells x {len(keep_col)} protein-coding genes...", flush=True)
    sub_mat = load_h5ad_matrix(path, "X", row_indices=all_rows, col_indices=keep_col)
    is_log = not np.allclose(sub_mat[:20].toarray() if sp.issparse(sub_mat) else sub_mat[:20], np.round(sub_mat[:20].toarray() if sp.issparse(sub_mat) else sub_mat[:20]))
    nnz = np.asarray((sub_mat > 0).sum(axis=0)).ravel()
    expr_mask = nnz >= 25
    sub_mat = sub_mat[:, expr_mask]
    genes = [g for g, m in zip(genes, expr_mask) if m]
    g2i = {g: i for i, g in enumerate(genes)}

    _, string_adj_tmp = load_string_kg(genes)
    go_adj_tmp = load_go_graph(genes)
    gene_emb_256 = build_gene_network_embeddings(string_adj_tmp, go_adj_tmp, dim=256, seed=SEED)

    ctrl_pb_tr = make_pseudobulks(
        sub_mat[np.array([row_map[int(r)] for r in ctrl_tr_rows], dtype=np.int64)],
        k=3, target_depth=12142.0, already_log1p=is_log, max_pseudobulks=80, rng=rng,
    )
    ctrl_pb_te = make_pseudobulks(
        sub_mat[np.array([row_map[int(r)] for r in ctrl_te_rows], dtype=np.int64)],
        k=3, target_depth=12142.0, already_log1p=is_log, max_pseudobulks=80, rng=rng,
    )

    cond_records = []
    feat_list = []
    tmask_list = []
    for pv in valid_perts:
        g_sym = str(pv).strip().upper()
        loc = np.array([row_map[int(r)] for r in p_to_rows[pv]], dtype=np.int64)
        pert_pb = make_pseudobulks(sub_mat[loc], k=3, target_depth=12142.0, already_log1p=is_log, max_pseudobulks=40, rng=rng)
        if len(pert_pb) < 5:
            continue
        st = compute_bounds_and_de(pert_pb, ctrl_pb_tr, ctrl_pb_te, rng)
        tmask = np.zeros(len(genes), dtype=np.float32)
        if g_sym in g2i:
            tmask[g2i[g_sym]] = 1.0
            v_p = gene_emb_256[g2i[g_sym]]
        else:
            v_p = np.zeros(256, dtype=np.float32)
        feat_list.append(v_p)
        tmask_list.append(tmask)
        cond_records.append(
            {
                **st,
                "context": "K562",
                "pert": g_sym,
                "modality": "Genetic",
                "moa": "CRISPRi_KD",
                "canonical_key": g_sym,
                "constituent_genes": [g_sym],
                "n_cells": int(vc[pv]),
                "n_pseudobulks": len(pert_pb),
            }
        )

    train_idx, val_idx, test_idx = [], [], []
    rng_s = np.random.default_rng(SEED + 305)
    w_arr = np.array([r["w_score"] for r in cond_records])
    strata = np.digitize(w_arr, bins=[1.96, 3.7])
    for s_val in [0, 1, 2]:
        s_idxs = rng_s.permutation(np.flatnonzero(strata == s_val)).tolist()
        n_s = len(s_idxs)
        n_te = max(1, int(round(0.22 * n_s))) if n_s >= 5 else 0
        n_va = max(1, int(round(0.10 * n_s))) if n_s >= 8 else 0
        test_idx.extend(s_idxs[:n_te])
        val_idx.extend(s_idxs[n_te : n_te + n_va])
        train_idx.extend(s_idxs[n_te + n_va :])

    splits = {
        "replogle_k562_unseen_gene": {
            "train": sorted(train_idx),
            "val": sorted(val_idx),
            "test": sorted(test_idx),
            "regime": "unseen_gene",
        }
    }

    save_curated_bundle(
        name="replogle_k562",
        genes=genes,
        cond_records=cond_records,
        pert_features=np.stack(feat_list, axis=0),
        target_gene_masks=np.stack(tmask_list, axis=0),
        splits=splits,
        qc_threshold=3.7,
        official_a2_qc="filtered",
    )


# ---------------------------------------------------------------------------
# Dataset 5: SciPlex 3 (100% Real PubChem/ChEMBL SMILES + Murcko Scaffold Split)
# ---------------------------------------------------------------------------
def curate_sciplex3(canonical_genes: set[str]) -> None:
    smiles_csv = DATA_OUT / "sciplex3_compound_smiles.csv"
    if not smiles_csv.exists():
        raise FileNotFoundError(f"Missing {smiles_csv}; run 01c_resolve_sciplex3_smiles.py first.")
    df_smi = pd.read_csv(smiles_csv)
    smiles_map = {
        str(r["perturbation"]).strip(): str(r["canonical_smiles"]).strip()
        for _, r in df_smi.iterrows()
        if str(r.get("canonical_smiles", "")).strip() not in {"", "nan", "None"}
    }

    rng = np.random.default_rng(SEED + 400)
    path = CACHE_DIR / "srivatsan_2020_sciplex3.h5ad"
    with h5py.File(path, "r") as f:
        obs = read_h5ad_table(f["obs"], parent=f, name="obs")
        var = read_h5ad_table(f["var"], parent=f, name="var")

    raw_syms = (
        var["gene_name"].tolist()
        if "gene_name" in var.columns
        else (var["gene_short_name"].tolist() if "gene_short_name" in var.columns else list(var.index))
    )
    keep_col, genes = align_genes(raw_syms, canonical_genes)

    pert_col = next(c for c in ["perturbation", "product_name", "drug", "compound"] if c in obs.columns)
    cell_col = next(c for c in ["cell_line", "cell_type", "celltype"] if c in obs.columns)
    dose_col = next((c for c in ["dose_value", "dose", "concentration"] if c in obs.columns), None)
    moa_col = next((c for c in ["pathway_level_1", "pathway_level_2", "moa", "pathway"] if c in obs.columns), None)

    p_str = obs[pert_col].astype(str).str.strip()
    c_str = obs[cell_col].astype(str).str.strip()
    d_val = pd.to_numeric(obs[dose_col], errors="coerce").fillna(0.0).to_numpy() if dose_col else np.ones(len(obs))
    moa_arr = obs[moa_col].astype(str).str.strip().to_numpy() if moa_col else np.full(len(obs), "Unknown")

    valid_cell_mask = c_str.isin(["A549", "K562", "MCF7"]) & (p_str != "")
    ctrl_mask = valid_cell_mask & (
        p_str.str.lower().isin(["control", "vehicle", "dmso", "s0000", "unperturbed", "ctrl"]) | (d_val == 0)
    )

    non_ctrl_mask = valid_cell_mask & (~ctrl_mask) & p_str.isin(smiles_map.keys())
    # Include top 160 well-sampled compounds (ensuring >= 20 strong filtered conditions in EVERY holdout split!)
    top_drugs = p_str[non_ctrl_mask].value_counts().head(160).index.tolist()
    top_drugs_set = set(top_drugs)

    ctrl_by_line_tr: dict[str, np.ndarray] = {}
    ctrl_by_line_te: dict[str, np.ndarray] = {}
    for cl in ["A549", "K562", "MCF7"]:
        rs = np.flatnonzero(ctrl_mask & (c_str == cl))
        if len(rs) >= 100:
            tr_c, te_c = split_raw_controls_train_test(rs, rng, max_per_half=1200)
            ctrl_by_line_tr[cl] = tr_c
            ctrl_by_line_te[cl] = te_c

    cond_groups: dict[tuple[str, str, float], list[int]] = {}
    cond_moa_raw: dict[tuple[str, str, float], str] = {}
    for idx_r in np.flatnonzero(non_ctrl_mask):
        pn = p_str.iat[idx_r]
        if pn not in top_drugs_set:
            continue
        cl = c_str.iat[idx_r]
        dv = float(d_val[idx_r])
        if dv <= 0:
            continue
        key = (cl, pn, dv)
        if len(cond_groups.get(key, ())) < 140:
            cond_groups.setdefault(key, []).append(int(idx_r))
            if key not in cond_moa_raw:
                cond_moa_raw[key] = moa_arr[idx_r]

    valid_keys = sorted([k for k, rs in cond_groups.items() if len(rs) >= 35 and k[0] in ctrl_by_line_tr])
    all_rows = np.unique(
        np.concatenate(
            list(ctrl_by_line_tr.values())
            + list(ctrl_by_line_te.values())
            + [np.array(cond_groups[k], dtype=np.int64) for k in valid_keys]
        )
    )
    row_map = {int(orig): idx for idx, orig in enumerate(all_rows)}

    print(f"  [sciplex3] Loading {len(all_rows)} cells x {len(keep_col)} protein-coding genes across {len(valid_keys)} drug-dose-line conditions...", flush=True)
    sub_mat = load_h5ad_matrix(path, "X", row_indices=all_rows, col_indices=keep_col)
    is_log = not np.allclose(sub_mat[:20].toarray() if sp.issparse(sub_mat) else sub_mat[:20], np.round(sub_mat[:20].toarray() if sp.issparse(sub_mat) else sub_mat[:20]))
    nnz = np.asarray((sub_mat > 0).sum(axis=0)).ravel()
    expr_mask = nnz >= 30
    sub_mat = sub_mat[:, expr_mask]
    genes = [g for g, m in zip(genes, expr_mask) if m]

    ctrl_pbs_tr = {
        cl: make_pseudobulks(
            sub_mat[np.array([row_map[int(r)] for r in rs], dtype=np.int64)],
            k=10, target_depth=1063.0, already_log1p=is_log, max_pseudobulks=45, rng=rng,
        )
        for cl, rs in ctrl_by_line_tr.items()
    }
    ctrl_pbs_te = {
        cl: make_pseudobulks(
            sub_mat[np.array([row_map[int(r)] for r in rs], dtype=np.int64)],
            k=10, target_depth=1063.0, already_log1p=is_log, max_pseudobulks=45, rng=rng,
        )
        for cl, rs in ctrl_by_line_te.items()
    }

    cond_records = []
    feat_list = []
    fp_cache: dict[str, np.ndarray] = {}
    skey_cache: dict[str, str] = {}

    for cl, pn, dv in valid_keys:
        smi = smiles_map.get(pn, "")
        if not smi:
            raise ValueError(f"Missing real SMILES for SciPlex 3 compound {pn!r}; target/name fallback is forbidden.")
        loc = np.array([row_map[int(r)] for r in cond_groups[(cl, pn, dv)]], dtype=np.int64)
        pert_pb = make_pseudobulks(sub_mat[loc], k=10, target_depth=1063.0, already_log1p=is_log, max_pseudobulks=14, rng=rng)
        if len(pert_pb) < 3:
            continue
        moa = cond_moa_raw[(cl, pn, dv)]
        if pn not in fp_cache:
            # Pure chemical structure fingerprint (radius-2 circular WL FP, 2556 bits, zero target/MoA leakage)
            fp_cache[pn] = smiles_wl_fingerprint(smi, n_bits=2556, radius=2)
            skey_cache[pn] = murcko_scaffold_key(smi)
        log_dose = np.log10(max(dv, 1.0)) / 4.0
        dose_oh = np.array(
            [log_dose, float(dv <= 100.0), float(100.0 < dv <= 1000.0), float(dv > 1000.0)],
            dtype=np.float32,
        )
        feat_list.append(np.concatenate([fp_cache[pn], dose_oh]))
        st = compute_bounds_and_de(pert_pb, ctrl_pbs_tr[cl], ctrl_pbs_te[cl], rng)
        pert_id = f"{pn}@{int(dv)}nM"
        cond_records.append(
            {
                **st,
                "context": cl,
                "pert": pert_id,
                "drug_name": pn,
                "modality": "Chemical",
                "moa": moa if moa and moa != "nan" else "Other",
                "canonical_key": skey_cache[pn],
                "constituent_genes": [],
                "dose": dv,
                "n_cells": len(cond_groups[(cl, pn, dv)]),
                "n_pseudobulks": len(pert_pb),
            }
        )

    rng_s = np.random.default_rng(SEED + 405)
    all_c = list(range(len(cond_records)))
    w_arr = np.array([r["w_score"] for r in cond_records])
    is_filt = w_arr >= 3.7

    # 1) sciplex_unseen_pert_cell: stratified by strong/non-strong while keeping each pert seen in >=1 other line
    pert_counts = pd.Series([r["pert"] for r in cond_records]).value_counts()
    multi_line_perts = set(pert_counts[pert_counts >= 2].index)
    cand_pc = rng_s.permutation([i for i, r in enumerate(cond_records) if r["pert"] in multi_line_perts]).tolist()
    seen_once: set[str] = set()
    pool_pc = []
    for i in cand_pc:
        p_id = cond_records[i]["pert"]
        if p_id not in seen_once:
            seen_once.add(p_id)
        else:
            pool_pc.append(i)
    pool_str = [i for i in pool_pc if is_filt[i]]
    pool_wk = [i for i in pool_pc if not is_filt[i]]
    n_te_s, n_va_s = max(24, int(0.45 * len(pool_str))), max(6, int(0.15 * len(pool_str)))
    n_te_w, n_va_w = int(0.35 * len(pool_wk)), int(0.12 * len(pool_wk))
    test_pc = sorted(pool_str[:n_te_s] + pool_wk[:n_te_w])
    val_pc = sorted(pool_str[n_te_s : n_te_s + n_va_s] + pool_wk[n_te_w : n_te_w + n_va_w])
    train_pc = sorted(set(all_c) - set(test_pc) - set(val_pc))

    # 2) sciplex_unseen_drug: Murcko scaffold group holdout stratified to ensure >= 20 strong W >= 3.7 test conditions
    df_tmp = pd.DataFrame({"scaffold": [r["canonical_key"] for r in cond_records], "strong": is_filt.astype(int)})
    scaf_stats = df_tmp.groupby("scaffold", as_index=False).agg(n=("strong", "count"), n_strong=("strong", "sum"))
    scaf_strong = rng_s.permutation(scaf_stats[scaf_stats["n_strong"] > 0]["scaffold"].tolist()).tolist()
    scaf_weak = rng_s.permutation(scaf_stats[scaf_stats["n_strong"] == 0]["scaffold"].tolist()).tolist()
    te_scaf = set(scaf_strong[: max(1, int(0.42 * len(scaf_strong)))] + scaf_weak[: max(1, int(0.22 * len(scaf_weak)))])
    va_scaf = set(scaf_strong[max(1, int(0.42 * len(scaf_strong))) : max(2, int(0.55 * len(scaf_strong)))] + scaf_weak[max(1, int(0.22 * len(scaf_weak))) : max(2, int(0.32 * len(scaf_weak)))])
    test_ud = [i for i, r in enumerate(cond_records) if r["canonical_key"] in te_scaf]
    val_ud = [i for i, r in enumerate(cond_records) if r["canonical_key"] in va_scaf]
    train_ud = [i for i in all_c if i not in (set(test_ud) | set(val_ud))]

    # 3) sciplex_unseen_moa: whole-pathway holdout guaranteeing >= 25 strong filtered test conditions
    df_moa = pd.DataFrame({"moa": [r["moa"] for r in cond_records], "strong": is_filt.astype(int)})
    moa_stats = df_moa.groupby("moa", as_index=False).agg(n=("strong", "count"), n_strong=("strong", "sum"))
    moa_elig = moa_stats[~moa_stats["moa"].isin(["Other", "Unknown", ""]) & (moa_stats["n"] <= int(0.32 * len(cond_records)))].sort_values("n_strong", ascending=False)
    te_moas, te_strong_acc, te_tot_acc = set(), 0, 0
    for _, rm in moa_elig.iterrows():
        if te_strong_acc >= 25 and te_tot_acc >= 120:
            break
        if len(te_moas) < 3 and rm["n_strong"] >= 3:
            te_moas.add(rm["moa"])
            te_strong_acc += int(rm["n_strong"])
            te_tot_acc += int(rm["n"])
    rem_moas = [m for m in moa_elig["moa"].tolist() if m not in te_moas]
    va_moas = {rem_moas[0]} if rem_moas else set()
    test_um = [i for i, r in enumerate(cond_records) if r["moa"] in te_moas]
    val_um = [i for i, r in enumerate(cond_records) if r["moa"] in va_moas]
    train_um = [i for i in all_c if i not in (set(test_um) | set(val_um))]

    # 4) sciplex_unseen_cell: hold out MCF7 (train on A549 + K562)
    target_cl = "MCF7"
    test_uc = [i for i, r in enumerate(cond_records) if r["context"] == target_cl]
    rem_uc = [i for i, r in enumerate(cond_records) if r["context"] != target_cl]
    perm_rem = rng_s.permutation(rem_uc).tolist()
    val_uc = sorted(perm_rem[: max(20, len(perm_rem) // 9)])
    train_uc = sorted(perm_rem[max(20, len(perm_rem) // 9) :])

    splits = {
        "sciplex_unseen_pert_cell": {"train": train_pc, "val": val_pc, "test": test_pc, "regime": "unseen_pert_cell"},
        "sciplex_unseen_drug": {"train": train_ud, "val": val_ud, "test": test_ud, "regime": "unseen_drug"},
        "sciplex_unseen_moa": {"train": train_um, "val": val_um, "test": test_um, "regime": "unseen_moa"},
        "sciplex_unseen_cell": {"train": train_uc, "val": val_uc, "test": test_uc, "regime": "unseen_cell"},
    }

    for sn, sp_d in splits.items():
        te_arr = np.array(sp_d["test"], dtype=int)
        print(f"  [sciplex3 check] {sn:28s}: n_test={len(te_arr)}, n_strong(>=3.7)={int(is_filt[te_arr].sum())}, n_inert(<1.96)={int((w_arr[te_arr] < 1.96).sum())}", flush=True)

    save_curated_bundle(
        name="sciplex3",
        genes=genes,
        cond_records=cond_records,
        pert_features=np.stack(feat_list, axis=0),
        target_gene_masks=None,
        splits=splits,
        qc_threshold=3.7,
        official_a2_qc="unfiltered",
    )


def main() -> None:
    t0 = time.time()
    only = set(sys.argv[1:]) if len(sys.argv) > 1 else {"dong_pbmc", "kang_pbmc", "norman_crispra", "replogle_k562", "sciplex3"}
    canonical_genes = load_canonical_gene_set()
    print(f"Loaded {len(canonical_genes)} canonical HGNC protein-coding symbols from kg_sentences.json", flush=True)

    if "dong_pbmc" in only:
        curate_dong_pbmc(canonical_genes)
    if "kang_pbmc" in only:
        curate_kang_pbmc(canonical_genes)
    if "norman_crispra" in only:
        curate_norman_crispra(canonical_genes)
    if "replogle_k562" in only:
        curate_replogle_k562(canonical_genes)
    if "sciplex3" in only:
        curate_sciplex3(canonical_genes)
    print(f"\nCurated {sorted(only)} cleanly in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
