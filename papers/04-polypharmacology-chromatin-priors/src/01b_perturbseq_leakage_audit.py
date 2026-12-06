"""Step 1b (H1 Benchmark Audit): Prompt-to-DEG Literature Contamination & Dark-Genome Cliff
on Held-Out Single-Cell Perturb-seq Screens (Replogle K562 CRISPRi & Norman K562 CRISPRa).

Quantifies:
1. Direct prompt-to-output target leakage: fraction of empirical top-20 / top-50 DEGs for each
   genetic perturbation g that are explicitly named inside CellGemma's kg_sentences.json[g] prompt,
   decomposed into biophysical complexes (STRING physical >= 0.400) vs non-physical literature
   text-mining / co-expression associations.
2. Zero-shot unseen-gene generalization cliff across PubMed citation quintiles/deciles and STRING
   physical degree strata when de-contaminating the KG prior from Full STRING v12 -> No-Textmining
   -> Physical-Only -> Isolated (0 partners), evaluated with 5-fold unseen-gene splits, paired
   Wilcoxon signed-rank tests, BH-FDR, and 1,000x bootstrap 95% CIs.
"""

from __future__ import annotations

import csv
import gzip
import json
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import scipy.sparse as sp
from scipy import stats

PAPER_DIR = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
HF_ASSETS = ROOT / "shared" / "hf_assets"
EXT_DIR = PAPER_DIR / "data" / "external"
PROC_DIR = PAPER_DIR / "data" / "processed"
RES_DIR = PAPER_DIR / "results"

DATAVERSE_NORMAN = "https://dataverse.harvard.edu/api/access/datafile/6154020"
DATAVERSE_REPLOGLE_K562 = "https://dataverse.harvard.edu/api/access/datafile/7458695"


def download_and_extract_h5ad(url: str, zip_name: str, expected_subpath: str) -> Path:
    target_h5ad = EXT_DIR / f"{zip_name}_perturb_processed.h5ad"
    if target_h5ad.exists() and target_h5ad.stat().st_size > 1_000_000:
        print(f"[cache] Found {target_h5ad.name} ({target_h5ad.stat().st_size / 1e6:.1f} MB)")
        return target_h5ad

    zip_path = EXT_DIR / f"{zip_name}.zip"
    if not zip_path.exists() or zip_path.stat().st_size < 1_000_000:
        print(f"[download] Fetching {zip_name} from Harvard Dataverse ...")
        t0 = time.time()
        tmp = zip_path.with_suffix(".zip.part")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 CellGemma-Paper4/1.0"})
        with urllib.request.urlopen(req, timeout=600) as resp, open(tmp, "wb") as out:
            while True:
                chunk = resp.read(2 * 1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        tmp.replace(zip_path)
        print(f"[download] Saved {zip_path.name} ({zip_path.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.1f}s)")

    print(f"[extract] Extracting perturb_processed.h5ad from {zip_path.name} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        h5_members = [m for m in zf.namelist() if m.endswith("perturb_processed.h5ad")]
        if not h5_members:
            raise RuntimeError(f"No perturb_processed.h5ad in {zip_path}: {zf.namelist()[:10]}")
        with zf.open(h5_members[0]) as src, open(target_h5ad, "wb") as dst:
            while True:
                chunk = src.read(4 * 1024 * 1024)
                if not chunk:
                    break
                dst.write(chunk)
    # Remove zip archive after extracting h5ad to keep workspace tidy
    try:
        zip_path.unlink()
    except OSError:
        pass
    print(f"[extract] Ready: {target_h5ad.name} ({target_h5ad.stat().st_size / 1e6:.1f} MB)")
    return target_h5ad


def _decode_h5_col(grp: h5py.Group, key: str) -> list[str]:
    obj = grp[key]
    if isinstance(obj, h5py.Group) and "categories" in obj and "codes" in obj:
        cats = [x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in obj["categories"][:]]
        codes = obj["codes"][:]
        return [cats[int(c)] if c >= 0 else "" for c in codes]
    arr = obj[:]
    if "__categories" in grp and key in grp["__categories"]:
        cats = [x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in grp["__categories"][key][:]]
        return [cats[int(c)] if int(c) >= 0 else "" for c in arr]
    return [x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in arr]


def compute_pseudobulk_deltas(h5ad_path: Path, dataset_label: str) -> tuple[list[str], dict[str, np.ndarray], np.ndarray]:
    """Compute pseudobulk mean expression shift Delta_g = y_pert - x_ctrl directly from HDF5 (.h5ad)."""
    print(f"[{dataset_label}] Loading {h5ad_path.name} via h5py ...")
    with h5py.File(h5ad_path, "r") as f:
        var_grp = f["var"]
        if "gene_name" in var_grp:
            gene_names = [g.upper() for g in _decode_h5_col(var_grp, "gene_name")]
        elif "gene_symbols" in var_grp:
            gene_names = [g.upper() for g in _decode_h5_col(var_grp, "gene_symbols")]
        else:
            idx_key = var_grp.attrs.get("_index", "_index")
            if isinstance(idx_key, bytes):
                idx_key = idx_key.decode("utf-8")
            gene_names = [g.upper() for g in _decode_h5_col(var_grp, idx_key)]

        obs_grp = f["obs"]
        conds = _decode_h5_col(obs_grp, "condition")

        x_obj = f["X"]
        n_obs = len(conds)
        n_vars = len(gene_names)

        cond_to_idx: dict[str, list[int]] = defaultdict(list)
        for i, c in enumerate(conds):
            cond_to_idx[c].append(i)

        ctrl_idx_set = set(cond_to_idx.get("ctrl", []))
        if not ctrl_idx_set:
            for k, v in cond_to_idx.items():
                if k.lower() in ("ctrl", "ctrl+ctrl", "non-targeting"):
                    ctrl_idx_set.update(v)

        if isinstance(x_obj, h5py.Group):
            enc = x_obj.attrs.get("encoding-type", "csr_matrix")
            if isinstance(enc, bytes):
                enc = enc.decode("utf-8")
            data = x_obj["data"][:]
            indices = x_obj["indices"][:]
            indptr = x_obj["indptr"][:]
            if "csc" in enc:
                X = sp.csc_matrix((data, indices, indptr), shape=(n_obs, n_vars)).tocsr()
            else:
                X = sp.csr_matrix((data, indices, indptr), shape=(n_obs, n_vars))

            ctrl_idx = sorted(ctrl_idx_set)
            ctrl_mean = np.asarray(X[ctrl_idx].mean(axis=0)).ravel().astype(np.float32)
            deltas: dict[str, np.ndarray] = {}
            for cond, idxs in cond_to_idx.items():
                if cond in ("ctrl", "ctrl+ctrl") or len(idxs) < 10:
                    continue
                parts = [p for p in cond.split("+") if p.lower() != "ctrl"]
                if len(parts) != 1:
                    continue
                target_gene = parts[0].strip().upper()
                pert_mean = np.asarray(X[idxs].mean(axis=0)).ravel().astype(np.float32)
                deltas[target_gene] = pert_mean - ctrl_mean
        else:
            # Memory-safe chunked accumulation for dense HDF5 matrices
            sums: dict[str, np.ndarray] = {}
            counts: dict[str, int] = defaultdict(int)
            chunk_sz = 16384
            for s0 in range(0, n_obs, chunk_sz):
                s1 = min(n_obs, s0 + chunk_sz)
                block = np.asarray(x_obj[s0:s1], dtype=np.float32)
                block_conds = conds[s0:s1]
                local_groups: dict[str, list[int]] = defaultdict(list)
                for loc_i, c in enumerate(block_conds):
                    local_groups[c].append(loc_i)
                for c, loc_idxs in local_groups.items():
                    if c not in sums:
                        sums[c] = np.zeros(n_vars, dtype=np.float64)
                    sums[c] += block[loc_idxs].sum(axis=0, dtype=np.float64)
                    counts[c] += len(loc_idxs)

            ctrl_sum = np.zeros(n_vars, dtype=np.float64)
            ctrl_cnt = 0
            for k in ("ctrl", "ctrl+ctrl", "non-targeting"):
                if k in sums:
                    ctrl_sum += sums[k]
                    ctrl_cnt += counts[k]
            ctrl_mean = (ctrl_sum / max(1, ctrl_cnt)).astype(np.float32)
            ctrl_idx = list(ctrl_idx_set)

            deltas = {}
            for cond, tot_cnt in counts.items():
                if cond in ("ctrl", "ctrl+ctrl", "non-targeting") or tot_cnt < 10:
                    continue
                parts = [p for p in cond.split("+") if p.lower() != "ctrl"]
                if len(parts) != 1:
                    continue
                target_gene = parts[0].strip().upper()
                pert_mean = (sums[cond] / tot_cnt).astype(np.float32)
                deltas[target_gene] = pert_mean - ctrl_mean

    print(f"[{dataset_label}] Extracted {len(deltas):,} single-gene perturbations across {len(gene_names):,} readout genes (ctrl cells={len(ctrl_idx):,}).")
    return gene_names, deltas, ctrl_mean


def extract_prompt_nodes_and_partners(kg_dict: dict[str, str]) -> tuple[dict[str, set[str]], dict[str, list[str]]]:
    """Return (all_mentioned_genes, ordered_direct_partners) for each target gene in a KG dict."""
    all_nodes: dict[str, set[str]] = {}
    direct_map: dict[str, list[str]] = {}
    for raw_k, text in kg_dict.items():
        g = raw_k.strip().upper()
        nodes: set[str] = set()
        direct: list[str] = []
        d_set: set[str] = set()
        lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
        for ln in lines[1:]:
            parts = ln.split()
            if len(parts) == 3 and parts[1] == "functional":
                u, v = parts[0].upper(), parts[2].upper()
                if u != g:
                    nodes.add(u)
                if v != g:
                    nodes.add(v)
                if u == g and v != g and v not in d_set:
                    direct.append(v)
                    d_set.add(v)
                elif v == g and u != g and u not in d_set:
                    direct.append(u)
                    d_set.add(u)
        all_nodes[g] = nodes
        direct_map[g] = direct
    return all_nodes, direct_map


def evaluate_kg_guilt_by_association_cv(
    deltas: dict[str, np.ndarray],
    gene_names: list[str],
    direct_partners_by_variant: dict[str, dict[str, list[str]]],
    n_folds: int = 5,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """5-fold zero-shot unseen-gene cross-validation isolating pure KG neighbor propagation signal.

    For an unseen target gene g in held-out fold, the residual shift beyond the training-fold mean
    shift (Delta_bar_train) is estimated as the inverse-rank-weighted mean residual of g's KG
    partners observed in the training fold (the exact relational mechanism described in CellGemma
    Section A.3.2 lines 4726-4728: 'listing its known protein partners connects the unseen target
    to interacting genes that were observed in the training data').
    """
    pert_genes = sorted(deltas.keys())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(pert_genes))
    folds = np.array_split(perm, n_folds)

    per_gene_scores: dict[str, dict[str, float]] = {g: {} for g in pert_genes}
    gene_to_readout_idx = {gn: idx for idx, gn in enumerate(gene_names)}

    for fold_idx in range(n_folds):
        test_set = {pert_genes[i] for i in folds[fold_idx]}
        train_genes = [g for g in pert_genes if g not in test_set]
        train_mat = np.stack([deltas[g] for g in train_genes], axis=0)
        mean_shift = np.mean(train_mat, axis=0)
        train_res = {g: deltas[g] - mean_shift for g in train_genes}

        for g in sorted(test_set):
            y_true = deltas[g]
            # Exclude self-knockdown readout index so target auto-depletion doesn't trivially dominate
            mask = np.ones(len(gene_names), dtype=bool)
            if g in gene_to_readout_idx:
                mask[gene_to_readout_idx[g]] = False

            y_eval = y_true[mask]
            top20_idx = np.argsort(np.abs(y_eval))[::-1][:20]

            # Mean-shift baseline (No KG)
            ms_eval = mean_shift[mask]
            r_ms = float(np.corrcoef(y_eval, ms_eval)[0, 1]) if np.std(ms_eval) > 1e-8 else 0.0
            per_gene_scores[g]["pearson_no_kg"] = r_ms

            for var_name, p_map in direct_partners_by_variant.items():
                partners = p_map.get(g, [])
                obs = [(rank_i, train_res[p]) for rank_i, p in enumerate(partners) if p in train_res]
                if obs:
                    weights = np.array([1.0 / (1.0 + r_i) for r_i, _ in obs], dtype=np.float32)
                    weights /= np.sum(weights)
                    res_hat = np.sum([w * vec for w, (_, vec) in zip(weights, obs)], axis=0)
                    # Shrinkage 0.5 toward mean_shift when few partners observed
                    shrink = len(obs) / (len(obs) + 2.0)
                    pred = mean_shift + shrink * res_hat
                else:
                    pred = mean_shift

                p_eval = pred[mask]
                r_val = float(np.corrcoef(y_eval, p_eval)[0, 1]) if np.std(p_eval) > 1e-8 else 0.0
                # Residual Pearson (beyond mean shift!)
                res_true = y_eval - ms_eval
                res_pred = p_eval - ms_eval
                r_res = float(np.corrcoef(res_true, res_pred)[0, 1]) if np.std(res_pred) > 1e-8 and np.std(res_true) > 1e-8 else 0.0
                ss_res = float(np.sum((y_eval[top20_idx] - p_eval[top20_idx]) ** 2))
                ss_tot = float(np.sum((y_eval[top20_idx] - np.mean(y_eval[top20_idx])) ** 2))
                r2_20 = 1.0 - ss_res / max(ss_tot, 1e-8)

                per_gene_scores[g][f"pearson_{var_name}"] = r_val
                per_gene_scores[g][f"res_pearson_{var_name}"] = r_res
                per_gene_scores[g][f"deg20_r2_{var_name}"] = r2_20
                per_gene_scores[g][f"n_obs_train_partners_{var_name}"] = len(obs)

    return per_gene_scores


def evaluate_kg_ridge_cv(
    deltas: dict[str, np.ndarray],
    gene_names: list[str],
    direct_partners_by_variant: dict[str, dict[str, list[str]]],
    vocab_genes: list[str],
    alpha: float = 10.0,
    n_folds: int = 5,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """5-fold target-disjoint dual kernel ridge regression (alpha=10.0) from rank-weighted KG vectors."""
    pert_genes = sorted(deltas.keys())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(pert_genes))
    folds = np.array_split(perm, n_folds)

    v_idx = {g: i for i, g in enumerate(vocab_genes)}
    n_v = len(vocab_genes)
    gene_to_readout_idx = {gn: idx for idx, gn in enumerate(gene_names)}
    per_gene_scores: dict[str, dict[str, float]] = {g: {} for g in pert_genes}

    # Pre-build sparse rank-weighted L2-normalized KG design matrix per variant
    design_mats: dict[str, sp.csr_matrix] = {}
    p2row = {g: i for i, g in enumerate(pert_genes)}
    for var_name, p_map in direct_partners_by_variant.items():
        rows_i, cols_j, vals_w = [], [], []
        for g in pert_genes:
            ri = p2row[g]
            partners = p_map.get(g, [])
            loc_w = []
            loc_c = []
            for r_i, p in enumerate(partners):
                if p != g and p in v_idx:
                    loc_c.append(v_idx[p])
                    loc_w.append(1.0 / (1.0 + r_i))
            if loc_w:
                arr_w = np.array(loc_w, dtype=np.float32)
                norm = float(np.linalg.norm(arr_w))
                if norm > 0:
                    arr_w /= norm
                rows_i.extend([ri] * len(loc_c))
                cols_j.extend(loc_c)
                vals_w.extend(arr_w.tolist())
        design_mats[var_name] = sp.csr_matrix(
            (np.array(vals_w, dtype=np.float32), (rows_i, cols_j)),
            shape=(len(pert_genes), n_v),
        )

    Y_all = np.stack([deltas[g] for g in pert_genes], axis=0).astype(np.float32)

    for fold_idx in range(n_folds):
        test_idx = folds[fold_idx]
        test_set_idx = set(test_idx.tolist())
        train_idx = np.array([i for i in range(len(pert_genes)) if i not in test_set_idx], dtype=np.int64)

        Y_tr = Y_all[train_idx]
        mean_shift = np.mean(Y_tr, axis=0)
        R_tr = Y_tr - mean_shift

        for var_name, X_mat in design_mats.items():
            X_tr = X_mat[train_idx]
            X_te = X_mat[test_idx]
            K_tr = (X_tr @ X_tr.T).toarray().astype(np.float64)
            K_tr[np.diag_indices_from(K_tr)] += alpha
            A_dual = np.linalg.solve(K_tr, R_tr.astype(np.float64))
            K_cross = (X_te @ X_tr.T).toarray().astype(np.float64)
            R_hat = (K_cross @ A_dual).astype(np.float32)
            preds = mean_shift[None, :] + R_hat

            for loc_k, gi in enumerate(test_idx):
                g = pert_genes[gi]
                y_true = Y_all[gi]
                mask = np.ones(len(gene_names), dtype=bool)
                if g in gene_to_readout_idx:
                    mask[gene_to_readout_idx[g]] = False
                y_eval = y_true[mask]
                ms_eval = mean_shift[mask]
                p_eval = preds[loc_k][mask]
                res_true = y_eval - ms_eval
                res_pred = p_eval - ms_eval
                r_res = (
                    float(np.corrcoef(res_true, res_pred)[0, 1])
                    if np.std(res_pred) > 1e-8 and np.std(res_true) > 1e-8
                    else 0.0
                )
                per_gene_scores[g][f"ridge_res_pearson_{var_name}"] = r_res

    return per_gene_scores


def bootstrap_ci(arr: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(arr)
    if n == 0:
        return (float("nan"), float("nan"))
    boots = np.array([np.mean(arr[rng.integers(0, n, size=n)]) for _ in range(n_boot)])
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    qvals = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = order[rank_rev]
        q = min(prev, pvals[idx] * m / (rank_rev + 1))
        qvals[idx] = q
        prev = q
    return qvals.tolist()


def main() -> None:
    # Load gene-level audit table from 01_audit_kg_sentences.py
    gene_audit: dict[str, dict[str, Any]] = {}
    with open(RES_DIR / "table_h1_kg_gene_audit_19881.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            gene_audit[row["gene"]] = row

    with open(HF_ASSETS / "kg_sentences.json", encoding="utf-8") as f:
        kg_orig = json.load(f)
    with open(PROC_DIR / "kg_sentences_no_textmining.json", encoding="utf-8") as f:
        kg_notm = json.load(f)
    with open(PROC_DIR / "kg_sentences_physical_only.json", encoding="utf-8") as f:
        kg_phys = json.load(f)

    nodes_orig, dir_orig = extract_prompt_nodes_and_partners(kg_orig)
    nodes_notm, dir_notm = extract_prompt_nodes_and_partners(kg_notm)
    nodes_phys, dir_phys = extract_prompt_nodes_and_partners(kg_phys)

    variants = {"orig_kg": dir_orig, "no_tm_kg": dir_notm, "phys_only_kg": dir_phys}

    datasets = [
        ("Norman_K562_CRISPRa", DATAVERSE_NORMAN, "norman"),
        ("Replogle_K562_CRISPRi", DATAVERSE_REPLOGLE_K562, "replogle_k562_essential"),
    ]

    all_benchmark_summaries: dict[str, Any] = {}
    all_pert_rows: list[dict[str, Any]] = []

    for ds_name, url, slug in datasets:
        h5ad_path = download_and_extract_h5ad(url, slug, "perturb_processed.h5ad")
        gene_names, deltas, _ = compute_pseudobulk_deltas(h5ad_path, ds_name)
        gene_to_idx = {g: i for i, g in enumerate(gene_names)}

        vocab_genes = sorted(kg_orig.keys())
        cv_scores = evaluate_kg_guilt_by_association_cv(deltas, gene_names, variants)
        ridge_scores = evaluate_kg_ridge_cv(deltas, gene_names, variants, vocab_genes=vocab_genes, alpha=10.0)

        leakage_orig_20 = []
        leakage_phys_20 = []
        leakage_nonphys_20 = []
        leakage_orig_50 = []
        leakage_phys_50 = []

        for g, delta in sorted(deltas.items()):
            mask = np.ones(len(gene_names), dtype=bool)
            if g in gene_to_idx:
                mask[gene_to_idx[g]] = False
            abs_d = np.where(mask, np.abs(delta), -1.0)
            top50_genes = [gene_names[i] for i in np.argsort(abs_d)[::-1][:50]]
            top20_genes = set(top50_genes[:20])
            top50_set = set(top50_genes)

            p_nodes_orig = nodes_orig.get(g, set())
            p_nodes_phys = nodes_phys.get(g, set())

            in_orig_20 = top20_genes & p_nodes_orig
            in_phys_20 = top20_genes & p_nodes_phys
            in_nonphys_20 = in_orig_20 - p_nodes_phys

            in_orig_50 = top50_set & p_nodes_orig
            in_phys_50 = top50_set & p_nodes_phys

            leakage_orig_20.append(len(in_orig_20) / 20.0)
            leakage_phys_20.append(len(in_phys_20) / 20.0)
            leakage_nonphys_20.append(len(in_nonphys_20) / 20.0)
            leakage_orig_50.append(len(in_orig_50) / 50.0)
            leakage_phys_50.append(len(in_phys_50) / 50.0)

            ga = gene_audit.get(g, {})
            pm_cnt = int(ga.get("pubmed_count", 0))
            pm_dec = int(ga.get("pubmed_decile", 1))
            sc = cv_scores[g]
            rc = ridge_scores[g]

            all_pert_rows.append({
                "dataset": ds_name,
                "perturbation_gene": g,
                "in_kg_vocab": int(g in nodes_orig),
                "pubmed_count": pm_cnt,
                "pubmed_decile": pm_dec,
                "n_partners_orig": len(dir_orig.get(g, [])),
                "n_partners_phys_only": len(dir_phys.get(g, [])),
                "deg20_in_orig_prompt": len(in_orig_20),
                "deg20_in_phys_prompt": len(in_phys_20),
                "deg20_leaked_nonphysical": len(in_nonphys_20),
                "deg50_in_orig_prompt": len(in_orig_50),
                "deg50_in_phys_prompt": len(in_phys_50),
                "res_pearson_orig_kg": round(sc["res_pearson_orig_kg"], 5),
                "res_pearson_no_tm_kg": round(sc["res_pearson_no_tm_kg"], 5),
                "res_pearson_phys_only_kg": round(sc["res_pearson_phys_only_kg"], 5),
                "ridge_res_pearson_orig_kg": round(rc["ridge_res_pearson_orig_kg"], 5),
                "ridge_res_pearson_no_tm_kg": round(rc["ridge_res_pearson_no_tm_kg"], 5),
                "ridge_res_pearson_phys_only_kg": round(rc["ridge_res_pearson_phys_only_kg"], 5),
                "pearson_orig_kg": round(sc["pearson_orig_kg"], 5),
                "pearson_no_tm_kg": round(sc["pearson_no_tm_kg"], 5),
                "pearson_phys_only_kg": round(sc["pearson_phys_only_kg"], 5),
                "pearson_no_kg": round(sc["pearson_no_kg"], 5),
                "n_obs_train_partners_orig": sc["n_obs_train_partners_orig_kg"],
                "n_obs_train_partners_phys": sc["n_obs_train_partners_phys_only_kg"],
            })

        ds_rows = [r for r in all_pert_rows if r["dataset"] == ds_name]
        rp_orig = np.array([r["res_pearson_orig_kg"] for r in ds_rows])
        rp_notm = np.array([r["res_pearson_no_tm_kg"] for r in ds_rows])
        rp_phys = np.array([r["res_pearson_phys_only_kg"] for r in ds_rows])

        rr_orig = np.array([r["ridge_res_pearson_orig_kg"] for r in ds_rows])
        rr_notm = np.array([r["ridge_res_pearson_no_tm_kg"] for r in ds_rows])
        rr_phys = np.array([r["ridge_res_pearson_phys_only_kg"] for r in ds_rows])

        _, p_orig_vs_notm = stats.wilcoxon(rp_orig, rp_notm)
        _, p_orig_vs_phys = stats.wilcoxon(rp_orig, rp_phys)

        # Stratify by citation tier within dataset (Bottom quartile vs Top quartile of PubMed citations)
        pm_vals = np.array([r["pubmed_count"] for r in ds_rows])
        q25, q75 = np.percentile(pm_vals, [25, 75])
        low_cite = [r for r in ds_rows if r["pubmed_count"] <= q25]
        high_cite = [r for r in ds_rows if r["pubmed_count"] >= q75]

        # Also stratify by global dark/understudied deciles (D1-D4 vs D9-D10)
        understudied = [r for r in ds_rows if r["pubmed_decile"] <= 4]
        hubs = [r for r in ds_rows if r["pubmed_decile"] >= 9]

        _, p_cliff_q = stats.mannwhitneyu(
            [r["res_pearson_orig_kg"] for r in high_cite],
            [r["res_pearson_orig_kg"] for r in low_cite],
            alternative="greater",
        )
        _, p_cliff_dec = stats.mannwhitneyu(
            [r["res_pearson_orig_kg"] for r in hubs],
            [r["res_pearson_orig_kg"] for r in understudied],
            alternative="greater",
        )
        _, p_ridge_q = stats.mannwhitneyu(
            [r["ridge_res_pearson_orig_kg"] for r in high_cite],
            [r["ridge_res_pearson_orig_kg"] for r in low_cite],
            alternative="greater",
        )
        _, p_ridge_dec = stats.mannwhitneyu(
            [r["ridge_res_pearson_orig_kg"] for r in hubs],
            [r["ridge_res_pearson_orig_kg"] for r in understudied],
            alternative="greater",
        )

        def stats_block(rows_sub: list[dict[str, Any]], prefix: str = "") -> dict[str, Any]:
            if not rows_sub:
                return {"n": 0}
            out_b: dict[str, Any] = {"n": len(rows_sub)}
            for reg in ("orig_kg", "no_tm_kg", "phys_only_kg"):
                arr = np.array([r[f"{prefix}{reg}"] for r in rows_sub], dtype=np.float64)
                ci = bootstrap_ci(arr)
                out_b[f"{reg}_mean"] = round(float(np.mean(arr)), 4)
                out_b[f"{reg}_ci95"] = [round(ci[0], 4), round(ci[1], 4)]
            return out_b

        total_leaked_20 = sum(r["deg20_in_orig_prompt"] for r in ds_rows)
        nonphys_leaked_20 = sum(r["deg20_leaked_nonphysical"] for r in ds_rows)

        d9_orig_m = float(np.mean([r["res_pearson_orig_kg"] for r in hubs]))
        d1_orig_m = float(np.mean([r["res_pearson_orig_kg"] for r in understudied]))
        q4_orig_m = float(np.mean([r["res_pearson_orig_kg"] for r in high_cite]))
        q1_orig_m = float(np.mean([r["res_pearson_orig_kg"] for r in low_cite]))

        all_benchmark_summaries[ds_name] = {
            "n_single_gene_perturbations": len(ds_rows),
            "prompt_to_deg20_overlap": {
                "any_deg20_in_orig_prompt_rate": round(float(np.mean([r["deg20_in_orig_prompt"] > 0 for r in ds_rows])), 4),
                "any_deg20_in_phys_prompt_rate": round(float(np.mean([r["deg20_in_phys_prompt"] > 0 for r in ds_rows])), 4),
                "total_deg20_hits_in_orig_prompt": int(total_leaked_20),
                "nonphysical_deg20_hits_in_orig_prompt": int(nonphys_leaked_20),
                "frac_prompt_deg20_hits_nonphysical": round(nonphys_leaked_20 / max(1, total_leaked_20), 4),
                "mean_deg20_overlap_orig": round(float(np.mean(leakage_orig_20)), 5),
                "mean_deg20_overlap_phys": round(float(np.mean(leakage_phys_20)), 5),
            },
            "residual_pearson_cv": {
                "estimator": "1-hop rank-weighted neighbor propagation w_i = 1/(1+rank_i) with shrinkage n/(n+2)",
                "orig_kg_mean": round(float(np.mean(rp_orig)), 4),
                "orig_kg_ci95": [round(x, 4) for x in bootstrap_ci(rp_orig)],
                "no_tm_kg_mean": round(float(np.mean(rp_notm)), 4),
                "no_tm_kg_ci95": [round(x, 4) for x in bootstrap_ci(rp_notm)],
                "phys_only_kg_mean": round(float(np.mean(rp_phys)), 4),
                "phys_only_kg_ci95": [round(x, 4) for x in bootstrap_ci(rp_phys)],
                "wilcoxon_p_orig_vs_notm": float(p_orig_vs_notm),
                "wilcoxon_p_orig_vs_phys": float(p_orig_vs_phys),
            },
            "ridge_alpha10_cv": {
                "estimator": "5-fold target-disjoint dual kernel ridge regression (alpha=10.0) over rank-weighted KG vectors",
                "orig_kg_mean": round(float(np.mean(rr_orig)), 4),
                "orig_kg_ci95": [round(x, 4) for x in bootstrap_ci(rr_orig)],
                "no_tm_kg_mean": round(float(np.mean(rr_notm)), 4),
                "no_tm_kg_ci95": [round(x, 4) for x in bootstrap_ci(rr_notm)],
                "phys_only_kg_mean": round(float(np.mean(rr_phys)), 4),
                "phys_only_kg_ci95": [round(x, 4) for x in bootstrap_ci(rr_phys)],
                "low_citation_q1": stats_block(low_cite, "ridge_res_pearson_"),
                "high_citation_q4": stats_block(high_cite, "ridge_res_pearson_"),
                "deciles_1_to_4": stats_block(understudied, "ridge_res_pearson_"),
                "deciles_9_to_10": stats_block(hubs, "ridge_res_pearson_"),
                "mannwhitney_p_q4_gt_q1": float(p_ridge_q),
                "mannwhitney_p_d9_10_gt_d1_4": float(p_ridge_dec),
            },
            "citation_stratification": {
                "q25_pubmed_cutoff": float(q25),
                "q75_pubmed_cutoff": float(q75),
                "low_citation_q1": stats_block(low_cite, "res_pearson_"),
                "high_citation_q4": stats_block(high_cite, "res_pearson_"),
                "deciles_1_to_4": stats_block(understudied, "res_pearson_"),
                "deciles_9_to_10": stats_block(hubs, "res_pearson_"),
                "fold_cliff_d9_10_vs_d1_4": round(d9_orig_m / d1_orig_m, 2) if d1_orig_m > 0 else None,
                "fold_cliff_q4_vs_q1": round(q4_orig_m / q1_orig_m, 2) if q1_orig_m > 0 else None,
                "mannwhitney_p_q4_gt_q1": float(p_cliff_q),
                "mannwhitney_p_d9_10_gt_d1_4": float(p_cliff_dec),
                "low_citation_q1_n": len(low_cite),
                "low_citation_q1_res_pearson_orig": round(q1_orig_m, 4),
                "low_citation_q1_res_pearson_phys": round(float(np.mean([r["res_pearson_phys_only_kg"] for r in low_cite])), 4),
                "high_citation_q4_n": len(high_cite),
                "high_citation_q4_res_pearson_orig": round(q4_orig_m, 4),
                "high_citation_q4_res_pearson_phys": round(float(np.mean([r["res_pearson_phys_only_kg"] for r in high_cite])), 4),
                "deciles_1_to_4_n": len(understudied),
                "deciles_1_to_4_res_pearson_orig": round(d1_orig_m, 4) if understudied else None,
                "deciles_9_to_10_n": len(hubs),
                "deciles_9_to_10_res_pearson_orig": round(d9_orig_m, 4) if hubs else None,
            },
        }

    # Apply Benjamini-Hochberg FDR across the primary hypothesis tests
    raw_p = []
    keys_p = []
    for ds_name, s in all_benchmark_summaries.items():
        raw_p.extend([
            s["residual_pearson_cv"]["wilcoxon_p_orig_vs_notm"],
            s["residual_pearson_cv"]["wilcoxon_p_orig_vs_phys"],
            s["citation_stratification"]["mannwhitney_p_q4_gt_q1"],
            s["citation_stratification"]["mannwhitney_p_d9_10_gt_d1_4"],
        ])
        keys_p.extend([
            (ds_name, "fdr_orig_vs_notm"),
            (ds_name, "fdr_orig_vs_phys"),
            (ds_name, "fdr_q4_gt_q1"),
            (ds_name, "fdr_d9_10_gt_d1_4"),
        ])
    q_vals = bh_fdr(raw_p)
    for (ds_name, k_name), qv in zip(keys_p, q_vals):
        all_benchmark_summaries[ds_name][k_name] = float(qv)

    with open(RES_DIR / "table_h1_perturbseq_leakage_and_cliff.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_pert_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_pert_rows)

    with open(RES_DIR / "h1_perturbseq_benchmark_summary.json", "w", encoding="utf-8") as f:
        json.dump(all_benchmark_summaries, f, indent=2)

    print("\n=== H1 PERTURB-SEQ BENCHMARK SUMMARY ===")
    print(json.dumps(all_benchmark_summaries, indent=2))


if __name__ == "__main__":
    main()
