"""Execute the full 4-way factorial ablation across all 13 benchmark splits (OOF CV + zero control leakage)."""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features_and_priors import EmpiricalPriorBank, build_coexpression_graph_train_only
from metrics_and_stats import (
    bootstrap_ci,
    evaluate_condition_predictions,
    exact_shapley_attribution,
    paired_wilcoxon_bh,
    type2_anova_eta2,
)
from models_and_losses import (
    FeedforwardMLPModel,
    GEARSDualGraphModel,
    RhaisterPlusCholeskyIRLS,
    TxPertGATv2Model,
    asymmetric_mse_loss,
    scipy_csr_to_torch_coo,
)

ROOT = Path(__file__).resolve().parents[3]
PAPER_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PAPER_DIR / "data"
RESULTS_DIR = PAPER_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 20261202
ARCHITECTURES = ("Rhaister+", "MLP", "GATv2", "GEARS")
OBJECTIVES = ("direct", "residual")
ALPHAS = (1.0, 5.0, 20.0, 50.0)

# Datasets tested across BOTH Filtered & Unfiltered Training (H2) vs Official Table A.2 only
H2_DATASETS = {"dong_pbmc", "replogle_k562", "sciplex3"}
OFFICIAL_A2_QC = {
    "dong_pbmc": "filtered",
    "replogle_k562": "filtered",
    "kang_pbmc": "unfiltered",
    "norman_crispra": "unfiltered",
    "sciplex3": "unfiltered",
}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def sparsify_top_k_per_row(csr: sp.csr_matrix, k: int = 8) -> sp.csr_matrix:
    csr = csr.tocsr()
    rows, cols, vals = [], [], []
    for i in range(csr.shape[0]):
        s, e = csr.indptr[i], csr.indptr[i + 1]
        if e == s:
            continue
        c_idx = csr.indices[s:e]
        v_arr = csr.data[s:e]
        if len(v_arr) > k:
            top = np.argpartition(v_arr, -k)[-k:]
            c_idx = c_idx[top]
            v_arr = v_arr[top]
        rows.extend([i] * len(c_idx))
        cols.extend(c_idx.tolist())
        vals.extend(v_arr.tolist())
    return sp.coo_matrix((vals, (rows, cols)), shape=csr.shape, dtype=np.float32).tocsr()


def instantiate_neural_model(
    arch: str,
    objective: str,
    n_genes: int,
    d_pert: int,
    kg_gene_emb_t: torch.Tensor,
    edge_src: torch.Tensor,
    edge_dst: torch.Tensor,
    edge_w: torch.Tensor,
    go_prop_t: torch.Tensor,
    coexpr_prop_t: torch.Tensor,
    device: torch.device,
) -> nn.Module:
    if arch == "MLP":
        model = FeedforwardMLPModel(n_genes, d_pert, objective=objective, hidden=256)
    elif arch == "GATv2":
        model = TxPertGATv2Model(
            n_genes,
            d_pert,
            gene_node_init=kg_gene_emb_t,
            edge_src=edge_src,
            edge_dst=edge_dst,
            edge_w=edge_w,
            objective=objective,
            d_latent=48,
        )
    elif arch == "GEARS":
        model = GEARSDualGraphModel(
            n_genes,
            d_pert,
            go_prop_emb=go_prop_t,
            coexpr_prop_emb=coexpr_prop_t,
            objective=objective,
            d_latent=48,
        )
    else:
        raise ValueError(f"Unknown neural architecture: {arch}")
    return model.to(device)


def train_and_predict_neural(
    model: nn.Module,
    arch: str,
    objective: str,
    alpha: float,
    train_x: torch.Tensor,
    train_base: torch.Tensor,
    train_y: torch.Tensor,
    train_v: torch.Tensor,
    train_tmask: torch.Tensor | None,
    val_x: torch.Tensor,
    val_base: torch.Tensor,
    val_y: torch.Tensor,
    val_v: torch.Tensor,
    val_tmask: torch.Tensor | None,
    test_x: torch.Tensor,
    test_base: torch.Tensor,
    test_v: torch.Tensor,
    test_tmask: torch.Tensor | None,
    n_epochs: int = 26,
    batch_size: int = 128,
    check_nonzero_grad: bool = False,
) -> tuple[np.ndarray, float]:
    """Train neural baseline under Eq. M.10 asymmetric MSE with gradient verification."""
    lr = 1.5e-3
    wd = 1e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=lr * 0.1)

    n_train = train_x.shape[0]
    eff_bs = 384 if n_train > 3000 else (256 if n_train > 1500 else batch_size)
    best_val_loss = float("inf")
    best_state = None
    uses_tmask = arch in {"GATv2", "GEARS"} and train_tmask is not None

    ref_anchor_train = train_x if objective == "direct" else train_base
    true_delta_train = train_y - ref_anchor_train

    ref_anchor_val = val_x if objective == "direct" else val_base
    true_delta_val = val_y - ref_anchor_val

    first_grad_norm = 0.0
    for epoch in range(n_epochs):
        model.train()
        perm = torch.randperm(n_train, device=train_x.device)
        for b_i, start in enumerate(range(0, n_train, eff_bs)):
            idx = perm[start : start + eff_bs]
            opt.zero_grad(set_to_none=True)
            if uses_tmask:
                pred_y = model(train_x[idx], train_base[idx], train_v[idx], train_tmask[idx])
            else:
                pred_y = model(train_x[idx], train_base[idx], train_v[idx])
            pred_delta = pred_y - ref_anchor_train[idx]
            loss = asymmetric_mse_loss(pred_delta, true_delta_train[idx], alpha=alpha)
            loss.backward()
            if epoch == 0 and b_i == 0:
                total_sq = sum(float(p.grad.detach().pow(2).sum().item()) for p in model.parameters() if p.grad is not None)
                first_grad_norm = float(np.sqrt(total_sq))
                if check_nonzero_grad and first_grad_norm <= 1e-5:
                    raise RuntimeError(f"Dead gradient detected in {arch} ({objective}, alpha={alpha}): ||grad||={first_grad_norm}")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if (epoch + 1) in {8, 16, n_epochs}:
            model.eval()
            with torch.no_grad():
                if len(val_x) > 0:
                    if uses_tmask and val_tmask is not None:
                        vy_hat = model(val_x, val_base, val_v, val_tmask)
                    else:
                        vy_hat = model(val_x, val_base, val_v)
                    v_loss = float(asymmetric_mse_loss(vy_hat - ref_anchor_val, true_delta_val, alpha=alpha).item())
                    if v_loss < best_val_loss:
                        best_val_loss = v_loss
                        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        if uses_tmask and test_tmask is not None:
            test_pred = model(test_x, test_base, test_v, test_tmask)
        else:
            test_pred = model(test_x, test_base, test_v)
    return test_pred.detach().cpu().numpy().astype(np.float32), first_grad_norm


def evaluate_against_halves(
    y_pred: np.ndarray,
    y_half_a: np.ndarray,
    y_half_b: np.ndarray,
    x_ctrl_test: np.ndarray,
    top20_idx: np.ndarray,
    top100_idx: np.ndarray,
    sig_mask: np.ndarray,
) -> dict[str, float]:
    """Symmetric half-split evaluation matching empirical UB variance and using disjoint x_ctrl_test."""
    ma = evaluate_condition_predictions(y_pred, y_half_a, x_ctrl_test, top20_idx, top100_idx, sig_mask)
    mb = evaluate_condition_predictions(y_pred, y_half_b, x_ctrl_test, top20_idx, top100_idx, sig_mask)
    out = {}
    for k in ma:
        vals = [v for v in (ma[k], mb[k]) if not np.isnan(v)]
        out[k] = float(np.mean(vals)) if vals else np.nan
    return out


def filter_train_val_indices(
    base_train_idx: np.ndarray,
    base_val_idx: np.ndarray,
    df_cond: pd.DataFrame,
    train_qc: str,
) -> tuple[np.ndarray, np.ndarray]:
    if train_qc != "filtered":
        return base_train_idx, base_val_idx
    filt_mask_tr = df_cond.iloc[base_train_idx]["passes_qc_filter"].to_numpy(dtype=bool)
    filt_mask_va = df_cond.iloc[base_val_idx]["passes_qc_filter"].to_numpy(dtype=bool)
    train_idx = base_train_idx[filt_mask_tr]
    val_idx = base_val_idx[filt_mask_va]
    if len(train_idx) < 6:
        w_tr = df_cond.iloc[base_train_idx]["wilcoxon_score"].to_numpy()
        top_tr = np.argsort(w_tr)[::-1][: max(6, len(base_train_idx) // 3)]
        train_idx = base_train_idx[np.sort(top_tr)]
    if len(val_idx) < 2 and len(base_val_idx) > 0:
        w_va = df_cond.iloc[base_val_idx]["wilcoxon_score"].to_numpy()
        val_idx = base_val_idx[np.argsort(w_va)[::-1][: max(2, len(base_val_idx) // 2)]]
    return train_idx, val_idx


def run_single_fold(
    split_name: str,
    fold_id: int,
    regime: str,
    train_qc: str,
    base_train_idx: np.ndarray,
    base_val_idx: np.ndarray,
    test_idx: np.ndarray,
    arrays: dict,
    df_cond: pd.DataFrame,
    constituent_lists: list[list[str]],
    device: torch.device,
    verify_mlp_direct: bool = False,
) -> dict[tuple[str, str, float], np.ndarray]:
    y_means = arrays["y_means"]
    x_means_train = arrays["x_means_train"]
    x_means_test = arrays["x_means_test"]
    pb_x = arrays["pb_x"]
    pb_y = arrays["pb_y"]
    pb_cond_idx = arrays["pb_cond_idx"]
    pert_features = arrays["pert_features"]
    target_masks = arrays["target_masks"]
    go_adj = arrays["go_adj"]
    go_gene_emb = arrays["go_gene_emb"]
    kg_gene_emb_t = arrays["kg_gene_emb_t"]
    edge_src = arrays["edge_src"]
    edge_dst = arrays["edge_dst"]
    edge_w = arrays["edge_w"]
    go_prop_t = arrays["go_prop_t"]
    n_cond, n_genes = y_means.shape
    d_pert = pert_features.shape[1]

    train_idx, val_idx = filter_train_val_indices(base_train_idx, base_val_idx, df_cond, train_qc)

    # Fit Δ̄ strictly using training conditions & disjoint x_means_train controls!
    prior_bank = EmpiricalPriorBank().fit(
        train_contexts=df_cond.iloc[train_idx]["context"].tolist(),
        train_perts=df_cond.iloc[train_idx]["pert"].tolist(),
        train_deltas=y_means[train_idx] - x_means_train[train_idx],
        train_constituent_genes=[constituent_lists[i] for i in train_idx],
    )
    prior_deltas = np.stack(
        [
            prior_bank.get_prior(
                df_cond.iat[i, df_cond.columns.get_loc("context")],
                df_cond.iat[i, df_cond.columns.get_loc("pert")],
                regime=regime,
                constituent_genes=constituent_lists[i],
            )
            for i in range(n_cond)
        ],
        axis=0,
    )

    pb_in_train = np.isin(pb_cond_idx, train_idx)
    coexpr_adj = build_coexpression_graph_train_only(pb_x[pb_in_train][:180], top_k=15, min_abs_r=0.4)
    # Strictly GO-only embedding propagation for GEARS-lite (zero STRING leakage!)
    coexpr_prop_t = torch.from_numpy((coexpr_adj @ go_gene_emb).astype(np.float32)).to(device)

    tr_pb_x = pb_x[pb_in_train]
    tr_pb_y = pb_y[pb_in_train]
    tr_pb_c = pb_cond_idx[pb_in_train]
    tr_pb_base = np.maximum(0.0, tr_pb_x + prior_deltas[tr_pb_c]).astype(np.float32)
    tr_pb_v = pert_features[tr_pb_c]

    val_x_np = x_means_train[val_idx]
    val_base_np = np.maximum(0.0, val_x_np + prior_deltas[val_idx]).astype(np.float32)
    val_y_np = y_means[val_idx]
    val_v_np = pert_features[val_idx]

    # Feed independent train-pool controls at inference (preventing Csendes et al. 2025 RTM denoising leak),
    # then project predicted shift (yp - test_in_x) onto disjoint evaluation reference x_means_test!
    test_in_x_np = x_means_train[test_idx]
    test_in_base_np = np.maximum(0.0, test_in_x_np + prior_deltas[test_idx]).astype(np.float32)
    test_ref_x_np = x_means_test[test_idx]
    test_v_np = pert_features[test_idx]

    train_x_t = torch.from_numpy(tr_pb_x).to(device)
    train_base_t = torch.from_numpy(tr_pb_base).to(device)
    train_y_t = torch.from_numpy(tr_pb_y).to(device)
    train_v_t = torch.from_numpy(tr_pb_v).to(device)
    train_tm_t = torch.from_numpy(target_masks[tr_pb_c]).to(device) if target_masks is not None else None

    val_x_t = torch.from_numpy(val_x_np).to(device)
    val_base_t = torch.from_numpy(val_base_np).to(device)
    val_y_t = torch.from_numpy(val_y_np).to(device)
    val_v_t = torch.from_numpy(val_v_np).to(device)
    val_tm_t = torch.from_numpy(target_masks[val_idx]).to(device) if target_masks is not None else None

    test_x_t = torch.from_numpy(test_in_x_np).to(device)
    test_base_t = torch.from_numpy(test_in_base_np).to(device)
    test_v_t = torch.from_numpy(test_v_np).to(device)
    test_tm_t = torch.from_numpy(target_masks[test_idx]).to(device) if target_masks is not None else None

    preds_in: dict[tuple[str, str, float], np.ndarray] = {
        ("MeanShift", "residual", 0.0): test_in_base_np,
        ("Control", "direct", 0.0): test_in_x_np,
    }

    # 1. Exact Closed-Form Cholesky Ridge + IRLS Asymmetric Solver (Rhaister+)
    for obj in OBJECTIVES:
        for alpha in ALPHAS:
            rh_seed = SEED + (hash(f"{split_name}|{fold_id}|{train_qc}|Rhaister+|{obj}|{alpha}") % 10000)
            solver = RhaisterPlusCholeskyIRLS(objective=obj, seed=rh_seed)
            y_pred_rh = solver.fit_and_predict(
                train_x=tr_pb_x,
                train_base=tr_pb_base,
                train_y=tr_pb_y,
                train_v=tr_pb_v,
                val_x=val_x_np,
                val_base=val_base_np,
                val_y=val_y_np,
                val_v=val_v_np,
                test_x=test_in_x_np,
                test_base=test_in_base_np,
                test_v=test_v_np,
                alpha=alpha,
                device=device,
            )
            preds_in[("Rhaister+", obj, alpha)] = y_pred_rh

    # 2. Compact Neural Architectures (MLP, GATv2-lite, GEARS-lite)
    mlp_dir_preds: dict[float, np.ndarray] = {}
    for arch in ("MLP", "GATv2", "GEARS"):
        for obj in OBJECTIVES:
            for alpha in ALPHAS:
                cfg_seed = SEED + (hash(f"{split_name}|{fold_id}|{train_qc}|{arch}|{obj}|{alpha}") % 10000)
                set_seed(cfg_seed)
                model = instantiate_neural_model(
                    arch=arch,
                    objective=obj,
                    n_genes=n_genes,
                    d_pert=d_pert,
                    kg_gene_emb_t=kg_gene_emb_t,
                    edge_src=edge_src,
                    edge_dst=edge_dst,
                    edge_w=edge_w,
                    go_prop_t=go_prop_t,
                    coexpr_prop_t=coexpr_prop_t,
                    device=device,
                )
                y_pred_test, gnorm = train_and_predict_neural(
                    model=model,
                    arch=arch,
                    objective=obj,
                    alpha=alpha,
                    train_x=train_x_t,
                    train_base=train_base_t,
                    train_y=train_y_t,
                    train_v=train_v_t,
                    train_tmask=train_tm_t,
                    val_x=val_x_t,
                    val_base=val_base_t,
                    val_y=val_y_t,
                    val_v=val_v_t,
                    val_tmask=val_tm_t,
                    test_x=test_x_t,
                    test_base=test_base_t,
                    test_v=test_v_t,
                    test_tmask=test_tm_t,
                    check_nonzero_grad=True,
                )
                preds_in[(arch, obj, alpha)] = y_pred_test
                if verify_mlp_direct and arch == "MLP" and obj == "direct":
                    mlp_dir_preds[alpha] = y_pred_test
                del model

    if verify_mlp_direct and 1.0 in mlp_dir_preds and 50.0 in mlp_dir_preds:
        max_diff = float(np.max(np.abs(mlp_dir_preds[1.0] - mlp_dir_preds[50.0])))
        assert max_diff > 1e-3, f"MLP Direct alpha=1 vs 50 collapsed identically! max_diff={max_diff}"
        print(f"  [GRAD CHECK PASS] {split_name} fold={fold_id}: MLP Direct max|a1 - a50| = {max_diff:.4f}", flush=True)

    preds_by_config = {
        k: np.maximum(0.0, test_ref_x_np + (yp_in - test_in_x_np)).astype(np.float32)
        for k, yp_in in preds_in.items()
    }
    return preds_by_config


def run_dataset_benchmark(dataset_name: str, device: torch.device) -> tuple[list[dict], list[dict]]:
    npz_path = DATA_DIR / f"{dataset_name}_curated.npz"
    ckpt_cond = RESULTS_DIR / f"partial_{dataset_name}_cond.csv"
    ckpt_sum = RESULTS_DIR / f"partial_{dataset_name}_sum.csv"
    if ckpt_cond.exists() and ckpt_sum.exists() and ckpt_sum.stat().st_mtime > npz_path.stat().st_mtime:
        print(f"[SKIP] {dataset_name} up-to-date in results/partial_{dataset_name}_*.csv", flush=True)
        return pd.read_csv(ckpt_cond).to_dict("records"), pd.read_csv(ckpt_sum).to_dict("records")

    t_ds = time.time()
    bundle = np.load(npz_path, allow_pickle=False)
    df_cond = pd.read_csv(DATA_DIR / f"{dataset_name}_conditions.csv")
    splits = json.loads((DATA_DIR / f"{dataset_name}_splits.json").read_text(encoding="utf-8"))
    string_adj = sp.load_npz(DATA_DIR / f"{dataset_name}_string_adj.npz")
    go_adj = sp.load_npz(DATA_DIR / f"{dataset_name}_go_adj.npz")

    y_means = bundle["y_means"]
    y_half_a = bundle["y_half_a"]
    y_half_b = bundle["y_half_b"]
    x_means_train = bundle["x_means_train"]
    x_means_test = bundle["x_means_test"]
    top20_all = bundle["top20_idx"]
    top100_all = bundle["top100_idx"]
    sig_masks = bundle["sig_masks"]

    pb_x_full = bundle["pb_x"]
    pb_y_full = bundle["pb_y"]
    pb_cond_full = bundle["pb_cond_idx"]
    keep_pb_mask = np.zeros(len(pb_cond_full), dtype=bool)
    seen_cnt: dict[int, int] = {}
    for idx_p, c_id in enumerate(pb_cond_full):
        cnt = seen_cnt.get(int(c_id), 0)
        if cnt < 2:
            keep_pb_mask[idx_p] = True
            seen_cnt[int(c_id)] = cnt + 1
    pb_x = pb_x_full[keep_pb_mask].copy()
    pb_y = pb_y_full[keep_pb_mask].copy()
    pb_cond_idx = pb_cond_full[keep_pb_mask].copy()
    del pb_x_full, pb_y_full, pb_cond_full

    pert_features = bundle["pert_features"]
    kg_gene_emb = bundle["gene_emb"]
    go_gene_emb = bundle["go_gene_emb"]
    target_masks = bundle["target_gene_masks"] if "target_gene_masks" in bundle.files else None
    bundle.close()

    comb_graph = sparsify_top_k_per_row((0.6 * string_adj + 0.4 * go_adj).tocsr(), k=8)
    edge_src, edge_dst, edge_w = scipy_csr_to_torch_coo(comb_graph, device)
    kg_gene_emb_t = torch.from_numpy(kg_gene_emb).to(device)
    go_prop_t = torch.from_numpy((go_adj @ go_gene_emb).astype(np.float32)).to(device)

    arrays = {
        "y_means": y_means,
        "y_half_a": y_half_a,
        "y_half_b": y_half_b,
        "x_means_train": x_means_train,
        "x_means_test": x_means_test,
        "pb_x": pb_x,
        "pb_y": pb_y,
        "pb_cond_idx": pb_cond_idx,
        "pert_features": pert_features,
        "target_masks": target_masks,
        "go_adj": go_adj,
        "go_gene_emb": go_gene_emb,
        "kg_gene_emb_t": kg_gene_emb_t,
        "edge_src": edge_src,
        "edge_dst": edge_dst,
        "edge_w": edge_w,
        "go_prop_t": go_prop_t,
    }

    constituent_lists = [
        [g for g in str(s).split("|") if g] if pd.notna(s) and str(s) else []
        for s in df_cond["constituent_genes"].tolist()
    ]

    train_qc_list = ("unfiltered", "filtered") if dataset_name in H2_DATASETS else ("unfiltered",)
    official_qc_tag = OFFICIAL_A2_QC[dataset_name]

    cond_level_rows: list[dict] = []
    setting_summary_rows: list[dict] = []
    did_verify = False

    for split_name, sp_spec in splits.items():
        regime = sp_spec["regime"]
        folds = sp_spec["folds"] if "folds" in sp_spec else [{"train": sp_spec["train"], "val": sp_spec["val"], "test": sp_spec["test"]}]

        for train_qc in train_qc_list:
            t_sp = time.time()
            # Pool out-of-fold condition predictions across all folds of this split
            pooled_preds: dict[tuple[str, str, float], list[np.ndarray]] = {}
            pooled_test_idx: list[np.ndarray] = []

            for f_id, fold in enumerate(folds):
                tr_arr = np.array(fold["train"], dtype=np.int32)
                va_arr = np.array(fold["val"], dtype=np.int32)
                te_arr = np.array(fold["test"], dtype=np.int32)
                if len(te_arr) == 0:
                    continue
                fold_preds = run_single_fold(
                    split_name=split_name,
                    fold_id=f_id,
                    regime=regime,
                    train_qc=train_qc,
                    base_train_idx=tr_arr,
                    base_val_idx=va_arr,
                    test_idx=te_arr,
                    arrays=arrays,
                    df_cond=df_cond,
                    constituent_lists=constituent_lists,
                    device=device,
                    verify_mlp_direct=(not did_verify),
                )
                did_verify = True
                pooled_test_idx.append(te_arr)
                for cfg_k, y_mat in fold_preds.items():
                    pooled_preds.setdefault(cfg_k, []).append(y_mat)

            test_idx_all = np.concatenate(pooled_test_idx)
            for cfg_k, mat_list in pooled_preds.items():
                arch, obj, alpha = cfg_k
                y_pred_mat = np.vstack(mat_list)
                per_cond_metrics = []
                for local_k, c_idx in enumerate(test_idx_all):
                    m_dict = evaluate_against_halves(
                        y_pred=y_pred_mat[local_k],
                        y_half_a=y_half_a[c_idx],
                        y_half_b=y_half_b[c_idx],
                        x_ctrl_test=x_means_test[c_idx],
                        top20_idx=top20_all[c_idx],
                        top100_idx=top100_all[c_idx],
                        sig_mask=sig_masks[c_idx],
                    )
                    c_row = df_cond.iloc[c_idx]
                    ub_p = float(c_row["ub_pearson_delta"])
                    cc_p = float(c_row["cc_pearson_delta"])
                    nr_p = (m_dict["pearson_delta"] - cc_p) / max(ub_p - cc_p, 1e-3)
                    rec = {
                        "dataset": dataset_name,
                        "modality": c_row["modality"],
                        "split": split_name,
                        "regime": regime,
                        "train_qc": train_qc,
                        "cond_idx": int(c_idx),
                        "context": c_row["context"],
                        "pert": c_row["pert"],
                        "wilcoxon_score": float(c_row["wilcoxon_score"]),
                        "passes_qc_filter": bool(c_row["passes_qc_filter"]),
                        "qc_stratum": c_row["qc_stratum"],
                        "architecture": arch,
                        "objective": obj,
                        "alpha": alpha,
                        "ub_pearson_delta": ub_p,
                        "cc_pearson_delta": cc_p,
                        "norm_recovery_pearson": nr_p,
                        **m_dict,
                    }
                    cond_level_rows.append(rec)
                    per_cond_metrics.append(rec)

                df_cfg = pd.DataFrame(per_cond_metrics)
                eval_modes = ("unfiltered", "filtered") if dataset_name in H2_DATASETS else ("unfiltered",)
                for eval_qc in eval_modes:
                    sub_e = df_cfg[df_cfg["passes_qc_filter"]] if eval_qc == "filtered" else df_cfg
                    if len(sub_e) == 0:
                        continue
                    p_mean, p_lo, p_hi = bootstrap_ci(sub_e["pearson_delta"].to_numpy())
                    r2_mean, r2_lo, r2_hi = bootstrap_ci(sub_e["degr2_k20"].to_numpy())
                    ub_m = float(sub_e["ub_pearson_delta"].mean())
                    cc_m = float(sub_e["cc_pearson_delta"].mean())
                    nr_setting = (p_mean - cc_m) / max(ub_m - cc_m, 1e-4)

                    inert_sub = df_cfg[(df_cfg["wilcoxon_score"] < 1.96) & (df_cfg["n_true_sig_degs"] == 0)]
                    fp_inert = float(inert_sub["fp_deg_count_025"].mean()) if len(inert_sub) > 0 else np.nan
                    amp_inert = float(inert_sub["amp_ratio"].mean()) if len(inert_sub) > 0 else np.nan
                    is_official_a2 = (train_qc == official_qc_tag) and (eval_qc == official_qc_tag)

                    setting_summary_rows.append(
                        {
                            "dataset": dataset_name,
                            "modality": df_cfg["modality"].iat[0],
                            "split": split_name,
                            "regime": regime,
                            "train_qc": train_qc,
                            "eval_qc": eval_qc,
                            "official_a2_regime": is_official_a2,
                            "n_test_conds": len(sub_e),
                            "n_inert_conds": len(inert_sub),
                            "architecture": arch,
                            "objective": obj,
                            "alpha": alpha,
                            "pearson_delta": p_mean,
                            "pearson_ci95_low": p_lo,
                            "pearson_ci95_high": p_hi,
                            "norm_recovery_pearson": nr_setting,
                            "degr2_k20": r2_mean,
                            "degr2_k20_ci95_low": r2_lo,
                            "degr2_k20_ci95_high": r2_hi,
                            "degr2_k100": float(sub_e["degr2_k100"].mean()),
                            "de_spearman_lfc": float(sub_e["de_spearman_lfc"].mean()),
                            "roc_auc": float(sub_e["roc_auc"].dropna().mean()) if sub_e["roc_auc"].notna().any() else np.nan,
                            "fp_deg_count_all": float(sub_e["fp_deg_count_025"].mean()),
                            "fp_deg_count_inert": fp_inert,
                            "amp_ratio_inert": amp_inert,
                            "ub_pearson_delta": ub_m,
                            "cc_pearson_delta": cc_m,
                        }
                    )

            off_rows = [s for s in setting_summary_rows if s["split"] == split_name and s["train_qc"] == train_qc and s["eval_qc"] == official_qc_tag]
            best_res = max(s["pearson_delta"] for s in off_rows if s["objective"] == "residual" and s["architecture"] in ARCHITECTURES)
            best_dir = max(s["pearson_delta"] for s in off_rows if s["objective"] == "direct" and s["architecture"] in ARCHITECTURES)
            ms_val = next(s["pearson_delta"] for s in off_rows if s["architecture"] == "MeanShift")
            n_eval_te = next(s["n_test_conds"] for s in off_rows if s["architecture"] == "MeanShift")
            print(
                f"  [{split_name:25s} | tr={train_qc:10s} | ev={official_qc_tag:10s} n={n_eval_te:3d}] "
                f"{time.time()-t_sp:5.1f}s | Direct={best_dir:.3f}, MeanShift={ms_val:.3f}, Residual+α={best_res:.3f}",
                flush=True,
            )

    pd.DataFrame(cond_level_rows).to_csv(ckpt_cond, index=False)
    pd.DataFrame(setting_summary_rows).to_csv(ckpt_sum, index=False)
    gc.collect()
    print(f"[CHECKPOINTED {dataset_name}] Elapsed: {time.time() - t_ds:.1f}s\n", flush=True)
    return cond_level_rows, setting_summary_rows


def compute_anova_shapley_and_wilcoxon(df_cond_all: pd.DataFrame, df_sum_all: pd.DataFrame) -> None:
    # 1. Strictly Non-Pseudoreplicated ANOVA over unique trained models (official Table A.2 regimes, 13 splits x 32 = 416)
    unique_models = df_sum_all[
        df_sum_all["official_a2_regime"] & df_sum_all["architecture"].isin(ARCHITECTURES)
    ].copy()
    unique_models["alpha_str"] = unique_models["alpha"].astype(int).astype(str)

    n_splits = unique_models["split"].nunique()
    assert len(unique_models) == n_splits * 32, f"Expected {n_splits * 32} unique trained models, got {len(unique_models)}"

    anova_within = type2_anova_eta2(
        unique_models,
        response="norm_recovery_pearson",
        factors=["split", "objective", "alpha_str", "architecture"],
        interactions=[("objective", "alpha_str"), ("architecture", "objective"), ("architecture", "alpha_str")],
        block_factor="split",
    )
    anova_within.to_csv(RESULTS_DIR / "factorial_anova_within_split_design_variance.csv", index=False)

    anova_degr2 = type2_anova_eta2(
        unique_models,
        response="degr2_k20",
        factors=["split", "objective", "alpha_str", "architecture"],
        interactions=[("objective", "alpha_str"), ("architecture", "objective"), ("architecture", "alpha_str")],
        block_factor="split",
    )
    anova_degr2.to_csv(RESULTS_DIR / "factorial_anova_within_split_degr2.csv", index=False)

    # 2. Strictly Magic-Free Exact 3-Player Empirical Shapley Attribution over Measured Coalition Cells
    grid = unique_models.groupby(["architecture", "objective", "alpha"])["norm_recovery_pearson"].mean().to_dict()
    best_graph_arch = max(["Rhaister+", "GATv2", "GEARS"], key=lambda a: grid[(a, "residual", 50.0)])

    players_3 = ["Residual_Prior", "Asymmetric_Alpha50", "Domain_Graph_Arch"]

    def v_empirical(coalition: frozenset[str]) -> float:
        obj = "residual" if "Residual_Prior" in coalition else "direct"
        alp = 50.0 if "Asymmetric_Alpha50" in coalition else 1.0
        arch = best_graph_arch if "Domain_Graph_Arch" in coalition else "MLP"
        return float(grid[(arch, obj, alp)])

    shap_3 = exact_shapley_attribution(players_3, v_empirical)
    total_gain = sum(shap_3.values())
    df_shap = pd.DataFrame(
        [
            {
                "component": k,
                "shapley_norm_recovery": v,
                "pct_of_total_gain": 100.0 * v / max(abs(total_gain), 1e-9),
                "best_non_llm_arch": best_graph_arch,
                "v_empty_mlp_direct_a1": v_empirical(frozenset()),
                "v_full_nonllm": v_empirical(frozenset(players_3)),
            }
            for k, v in shap_3.items()
        ]
    )
    df_shap.to_csv(RESULTS_DIR / "shapley_gain_attribution.csv", index=False)

    # 3. H1 Condition-Paired Wilcoxon Tests under Official Table A.2 evaluation regimes
    cond_official = df_cond_all.copy()
    is_off_cond = (
        ((cond_official["dataset"].isin(["dong_pbmc", "replogle_k562"])) & (cond_official["train_qc"] == "filtered") & cond_official["passes_qc_filter"])
        | ((cond_official["dataset"].isin(["kang_pbmc", "norman_crispra", "sciplex3"])) & (cond_official["train_qc"] == "unfiltered"))
    )
    cond_official = cond_official[is_off_cond].copy()

    wilcox_rows = []
    for arch in ARCHITECTURES:
        sub_res = cond_official[(cond_official["architecture"] == arch) & (cond_official["objective"] == "residual") & (cond_official["alpha"] == 50.0)]
        sub_dir = cond_official[(cond_official["architecture"] == arch) & (cond_official["objective"] == "direct") & (cond_official["alpha"] == 1.0)]
        merged = sub_res.merge(
            sub_dir[["split", "cond_idx", "pearson_delta", "degr2_k20"]],
            on=["split", "cond_idx"],
            suffixes=("_res50", "_dir1"),
        )
        w_df = paired_wilcoxon_bh(merged, "split", "pearson_delta_res50", "pearson_delta_dir1", alternative="two-sided")
        w_df["comparison"] = f"{arch}: Residual(α=50) vs Direct(α=1)"
        wilcox_rows.append(w_df)

        sub_res1 = cond_official[(cond_official["architecture"] == arch) & (cond_official["objective"] == "residual") & (cond_official["alpha"] == 1.0)]
        merged_a = sub_res.merge(
            sub_res1[["split", "cond_idx", "pearson_delta", "degr2_k20"]],
            on=["split", "cond_idx"],
            suffixes=("_a50", "_a1"),
        )
        w_a = paired_wilcoxon_bh(merged_a, "split", "pearson_delta_a50", "pearson_delta_a1", alternative="two-sided")
        w_a["comparison"] = f"{arch}: Residual(α=50) vs Residual(α=1)"
        wilcox_rows.append(w_a)

    pd.concat(wilcox_rows, ignore_index=True).to_csv(RESULTS_DIR / "h1_paired_wilcoxon_bh.csv", index=False)

    # 4. H2 Deduplicated Inert Perturbations (W_c < 1.96 & 0 true q < 0.05 DEGs) Paired Wilcoxon Test
    inert_raw = df_cond_all[
        df_cond_all["dataset"].isin(H2_DATASETS)
        & (df_cond_all["wilcoxon_score"] < 1.96)
        & (df_cond_all["n_true_sig_degs"] == 0)
        & (df_cond_all["architecture"].isin(ARCHITECTURES))
        & (df_cond_all["objective"] == "residual")
        & (df_cond_all["alpha"] == 50.0)
    ].copy()

    # Deduplicate by unique biological (dataset, cond_idx, architecture, train_qc) so zero multi-split double counting!
    inert_dedup = inert_raw.groupby(
        ["dataset", "cond_idx", "architecture", "train_qc"], as_index=False
    )[["fp_deg_count_025", "amp_ratio", "wilcoxon_score", "n_true_sig_degs"]].mean()

    f_tr = inert_dedup[inert_dedup["train_qc"] == "filtered"]
    u_tr = inert_dedup[inert_dedup["train_qc"] == "unfiltered"]
    m_h2 = f_tr.merge(
        u_tr[["dataset", "cond_idx", "architecture", "fp_deg_count_025", "amp_ratio"]],
        on=["dataset", "cond_idx", "architecture"],
        suffixes=("_filt_train", "_unfilt_train"),
    )
    if len(m_h2) > 0:
        w_h2 = paired_wilcoxon_bh(m_h2, "architecture", "fp_deg_count_025_filt_train", "fp_deg_count_025_unfilt_train", alternative="two-sided")
        w_h2.to_csv(RESULTS_DIR / "h2_inert_fp_deg_wilcoxon.csv", index=False)
        amp_h2 = paired_wilcoxon_bh(m_h2, "architecture", "amp_ratio_filt_train", "amp_ratio_unfilt_train", alternative="two-sided")
        amp_h2.to_csv(RESULTS_DIR / "h2_inert_amplitude_wilcoxon.csv", index=False)

    print(f"=== NON-PSEUDOREPLICATED TYPE II ANOVA (N = {len(unique_models)} UNIQUE TRAINED MODELS) ===")
    print(anova_within[["term", "df", "sum_sq", "pct_total_ss", "pct_within_split_ss", "partial_eta_sq", "f_stat", "p_value"]].to_string(index=False))
    print("\n=== MAGIC-FREE 3-PLAYER EMPIRICAL SHAPLEY ATTRIBUTION (13 SPLITS) ===")
    print(df_shap.to_string(index=False))
    if len(m_h2) > 0:
        print("\n=== H2 DEDUPLICATED INERT PERTURBATION FALSE-POSITIVE DEG INFLATION (W < 1.96, 0 DEGs) ===")
        print(w_h2.to_string(index=False))


def main() -> None:
    t0 = time.time()
    torch.set_num_threads(8)
    use_cuda = False
    if torch.cuda.is_available():
        free_b, _ = torch.cuda.mem_get_info(0)
        if free_b > 4.0 * (1024**3):
            use_cuda = True
    device = torch.device("cuda" if use_cuda else "cpu")
    print(f"Running Paper 1 Factorial Benchmark on device: {device}", flush=True)

    all_cond_rows: list[dict] = []
    all_sum_rows: list[dict] = []

    for ds in ["dong_pbmc", "kang_pbmc", "norman_crispra", "replogle_k562", "sciplex3"]:
        c_rows, s_rows = run_dataset_benchmark(ds, device)
        all_cond_rows.extend(c_rows)
        all_sum_rows.extend(s_rows)

    df_cond_all = pd.DataFrame(all_cond_rows)
    df_sum_all = pd.DataFrame(all_sum_rows)

    df_cond_all.to_csv(RESULTS_DIR / "factorial_condition_level_metrics.csv", index=False)
    # Write both exact 13-split file and legacy alias so downstream tools are seamless
    df_sum_all.to_csv(RESULTS_DIR / "factorial_13splits_summary.csv", index=False)
    df_sum_all.to_csv(RESULTS_DIR / "factorial_12splits_summary.csv", index=False)

    compute_anova_shapley_and_wilcoxon(df_cond_all, df_sum_all)
    print(f"\nCompleted full factorial benchmark & attribution in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
