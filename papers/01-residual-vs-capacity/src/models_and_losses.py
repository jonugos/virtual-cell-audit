"""Factorial perturbation architectures (Rhaister+ Cholesky-IRLS, MLP, GATv2-lite, GEARS-lite) & asymmetric α loss (Eq. M.10)."""

from __future__ import annotations

from typing import Literal
import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
import torch
from torch import nn
import torch.nn.functional as F


def soft_nonneg_delta(raw_delta: torch.Tensor, x_base: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """CellGemma Eq. M.9 non-negative exponential bounding so x_base + delta_hat >= 0."""
    base_safe = x_base + eps
    exp_arg = (raw_delta / base_safe).clamp(min=-40.0, max=40.0)
    neg_branch = base_safe * (torch.exp(exp_arg) - 1.0)
    return torch.where(raw_delta > 0.0, raw_delta, neg_branch)


def soft_nonneg_delta_np(raw_delta: np.ndarray, x_base: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """NumPy version of Eq. M.9 exponential clamping for closed-form Rhaister+ solver."""
    base_safe = np.maximum(x_base, 0.0) + eps
    exp_arg = np.clip(raw_delta / base_safe, -40.0, 40.0)
    neg_branch = base_safe * (np.exp(exp_arg) - 1.0)
    return np.where(raw_delta > 0.0, raw_delta, neg_branch).astype(np.float32)


def asymmetric_mse_loss(pred_delta: torch.Tensor, true_delta: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """CellGemma Eq. M.10 asymmetric overprediction shrinkage MSE loss."""
    sq_err = (pred_delta - true_delta) ** 2
    if alpha == 1.0:
        return sq_err.mean()
    over = (pred_delta.abs() > true_delta.abs()).to(pred_delta.dtype)
    weights = 1.0 + (alpha - 1.0) * over
    return (weights * sq_err).mean()


def scipy_csr_to_torch_coo(csr: sp.csr_matrix, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    coo = csr.tocoo()
    src = torch.from_numpy(coo.row.astype(np.int64)).to(device)
    dst = torch.from_numpy(coo.col.astype(np.int64)).to(device)
    val = torch.from_numpy(coo.data.astype(np.float32)).to(device)
    return src, dst, val


class RhaisterPlusCholeskyIRLS:
    """Inductive regularized bilinear Cholesky ridge + damped IRLS asymmetric solver (Rhaister+).

    Step 1: Constructs train-fitted low-rank SVD perturbation and basal cell-state descriptors plus
            bilinear elementwise interactions Z in R^{N x D} (D <= 96).
    Step 2: Solves closed-form SPD Cholesky ridge normal equations (Z^T Z + lambda I) B = Z^T T at alpha=1,
            grid-searching lambda in {1, 10, 50, 200} on validation MSE.
    Step 3: For alpha > 1, runs 6 damped per-gene Cholesky IRLS iterations under exact Eq. M.10 weights
            W_{i,g} = alpha if |delta_hat_{i,g}| > |T_{i,g}| else 1, selecting the best validation iterate.
    """

    def __init__(
        self,
        objective: Literal["direct", "residual"],
        d_pert_svd: int = 44,
        d_base_svd: int = 24,
        d_inter: int = 23,
        seed: int = 20261202,
    ):
        self.objective = objective
        self.d_pert_svd = d_pert_svd
        self.d_base_svd = d_base_svd
        self.d_inter = d_inter
        self.seed = seed

    def _fit_feature_map(self, tr_ref: np.ndarray, tr_v: np.ndarray) -> tuple[callable, int]:
        n_tr = tr_v.shape[0]
        k_p = min(self.d_pert_svd, tr_v.shape[1] - 1 if tr_v.shape[1] > 1 else 1, max(1, n_tr - 2))
        k_b = min(self.d_base_svd, tr_ref.shape[1] - 1 if tr_ref.shape[1] > 1 else 1, max(1, n_tr - 2))
        k_int = min(self.d_inter, k_p, k_b)

        v_mean = tr_v.mean(axis=0, keepdims=True)
        v_std_raw = tr_v.std(axis=0, keepdims=True)
        v_mask = (v_std_raw > 1e-4).astype(np.float32)
        v_std = np.where(v_std_raw > 1e-2, v_std_raw, 1.0).astype(np.float32)
        tr_v_z = ((tr_v - v_mean) / v_std * v_mask).astype(np.float32)

        r_mean = tr_ref.mean(axis=0, keepdims=True)
        r_std_raw = tr_ref.std(axis=0, keepdims=True)
        r_mask = (r_std_raw > 1e-4).astype(np.float32)
        r_std = np.where(r_std_raw > 1e-2, r_std_raw, 1.0).astype(np.float32)
        tr_r_z = ((tr_ref - r_mean) / r_std * r_mask).astype(np.float32)

        svd_p = TruncatedSVD(n_components=k_p, random_state=self.seed).fit(tr_v_z)
        svd_b = TruncatedSVD(n_components=k_b, random_state=self.seed + 1).fit(tr_r_z)

        up_tr = svd_p.transform(tr_v_z)
        ub_tr = svd_b.transform(tr_r_z)
        keep_p = up_tr.std(axis=0) > 1e-2
        if not keep_p.any():
            keep_p[0] = True
        keep_b = ub_tr.std(axis=0) > 1e-2
        if not keep_b.any():
            keep_b[0] = True
        up_scale = np.maximum(up_tr[:, keep_p].std(axis=0, keepdims=True), 1.0).astype(np.float32)
        ub_scale = np.maximum(ub_tr[:, keep_b].std(axis=0, keepdims=True), 1.0).astype(np.float32)

        def transform(ref_mat: np.ndarray, v_mat: np.ndarray) -> np.ndarray:
            vz = ((v_mat - v_mean) / v_std * v_mask).astype(np.float32)
            rz = ((ref_mat - r_mean) / r_std * r_mask).astype(np.float32)
            up = np.clip(svd_p.transform(vz)[:, keep_p] / up_scale, -5.0, 5.0)
            ub = np.clip(svd_b.transform(rz)[:, keep_b] / ub_scale, -5.0, 5.0)
            ki = min(self.d_inter, up.shape[1], ub.shape[1])
            inter = up[:, :ki] * ub[:, :ki]
            ones = np.ones((len(ref_mat), 1), dtype=np.float32)
            return np.hstack([up, ub, inter, ones]).astype(np.float32)

        Z0 = transform(tr_ref, tr_v)
        return transform, Z0.shape[1]

    def fit_and_predict(
        self,
        train_x: np.ndarray,
        train_base: np.ndarray,
        train_y: np.ndarray,
        train_v: np.ndarray,
        val_x: np.ndarray,
        val_base: np.ndarray,
        val_y: np.ndarray,
        val_v: np.ndarray,
        test_x: np.ndarray,
        test_base: np.ndarray,
        test_v: np.ndarray,
        alpha: float,
        device: torch.device,
    ) -> np.ndarray:
        tr_ref = train_x if self.objective == "direct" else train_base
        va_ref = val_x if self.objective == "direct" else val_base
        te_ref = test_x if self.objective == "direct" else test_base

        feat_fn, dim_z = self._fit_feature_map(tr_ref, train_v)
        Z_tr = feat_fn(tr_ref, train_v)
        Z_va = feat_fn(va_ref, val_v) if len(val_x) > 0 else np.zeros((0, dim_z), dtype=np.float32)
        Z_te = feat_fn(te_ref, test_v)

        T_tr = (train_y - tr_ref).astype(np.float32)
        T_va = (val_y - va_ref).astype(np.float32) if len(val_x) > 0 else np.zeros((0, train_y.shape[1]), dtype=np.float32)

        # Closed-form SPD Cholesky ridge grid search for alpha=1 warm start
        ZtZ = (Z_tr.T @ Z_tr).astype(np.float64)
        ZtT = (Z_tr.T @ T_tr).astype(np.float64)
        eye_d = np.eye(dim_z, dtype=np.float64)

        best_lam = 100.0
        best_B = None
        best_val_mse = float("inf")
        for lam in (5.0, 25.0, 100.0, 500.0, 2500.0):
            L = np.linalg.cholesky(ZtZ + lam * eye_d)
            Y_tmp = np.linalg.solve(L, ZtT)
            B_cand = np.linalg.solve(L.T, Y_tmp).astype(np.float32)
            if len(Z_va) > 0:
                pred_va = soft_nonneg_delta_np(Z_va @ B_cand, va_ref)
                mse_va = float(np.mean((pred_va - T_va) ** 2))
                if mse_va < best_val_mse:
                    best_val_mse = mse_va
                    best_lam = lam
                    best_B = B_cand
            elif lam == 10.0:
                best_B = B_cand

        assert best_B is not None
        B_cur = best_B.copy()

        # Exact Eq. M.10 Cholesky IRLS for alpha > 1 with damping and validation selection
        if alpha > 1.0:
            Z_tr_t = torch.from_numpy(Z_tr).to(device=device, dtype=torch.float32)
            T_tr_t = torch.from_numpy(T_tr).to(device=device, dtype=torch.float32)
            ref_tr_t = torch.from_numpy(tr_ref).to(device=device, dtype=torch.float32)
            B_t = torch.from_numpy(B_cur).to(device=device, dtype=torch.float32)

            if len(Z_va) > 0:
                Z_va_t = torch.from_numpy(Z_va).to(device=device, dtype=torch.float32)
                T_va_t = torch.from_numpy(T_va).to(device=device, dtype=torch.float32)
                ref_va_t = torch.from_numpy(va_ref).to(device=device, dtype=torch.float32)
                best_val_asym = float(
                    asymmetric_mse_loss(soft_nonneg_delta(Z_va_t @ B_t, ref_va_t), T_va_t, alpha=alpha).item()
                )
            else:
                best_val_asym = float("inf")

            best_B_t = B_t.clone()
            lam_eff = float(best_lam * np.sqrt(alpha))
            eye_t = torch.eye(dim_z, device=device, dtype=torch.float32).unsqueeze(0) * lam_eff
            n_genes = T_tr.shape[1]
            chunk_g = 1024

            for _ in range(6):
                pred_tr = soft_nonneg_delta(Z_tr_t @ B_t, ref_tr_t)
                over_tr = (pred_tr.abs() > T_tr_t.abs()).to(torch.float32)
                W_tr = 1.0 + (alpha - 1.0) * over_tr  # (N, G)
                WT_tr = W_tr * T_tr_t

                B_new_chunks = []
                for g0 in range(0, n_genes, chunk_g):
                    g1 = min(n_genes, g0 + chunk_g)
                    W_c = W_tr[:, g0:g1]  # (N, C)
                    WT_c = WT_tr[:, g0:g1]  # (N, C)
                    # Normal equations per gene: A_g = Z^T diag(W_{.,g}) Z + lam_eff I
                    A_g = torch.einsum("ni,ng,nj->gij", Z_tr_t, W_c, Z_tr_t) + eye_t
                    rhs_g = torch.einsum("ni,ng->gi", Z_tr_t, WT_c).unsqueeze(-1)
                    L_g = torch.linalg.cholesky(A_g)
                    B_sol = torch.cholesky_solve(rhs_g, L_g).squeeze(-1).T  # (D, C)
                    B_new_chunks.append(B_sol)

                B_sol_all = torch.cat(B_new_chunks, dim=1)
                B_t = 0.5 * B_t + 0.5 * B_sol_all

                if len(Z_va) > 0:
                    val_pred = soft_nonneg_delta(Z_va_t @ B_t, ref_va_t)
                    v_asym = float(asymmetric_mse_loss(val_pred, T_va_t, alpha=alpha).item())
                    if v_asym <= best_val_asym:
                        best_val_asym = v_asym
                        best_B_t = B_t.clone()
                else:
                    best_B_t = B_t.clone()

            B_cur = best_B_t.detach().cpu().numpy().astype(np.float32)

        raw_te = Z_te @ B_cur
        delta_te = soft_nonneg_delta_np(raw_te, te_ref)
        return np.maximum(0.0, te_ref + delta_te).astype(np.float32)


class FeedforwardMLPModel(nn.Module):
    """2-layer ReLU MLP (256 hidden units, LayerNorm) matched across Direct and Residual regimes."""

    def __init__(self, n_genes: int, d_pert: int, objective: Literal["direct", "residual"], hidden: int = 256):
        super().__init__()
        self.objective = objective
        in_dim = (n_genes + d_pert) if objective == "direct" else (2 * n_genes + d_pert)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, n_genes),
        )
        if objective == "direct":
            # Non-zero Xavier init + smooth positive F.softplus prevents Dead-ReLU zero gradients
            nn.init.xavier_uniform_(self.net[-1].weight, gain=0.1)
            nn.init.constant_(self.net[-1].bias, 0.1)
        else:
            # Small symmetric symmetry-breaking weights around residual zero
            nn.init.normal_(self.net[-1].weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, x_ctrl: torch.Tensor, x_base: torch.Tensor, v_pert: torch.Tensor) -> torch.Tensor:
        if self.objective == "direct":
            inp = torch.cat([x_ctrl, v_pert], dim=-1)
            return F.softplus(self.net(inp), beta=4.0)
        delta_prior = x_base - x_ctrl
        inp = torch.cat([x_ctrl, delta_prior, v_pert], dim=-1)
        raw = self.net(inp)
        return x_base + soft_nonneg_delta(raw, x_base)


class SparseGATv2Layer(nn.Module):
    """Edge-sparse multi-head GATv2 message passing layer (Brody et al., ICLR 2022)."""

    def __init__(self, d_in: int, d_out: int, n_heads: int = 2):
        super().__init__()
        assert d_out % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_out // n_heads
        self.lin_l = nn.Linear(d_in, d_out, bias=False)
        self.lin_r = nn.Linear(d_in, d_out, bias=False)
        self.att = nn.Parameter(torch.randn(1, n_heads, self.d_head) * 0.05)

    def forward(self, h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, edge_w: torch.Tensor) -> torch.Tensor:
        hl = self.lin_l(h).view(-1, self.n_heads, self.d_head)
        hr = self.lin_r(h).view(-1, self.n_heads, self.d_head)
        e_raw = F.leaky_relu(hl[src] + hr[dst], negative_slope=0.2)
        logits = (e_raw * self.att).sum(dim=-1) + torch.log(edge_w.unsqueeze(-1) + 1e-6)
        logits = logits - logits.max().detach()
        exp_e = torch.exp(logits.clamp(min=-20.0, max=15.0))
        denom = torch.zeros((h.shape[0], self.n_heads), device=h.device, dtype=h.dtype)
        denom.index_add_(0, dst, exp_e)
        alpha = exp_e / (denom[dst] + 1e-8)
        msg = hl[src] * alpha.unsqueeze(-1)
        out = torch.zeros((h.shape[0], self.n_heads, self.d_head), device=h.device, dtype=h.dtype)
        out.index_add_(0, dst, msg)
        return F.elu(out.reshape(h.shape[0], -1) + hr.reshape(h.shape[0], -1))


class TxPertGATv2Model(nn.Module):
    """Matched-feature compact STRING + GO GATv2 architecture (GATv2-lite)."""

    def __init__(
        self,
        n_genes: int,
        d_pert: int,
        gene_node_init: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_w: torch.Tensor,
        objective: Literal["direct", "residual"],
        d_latent: int = 48,
    ):
        super().__init__()
        self.n_genes = n_genes
        self.objective = objective
        self.register_buffer("gene_node_init", gene_node_init)
        self.register_buffer("edge_src", edge_src)
        self.register_buffer("edge_dst", edge_dst)
        self.register_buffer("edge_w", edge_w)

        d_node_in = gene_node_init.shape[1]
        self.gat1 = SparseGATv2Layer(d_node_in, d_latent, n_heads=2)
        self.gat2 = SparseGATv2Layer(d_latent, d_latent, n_heads=2)

        basal_in = n_genes if objective == "direct" else 2 * n_genes
        self.basal_enc = nn.Sequential(
            nn.Linear(basal_in, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, d_latent),
        )
        self.pert_to_graph = nn.Sequential(
            nn.Linear(d_pert, 256),
            nn.ReLU(),
            nn.Linear(256, d_latent),
        )
        self.decoder = nn.Sequential(
            nn.Linear(2 * d_latent, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(256, n_genes),
        )
        self.node_readout = nn.Linear(d_latent, 1, bias=False)
        if objective == "direct":
            nn.init.xavier_uniform_(self.decoder[-1].weight, gain=0.05)
            nn.init.constant_(self.decoder[-1].bias, 0.1)
        else:
            nn.init.normal_(self.decoder[-1].weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.decoder[-1].bias)
        nn.init.normal_(self.node_readout.weight, mean=0.0, std=1e-3)

    def forward(
        self,
        x_ctrl: torch.Tensor,
        x_base: torch.Tensor,
        v_pert: torch.Tensor,
        target_gene_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h_nodes = self.gat2(
            self.gat1(self.gene_node_init, self.edge_src, self.edge_dst, self.edge_w),
            self.edge_src,
            self.edge_dst,
            self.edge_w,
        )

        z_p_feat = self.pert_to_graph(v_pert)
        if target_gene_mask is not None and target_gene_mask.shape[1] == self.n_genes:
            z_p_graph = target_gene_mask @ h_nodes
            z_pert = z_p_feat + z_p_graph
        else:
            attn = torch.softmax((z_p_feat @ h_nodes.T) / 8.0, dim=-1)
            z_pert = z_p_feat + (attn @ h_nodes)

        if self.objective == "direct":
            z_basal = self.basal_enc(x_ctrl)
            z_joint = torch.cat([z_basal + z_pert, z_basal * z_pert], dim=-1)
            gene_specific = (z_pert @ h_nodes.T) * 0.05
            return F.softplus(self.decoder(z_joint) + gene_specific, beta=4.0)

        z_basal = self.basal_enc(torch.cat([x_ctrl, x_base - x_ctrl], dim=-1))
        z_joint = torch.cat([z_basal + z_pert, z_basal * z_pert], dim=-1)
        gene_specific = (z_pert @ h_nodes.T) * 0.05
        raw = self.decoder(z_joint) + gene_specific
        return x_base + soft_nonneg_delta(raw, x_base)


class GEARSDualGraphModel(nn.Module):
    """Compact dual GO + Train-Control Co-expression SGConv model (GEARS-lite, zero STRING leakage)."""

    def __init__(
        self,
        n_genes: int,
        d_pert: int,
        go_prop_emb: torch.Tensor,
        coexpr_prop_emb: torch.Tensor,
        objective: Literal["direct", "residual"],
        d_latent: int = 48,
    ):
        super().__init__()
        self.n_genes = n_genes
        self.objective = objective
        self.register_buffer("go_prop_emb", go_prop_emb)
        self.register_buffer("coexpr_prop_emb", coexpr_prop_emb)

        d_emb = go_prop_emb.shape[1]
        self.go_lin = nn.Linear(d_emb, d_latent)
        self.coexpr_lin = nn.Linear(d_emb, d_latent)
        self.pert_lin = nn.Sequential(nn.Linear(d_pert, 256), nn.ReLU(), nn.Linear(256, d_latent))
        self.cell_enc = nn.Sequential(
            nn.Linear(n_genes, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, d_latent),
        )
        self.cross_gene = nn.Sequential(
            nn.Linear(3 * d_latent, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(256, n_genes),
        )
        nn.init.normal_(self.cross_gene[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.cross_gene[-1].bias)

    def forward(
        self,
        x_ctrl: torch.Tensor,
        x_base: torch.Tensor,
        v_pert: torch.Tensor,
        target_gene_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h_go = F.relu(self.go_lin(self.go_prop_emb))
        h_co = F.relu(self.coexpr_lin(self.coexpr_prop_emb))

        z_feat = self.pert_lin(v_pert)
        if target_gene_mask is not None and target_gene_mask.shape[1] == self.n_genes:
            z_go = target_gene_mask @ h_go + z_feat
        else:
            w_go = torch.softmax((z_feat @ h_go.T) / 8.0, dim=-1)
            z_go = (w_go @ h_go) + z_feat

        ref_state = x_ctrl if self.objective == "direct" else x_base
        z_cell = self.cell_enc(ref_state)
        z_co_global = (ref_state @ h_co) / float(self.n_genes)

        fused = torch.cat([z_go, z_cell, z_co_global], dim=-1)
        coexpr_mod = (z_go @ h_co.T) * 0.05
        raw_delta = self.cross_gene(fused) + coexpr_mod

        anchor = x_ctrl if self.objective == "direct" else x_base
        return anchor + soft_nonneg_delta(raw_delta, anchor)
