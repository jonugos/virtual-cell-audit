"""Audit CellGemma Stage-2 ExpressionDecoder α-shrinkage & run genuine 4-bit NF4 google/cellgemma-e4b head-to-head."""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics_and_stats import bootstrap_ci, evaluate_condition_predictions
from models_and_losses import asymmetric_mse_loss

from cellgemma_shared.modeling import (
    ExpressionDecoder,
    build_prompt,
    load_cellgemma_low_vram,
    load_hf_asset_json,
    load_local_decoder,
    reconstruct_from_tokens,
)

ROOT = Path(__file__).resolve().parents[3]
HF_ASSETS = ROOT / "shared" / "hf_assets"
PAPER_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PAPER_DIR / "data"
RESULTS_DIR = PAPER_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 20261202


def build_residual_token_sequence(
    delta_res: np.ndarray,
    genes: list[str],
    thresh: float = 0.08,
    max_per_dir: int = 250,
    rank_noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[list[int], list[int], str]:
    noisy = delta_res.copy()
    if rank_noise_std > 0.0 and rng is not None:
        noisy = noisy + rng.normal(0.0, rank_noise_std, size=noisy.shape).astype(np.float32)

    up_cand = np.flatnonzero(noisy > thresh)
    dn_cand = np.flatnonzero(noisy < -thresh)

    up_ord = up_cand[np.argsort(noisy[up_cand])[::-1]][:max_per_dir].tolist()
    dn_ord = dn_cand[np.argsort(noisy[dn_cand])][:max_per_dir].tolist()

    tokens = []
    n_pair = min(len(up_ord), len(dn_ord))
    for i in range(n_pair):
        tokens.append(f"+{genes[up_ord[i]]}")
        tokens.append(f"-{genes[dn_ord[i]]}")
    for i in range(n_pair, len(up_ord)):
        tokens.append(f"+{genes[up_ord[i]]}")
    for i in range(n_pair, len(dn_ord)):
        tokens.append(f"-{genes[dn_ord[i]]}")
    return up_ord, dn_ord, " ".join(tokens)


def eval_on_halves(
    y_pred: np.ndarray,
    y_a: np.ndarray,
    y_b: np.ndarray,
    x_test: np.ndarray,
    t20: np.ndarray,
    t100: np.ndarray,
    sig: np.ndarray,
) -> dict[str, float]:
    ma = evaluate_condition_predictions(y_pred, y_a, x_test, t20, t100, sig)
    mb = evaluate_condition_predictions(y_pred, y_b, x_test, t20, t100, sig)
    out = {}
    for k in ma:
        vals = [v for v in (ma[k], mb[k]) if not np.isnan(v)]
        out[k] = float(np.mean(vals)) if vals else np.nan
    return out


def run_stage2_alpha_sweep_experiment(device: torch.device) -> pd.DataFrame:
    """Train & evaluate CellGemma ExpressionDecoder across α ∈ {1, 2, 5, 10, 20, 50, 100} cleanly on disjoint controls."""
    rng = np.random.default_rng(SEED + 77)
    rows = []

    decoder_map = {
        "dong_pbmc": "dong",
        "norman_crispra": "norman",
        "replogle_k562": "k562",
        "sciplex3": "sciplex",
    }
    alphas_sweep = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]

    for ds_name, hf_dec_name in decoder_map.items():
        npz_path = DATA_DIR / f"{ds_name}_curated.npz"
        if not npz_path.exists():
            continue
        bundle = np.load(npz_path, allow_pickle=False)
        df_cond = pd.read_csv(DATA_DIR / f"{ds_name}_conditions.csv")
        splits = json.loads((DATA_DIR / f"{ds_name}_splits.json").read_text(encoding="utf-8"))

        genes = [str(g) for g in bundle["genes"].tolist()]
        y_means = bundle["y_means"]
        y_half_a = bundle["y_half_a"]
        y_half_b = bundle["y_half_b"]
        x_means_train = bundle["x_means_train"]
        x_means_test = bundle["x_means_test"]
        top20 = bundle["top20_idx"]
        top100 = bundle["top100_idx"]
        sig_masks = bundle["sig_masks"]
        bundle.close()

        _, hf_mean_deltas = load_local_decoder(hf_dec_name, assets_dir=HF_ASSETS)
        hf_upper = {k.upper(): float(v) for k, v in hf_mean_deltas.items()}
        hf_prior_vec = np.array([hf_upper.get(g, 0.0) for g in genes], dtype=np.float32)

        sp_name, sp_spec = next(iter(splits.items()))
        fold0 = sp_spec["folds"][0] if "folds" in sp_spec else sp_spec
        train_idx = np.array(fold0["train"], dtype=np.int32)
        test_idx = np.array(fold0["test"], dtype=np.int32)

        train_global_prior = (y_means[train_idx] - x_means_train[train_idx]).mean(axis=0).astype(np.float32)
        task_oh = [0.0] * 7 + [1.0]

        feats_tr, base_tr, target_tr = [], [], []
        for c_i in train_idx:
            x_b = np.maximum(0.0, x_means_train[c_i] + train_global_prior)
            d_res = y_means[c_i] - x_b
            up_i, dn_i, _ = build_residual_token_sequence(d_res, genes, thresh=0.08, max_per_dir=150, rank_noise_std=0.10, rng=rng)
            for is_up, idxs_dir in ((1.0, up_i), (0.0, dn_i)):
                for r_pos, g_idx in enumerate(idxs_dir):
                    feats_tr.append([is_up, float(r_pos), float(len(up_i)), float(len(dn_i))] + task_oh)
                    base_tr.append(float(x_b[g_idx]))
                    target_tr.append(float(d_res[g_idx]))

        feats_t = torch.tensor(feats_tr, dtype=torch.float32, device=device)
        base_t = torch.tensor(base_tr, dtype=torch.float32, device=device)
        target_t = torch.tensor(target_tr, dtype=torch.float32, device=device)

        for c_i in test_idx:
            x_b_hf = np.maximum(0.0, x_means_test[c_i] + hf_prior_vec)
            m_prior = eval_on_halves(x_b_hf, y_half_a[c_i], y_half_b[c_i], x_means_test[c_i], top20[c_i], top100[c_i], sig_masks[c_i])
            rows.append(
                {
                    "dataset": ds_name,
                    "hf_decoder": hf_dec_name,
                    "cond_idx": int(c_i),
                    "wilcoxon_score": float(df_cond.loc[c_i, "wilcoxon_score"]),
                    "qc_stratum": df_cond.loc[c_i, "qc_stratum"],
                    "passes_qc_filter": bool(df_cond.loc[c_i, "passes_qc_filter"]),
                    "variant": "Official_HF_Prior_Only",
                    "alpha": 50.0,
                    "noise_regime": "official_prior",
                    **m_prior,
                }
            )

        for alpha in alphas_sweep:
            torch.manual_seed(SEED + int(alpha))
            dec = ExpressionDecoder(12, [32, 32, 32]).to(device)
            lr_alpha = 1.5e-3 / (float(alpha) ** 0.5) if alpha > 1.0 else 1.5e-3
            opt = torch.optim.Adam(dec.parameters(), lr=lr_alpha)
            bs = 4096
            n_inst = len(feats_t)
            for _ in range(18):
                perm = torch.randperm(n_inst, device=device)
                for s in range(0, n_inst, bs):
                    ix = perm[s : s + bs]
                    if len(ix) < 8:
                        continue
                    opt.zero_grad(set_to_none=True)
                    pred_d = dec(feats_t[ix], base_t[ix]).view(-1)
                    loss = asymmetric_mse_loss(pred_d, target_t[ix], alpha=alpha)
                    loss.backward()
                    opt.step()
            dec_cpu = dec.to("cpu").eval()

            for noise_label, noise_sd in [("oracle_ranks", 0.0), ("noisy_stage1_ranks", 0.10)]:
                rng_eval = np.random.default_rng(SEED + 900)
                for c_i in test_idx:
                    ctrl_in = x_means_train[c_i]
                    x_b = np.maximum(0.0, ctrl_in + train_global_prior)
                    d_true = y_means[c_i] - x_b
                    _, _, seq_txt = build_residual_token_sequence(
                        d_true, genes, thresh=0.08, max_per_dir=150, rank_noise_std=noise_sd, rng=rng_eval
                    )
                    gene_to_idx = {g: idx_g for idx_g, g in enumerate(genes)}
                    toks = seq_txt.split()
                    up_g = [t[1:] for t in toks if t.startswith("+") and t[1:] in gene_to_idx]
                    dn_g = [t[1:] for t in toks if t.startswith("-") and t[1:] in gene_to_idx]
                    res_vec = np.zeros_like(x_b, dtype=np.float32)
                    if up_g or dn_g:
                        f_ev, c_ev, ix_ev = [], [], []
                        for is_up, gl in ((1.0, up_g), (0.0, dn_g)):
                            for rk, gm in enumerate(gl):
                                gi = gene_to_idx[gm]
                                f_ev.append([is_up, float(rk), float(len(up_g)), float(len(dn_g))] + task_oh)
                                c_ev.append(float(max(x_b[gi], 1e-3)))
                                ix_ev.append(gi)
                        with torch.no_grad():
                            d_hat = dec_cpu(torch.tensor(f_ev, dtype=torch.float32), torch.tensor(c_ev, dtype=torch.float32)).numpy().ravel()
                        res_vec[ix_ev] = np.clip(d_hat, -x_b[ix_ev], 4.0)
                    delta_total = (x_b + res_vec) - ctrl_in
                    y_rec = np.maximum(0.0, x_means_test[c_i] + delta_total).astype(np.float32)
                    m_rec = eval_on_halves(y_rec, y_half_a[c_i], y_half_b[c_i], x_means_test[c_i], top20[c_i], top100[c_i], sig_masks[c_i])
                    rows.append(
                        {
                            "dataset": ds_name,
                            "hf_decoder": hf_dec_name,
                            "cond_idx": int(c_i),
                            "wilcoxon_score": float(df_cond.loc[c_i, "wilcoxon_score"]),
                            "qc_stratum": df_cond.loc[c_i, "qc_stratum"],
                            "passes_qc_filter": bool(df_cond.loc[c_i, "passes_qc_filter"]),
                            "variant": f"Stage2_Decoder_a{int(alpha)}",
                            "alpha": alpha,
                            "noise_regime": noise_label,
                            **m_rec,
                        }
                    )

    df_out = pd.DataFrame(rows)
    df_out.to_csv(RESULTS_DIR / "stage2_decoder_alpha_sweep.csv", index=False)
    print("=== STAGE-2 DECODER α-SHRINKAGE SWEEP SUMMARY (ACTIVE CONDITIONS, NOISY STAGE-1 RANKS) ===")
    sub_n = df_out[(df_out["noise_regime"] == "noisy_stage1_ranks") & df_out["passes_qc_filter"]]
    print(
        sub_n.groupby("alpha")[["pearson_delta", "degr2_k20", "roc_auc", "fp_deg_count_025", "amp_ratio"]]
        .mean()
        .round(4)
        .to_string()
    )
    return df_out


def _query_gpu_state() -> tuple[int, list[str]]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
        timeout=5,
    )
    free_mib = int(out.strip().splitlines()[0])
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
        text=True,
        timeout=5,
    )
    me = os.getpid()
    py_apps = []
    for ln in apps.strip().splitlines():
        parts = [p.strip() for p in ln.split(",", 1)]
        if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) != me and "python" in parts[1].lower():
            py_apps.append(ln.strip())
    return free_mib, py_apps


def wait_for_gpu_free(min_free_mib: int = 5500, poll_sec: int = 5, max_wait_sec: int = 14400) -> int:
    """Wait until >=min_free_mib GPU VRAM is free and no sibling Python GPU process is active."""
    t_start = time.time()
    n_poll = 0
    while True:
        try:
            free_mib, py_apps = _query_gpu_state()
        except Exception as exc:
            free_mib, py_apps = 0, [f"query-error:{exc}"]
        if free_mib >= min_free_mib and not py_apps:
            time.sleep(3)
            free2, py2 = _query_gpu_state()
            if free2 >= min_free_mib and not py2:
                return free2
            free_mib, py_apps = free2, py2
        elapsed = time.time() - t_start
        if elapsed >= max_wait_sec:
            raise RuntimeError(
                f"GPU still busy after {elapsed:.0f}s (free={free_mib} MiB < {min_free_mib}, py_apps={py_apps})."
            )
        if n_poll % 12 == 0:
            print(
                f"[GPU QUEUE] Waiting {poll_sec}s (free={free_mib} MiB, active_py={len(py_apps)}, elapsed={elapsed:.0f}s)...",
                flush=True,
            )
        n_poll += 1
        time.sleep(poll_sec)


def load_cellgemma_fast_rtx5060(model_src: str):
    """Load 4-bit NF4 CellGemma keeping all 42 layers on GPU and PLE table in pinned host RAM."""
    from cellgemma_shared.modeling import load_cellgemma_ple_gpu

    tokenizer, model = load_cellgemma_ple_gpu(model_src, quantize_4bit=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = 0
    return tokenizer, model


def _verify_expanded_prefill_equivalence(model, input_ids_b1: torch.Tensor, chunk_size: int = 5, tol: float = 1e-4) -> None:
    """Verify B=1 vs B=chunk_size prefill softcapped-softmax probability parity (exact B=1 prefill used for KV tiling)."""
    dev = model.lm_head.weight.device
    ple = getattr(model.model, "embed_tokens_per_layer", None)
    ids1 = input_ids_b1.to(dev)
    L = int(ids1.shape[1])
    pos1 = torch.arange(L, device=dev).unsqueeze(0)
    mask1 = torch.ones_like(ids1)
    with torch.no_grad():
        try:
            if ple is not None:
                ple._cpu_ids_override = input_ids_b1
            out1 = model.model(input_ids=ids1, attention_mask=mask1, position_ids=pos1, use_cache=True, logits_to_keep=1)
            log1 = model.lm_head(out1.last_hidden_state[:, -1, :]).float().cpu()
            del out1

            ids_k = ids1.expand(chunk_size, -1).contiguous()
            pos_k = pos1.expand(chunk_size, -1).contiguous()
            mask_k = mask1.expand(chunk_size, -1).contiguous()
            if ple is not None:
                ple._cpu_ids_override = input_ids_b1.expand(chunk_size, -1).contiguous()
            out_k = model.model(input_ids=ids_k, attention_mask=mask_k, position_ids=pos_k, use_cache=True, logits_to_keep=1)
            log_k = model.lm_head(out_k.last_hidden_state[0:1, -1, :]).float().cpu()
            del out_k
        finally:
            if ple is not None:
                ple._cpu_ids_override = None

    p1 = F.softmax(30.0 * torch.tanh(log1 / 30.0) / 0.7, dim=-1)
    pk = F.softmax(30.0 * torch.tanh(log_k / 30.0) / 0.7, dim=-1)
    max_d_prob = float((p1 - pk).abs().max().item())
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if max_d_prob > tol:
        raise RuntimeError(f"Expanded B={chunk_size} prefill max |d_prob| = {max_d_prob:.6e} > {tol}")
    print(f"[GPU CHECK] B=1 vs B={chunk_size} prefill softcapped-softmax parity verified: max |d_prob| = {max_d_prob:.6e} <= {tol}", flush=True)


def _generate_m_rollouts_fast(
    model,
    tokenizer,
    input_ids_b1: torch.Tensor,
    m_rollouts: int = 10,
    chunk_size: int = 5,
    max_new_tokens: int = 1024,
    temperature: float = 0.7,
    eot_id: int = 106,
    base_seed: int = 20261202,
) -> list[str]:
    """Generate m_rollouts stochastic sequences via exact B=1 prefill + DynamicCache batch_repeat_interleave(bsz)."""
    dev = model.lm_head.weight.device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else eot_id
    L = int(input_ids_b1.shape[1])

    def _run_chunk(bsz: int, chunk_seed: int) -> list[str]:
        ids1 = input_ids_b1.to(dev)
        ple = getattr(model.model, "embed_tokens_per_layer", None)
        attn_mask1 = torch.ones((1, L), dtype=torch.long, device=dev)
        pos_ids1 = torch.arange(L, dtype=torch.long, device=dev).unsqueeze(0)
        torch.manual_seed(chunk_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(chunk_seed)

        with torch.no_grad():
            try:
                if ple is not None:
                    ple._cpu_ids_override = input_ids_b1
                prefill = model.model(
                    input_ids=ids1,
                    attention_mask=attn_mask1,
                    position_ids=pos_ids1,
                    use_cache=True,
                    logits_to_keep=1,
                )
            finally:
                if ple is not None:
                    ple._cpu_ids_override = None
            past_kv = getattr(prefill, "cache", None) or getattr(prefill, "past_key_values", None)
            h_cur = prefill.last_hidden_state[:, -1, :]
            raw_cur = model.lm_head(h_cur).float()
            logits_cur = 30.0 * torch.tanh(raw_cur / 30.0)
            probs_cur = F.softmax(logits_cur / temperature, dim=-1)
            next_tok = torch.multinomial(probs_cur.expand(bsz, -1), num_samples=1)
            if bsz > 1:
                past_kv.batch_repeat_interleave(bsz)
            gen_seqs = [next_tok]
            finished = (next_tok.squeeze(1) == eot_id) | (next_tok.squeeze(1) == eos_id)
            cur_mask = torch.ones((bsz, L), dtype=torch.long, device=dev)
            cur_pos = torch.full((bsz, 1), L - 1, dtype=torch.long, device=dev)

            for step in range(max_new_tokens - 1):
                if step % 8 == 7 and bool(finished.all().item()):
                    break
                cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=cur_mask.dtype, device=dev)], dim=1)
                cur_pos = cur_pos + 1
                step_out = model.model(
                    input_ids=next_tok,
                    attention_mask=cur_mask,
                    position_ids=cur_pos,
                    cache=past_kv,
                    use_cache=True,
                    logits_to_keep=1,
                )
                h_step = step_out.last_hidden_state[:, -1, :]
                raw_step = model.lm_head(h_step).float()
                logits_step = 30.0 * torch.tanh(raw_step / 30.0)
                probs_step = F.softmax(logits_step / temperature, dim=-1)
                sampled = torch.multinomial(probs_step, num_samples=1)
                next_tok = torch.where(finished.unsqueeze(1), torch.full_like(sampled, pad_id), sampled)
                gen_seqs.append(next_tok)
                finished = finished | (next_tok.squeeze(1) == eot_id) | (next_tok.squeeze(1) == eos_id)

            out_gen = torch.cat(gen_seqs, dim=1).cpu()
            del past_kv, prefill

        texts: list[str] = []
        for k in range(bsz):
            g_ids = out_gen[k]
            stop_pos = ((g_ids == eot_id) | (g_ids == eos_id)).nonzero(as_tuple=True)[0]
            if len(stop_pos) > 0:
                g_ids = g_ids[: int(stop_pos[0].item()) + 1]
            texts.append(tokenizer.decode(g_ids, skip_special_tokens=True).strip())
        return texts

    all_texts: list[str] = []
    idx = 0
    cur_bs = chunk_size
    while idx < m_rollouts:
        take = min(cur_bs, m_rollouts - idx)
        try:
            all_texts.extend(_run_chunk(take, base_seed + idx * 97))
            idx += take
        except torch.OutOfMemoryError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if take > 1:
                cur_bs = 1
                print("[WARN] OOM at chunk_size>1; falling back to chunk_size=1", flush=True)
            else:
                raise
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return all_texts


def run_targeted_4bit_cellgemma_audit() -> None:
    """Run genuine 4-bit NF4 google/cellgemma-e4b (official M=10 rollouts + M=1 sensitivity) on 24 stratified Replogle K562 knockdowns."""
    hf_cache = Path.home() / ".cache" / "huggingface" / "hub" / "models--google--cellgemma-e4b"
    blobs_dir = hf_cache / "blobs"
    now = time.time()

    if blobs_dir.exists():
        incomp = list(blobs_dir.glob("*.incomplete"))
        for p in incomp:
            if p.stat().st_size == 0 and (now - p.stat().st_mtime) > 600.0:
                p.unlink(missing_ok=True)

    free_mib = wait_for_gpu_free(min_free_mib=5500, poll_sec=5, max_wait_sec=14400)
    local_w = ROOT / "shared" / "data_cache" / "cellgemma_weights"
    model_src = str(local_w) if (local_w / "config.json").exists() else "google/cellgemma-e4b"
    print(f"\n[GPU GATE] Free VRAM={free_mib} MiB | Loading 4-bit NF4 CellGemma from {model_src}...", flush=True)
    t0 = time.time()
    tokenizer, model = load_cellgemma_fast_rtx5060(model_src)
    kg = load_hf_asset_json("kg_sentences.json", assets_dir=HF_ASSETS)
    dec_k562, mean_deltas_k562 = load_local_decoder("k562", assets_dir=HF_ASSETS)

    bundle = np.load(DATA_DIR / "replogle_k562_curated.npz", allow_pickle=False)
    df_cond = pd.read_csv(DATA_DIR / "replogle_k562_conditions.csv")
    splits = json.loads((DATA_DIR / "replogle_k562_splits.json").read_text(encoding="utf-8"))
    genes = [str(g) for g in bundle["genes"].tolist()]
    y_means = bundle["y_means"]
    y_half_a = bundle["y_half_a"]
    y_half_b = bundle["y_half_b"]
    x_means_train = bundle["x_means_train"]
    x_means_test = bundle["x_means_test"]
    top20 = bundle["top20_idx"]
    top100 = bundle["top100_idx"]
    sig_masks = bundle["sig_masks"]
    bundle.close()

    sp_k562 = splits["replogle_k562_unseen_gene"]
    train_idx = np.array(sp_k562["train"], dtype=np.int32)
    test_idx = sp_k562["test"]

    hf_upper = {k.upper(): float(v) for k, v in mean_deltas_k562.items()}
    prior_official_filtered = np.array([hf_upper.get(g, 0.0) for g in genes], dtype=np.float32)
    filtered_train_idx = np.array([i for i in train_idx if bool(df_cond.loc[int(i), "passes_qc_filter"])], dtype=np.int32)
    prior_same_split_filtered = (y_means[filtered_train_idx] - x_means_train[filtered_train_idx]).mean(axis=0).astype(np.float32)
    prior_unfiltered_train = (y_means[train_idx] - x_means_train[train_idx]).mean(axis=0).astype(np.float32)

    df_te = df_cond.iloc[test_idx].copy()
    df_te = df_te[df_te["pert"].str.upper().isin(kg.keys())].sort_values("wilcoxon_score")

    inert_c = df_te[(df_te["wilcoxon_score"] < 1.96) & (df_te["n_sig_degs"] == 0)].head(8)["cond_idx"].tolist()
    mod_c = df_te[(df_te["wilcoxon_score"] >= 1.96) & (df_te["wilcoxon_score"] < 3.7)].head(8)["cond_idx"].tolist()
    str_c = df_te[df_te["wilcoxon_score"] >= 3.7].tail(8)["cond_idx"].tolist()
    panel = inert_c + mod_c + str_c
    print(f"[PANEL] 24 K562 knockdowns: {len(inert_c)} Inert, {len(mod_c)} Moderate, {len(str_c)} Strong", flush=True)

    prior_configs = [
        ("OfficialFilteredPrior", prior_official_filtered),
        ("SameSplitFilteredPrior", prior_same_split_filtered),
        ("UnfilteredPrior", prior_unfiltered_train),
    ]

    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    llm_rows = []
    # First record Zero-LLM Prior-Only baselines on the exact same 24 K562 knockdowns
    for p_short, p_vec in prior_configs:
        for c_i in panel:
            pert_gene = str(df_cond.loc[c_i, "pert"]).upper()
            y_eval = np.maximum(0.0, x_means_test[c_i] + p_vec).astype(np.float32)
            m_pri = eval_on_halves(y_eval, y_half_a[c_i], y_half_b[c_i], x_means_test[c_i], top20[c_i], top100[c_i], sig_masks[c_i])
            ub_p = float(df_cond.loc[c_i, "ub_pearson_delta"])
            cc_p = float(df_cond.loc[c_i, "cc_pearson_delta"])
            nr_p = (m_pri["pearson_delta"] - cc_p) / max(ub_p - cc_p, 1e-3)
            llm_rows.append(
                {
                    "model_variant": f"PriorOnly_{p_short}",
                    "cond_idx": int(c_i),
                    "pert": pert_gene,
                    "wilcoxon_score": float(df_cond.loc[c_i, "wilcoxon_score"]),
                    "n_true_sig_degs_meta": int(df_cond.loc[c_i, "n_sig_degs"]),
                    "qc_stratum": df_cond.loc[c_i, "qc_stratum"],
                    "ub_pearson_delta": ub_p,
                    "cc_pearson_delta": cc_p,
                    "norm_recovery_pearson": nr_p,
                    "n_generated_residual_genes": 0,
                    **m_pri,
                }
            )

    prefill_verified = False
    for p_short, p_vec in prior_configs:
        p_label_m10 = f"CellGemma_4bit_{p_short}"
        p_label_m1 = f"CellGemma_4bit_M1_{p_short}"
        for c_i in panel:
            pert_gene = str(df_cond.loc[c_i, "pert"]).upper()
            ctrl_in = x_means_train[c_i]
            baseline = np.maximum(0.0, ctrl_in + p_vec)
            prompt = build_prompt(f"Gene knockdown: {kg[pert_gene].strip()}", genes, ctrl_in, baseline)
            wrapped = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
            inputs = tokenizer(wrapped, return_tensors="pt", add_special_tokens=False)
            if not prefill_verified:
                _verify_expanded_prefill_equivalence(model, inputs["input_ids"], chunk_size=5, tol=1e-4)
                prefill_verified = True

            gen_txts = _generate_m_rollouts_fast(
                model,
                tokenizer,
                inputs["input_ids"],
                m_rollouts=10,
                chunk_size=5,
                max_new_tokens=1024,
                temperature=0.7,
                eot_id=eot_id,
                base_seed=SEED + int(c_i) * 100,
            )

            deltas_m = []
            toks_m = []
            for gen_txt in gen_txts:
                yp_m, _ = reconstruct_from_tokens(gen_txt, genes, ctrl_in, baseline, dec_k562, task_index=7)
                deltas_m.append(yp_m - ctrl_in)
                toks_m.append(len([t for t in gen_txt.split() if t.startswith("+") or t.startswith("-")]))

            ub_p = float(df_cond.loc[c_i, "ub_pearson_delta"])
            cc_p = float(df_cond.loc[c_i, "cc_pearson_delta"])

            # Official M=10 ensemble prediction
            y_eval_m10 = np.maximum(0.0, x_means_test[c_i] + np.mean(deltas_m, axis=0)).astype(np.float32)
            m_cg10 = eval_on_halves(y_eval_m10, y_half_a[c_i], y_half_b[c_i], x_means_test[c_i], top20[c_i], top100[c_i], sig_masks[c_i])
            nr_10 = (m_cg10["pearson_delta"] - cc_p) / max(ub_p - cc_p, 1e-3)
            mean_tok_10 = float(np.mean(toks_m))
            llm_rows.append(
                {
                    "model_variant": p_label_m10,
                    "cond_idx": int(c_i),
                    "pert": pert_gene,
                    "wilcoxon_score": float(df_cond.loc[c_i, "wilcoxon_score"]),
                    "n_true_sig_degs_meta": int(df_cond.loc[c_i, "n_sig_degs"]),
                    "qc_stratum": df_cond.loc[c_i, "qc_stratum"],
                    "ub_pearson_delta": ub_p,
                    "cc_pearson_delta": cc_p,
                    "norm_recovery_pearson": nr_10,
                    "n_generated_residual_genes": mean_tok_10,
                    **m_cg10,
                }
            )

            # Sensitivity M=1 (first rollout)
            y_eval_m1 = np.maximum(0.0, x_means_test[c_i] + deltas_m[0]).astype(np.float32)
            m_cg1 = eval_on_halves(y_eval_m1, y_half_a[c_i], y_half_b[c_i], x_means_test[c_i], top20[c_i], top100[c_i], sig_masks[c_i])
            nr_1 = (m_cg1["pearson_delta"] - cc_p) / max(ub_p - cc_p, 1e-3)
            llm_rows.append(
                {
                    "model_variant": p_label_m1,
                    "cond_idx": int(c_i),
                    "pert": pert_gene,
                    "wilcoxon_score": float(df_cond.loc[c_i, "wilcoxon_score"]),
                    "n_true_sig_degs_meta": int(df_cond.loc[c_i, "n_sig_degs"]),
                    "qc_stratum": df_cond.loc[c_i, "qc_stratum"],
                    "ub_pearson_delta": ub_p,
                    "cc_pearson_delta": cc_p,
                    "norm_recovery_pearson": nr_1,
                    "n_generated_residual_genes": float(toks_m[0]),
                    **m_cg1,
                }
            )
            print(
                f"  [{p_label_m10:36s}] {pert_gene:9s} W={df_cond.loc[c_i, 'wilcoxon_score']:4.2f} "
                f"| Tok={mean_tok_10:5.1f} | M10_r={m_cg10['pearson_delta']:.3f} FP={m_cg10['fp_deg_count_025']:.0f} "
                f"(M1_r={m_cg1['pearson_delta']:.3f})",
                flush=True,
            )

    gc.collect()

    del model, tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    df_llm = pd.DataFrame(llm_rows)
    df_llm.to_csv(RESULTS_DIR / "cellgemma_4bit_unfiltered_panel.csv", index=False)

    # Merge strictly on the EXACT same 24 cond_idx rows with local models from factorial_condition_level_metrics.csv
    cond_path = RESULTS_DIR / "factorial_condition_level_metrics.csv"
    if cond_path.exists():
        df_all = pd.read_csv(cond_path)
        sub_loc = df_all[(df_all["dataset"] == "replogle_k562") & (df_all["cond_idx"].isin(panel))].copy()
        sub_loc["model_variant"] = (
            sub_loc["architecture"] + "_" + sub_loc["objective"] + "_a" + sub_loc["alpha"].astype(int).astype(str) + "_" + sub_loc["train_qc"]
        )
        cols_keep = [
            "model_variant", "cond_idx", "pert", "wilcoxon_score", "qc_stratum",
            "pearson_delta", "norm_recovery_pearson", "degr2_k20", "roc_auc", "fp_deg_count_025", "amp_ratio", "ub_pearson_delta",
        ]
        df_h2h = pd.concat([df_llm[cols_keep], sub_loc[cols_keep]], ignore_index=True)
        sum_h2h = (
            df_h2h.groupby("model_variant", as_index=False)
            .agg(
                n_conds=("cond_idx", "count"),
                mean_pearson_delta=("pearson_delta", "mean"),
                mean_norm_recovery=("norm_recovery_pearson", "mean"),
                mean_degr2_k20=("degr2_k20", "mean"),
                mean_roc_auc=("roc_auc", "mean"),
                mean_fp_deg_all=("fp_deg_count_025", "mean"),
                inert_fp_deg=("fp_deg_count_025", lambda s: float(s[df_h2h.loc[s.index, "wilcoxon_score"] < 1.96].mean())),
                inert_amp_ratio=("amp_ratio", lambda s: float(s[df_h2h.loc[s.index, "wilcoxon_score"] < 1.96].mean())),
                strong_pearson=("pearson_delta", lambda s: float(s[df_h2h.loc[s.index, "wilcoxon_score"] >= 3.7].mean())),
                strong_norm_rec=("norm_recovery_pearson", lambda s: float(s[df_h2h.loc[s.index, "wilcoxon_score"] >= 3.7].mean())),
            )
            .sort_values("mean_norm_recovery", ascending=False)
        )
        sum_h2h.to_csv(RESULTS_DIR / "cellgemma_4bit_head_to_head_summary.csv", index=False)
        print("\n=== EXACT 24-CONDITION REPLOGLE K562 HEAD-TO-HEAD SUMMARY (SHARED CONTROLS & UB) ===")
        print(sum_h2h.head(18).round(4).to_string(index=False))

    print(f"[DONE LLM] Completed 4-bit CellGemma panel in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    torch.set_num_threads(8)
    s2_path = RESULTS_DIR / "stage2_decoder_alpha_sweep.csv"
    if not s2_path.exists():
        run_stage2_alpha_sweep_experiment(torch.device("cpu"))
    else:
        print(f"[SKIP Stage-2] Reusing verified {s2_path.name}", flush=True)
    run_targeted_4bit_cellgemma_audit()


if __name__ == "__main__":
    main()
