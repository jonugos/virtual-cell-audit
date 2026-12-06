"""Forensic audit of all 13 official google/cellgemma-e4b pretrained priors and α=50 decoders using exact bn0 training stats."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import torch

from cellgemma_shared.modeling import DECODER_NAMES, load_local_decoder

ROOT = Path(__file__).resolve().parents[3]
HF_ASSETS = ROOT / "shared" / "hf_assets"
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

QC_METADATA = {
    "tahoe": ("Chemical", "Filtered (W >= 4.2)", 0.058),
    "emeraldbay": ("Chemical", "Unfiltered (Table A.2)", 0.351),
    "sciplex": ("Chemical", "Unfiltered (Table A.2)", 0.179),
    "l1000": ("Chemical", "Filtered (|LFC| >= 2.0)", 0.550),
    "hepg2": ("Genetic", "Filtered (W >= 3.7)", 0.037),
    "jurkat": ("Genetic", "Filtered (W >= 3.7)", 0.040),
    "k562": ("Genetic", "Filtered (W >= 3.7)", 0.024),
    "rpe1": ("Genetic", "Filtered (W >= 3.7)", 0.027),
    "vcc": ("Genetic", "Unfiltered (Table A.2)", 0.153),
    "norman": ("Genetic", "Unfiltered (Table A.2)", 0.191),
    "parse": ("Cytokine", "Filtered (W >= 3.7)", 0.227),
    "dong": ("Cytokine", "Filtered (W >= 3.0)", 0.269),
    "tisch": ("Clinical", "Filtered (W >= 4.2)", 0.499),
}


def main() -> None:
    prior_rows = []
    curve_rows = []

    base_ranks = [0, 4, 9, 19, 49, 99, 199, 349, 499, 749]
    for name in DECODER_NAMES:
        decoder, mean_deltas = load_local_decoder(name, assets_dir=HF_ASSETS)
        vals = np.array([float(v) for v in mean_deltas.values()], dtype=np.float64)
        abs_vals = np.abs(vals)
        modality, qc_label, retention = QC_METADATA[name]
        is_filtered = qc_label.startswith("Filtered")

        rm = decoder.bn0.running_mean.detach().cpu().numpy()
        n_up_mean = float(rm[2])
        n_dn_mean = float(rm[3])
        task_weights = "/".join(f"{float(x):.2f}" for x in rm[4:12])
        x_ctrl_mean = float(rm[12])

        prior_rows.append(
            {
                "decoder": name,
                "modality": modality,
                "qc_status": "Filtered" if is_filtered else "Unfiltered",
                "qc_detail": qc_label,
                "corpus_retention_frac": retention,
                "n_genes_in_prior": len(vals),
                "prior_l2_norm": float(np.linalg.norm(vals)),
                "prior_l1_mean": float(np.mean(abs_vals)),
                "prior_p99_abs": float(np.quantile(abs_vals, 0.99)),
                "prior_max_abs": float(np.max(abs_vals)),
                "n_genes_abs_gt_010": int(np.sum(abs_vals > 0.10)),
                "n_genes_abs_gt_025": int(np.sum(abs_vals > 0.25)),
                "n_up_train_mean": n_up_mean,
                "n_down_train_mean": n_dn_mean,
                "x_ctrl_train_mean": x_ctrl_mean,
                "task_weights_0_7": task_weights,
            }
        )

        # Evaluate rank curves strictly within 0 <= r < max_len using each decoder's exact bn0 training mean
        task_oh = [0.0] * 7 + [1.0]
        for is_up, dir_label, max_len in [(1.0, "up", n_up_mean), (0.0, "down", n_dn_mean)]:
            valid_upper = max(2, int(0.95 * max_len))
            ranks = sorted({r for r in base_ranks if r < valid_upper} | {max(1, int(0.90 * max_len))})
            feats = [[is_up, float(r), max(1.0, n_up_mean), max(1.0, n_dn_mean)] + task_oh for r in ranks]
            ctrl_vals = [x_ctrl_mean] * len(ranks)
            with torch.no_grad():
                out = decoder(
                    torch.tensor(feats, dtype=torch.float32),
                    torch.tensor(ctrl_vals, dtype=torch.float32),
                ).cpu().numpy().ravel()
            for r, delta_val in zip(ranks, out):
                curve_rows.append(
                    {
                        "decoder": name,
                        "modality": modality,
                        "qc_status": "Filtered" if is_filtered else "Unfiltered",
                        "direction": dir_label,
                        "rank": r + 1,
                        "rank_frac": float(r + 1) / max(max_len, 1.0),
                        "n_list_mean": max_len,
                        "x_base": x_ctrl_mean,
                        "predicted_residual_delta": float(delta_val),
                    }
                )

    df_priors = pd.DataFrame(prior_rows)
    df_curves = pd.DataFrame(curve_rows)
    df_priors.to_csv(RESULTS_DIR / "pretrained_13decoders_prior_audit.csv", index=False)
    df_curves.to_csv(RESULTS_DIR / "pretrained_13decoders_rank_curves.csv", index=False)

    print("=== 13 PRETRAINED DECODERS & GLOBAL MEAN-SHIFT PRIORS (BN0 CALIBRATED) ===")
    print(
        df_priors[
            ["decoder", "modality", "qc_status", "prior_l2_norm", "n_up_train_mean", "x_ctrl_train_mean", "task_weights_0_7"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
