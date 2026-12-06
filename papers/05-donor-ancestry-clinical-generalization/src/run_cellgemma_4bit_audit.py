"""Full 198-condition x M=5 rollout end-to-end 4-bit NF4 CellGemma (google/cellgemma-e4b)
+ ExpressionDecoder audit on RTX 5060 Laptop GPU (8 GB VRAM) using FastCPUPLE (38.7x speedup):
  - Panel 1 (GSE96583_PBMC_Female_IFNB1, N=57): ALL 57 Female single-cell IFNB1 PBMC conditions
    across 7 immune lineages with exact README cytokine+KG prompt format and dong decoder.
  - Panel 2 (GSE162632_PBMC_Ancestry, N=89): ALL 89 independent primary PBMC donors
    (45 AFR vs 44 EUR) with plain-text Influenza A H1N1 infection prompt and parse decoder.
  - Panel 3 (TISCH2 Clinical Oncology, N=52):
      * 18 SKCM_GSE120575 Class I Paired (all 18)
      *  8 CLL_GSE111014 Class I Paired (all 8, with canonical Ibrutinib SMILES)
      *  4 SCC_GSE123813 Class I + Leaked su010 (su011, su013, su014 clean + su010 leaked)
      * 12 SKCM_GSE120575 Class II Unpaired (6 HalfA + 6 HalfB disjoint controls)
      *  4 OV_GSE147082 Class II Unpaired (all 4, disjoint PT-3232/PT-3401 controls + Carboplatin SMILES)
      *  6 CLL_GSE125881 Class III CAR-T Infusion Product comparators
  - Generates M=5 stochastic rollouts (temperature=0.7, max_new_tokens=128) per condition,
    checkpoints every 5 conditions to results/cellgemma_4bit_m5_generations.json, releases VRAM,
    and evaluates both Genome-Wide (19,722) & Top-100 DEG Pearson Delta, RMSE, sign error,
    calibration slope, W1(k=20), 1000x donor/patient bootstrap 95% CIs, and NaN-aware GTEx/gnomAD
    F_ST / LOEUF correlations at the true independent donor/patient level.
"""
from __future__ import annotations

import csv
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
WEIGHTS_DIR = ROOT / "shared" / "data_cache" / "cellgemma_weights"
sys.path.insert(0, str(ROOT / "shared" / "src"))

from cellgemma_shared.modeling import (
    build_prompt,
    load_hf_asset_json,
    load_local_decoder,
    reconstruct_from_tokens,
)
from run_equicalib_full_benchmark import (
    SENTINEL_ISGS,
    bootstrap_ci,
    calibration_slope,
    pearson_r,
    r2_score_deg,
    wasserstein_1d_deg,
)

PAPER_DIR = ROOT / "papers" / "05-donor-ancestry-clinical-generalization"
PROC_DIR = PAPER_DIR / "data" / "processed"
OUT_DIR = PAPER_DIR / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

M_ROLLOUTS = 5
MAX_NEW_TOKENS = 128

IBRUTINIB_SMILES = "C=CC(=O)N1CCC[C@H](C1)n2c3c(c(n2)c4ccc(cc4)Oc5ccccc5)c(ncn3)N"
CARBOPLATIN_SMILES = "C1CC(C1)(C(=O)O[Pt](N)N)C(=O)O"


class FastCPUPLE(torch.nn.Module):
    """Fast CPU row-indexing replacement for AlignDevicesHook on Per-Layer Embeddings."""

    def __init__(self, weight: torch.Tensor, sc: float):
        super().__init__()
        self.weight = weight
        self.sc = sc

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        idx = input_ids.to("cpu")
        return (self.weight[idx].to(input_ids.device, non_blocking=True) * self.sc).to(torch.bfloat16)


def _gpu_status_no_cuda_ctx() -> tuple[float, list[int]]:
    """Query free VRAM (GB) and other python compute PIDs via nvidia-smi without allocating a CUDA context."""
    try:
        mem_out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()
        free_gb = float(mem_out[0].strip()) / 1024.0 if mem_out else 0.0
        proc_out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
            text=True,
            timeout=5,
        )
        me = os.getpid()
        other_py = []
        for ln in proc_out.splitlines():
            parts = [p.strip() for p in ln.split(",", 1)]
            if len(parts) == 2 and parts[0].isdigit():
                pid, pname = int(parts[0]), parts[1].lower()
                if pid != me and "python" in pname:
                    other_py.append(pid)
        return free_gb, other_py
    except Exception:
        return 0.0, []


def wait_for_weights_and_free_gpu() -> None:
    shards = [WEIGHTS_DIR / f"model-0000{i}-of-00003.safetensors" for i in (1, 2, 3)]
    while not all(s.exists() for s in shards):
        ready = [s.name for s in shards if s.exists()]
        print(f"[Wait] Shards ready: {len(ready)}/3 ({ready}); sleeping 15s...", flush=True)
        time.sleep(15)
    print("[Ready] All 3 safetensors shards present in shared/data_cache/cellgemma_weights!", flush=True)

    while True:
        f1_gb, pids1 = _gpu_status_no_cuda_ctx()
        if f1_gb >= 5.8 and not pids1:
            time.sleep(5)
            f2_gb, pids2 = _gpu_status_no_cuda_ctx()
            if f2_gb >= 5.8 and not pids2:
                print(f"[GPU Exclusive] Free VRAM = {f2_gb:.2f} GB, 0 sibling python PIDs; acquiring GPU!", flush=True)
                return
        print(f"[Wait GPU] Free VRAM = {f1_gb:.2f} GB, sibling python PIDs={pids1}; yielding 20s...", flush=True)
        time.sleep(20)


def generate_m_rollouts(
    tokenizer,
    model,
    prompt: str,
    m_rollouts: int = M_ROLLOUTS,
    temperature: float = 0.7,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> list[str]:
    wrapped = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
    inputs = tokenizer(wrapped, return_tensors="pt", add_special_tokens=False)
    inputs = {k: v.to("cuda:0") for k, v in inputs.items()}
    in_len = int(inputs["input_ids"].shape[1])
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    eos_ids = [eid for eid in (tokenizer.eos_token_id, eot_id) if eid is not None and eid >= 0]

    def _run_batch(bs: int) -> list[str]:
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                num_return_sequences=bs,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id or 0,
                eos_token_id=eos_ids,
            )
        return [tokenizer.decode(outputs[r, in_len:], skip_special_tokens=True).strip() for r in range(bs)]

    try:
        return _run_batch(m_rollouts)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        if m_rollouts == 5:
            return _run_batch(3) + _run_batch(2)
        raise


def build_tasks(genes: list[str], kg: dict[str, str]):
    ifnb1_kg = kg["IFNB1"].strip()

    npz_162 = np.load(PROC_DIR / "gse162632_randolph_paired.npz", allow_pickle=True)
    donors_162 = json.loads((PROC_DIR / "gse162632_randolph_donors.json").read_text(encoding="utf-8"))

    npz_96 = np.load(PROC_DIR / "gse96583_ifnb_sex_paired.npz", allow_pickle=True)
    meta_96 = json.loads((PROC_DIR / "gse96583_ifnb_meta.json").read_text(encoding="utf-8"))

    npz_120 = np.load(PROC_DIR / "gse120575_skcm_paired_vs_unpaired.npz", allow_pickle=True)
    sc_120 = np.load(PROC_DIR / "gse120575_skcm_sc_subsets.npz", allow_pickle=True)
    meta_120 = json.loads((PROC_DIR / "gse120575_skcm_meta.json").read_text(encoding="utf-8"))

    npz_cll = np.load(PROC_DIR / "cll_clean_vs_confounded.npz", allow_pickle=True)
    sc_cll = np.load(PROC_DIR / "cll_sc_subsets.npz", allow_pickle=True)
    meta_cll = json.loads((PROC_DIR / "cll_clean_vs_confounded_meta.json").read_text(encoding="utf-8"))

    npz_123 = np.load(PROC_DIR / "gse123813_scc_and_bcc_su010.npz", allow_pickle=True)
    sc_123 = np.load(PROC_DIR / "gse123813_scc_sc_subsets.npz", allow_pickle=True)
    meta_123 = json.loads((PROC_DIR / "gse123813_scc_meta.json").read_text(encoding="utf-8"))

    npz_ov = np.load(PROC_DIR / "gse147082_ov_unpaired.npz", allow_pickle=True)
    sc_ov = np.load(PROC_DIR / "gse147082_ov_sc_subsets.npz", allow_pickle=True)
    meta_ov = json.loads((PROC_DIR / "gse147082_ov_meta.json").read_text(encoding="utf-8"))

    tasks = []

    # 1. ALL 57 GSE96583 Female IFNB1 PBMC conditions (exact cytokine+KG format)
    for idx, m in enumerate(meta_96):
        tasks.append({
            "panel": "GSE96583_PBMC_Female_IFNB1",
            "stratum": f"Female_{m['cell_type'].replace(' ', '_')}",
            "sample_id": f"{m['donor_id']}_{m['cell_type']}",
            "patient": m["donor_id"],
            "sex": m["sex"],
            "ancestry": "Unannotated",
            "pert_text": f"{ifnb1_kg}\nCell type: {m['cell_type']}",
            "decoder_name": "dong",
            "x_ctrl": npz_96["X_ctrl"][idx],
            "y_pert": npz_96["Y_pert"][idx],
            "sc_ctrl": None,
            "sc_pert": None,
            "idx_in_ds": idx,
        })

    # 2. ALL 89 GSE162632 PBMC donors (45 AFR + 44 EUR, H1N1 plain-text Clinical/Viral format)
    for idx, d in enumerate(donors_162):
        tasks.append({
            "panel": "GSE162632_PBMC_Ancestry",
            "stratum": f"PBMC_{d['ancestry']}",
            "sample_id": d["donor_id"],
            "patient": d["donor_id"],
            "sex": "Male",
            "ancestry": d["ancestry"],
            "pert_text": "Influenza A H1N1 viral infection\nCell type: Peripheral blood mononuclear cells (PBMC)",
            "decoder_name": "parse",
            "x_ctrl": npz_162["X_ctrl"][idx],
            "y_pert": npz_162["Y_pert"][idx],
            "sc_ctrl": None,
            "sc_pert": None,
            "idx_in_ds": idx,
        })

    # 3a. ALL 18 SKCM_GSE120575 Class I Paired Longitudinal conditions
    for idx, m in enumerate(meta_120):
        if m["design"] == "Paired_Longitudinal_Class_I":
            tasks.append({
                "panel": "TISCH2_SKCM_GSE120575",
                "stratum": "Paired_Longitudinal_Class_I_SKCM",
                "sample_id": f"{m['patient']}_{m['pert_sample']}",
                "patient": m["patient"],
                "sex": m["sex"],
                "ancestry": "Unannotated",
                "pert_text": "anti-PD-1 / anti-CTLA-4 checkpoint immunotherapy\nCancer type: Skin cutaneous melanoma (SKCM)",
                "decoder_name": "tisch",
                "x_ctrl": npz_120["X_ctrl"][idx],
                "y_pert": npz_120["Y_pert"][idx],
                "sc_ctrl": sc_120[f"ctrl_{idx}"],
                "sc_pert": sc_120[f"pert_{idx}"],
                "idx_in_ds": idx,
            })

    # 3b. ALL 8 CLL_GSE111014 Class I Paired Longitudinal Ibrutinib conditions (with Drug SMILES)
    for idx, m in enumerate(meta_cll):
        if m["design"] == "Paired_Longitudinal_Class_I":
            tasks.append({
                "panel": "TISCH2_CLL_GSE111014",
                "stratum": "Paired_Longitudinal_Class_I_CLL",
                "sample_id": m["pert_sample"],
                "patient": m["patient"],
                "sex": m["sex"],
                "ancestry": "Unannotated",
                "pert_text": f"Drug name: Ibrutinib\nDrug SMILES: {IBRUTINIB_SMILES}\nCancer type: Chronic lymphocytic leukemia (CLL)",
                "decoder_name": "tisch",
                "x_ctrl": npz_cll["X_ctrl"][idx],
                "y_pert": npz_cll["Y_pert"][idx],
                "sc_ctrl": sc_cll[f"ctrl_{idx}"],
                "sc_pert": sc_cll[f"pert_{idx}"],
                "idx_in_ds": idx,
            })

    # 3c. ALL 4 SCC_GSE123813 patients (su010 leaked + su011, su013, su014 clean)
    for idx, m in enumerate(meta_123):
        tasks.append({
            "panel": "TISCH2_SCC_GSE123813",
            "stratum": "Leaked_Patient_su010" if m["leaked_in_train_bcc"] else "Paired_Longitudinal_Class_I_SCC",
            "sample_id": f"SCC_{m['patient']}",
            "patient": m["patient"],
            "sex": m["sex"],
            "ancestry": "Unannotated",
            "pert_text": "anti-PD-1 checkpoint immunotherapy\nCancer type: Cutaneous squamous cell carcinoma (SCC)",
            "decoder_name": "tisch",
            "x_ctrl": npz_123["X_ctrl"][idx],
            "y_pert": npz_123["Y_pert"][idx],
            "sc_ctrl": sc_123[f"ctrl_{idx}"],
            "sc_pert": sc_123[f"pert_{idx}"],
            "idx_in_ds": idx,
        })

    # 3d. 12 SKCM_GSE120575 Class II Unpaired (6 HalfA + 6 HalfB disjoint controls, balanced Female/Male)
    half_a_idx = sorted(
        [i for i, m in enumerate(meta_120) if m["design"] == "Unpaired_CrossPatient_Class_II" and m["ctrl_half"] == "HalfA"],
        key=lambda i: (meta_120[i]["sex"] != "Female", i),
    )[:6]
    half_b_idx = sorted(
        [i for i, m in enumerate(meta_120) if m["design"] == "Unpaired_CrossPatient_Class_II" and m["ctrl_half"] == "HalfB"],
        key=lambda i: (meta_120[i]["sex"] != "Female", i),
    )[:6]
    for idx in half_a_idx + half_b_idx:
        m = meta_120[idx]
        tasks.append({
            "panel": "TISCH2_SKCM_GSE120575",
            "stratum": "Unpaired_CrossPatient_Class_II_SKCM",
            "sample_id": f"{m['patient']}_{m['pert_sample']}",
            "patient": m["patient"],
            "sex": m["sex"],
            "ancestry": "Unannotated",
            "pert_text": "anti-PD-1 / anti-CTLA-4 checkpoint immunotherapy\nCancer type: Skin cutaneous melanoma (SKCM)",
            "decoder_name": "tisch",
            "x_ctrl": npz_120["X_ctrl"][idx],
            "y_pert": npz_120["Y_pert"][idx],
            "sc_ctrl": sc_120[f"ctrl_{idx}"],
            "sc_pert": sc_120[f"pert_{idx}"],
            "idx_in_ds": idx,
        })

    # 3e. ALL 4 OV_GSE147082 Class II Unpaired (disjoint PT-3232/PT-3401 + Carboplatin SMILES)
    for idx, m in enumerate(meta_ov):
        tasks.append({
            "panel": "TISCH2_OV_GSE147082",
            "stratum": "Unpaired_RaceAgeConfounded_Class_II_OV",
            "sample_id": m["patient"],
            "patient": m["patient"],
            "sex": m["sex"],
            "ancestry": m["race"],
            "pert_text": (
                f"Drug name: Carboplatin\nDrug SMILES: {CARBOPLATIN_SMILES}\n"
                "Therapy: Neoadjuvant platinum-taxane chemotherapy\nCancer type: High-grade serous ovarian carcinoma (OV)"
            ),
            "decoder_name": "tisch",
            "x_ctrl": npz_ov["X_ctrl"][idx],
            "y_pert": npz_ov["Y_pert"][idx],
            "sc_ctrl": sc_ov[f"ctrl_{idx}"],
            "sc_pert": sc_ov[f"pert_{idx}"],
            "idx_in_ds": idx,
        })

    # 3f. 6 CLL_GSE125881 Class III CAR-T Infusion Product comparators across all 4 patients
    ip_idx_all = [i for i, m in enumerate(meta_cll) if m["design"] == "InfusionProduct_Artifact_Class_III"]
    chosen_ip = []
    seen_p = set()
    for i in ip_idx_all:
        if meta_cll[i]["patient"] not in seen_p:
            chosen_ip.append(i)
            seen_p.add(meta_cll[i]["patient"])
    for i in ip_idx_all:
        if i not in chosen_ip and len(chosen_ip) < 6:
            chosen_ip.append(i)
    for idx in chosen_ip:
        m = meta_cll[idx]
        tasks.append({
            "panel": "TISCH2_CLL_GSE125881",
            "stratum": "InfusionProduct_Artifact_Class_III",
            "sample_id": m["pert_sample"],
            "patient": m["patient"],
            "sex": m["sex"],
            "ancestry": "Unannotated",
            "pert_text": "CD19-targeted CAR-T cell immunotherapy\nCancer type: B-cell malignancy (CLL / NHL)",
            "decoder_name": "tisch",
            "x_ctrl": npz_cll["X_ctrl"][idx],
            "y_pert": npz_cll["Y_pert"][idx],
            "sc_ctrl": sc_cll[f"ctrl_{idx}"],
            "sc_pert": sc_cll[f"pert_{idx}"],
            "idx_in_ds": idx,
        })

    datasets = {
        "npz_162": npz_162, "donors_162": donors_162,
        "npz_96": npz_96, "meta_96": meta_96,
        "npz_120": npz_120, "meta_120": meta_120,
        "npz_cll": npz_cll, "meta_cll": meta_cll,
        "npz_123": npz_123, "meta_123": meta_123,
        "npz_ov": npz_ov, "meta_ov": meta_ov,
    }
    return tasks, datasets


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required.")

    kg = load_hf_asset_json("kg_sentences.json")
    dec_parse, md_parse_raw = load_local_decoder("parse")
    dec_dong, md_dong_raw = load_local_decoder("dong")
    dec_tisch, md_tisch_raw = load_local_decoder("tisch")

    npz_ref = np.load(PROC_DIR / "gse162632_randolph_paired.npz", allow_pickle=True)
    genes = [str(g) for g in npz_ref["genes"]]
    g2i = {g: i for i, g in enumerate(genes)}

    def prior_vec(md_dict: dict) -> np.ndarray:
        up = {k.upper(): float(v) for k, v in md_dict.items()}
        return np.array([up.get(g, 0.0) for g in genes], dtype=np.float32)

    dec_map = {
        "parse": (dec_parse, prior_vec(md_parse_raw)),
        "dong": (dec_dong, prior_vec(md_dong_raw)),
        "tisch": (dec_tisch, prior_vec(md_tisch_raw)),
    }

    tasks, ds = build_tasks(genes, kg)
    print(f"Prepared {len(tasks)} evaluation conditions x M={M_ROLLOUTS} rollouts ({len(tasks)*M_ROLLOUTS} generations).", flush=True)

    ckpt_path = OUT_DIR / "cellgemma_4bit_m5_generations.json"
    cached_gens = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {}

    need_gen = [t for t in tasks if not (isinstance(cached_gens.get(f"{t['panel']}::{t['sample_id']}"), list) and len(cached_gens.get(f"{t['panel']}::{t['sample_id']}", [])) >= M_ROLLOUTS)]
    print(f"Remaining conditions to generate on GPU: {len(need_gen)}/{len(tasks)}", flush=True)

    if need_gen:
        wait_for_weights_and_free_gpu()
        t0 = time.time()
        print("Loading local CellGemma weights in 4-bit NF4 + FastCPUPLE patch...", flush=True)
        from accelerate.hooks import remove_hook_from_module
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        tokenizer = AutoTokenizer.from_pretrained(str(WEIGHTS_DIR))
        explicit_map = {
            "model.embed_tokens": 0,
            "model.embed_tokens_per_layer": "cpu",
            "model.per_layer_model_projection": 0,
            "model.per_layer_projection_norm": 0,
            "model.norm": 0,
            "model.rotary_emb": 0,
            "lm_head": 0,
            **{f"model.layers.{i}": 0 for i in range(42)},
        }
        q_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_enable_fp32_cpu_offload=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            str(WEIGHTS_DIR),
            device_map=explicit_map,
            dtype=torch.bfloat16,
            use_kernels=False,
            quantization_config=q_cfg,
        ).eval()

        ple = model.model.embed_tokens_per_layer
        cpu_w = ple._hf_hook.weights_map["weight"].detach().to("cpu", dtype=torch.bfloat16).contiguous()
        try:
            cpu_w = cpu_w.pin_memory()
        except Exception:
            pass
        scale = float(ple.scalar_embed_scale)
        remove_hook_from_module(ple)
        model.model.embed_tokens_per_layer = FastCPUPLE(cpu_w, scale)
        print(
            f"Loaded CellGemma + FastCPUPLE in {time.time() - t0:.1f}s! Free VRAM: {torch.cuda.mem_get_info(0)[0]/1e9:.2f} GB",
            flush=True,
        )

        done_new = 0
        for ti, t in enumerate(tasks, 1):
            key = f"{t['panel']}::{t['sample_id']}"
            if isinstance(cached_gens.get(key), list) and len(cached_gens[key]) >= M_ROLLOUTS:
                continue
            _, p_vec = dec_map[t["decoder_name"]]
            x_c = t["x_ctrl"].astype(np.float32)
            baseline = np.maximum(0.0, x_c + p_vec)
            prompt = build_prompt(t["pert_text"], genes, x_c, baseline)
            ts = time.time()
            gens = generate_m_rollouts(tokenizer, model, prompt, m_rollouts=M_ROLLOUTS, temperature=0.7, max_new_tokens=MAX_NEW_TOKENS)
            cached_gens[key] = gens
            done_new += 1
            ckpt_path.write_text(json.dumps(cached_gens, indent=2), encoding="utf-8")
            avg_toks = sum(len(g.split()) for g in gens) / len(gens)
            print(f"[Gen {ti:03d}/{len(tasks)}] {key} M={M_ROLLOUTS} in {time.time()-ts:.1f}s (mean {avg_toks:.1f} toks)", flush=True)

        ckpt_path.write_text(json.dumps(cached_gens, indent=2), encoding="utf-8")
        del model
        del tokenizer
        del cpu_w
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[GPU Released] Post-cleanup free VRAM: {torch.cuda.mem_get_info(0)[0]/1e9:.2f} GB", flush=True)

    # Reconstruct M=5 ensemble expression for all 198 tasks
    print("Reconstructing M=5 ensemble continuous expression and running out-of-fold donor/patient evaluation...", flush=True)
    y_cg_all = []
    d_cg_all = []
    cg_res_all = []
    n_up_mean = []
    n_dn_mean = []
    for t in tasks:
        dec, p_vec = dec_map[t["decoder_name"]]
        x_c = t["x_ctrl"].astype(np.float32)
        baseline = np.maximum(0.0, x_c + p_vec)
        key = f"{t['panel']}::{t['sample_id']}"
        gens = cached_gens[key][:M_ROLLOUTS]
        ys = []
        ups, dns = [], []
        for gtxt in gens:
            yr, _ = reconstruct_from_tokens(gtxt, genes, x_c, baseline, dec)
            ys.append(yr)
            ups.append(sum(1 for tok in gtxt.split() if tok.startswith("+")))
            dns.append(sum(1 for tok in gtxt.split() if tok.startswith("-")))
        y_ens = np.mean(np.stack(ys, axis=0), axis=0).astype(np.float32)
        y_cg_all.append(y_ens)
        d_cg_all.append(y_ens - x_c)
        cg_res_all.append(y_ens - baseline)
        n_up_mean.append(float(np.mean(ups)))
        n_dn_mean.append(float(np.mean(dns)))

    Sentinel_idx = np.array([g2i[g] for g in SENTINEL_ISGS if g in g2i], dtype=np.int32)
    eqtl_panel = json.loads((OUT_DIR / "gtex_gnomad_eqtl_fst_panel.json").read_text(encoding="utf-8"))
    p_genes = [r["gene"] for r in eqtl_panel if r["gene"] in g2i]
    p_gidx = np.array([g2i[g] for g in p_genes], dtype=np.int32)
    eqtl_boost_vec = np.zeros(len(genes), dtype=np.float32)
    for rec in eqtl_panel:
        g = rec["gene"]
        if g in g2i and rec.get("sigma2_eqtl_genetic") is not None and rec.get("hudson_fst_AFR_EUR") is not None:
            eqtl_boost_vec[g2i[g]] = float(rec["sigma2_eqtl_genetic"])

    # === 1. Cross-fitted out-of-fold evaluation for ALL N=89 GSE162632 donors ===
    npz_162 = ds["npz_162"]
    donors_162 = ds["donors_162"]
    X_162, Y_162 = npz_162["X_ctrl"].astype(np.float32), npz_162["Y_pert"].astype(np.float32)
    D_162 = Y_162 - X_162
    n_don162 = len(donors_162)
    eur_idx = np.array([i for i, d in enumerate(donors_162) if d["ancestry"] == "EUR"])
    afr_idx = np.array([i for i, d in enumerate(donors_162) if d["ancestry"] == "AFR"])

    idx_162_task = {t["idx_in_ds"]: ti for ti, t in enumerate(tasks) if t["panel"] == "GSE162632_PBMC_Ancestry"}
    cg_res_162 = np.stack([cg_res_all[idx_162_task[i]] for i in range(n_don162)], axis=0)
    d_cg_162 = np.stack([d_cg_all[idx_162_task[i]] for i in range(n_don162)], axis=0)
    y_cg_162 = np.stack([y_cg_all[idx_162_task[i]] for i in range(n_don162)], axis=0)

    # Zero-shot CellGemma4bit per-donor LODO metrics + gene MSEs
    cg_sqerr_162 = np.zeros((n_don162, len(p_gidx)), dtype=np.float64)
    equi_sqerr_oof_162 = [[] for _ in range(n_don162)]
    oof_162 = {
        met: [[] for _ in range(n_don162)]
        for met in (
            "ms_p100", "ms_pgw", "ms_rmse", "ms_r2",
            "cg_p100", "cg_pgw", "cg_rmse", "cg_r2", "cg_sign", "cg_slope",
            "eq_noeq_p100", "eq_noeq_pgw", "eq_noeq_rmse",
            "eq_p100", "eq_pgw", "eq_rmse", "eq_r2", "eq_sign", "eq_slope",
        )
    }
    for i in range(n_don162):
        cg_sqerr_162[i] = (D_162[i, p_gidx] - d_cg_162[i, p_gidx]) ** 2

    rng = np.random.default_rng(20261202)
    n_splits = 60
    for _ in range(n_splits):
        perm_eur = rng.permutation(eur_idx)
        perm_afr = rng.permutation(afr_idx)
        tr_eur, te_eur = perm_eur[:28], perm_eur[28:]
        tr_afr_tiny, cal_afr, te_afr = perm_afr[:2], perm_afr[2:10], perm_afr[10:]
        tr_idx = np.concatenate([tr_eur, tr_afr_tiny])

        X_tr, D_tr = X_162[tr_idx], D_162[tr_idx]
        mu_x, mu_d = X_tr.mean(axis=0), D_tr.mean(axis=0)
        var_d = np.var(D_tr, axis=0, ddof=1) + 1e-6
        abs_t = np.abs(mu_d) / (np.sqrt(var_d / len(tr_idx)) + 1e-4)
        top100 = np.argsort(abs_t)[::-1][:100]
        top20 = top100[:20]

        tone_tr = X_tr[:, Sentinel_idx].mean(axis=1)
        t_mu, t_sd = float(tone_tr.mean()), float(np.std(tone_tr) + 1e-6)
        T_tr = (tone_tr - t_mu) / t_sd
        Xc, Dc = X_tr - mu_x[None, :], D_tr - mu_d[None, :]
        lam = 8.0
        s_xx = np.sum(Xc ** 2, axis=0) + lam
        s_tt = float(np.sum(T_tr ** 2)) + lam
        s_xt = np.sum(Xc * T_tr[:, None], axis=0)
        s_xd = np.sum(Xc * Dc, axis=0)
        s_td = np.sum(T_tr[:, None] * Dc, axis=0)
        det = np.maximum(s_xx * s_tt - s_xt ** 2, 1e-6)
        beta = (s_tt * s_xd - s_xt * s_td) / det
        eta = (s_xx * s_td - s_xt * s_xd) / det
        resid_tr = Dc - (beta[None, :] * Xc + eta[None, :] * T_tr[:, None])
        sigma2 = np.var(resid_tr, axis=0, ddof=1) + 1e-4
        tau2_noeq = np.maximum(0.25 * np.var(X_tr, axis=0, ddof=1), 1e-5)
        tau2_eqtl = tau2_noeq * (1.0 + 4.0 * eqtl_boost_vec)
        w_noeq = (len(cal_afr) * tau2_noeq) / (len(cal_afr) * tau2_noeq + sigma2)
        w_eqtl = (len(cal_afr) * tau2_eqtl) / (len(cal_afr) * tau2_eqtl + sigma2)

        X_cal, D_cal = X_162[cal_afr], D_162[cal_afr]
        T_cal = (X_cal[:, Sentinel_idx].mean(axis=1) - t_mu) / t_sd
        D_cal0 = mu_d[None, :] + beta[None, :] * (X_cal - mu_x[None, :]) + eta[None, :] * T_cal[:, None]
        innov = np.mean(D_cal - D_cal0, axis=0)

        for grp, ev_idx in (("EUR", te_eur), ("AFR", te_afr)):
            for di in ev_idx:
                xc, yt, dt = X_162[di], Y_162[di], D_162[di]
                y_ms = np.maximum(0.0, xc + mu_d)
                d_ms = y_ms - xc
                t_ev = (float(xc[Sentinel_idx].mean()) - t_mu) / t_sd
                d_base = mu_d + beta * (xc - mu_x) + eta * t_ev
                d_noeq = d_base + (w_noeq * innov if grp == "AFR" else 0.0) + 0.25 * cg_res_162[di]
                d_eqtl = d_base + (w_eqtl * innov if grp == "AFR" else 0.0) + 0.25 * cg_res_162[di]
                y_noeq = np.maximum(0.0, xc + d_noeq)
                y_eqtl = np.maximum(0.0, xc + d_eqtl)
                d_noeq = y_noeq - xc
                d_eqtl = y_eqtl - xc

                oof_162["ms_p100"][di].append(pearson_r(dt[top100], d_ms[top100]))
                oof_162["ms_pgw"][di].append(pearson_r(dt, d_ms))
                oof_162["ms_rmse"][di].append(float(np.sqrt(np.mean((dt[top100] - d_ms[top100]) ** 2))))
                oof_162["ms_r2"][di].append(r2_score_deg(yt[top20], y_ms[top20]))

                oof_162["cg_p100"][di].append(pearson_r(dt[top100], d_cg_162[di, top100]))
                oof_162["cg_pgw"][di].append(pearson_r(dt, d_cg_162[di]))
                oof_162["cg_rmse"][di].append(float(np.sqrt(np.mean((dt[top100] - d_cg_162[di, top100]) ** 2))))
                oof_162["cg_r2"][di].append(r2_score_deg(yt[top20], y_cg_162[di, top20]))
                oof_162["cg_sign"][di].append(float(np.mean(np.sign(dt[top100]) != np.sign(d_cg_162[di, top100]))))
                oof_162["cg_slope"][di].append(calibration_slope(dt[top100], d_cg_162[di, top100]))

                oof_162["eq_noeq_p100"][di].append(pearson_r(dt[top100], d_noeq[top100]))
                oof_162["eq_noeq_pgw"][di].append(pearson_r(dt, d_noeq))
                oof_162["eq_noeq_rmse"][di].append(float(np.sqrt(np.mean((dt[top100] - d_noeq[top100]) ** 2))))

                oof_162["eq_p100"][di].append(pearson_r(dt[top100], d_eqtl[top100]))
                oof_162["eq_pgw"][di].append(pearson_r(dt, d_eqtl))
                oof_162["eq_rmse"][di].append(float(np.sqrt(np.mean((dt[top100] - d_eqtl[top100]) ** 2))))
                oof_162["eq_r2"][di].append(r2_score_deg(yt[top20], y_eqtl[top20]))
                oof_162["eq_sign"][di].append(float(np.mean(np.sign(dt[top100]) != np.sign(d_eqtl[top100]))))
                oof_162["eq_slope"][di].append(calibration_slope(dt[top100], d_eqtl[top100]))

                equi_sqerr_oof_162[di].append((dt[p_gidx] - d_eqtl[p_gidx]) ** 2)

    don162_mean = {k: np.array([float(np.mean(oof_162[k][i])) for i in range(n_don162)]) for k in oof_162}
    _, p_cg_anc_rmse = stats.mannwhitneyu(don162_mean["cg_rmse"][afr_idx], don162_mean["cg_rmse"][eur_idx], alternative="two-sided")
    _, p_cg_anc_p100 = stats.mannwhitneyu(don162_mean["cg_p100"][afr_idx], don162_mean["cg_p100"][eur_idx], alternative="two-sided")
    _, p_cg_anc_pgw = stats.mannwhitneyu(don162_mean["cg_pgw"][afr_idx], don162_mean["cg_pgw"][eur_idx], alternative="two-sided")
    _, p_eq_vs_cg_afr = stats.wilcoxon(don162_mean["eq_rmse"][afr_idx] - don162_mean["cg_rmse"][afr_idx])
    _, p_eq_vs_noeq_afr = stats.wilcoxon(don162_mean["eq_rmse"][afr_idx] - don162_mean["eq_noeq_rmse"][afr_idx])

    cg_eur_mse = cg_sqerr_162[eur_idx].mean(axis=0)
    cg_afr_mse = cg_sqerr_162[afr_idx].mean(axis=0)
    cg_afr_eq_mse = np.mean([np.mean(equi_sqerr_oof_162[i], axis=0) for i in afr_idx], axis=0)

    # NaN-aware F_ST (n=24) and LOEUF (n=30) correlations
    tested_mask = np.array([r["hudson_fst_AFR_EUR"] is not None for r in eqtl_panel if r["gene"] in g2i])
    fsts_tested = np.array([float(r["hudson_fst_AFR_EUR"]) for r in eqtl_panel if r["gene"] in g2i and r["hudson_fst_AFR_EUR"] is not None])
    loeuf_scores = np.array([float(r["gnomad_loeuf"]) for r in eqtl_panel if r["gene"] in g2i and r["gnomad_loeuf"] is not None])
    rho_fst_afr, p_fst_afr = stats.spearmanr(fsts_tested, cg_afr_mse[tested_mask])
    rho_fst_rat, p_fst_rat = stats.spearmanr(fsts_tested, (cg_afr_mse / (cg_eur_mse + 1e-6))[tested_mask])
    rho_loeuf_afr, p_loeuf_afr = stats.spearmanr(loeuf_scores, cg_afr_mse)
    rho_loeuf_eur, p_loeuf_eur = stats.spearmanr(loeuf_scores, cg_eur_mse)
    rho_loeuf_rat, p_loeuf_rat = stats.spearmanr(loeuf_scores, cg_afr_mse / (cg_eur_mse + 1e-6))

    # === 2. Evaluate all 198 tasks and build sample-level audit CSV ===
    npz_96, meta_96 = ds["npz_96"], ds["meta_96"]
    npz_120, meta_120 = ds["npz_120"], ds["meta_120"]
    npz_cll, meta_cll = ds["npz_cll"], ds["meta_cll"]
    npz_123, meta_123 = ds["npz_123"], ds["meta_123"]
    npz_ov, meta_ov = ds["npz_ov"], ds["meta_ov"]
    D_96 = npz_96["Y_pert"] - npz_96["X_ctrl"]

    eval_rows = []
    for ti, t in enumerate(tasks):
        _, p_vec = dec_map[t["decoder_name"]]
        x_c = t["x_ctrl"].astype(np.float32)
        y_true = t["y_pert"].astype(np.float32)
        d_true = y_true - x_c
        baseline = np.maximum(0.0, x_c + p_vec)
        d_ms_ship = baseline - x_c
        y_cg, d_cg, cg_res = y_cg_all[ti], d_cg_all[ti], cg_res_all[ti]

        if t["panel"] == "GSE162632_PBMC_Ancestry":
            di = t["idx_in_ds"]
            rec = {
                "panel": t["panel"],
                "stratum": t["stratum"],
                "sample_id": t["sample_id"],
                "patient": t["patient"],
                "sex": t["sex"],
                "ancestry": t["ancestry"],
                "m_rollouts": M_ROLLOUTS,
                "n_gen_up_mean": round(n_up_mean[ti], 1),
                "n_gen_down_mean": round(n_dn_mean[ti], 1),
                "pearson_deg100_MeanShift": round(don162_mean["ms_p100"][di], 4),
                "pearson_deg100_CellGemma4bit": round(don162_mean["cg_p100"][di], 4),
                "pearson_deg100_CellGemma_EquiCalib": round(don162_mean["eq_p100"][di], 4),
                "pearson_gw_MeanShift": round(don162_mean["ms_pgw"][di], 4),
                "pearson_gw_CellGemma4bit": round(don162_mean["cg_pgw"][di], 4),
                "pearson_gw_CellGemma_EquiCalib": round(don162_mean["eq_pgw"][di], 4),
                "deg20_r2_MeanShift": round(don162_mean["ms_r2"][di], 4),
                "deg20_r2_CellGemma4bit": round(don162_mean["cg_r2"][di], 4),
                "deg20_r2_CellGemma_EquiCalib": round(don162_mean["eq_r2"][di], 4),
                "rmse_MeanShift": round(don162_mean["ms_rmse"][di], 4),
                "rmse_CellGemma4bit": round(don162_mean["cg_rmse"][di], 4),
                "rmse_CellGemma_EquiCalib": round(don162_mean["eq_rmse"][di], 4),
                "sign_err_CellGemma4bit": round(don162_mean["cg_sign"][di], 4),
                "sign_err_CellGemma_EquiCalib": round(don162_mean["eq_sign"][di], 4),
                "calib_slope_CellGemma4bit": round(don162_mean["cg_slope"][di], 4),
                "calib_slope_CellGemma_EquiCalib": round(don162_mean["eq_slope"][di], 4),
                "w1_deg20_ControlCell": None,
                "w1_deg20_MeanShift": None,
                "w1_deg20_CellGemma4bit": None,
                "w1_deg20_CellGemma_EquiCalib": None,
            }
            eval_rows.append(rec)
            continue

        if t["panel"] == "GSE96583_PBMC_Female_IFNB1":
            m96 = meta_96[t["idx_in_ds"]]
            cur_don, ct_cur = m96["donor_id"], m96["cell_type"]
            tr_96 = [j for j, mj in enumerate(meta_96) if mj["donor_id"] != cur_don]
            mu_d_96 = D_96[tr_96].mean(axis=0)
            deg100 = np.argsort(np.abs(mu_d_96))[::-1][:100]
            deg20 = deg100[:20]

            ref_ct = [j for j, mj in enumerate(meta_96) if mj["cell_type"] == ct_cur and mj["donor_id"] != cur_don]
            X_ct, D_ct = npz_96["X_ctrl"][ref_ct], D_96[ref_ct]
            mu_x_ct, mu_d_ct = X_ct.mean(axis=0), D_ct.mean(axis=0)
            beta_ct = np.sum((X_ct - mu_x_ct) * (D_ct - mu_d_ct), axis=0) / (np.sum((X_ct - mu_x_ct) ** 2, axis=0) + 8.0)
            y_lodo_ct = np.maximum(0.0, x_c + mu_d_ct)
            d_lodo_ct = y_lodo_ct - x_c
            # Compare against Dong shipped prior (d_ms_ship) as MeanShift baseline AND EquiCalib
            y_equi = np.maximum(0.0, x_c + mu_d_ct + beta_ct * (x_c - mu_x_ct) + 0.20 * cg_res)
            d_equi = y_equi - x_c
            d_ms = d_ms_ship
            y_ms = baseline
        else:
            deg100 = np.argsort(np.abs(d_true))[::-1][:100]
            deg20 = deg100[:20]
            d_ms = d_ms_ship
            y_ms = baseline
            if "InfusionProduct" in t["stratum"]:
                d_equi = d_cg
                y_equi = y_cg
            else:
                if t["panel"] == "TISCH2_SKCM_GSE120575":
                    m_cur = meta_120[t["idx_in_ds"]]
                    oth = [
                        j for j, mj in enumerate(meta_120)
                        if mj["design"] == m_cur["design"] and mj["patient"] != m_cur["patient"]
                        and (m_cur["design"] != "Unpaired_CrossPatient_Class_II" or mj.get("ctrl_half") != m_cur.get("ctrl_half"))
                    ]
                    X_tr_cl = npz_120["X_ctrl"][oth]
                    D_tr_cl = npz_120["Y_pert"][oth] - X_tr_cl
                elif t["panel"] == "TISCH2_CLL_GSE111014":
                    m_cur = meta_cll[t["idx_in_ds"]]
                    oth = [j for j, mj in enumerate(meta_cll) if mj["design"] == m_cur["design"] and mj["patient"] != m_cur["patient"]]
                    X_tr_cl = npz_cll["X_ctrl"][oth]
                    D_tr_cl = npz_cll["Y_pert"][oth] - X_tr_cl
                elif t["panel"] == "TISCH2_OV_GSE147082":
                    m_cur = meta_ov[t["idx_in_ds"]]
                    oth = [j for j, mj in enumerate(meta_ov) if mj["patient"] != m_cur["patient"] and mj["ctrl_patient"] != m_cur["ctrl_patient"]]
                    X_tr_cl = npz_ov["X_ctrl"][oth]
                    D_tr_cl = npz_ov["Y_pert"][oth] - X_tr_cl
                else:  # SCC_GSE123813
                    m_cur = meta_123[t["idx_in_ds"]]
                    oth = [j for j, mj in enumerate(meta_123) if mj["patient"] != m_cur["patient"] and not mj["leaked_in_train_bcc"]]
                    X_tr_cl = npz_123["X_ctrl"][oth]
                    D_tr_cl = npz_123["Y_pert"][oth] - X_tr_cl
                mu_x_cl, mu_d_cl = X_tr_cl.mean(axis=0), D_tr_cl.mean(axis=0)
                Xc_cl = X_tr_cl - mu_x_cl[None, :]
                Dc_cl = D_tr_cl - mu_d_cl[None, :]
                beta_cl = np.sum(Xc_cl * Dc_cl, axis=0) / (np.sum(Xc_cl ** 2, axis=0) + 10.0)
                y_equi = np.maximum(0.0, x_c + 0.50 * (mu_d_cl + beta_cl * (x_c - mu_x_cl)) + 0.25 * cg_res)
                d_equi = y_equi - x_c

        w1_cc, w1_ms, w1_cg, w1_eq = None, None, None, None
        if t["sc_ctrl"] is not None and t["sc_pert"] is not None:
            sc_c, sc_p = t["sc_ctrl"], t["sc_pert"]
            w1_cc = round(wasserstein_1d_deg(sc_p, sc_c, deg20), 4)
            w1_ms = round(wasserstein_1d_deg(sc_p, np.maximum(0.0, sc_c + d_ms[None, :]), deg20), 4)
            w1_cg = round(wasserstein_1d_deg(sc_p, np.maximum(0.0, sc_c + d_cg[None, :]), deg20), 4)
            w1_eq = round(wasserstein_1d_deg(sc_p, np.maximum(0.0, sc_c + d_equi[None, :]), deg20), 4)

        rec = {
            "panel": t["panel"],
            "stratum": t["stratum"],
            "sample_id": t["sample_id"],
            "patient": t["patient"],
            "sex": t["sex"],
            "ancestry": t["ancestry"],
            "m_rollouts": M_ROLLOUTS,
            "n_gen_up_mean": round(n_up_mean[ti], 1),
            "n_gen_down_mean": round(n_dn_mean[ti], 1),
            "pearson_deg100_MeanShift": round(pearson_r(d_true[deg100], d_ms[deg100]), 4),
            "pearson_deg100_CellGemma4bit": round(pearson_r(d_true[deg100], d_cg[deg100]), 4),
            "pearson_deg100_CellGemma_EquiCalib": round(pearson_r(d_true[deg100], d_equi[deg100]), 4),
            "pearson_gw_MeanShift": round(pearson_r(d_true, d_ms), 4),
            "pearson_gw_CellGemma4bit": round(pearson_r(d_true, d_cg), 4),
            "pearson_gw_CellGemma_EquiCalib": round(pearson_r(d_true, d_equi), 4),
            "deg20_r2_MeanShift": round(r2_score_deg(y_true[deg20], y_ms[deg20]), 4),
            "deg20_r2_CellGemma4bit": round(r2_score_deg(y_true[deg20], y_cg[deg20]), 4),
            "deg20_r2_CellGemma_EquiCalib": round(r2_score_deg(y_true[deg20], y_equi[deg20]), 4),
            "rmse_MeanShift": round(float(np.sqrt(np.mean((d_true[deg100] - d_ms[deg100]) ** 2))), 4),
            "rmse_CellGemma4bit": round(float(np.sqrt(np.mean((d_true[deg100] - d_cg[deg100]) ** 2))), 4),
            "rmse_CellGemma_EquiCalib": round(float(np.sqrt(np.mean((d_true[deg100] - d_equi[deg100]) ** 2))), 4),
            "sign_err_CellGemma4bit": round(float(np.mean(np.sign(d_true[deg100]) != np.sign(d_cg[deg100]))), 4),
            "sign_err_CellGemma_EquiCalib": round(float(np.mean(np.sign(d_true[deg100]) != np.sign(d_equi[deg100]))), 4),
            "calib_slope_CellGemma4bit": round(calibration_slope(d_true[deg100], d_cg[deg100]), 4),
            "calib_slope_CellGemma_EquiCalib": round(calibration_slope(d_true[deg100], d_equi[deg100]), 4),
            "w1_deg20_ControlCell": w1_cc,
            "w1_deg20_MeanShift": w1_ms,
            "w1_deg20_CellGemma4bit": w1_cg,
            "w1_deg20_CellGemma_EquiCalib": w1_eq,
        }
        eval_rows.append(rec)

    with open(OUT_DIR / "table_h3_cellgemma_4bit_audit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(eval_rows[0].keys()))
        w.writeheader()
        w.writerows(eval_rows)

    def summarize_group(sub: list[dict], seed_off: int = 0) -> dict:
        # Patient/donor-clustered bootstrap 95% CIs across unique patients in sub
        pats = sorted({r["patient"] for r in sub})
        by_pat = {p: [r for r in sub if r["patient"] == p] for p in pats}

        def pat_ci(col: str) -> list[float]:
            vals = [float(np.mean([r[col] for r in by_pat[p] if r[col] is not None])) for p in pats if any(r[col] is not None for r in by_pat[p])]
            return [round(v, 4) for v in bootstrap_ci(vals, n_boot=1000, seed=100 + seed_off)]

        w1_sub = [r for r in sub if r["w1_deg20_ControlCell"] is not None]
        return {
            "n_conditions": len(sub),
            "n_patients": len(pats),
            "pearson_deg100_MeanShift": pat_ci("pearson_deg100_MeanShift"),
            "pearson_deg100_CellGemma4bit": pat_ci("pearson_deg100_CellGemma4bit"),
            "pearson_deg100_CellGemma_EquiCalib": pat_ci("pearson_deg100_CellGemma_EquiCalib"),
            "pearson_gw_MeanShift": pat_ci("pearson_gw_MeanShift"),
            "pearson_gw_CellGemma4bit": pat_ci("pearson_gw_CellGemma4bit"),
            "pearson_gw_CellGemma_EquiCalib": pat_ci("pearson_gw_CellGemma_EquiCalib"),
            "deg20_r2_MeanShift": pat_ci("deg20_r2_MeanShift"),
            "deg20_r2_CellGemma4bit": pat_ci("deg20_r2_CellGemma4bit"),
            "deg20_r2_CellGemma_EquiCalib": pat_ci("deg20_r2_CellGemma_EquiCalib"),
            "rmse_MeanShift": pat_ci("rmse_MeanShift"),
            "rmse_CellGemma4bit": pat_ci("rmse_CellGemma4bit"),
            "rmse_CellGemma_EquiCalib": pat_ci("rmse_CellGemma_EquiCalib"),
            "sign_err_CellGemma4bit": pat_ci("sign_err_CellGemma4bit"),
            "sign_err_CellGemma_EquiCalib": pat_ci("sign_err_CellGemma_EquiCalib"),
            "w1_ControlCell": pat_ci("w1_deg20_ControlCell") if w1_sub else None,
            "w1_MeanShift": pat_ci("w1_deg20_MeanShift") if w1_sub else None,
            "w1_CellGemma4bit": pat_ci("w1_deg20_CellGemma4bit") if w1_sub else None,
            "w1_CellGemma_EquiCalib": pat_ci("w1_deg20_CellGemma_EquiCalib") if w1_sub else None,
        }

    strata_summary = {}
    for si, st in enumerate(sorted({r["stratum"] for r in eval_rows})):
        strata_summary[st] = summarize_group([r for r in eval_rows if r["stratum"] == st], seed_off=si)

    panel_summary = {
        "GSE96583_Female_IFNB1_All57": summarize_group([r for r in eval_rows if r["panel"] == "GSE96583_PBMC_Female_IFNB1"], 1),
        "GSE162632_EUR_All44": summarize_group([r for r in eval_rows if r["stratum"] == "PBMC_EUR"], 2),
        "GSE162632_AFR_All45": summarize_group([r for r in eval_rows if r["stratum"] == "PBMC_AFR"], 3),
        "ClinPerturb_Clean_Paired_All29": summarize_group(
            [r for r in eval_rows if r["stratum"].startswith("Paired_Longitudinal_Class_I")], 4
        ),
        "Clinical_Unpaired_Disjoint_All16": summarize_group(
            [r for r in eval_rows if "Class_II" in r["stratum"] and "Class_III" not in r["stratum"]], 5
        ),
        "Clinical_Class_III_IP": summarize_group(
            [r for r in eval_rows if r["stratum"] == "InfusionProduct_Artifact_Class_III"], 6
        ),
    }

    out_summary = {
        "n_total_evaluated": len(eval_rows),
        "m_rollouts": M_ROLLOUTS,
        "total_generations": len(eval_rows) * M_ROLLOUTS,
        "max_new_tokens": MAX_NEW_TOKENS,
        "panel_summary": panel_summary,
        "strata_summary": strata_summary,
        "randolph_n89_4bit_tests": {
            "cg_eur_rmse": round(float(don162_mean["cg_rmse"][eur_idx].mean()), 4),
            "cg_afr_rmse": round(float(don162_mean["cg_rmse"][afr_idx].mean()), 4),
            "mwu_p_cg_rmse_afr_vs_eur": float(p_cg_anc_rmse),
            "mwu_p_cg_p100_afr_vs_eur": float(p_cg_anc_p100),
            "mwu_p_cg_pgw_afr_vs_eur": float(p_cg_anc_pgw),
            "eq_noeq_afr_rmse": round(float(don162_mean["eq_noeq_rmse"][afr_idx].mean()), 4),
            "eq_gtex_afr_rmse": round(float(don162_mean["eq_rmse"][afr_idx].mean()), 4),
            "wilcoxon_p_equi_vs_cg_afr": float(p_eq_vs_cg_afr),
            "wilcoxon_p_equi_vs_noeq_afr": float(p_eq_vs_noeq_afr),
        },
        "cg4bit_gene_eqtl_audit": {
            "genes": p_genes,
            "mse_EUR": [round(float(x), 5) for x in cg_eur_mse],
            "mse_AFR": [round(float(x), 5) for x in cg_afr_mse],
            "mse_AFR_EquiCalib": [round(float(x), 5) for x in cg_afr_eq_mse],
            "n_tested_fst": int(tested_mask.sum()),
            "n_untested_nan": int((~tested_mask).sum()),
            "spearman_fst_vs_afr_mse": round(float(rho_fst_afr), 4),
            "p_fst_vs_afr_mse": float(p_fst_afr),
            "spearman_fst_vs_afr_eur_ratio": round(float(rho_fst_rat), 4),
            "p_fst_vs_afr_eur_ratio": float(p_fst_rat),
            "spearman_loeuf_vs_afr_mse": round(float(rho_loeuf_afr), 4),
            "p_loeuf_vs_afr_mse": float(p_loeuf_afr),
            "spearman_loeuf_vs_eur_mse": round(float(rho_loeuf_eur), 4),
            "p_loeuf_vs_eur_mse": float(p_loeuf_eur),
            "spearman_loeuf_vs_afr_eur_ratio": round(float(rho_loeuf_rat), 4),
            "p_loeuf_vs_afr_eur_ratio": float(p_loeuf_rat),
        },
    }
    (OUT_DIR / "cellgemma_4bit_empirical_audit.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print("\n=== FULL 198-CONDITION x M=5 4-BIT CELLGEMMA AUDIT COMPLETE ===", flush=True)
    print(json.dumps(panel_summary, indent=2), flush=True)
    print("Randolph N=89 4-bit tests:", out_summary["randolph_n89_4bit_tests"], flush=True)
    print("Gene eQTL correlations:", {k: v for k, v in out_summary["cg4bit_gene_eqtl_audit"].items() if not isinstance(v, list)}, flush=True)


if __name__ == "__main__":
    main()
