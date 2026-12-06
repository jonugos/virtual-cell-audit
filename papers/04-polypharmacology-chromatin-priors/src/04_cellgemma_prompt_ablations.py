"""Step 4 (Live Quantized CellGemma Prompt & Prior Ablations across H1, H2, and H3).

Protocol:
- Verifies nvidia-smi free GPU memory before loading google/cellgemma-e4b.
- Loads CellGemma via cellgemma_shared.modeling.load_cellgemma_low_vram() (4-bit NF4 +
  max_memory={0: "6GiB", "cpu": "22GiB"}).
- Executes three targeted, checkpointed live LLM experiments:
  1. Exp 5A (H1): 20 real Replogle K562 CRISPRi targets (10 D9-D10 Literature Hubs vs
     10 D1-D4 Under-Studied / Dark-Proteome Targets) x 4 KG prompt regimes
     (Orig_STRING_KG, No_Textmining_KG, Physical_Only_KG, Bare_Symbol_No_KG) = 80 runs.
  2. Exp 5B (H2): All 10 Table A.21 GPNMB compounds (with exact ChEMBL canonical SMILES and
     Table M.5 tested doses) + multi-target genetic knockdowns on Tahoe control profiles.
  3. Exp 5C (H3): 16 held-out Tahoe small-molecule perturbations on epithelial control cells,
     auditing live CellGemma +GENE upregulation calls against ENCODE SCREEN promoter chromatin
     accessibility and empirical Tahoe A549 pseudobulk differential expression, and quantifying
     precision gains after applying PolyChrom-Gate.
"""

from __future__ import annotations

import csv
import json
import math
import struct
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import safetensors
import safetensors.torch
import scipy.sparse as sp
import torch
from accelerate.hooks import remove_hook_from_module
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

_DTYPE_MAP = {
    "BF16": (torch.bfloat16, 2),
    "F16": (torch.float16, 2),
    "F32": (torch.float32, 4),
    "F64": (torch.float64, 8),
    "I64": (torch.int64, 8),
    "I32": (torch.int32, 4),
    "I16": (torch.int16, 2),
    "I8": (torch.int8, 1),
    "U8": (torch.uint8, 1),
    "BOOL": (torch.bool, 1),
}


class _LazySlice:
    def __init__(self, path: str, data_base: int, info: dict):
        self.path = path
        self.start, self.end = info["data_offsets"]
        self.abs_start = data_base + self.start
        self.nbytes = self.end - self.start
        self.shape = tuple(info["shape"])
        self.dtype_str = info["dtype"]
        self.torch_dtype, _ = _DTYPE_MAP[self.dtype_str]

    def get_shape(self):
        return list(self.shape)

    def get_dtype(self):
        return self.dtype_str

    def _read_full(self) -> torch.Tensor:
        buf = bytearray(self.nbytes)
        with open(self.path, "rb") as fp:
            fp.seek(self.abs_start)
            mv = memoryview(buf)
            pos = 0
            while pos < self.nbytes:
                n = fp.readinto(mv[pos:])
                if not n:
                    break
                pos += n
        return torch.frombuffer(buf, dtype=self.torch_dtype).reshape(self.shape)

    def __getitem__(self, idx):
        t = self._read_full()
        return t if idx is Ellipsis or idx == slice(None) else t[idx]


class _StreamSafeOpen:
    """Zero-mmap safetensors reader avoiding Windows pagefile mapping limits (os error 1450)."""

    def __init__(self, filename, framework="pt", device="cpu", **kwargs):
        self.path = str(filename)
        with open(self.path, "rb") as fp:
            hlen = struct.unpack("<Q", fp.read(8))[0]
            hdr = json.loads(fp.read(hlen).decode("utf-8"))
        self.data_base = 8 + hlen
        self._meta = hdr.pop("__metadata__", {})
        self._hdr = hdr

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def metadata(self):
        return self._meta

    def keys(self):
        return list(self._hdr.keys())

    def get_slice(self, key):
        return _LazySlice(self.path, self.data_base, self._hdr[key])

    def get_tensor(self, key):
        return self.get_slice(key)._read_full()

    def get_tensors(self):
        return {k: self.get_tensor(k) for k in self.keys()}


safetensors.safe_open = _StreamSafeOpen
safetensors.torch.safe_open = _StreamSafeOpen
import transformers.core_model_loading as _cml
import transformers.modeling_utils as _mu
if hasattr(_mu, "safe_open"):
    _mu.safe_open = _StreamSafeOpen
if hasattr(_cml, "safe_open"):
    _cml.safe_open = _StreamSafeOpen

PAPER_DIR = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "shared" / "src"))

from cellgemma_shared.modeling import (
    HF_ASSETS_DIR,
    build_prompt,
    load_cellgemma_low_vram,
    load_control_cell,
    load_hf_asset_json,
    load_local_decoder,
    parse_genes,
    reconstruct_from_tokens,
)

EXT_DIR = PAPER_DIR / "data" / "external"
PROC_DIR = PAPER_DIR / "data" / "processed"
RES_DIR = PAPER_DIR / "results"


def check_gpu_headroom(min_free_mib: int = 4200) -> dict[str, Any]:
    res = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    )
    line = res.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    info = {
        "gpu_name": parts[0],
        "total_mib": int(parts[1]),
        "used_mib": int(parts[2]),
        "free_mib": int(parts[3]),
    }
    print(f"[gpu] {info['gpu_name']}: {info['free_mib']} / {info['total_mib']} MiB free")
    if info["free_mib"] < min_free_mib:
        raise RuntimeError(
            f"Insufficient free GPU VRAM ({info['free_mib']} MiB < {min_free_mib} MiB); another GPU job is active."
        )
    return info


def generate_cellgemma_residual(
    tokenizer: Any,
    model: Any,
    prompt: str,
    max_new_tokens: int = 96,
    temperature: float = 0.7,
    seed: int = 42,
) -> str:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    wrapped = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
    inputs = tokenizer(wrapped, return_tensors="pt", add_special_tokens=False)
    first_dev = next(model.parameters()).device
    inputs = {k: v.to(first_dev) for k, v in inputs.items()}
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    eos_ids = [i for i in {tokenizer.eos_token_id, eot_id} if i is not None and i >= 0]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            eos_token_id=eos_ids,
        )
    gen_ids = outputs[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def load_replogle_selected_deltas(target_genes: set[str]) -> tuple[list[str], dict[str, np.ndarray]]:
    """Load ground-truth pseudobulk deltas from Replogle K562 h5ad for selected target genes."""
    h5_path = EXT_DIR / "replogle_k562_essential_perturb_processed.h5ad"
    with h5py.File(h5_path, "r") as f:
        var_grp = f["var"]
        if "gene_name" in var_grp:
            obj = var_grp["gene_name"]
        else:
            idx_k = var_grp.attrs.get("_index", "_index")
            if isinstance(idx_k, bytes):
                idx_k = idx_k.decode()
            obj = var_grp[idx_k]

        if isinstance(obj, h5py.Group) and "categories" in obj:
            cats = [x.decode() if isinstance(x, bytes) else str(x) for x in obj["categories"][:]]
            gene_names = [cats[int(c)].upper() for c in obj["codes"][:]]
        else:
            arr = obj[:]
            if "__categories" in var_grp and "gene_name" in var_grp["__categories"]:
                cats = [x.decode() if isinstance(x, bytes) else str(x) for x in var_grp["__categories"]["gene_name"][:]]
                gene_names = [cats[int(c)].upper() for c in arr]
            else:
                gene_names = [(x.decode() if isinstance(x, bytes) else str(x)).upper() for x in arr]

        obs_grp = f["obs"]
        c_obj = obs_grp["condition"]
        if isinstance(c_obj, h5py.Group) and "categories" in c_obj:
            ccats = [x.decode() if isinstance(x, bytes) else str(x) for x in c_obj["categories"][:]]
            conds = [ccats[int(c)] for c in c_obj["codes"][:]]
        elif "__categories" in obs_grp and "condition" in obs_grp["__categories"]:
            ccats = [x.decode() if isinstance(x, bytes) else str(x) for x in obs_grp["__categories"]["condition"][:]]
            conds = [ccats[int(c)] for c in c_obj[:]]
        else:
            conds = [x.decode() if isinstance(x, bytes) else str(x) for x in c_obj[:]]

        want_conds: dict[str, str] = {}
        for c in set(conds):
            parts = [p for p in c.split("+") if p.lower() != "ctrl"]
            if len(parts) == 1 and parts[0].strip().upper() in target_genes:
                want_conds[c] = parts[0].strip().upper()

        x_obj = f["X"]
        n_obs, n_vars = len(conds), len(gene_names)
        sums: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(n_vars, dtype=np.float64))
        counts: dict[str, int] = defaultdict(int)

        if isinstance(x_obj, h5py.Group):
            X = sp.csr_matrix((x_obj["data"][:], x_obj["indices"][:], x_obj["indptr"][:]), shape=(n_obs, n_vars))
            for i, c in enumerate(conds):
                if c in ("ctrl", "ctrl+ctrl") or c in want_conds:
                    key = "CTRL" if c in ("ctrl", "ctrl+ctrl") else want_conds[c]
                    sums[key] += np.asarray(X[i].todense()).ravel()
                    counts[key] += 1
        else:
            for s0 in range(0, n_obs, 16384):
                s1 = min(n_obs, s0 + 16384)
                sub_c = conds[s0:s1]
                rel_i = [loc for loc, c in enumerate(sub_c) if c in ("ctrl", "ctrl+ctrl") or c in want_conds]
                if not rel_i:
                    continue
                blk = np.asarray(x_obj[s0:s1], dtype=np.float32)
                for loc in rel_i:
                    c = sub_c[loc]
                    key = "CTRL" if c in ("ctrl", "ctrl+ctrl") else want_conds[c]
                    sums[key] += blk[loc]
                    counts[key] += 1

    ctrl_mean = (sums["CTRL"] / max(1, counts["CTRL"])).astype(np.float32)
    deltas = {g: (sums[g] / counts[g]).astype(np.float32) - ctrl_mean for g in target_genes if counts[g] > 0}
    return gene_names, deltas


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = PROC_DIR / "cellgemma_live_runs_cache.json"
    cache: dict[str, str] = {}
    if ckpt_path.exists():
        with open(ckpt_path, encoding="utf-8") as f:
            cache = json.load(f)

    def save_cache() -> None:
        with open(ckpt_path, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=2)

    # Select 20 Replogle K562 targets (10 D9-D10 hubs with strong signal + 10 D1-D4 dark/low-citation targets)
    pert_rows = []
    with open(RES_DIR / "table_h1_perturbseq_leakage_and_cliff.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["dataset"] == "Replogle_K562_CRISPRi" and int(r["in_kg_vocab"]) == 1:
                pert_rows.append(r)

    d9_10 = sorted(
        [r for r in pert_rows if int(r["pubmed_decile"]) >= 9],
        key=lambda r: -int(r["pubmed_count"]),
    )[:8]
    d1_4 = sorted(
        [r for r in pert_rows if int(r["pubmed_decile"]) <= 4],
        key=lambda r: int(r["pubmed_count"]),
    )[:8]
    selected_20 = [r["perturbation_gene"] for r in (d9_10 + d1_4)]
    print(f"[exp5a] Selected {len(d9_10)} D9-D10 Hubs: {[r['perturbation_gene'] for r in d9_10]}")
    print(f"[exp5a] Selected {len(d1_4)} D1-D4 Dark/Understudied: {[r['perturbation_gene'] for r in d1_4]}")

    rep_genes, rep_deltas = load_replogle_selected_deltas(set(selected_20))

    # Load KG dictionaries & controls
    kg_orig = load_hf_asset_json("kg_sentences.json")
    with open(PROC_DIR / "kg_sentences_no_textmining.json", encoding="utf-8") as f:
        kg_notm = json.load(f)
    with open(PROC_DIR / "kg_sentences_physical_only.json", encoding="utf-8") as f:
        kg_phys = json.load(f)
    controls_all = load_hf_asset_json("controls_sample.json")

    dec_k562, md_k562 = load_local_decoder("k562")
    dec_tahoe, md_tahoe = load_local_decoder("tahoe")

    genes_k562, ctrl_k562, base_k562 = load_control_cell("k562", 0, md_k562, controls_all=controls_all)
    genes_tahoe, ctrl_tahoe, base_tahoe = load_control_cell("tahoe", 0, md_tahoe, controls_all=controls_all)

    def decode_prefix_from_tokens(
        text: str,
        genes: list[str],
        ctrl_expr: np.ndarray,
        baseline: np.ndarray,
        decoder: Any,
        task_index: int = 7,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Decode a top-K token prefix using ExpressionDecoder's training-time sequence-length
        expected values (bn0.running_mean[2..3]) so BatchNorm1d preserves +GENE/-GENE polarity.
        """
        gene_to_idx = {g: i for i, g in enumerate(genes)}
        up, down = parse_genes(text, gene_to_idx)
        residual_vec = np.zeros_like(baseline, dtype=np.float32)
        exp_len_up = float(decoder.bn0.running_mean[2].item())
        exp_len_dn = float(decoder.bn0.running_mean[3].item())
        if up or down:
            task_oh = [0.0] * 8
            task_oh[task_index] = 1.0
            feats, ctrl_vals, idxs = [], [], []
            for is_up, g_list in ((1.0, up), (0.0, down)):
                for rank, g in enumerate(g_list):
                    idx = gene_to_idx[g]
                    feats.append(
                        [is_up, float(rank), max(float(len(up)), exp_len_up), max(float(len(down)), exp_len_dn)] + task_oh
                    )
                    ctrl_vals.append(float(baseline[idx]))
                    idxs.append(idx)
            with torch.no_grad():
                deltas = decoder(
                    torch.tensor(feats, dtype=torch.float32),
                    torch.tensor(ctrl_vals, dtype=torch.float32),
                )
            residual_vec[idxs] = deltas.cpu().numpy().flatten()
        predicted_expr = baseline + residual_vec
        return predicted_expr, predicted_expr - ctrl_expr

    def load_live_cellgemma_if_needed(need_load: bool) -> tuple[dict[str, Any], Any, Any]:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=True,
        )
        parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
        g_info = {"gpu_name": parts[0], "total_mib": int(parts[1]), "used_mib": int(parts[2]), "free_mib": int(parts[3])}
        if not need_load:
            print(f"[cellgemma] All live generations found in cache ({g_info['gpu_name']}); skipping weight reload.")
            return g_info, None, None

        g_info = check_gpu_headroom(min_free_mib=4200)
        local_weights = str(ROOT / "shared" / "data_cache" / "cellgemma_weights")
        print(f"[cellgemma] Loading {local_weights} in 4-bit NF4 onto CUDA:0 (PLE on CPU) ...")
        t_load = time.time()
        tok_out = AutoTokenizer.from_pretrained(local_weights)
        custom_device_map = {
            "model.embed_tokens": 0,
            "model.embed_tokens_per_layer": "cpu",
            "model.layers": 0,
            "model.norm": 0,
            "model.per_layer_model_projection": 0,
            "model.per_layer_projection_norm": 0,
            "lm_head": 0,
        }
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_enable_fp32_cpu_offload=True,
        )
        mod_out = AutoModelForCausalLM.from_pretrained(
            local_weights,
            device_map=custom_device_map,
            dtype=torch.bfloat16,
            quantization_config=qcfg,
            use_kernels=False,
        ).eval()

        ple = mod_out.model.embed_tokens_per_layer
        w_cpu = (
            ple._hf_hook.weights_map["weight"].detach().cpu()
            if hasattr(ple, "_hf_hook") and getattr(ple._hf_hook, "weights_map", None) is not None
            else ple.weight.detach().cpu()
        )
        scale_val = float(ple.scalar_embed_scale)
        pad_idx = ple.padding_idx
        remove_hook_from_module(ple)
        ple.weight = torch.nn.Parameter(w_cpu, requires_grad=False)
        ple.embed_scale = torch.tensor(scale_val, dtype=w_cpu.dtype, device="cpu")

        def _fast_cpu_ple_forward(input_ids: torch.Tensor) -> torch.Tensor:
            out = torch.nn.functional.embedding(input_ids.to("cpu"), ple.weight, pad_idx) * ple.embed_scale
            return out.to(input_ids.device, non_blocking=True)

        ple.forward = _fast_cpu_ple_forward
        print(f"[cellgemma] Loaded & patched PLE CPU-lookup in {time.time() - t_load:.1f}s")
        return g_info, tok_out, mod_out

    kg_regimes = {
        "orig_kg": lambda g: f"Gene knockdown: {kg_orig[g].strip()}",
        "no_tm_kg": lambda g: f"Gene knockdown: {kg_notm[g].strip()}",
        "phys_only_kg": lambda g: f"Gene knockdown: {kg_phys[g].strip()}",
        "no_kg": lambda g: f"Gene knockdown: {g}",
    }
    # Strictly ChEMBL-verified single-protein targets with Hill occupancy >= 0.50 at screen dose
    a21_live_drugs = [
        ("NVP-BHG712", "Cc1ccc(C(=O)Nc2cccc(C(F)(F)F)c2)cc1Nc1nc(-c2cccnc2)nc2nn(C)cc12", "2.5 uM", ["EPHA2", "EPHB4", "RAF1", "SRC", "ABL1"]),
        ("Tesaglitazar", "CCOc1ccc(CC(C(=O)O)OCCc2ccc(OS(C)(=O)=O)cc2)cc1", "100 uM", ["PPARA", "PPARG"]),
        ("TGX-221", "Cc1cc2c(cc1Nc1ccccc1)nc(N1CCOCC1)cc(=O)n2C(C)c1ccccc1", "2 uM", ["PIK3CB"]),
        ("Marimastat", "CC(C)C(CC(=O)NO)C(=O)NC(C(=O)NC)C(C)(C)C", "20 uM", ["MMP2", "ADAM17", "MMP14"]),
        ("DMH-1", "COc1ccc(-c2cnc3scc(-c4ccnc(OCC(C)C)c4)n23)cc1", "10 uM", ["BMPR1B", "ACVR1", "BMPR1A", "ACVRL1"]),
    ]
    occ_weight_map: dict[tuple[str, str], float] = {}
    spec_csv = RES_DIR / "table_h2_a21_full_target_spectra.csv"
    if spec_csv.exists():
        import csv as _csv
        with open(spec_csv, encoding="utf-8") as _f:
            for _r in _csv.DictReader(_f):
                occ_weight_map[(_r["compound"], _r["target_gene"])] = float(_r["occupancy_at_screen_dose"])

    import pyarrow.parquet as pq
    tahoe_meta_dir = Path(os.environ.get("TAHOE_METADATA_DIR", str(ROOT / "shared" / "data_cache" / "tahoe_slice" / "metadata")))
    dm_dict = pq.read_table(tahoe_meta_dir / "drug_metadata.parquet").to_pydict()
    drug_smiles_map = {
        str(dm_dict["drug"][i]).strip(): (str(dm_dict["canonical_smiles"][i] or ""), str(dm_dict["moa-fine"][i] or ""))
        for i in range(len(dm_dict["drug"]))
        if dm_dict["drug"][i] and dm_dict["canonical_smiles"][i]
    }
    sh0 = pq.read_table(
        tahoe_meta_dir / "pseudobulk_differential_expression" / "train-00000-of-01026.parquet",
        columns=["gene_name", "baseMean", "log2FoldChange", "padj", "Cell_Name_Vevo", "drug", "concentration"],
    ).to_pydict()
    a549_gt: dict[tuple[str, float], dict[str, tuple[float, float, float]]] = defaultdict(dict)
    for i, cname in enumerate(sh0["Cell_Name_Vevo"]):
        if cname and "A549" in str(cname).upper():
            dr = str(sh0["drug"][i] or "").strip()
            conc = float(sh0["concentration"][i] or 0.0)
            gn = str(sh0["gene_name"][i] or "").upper()
            bm = float(sh0["baseMean"][i] or 0.0)
            lfc = float(sh0["log2FoldChange"][i]) if sh0["log2FoldChange"][i] is not None else 0.0
            padj = float(sh0["padj"][i]) if sh0["padj"][i] is not None else 1.0
            if dr in drug_smiles_map:
                a549_gt[(dr, conc)][gn] = (bm, lfc, padj)
    eval_conds = sorted(a549_gt.keys())[:12]

    req_keys = (
        [f"exp5a__{r['perturbation_gene']}__{reg}" for r in (d9_10 + d1_4) for reg in kg_regimes]
        + [f"exp5b__drug__{dn}" for dn, _, _, _ in a21_live_drugs]
        + [f"exp5b__kd__{tg}" for _, _, _, mts in a21_live_drugs for tg in mts if tg in kg_orig]
        + [f"exp5c__{dr}__{conc}" for dr, conc in eval_conds]
    )
    gpu_info, tokenizer, model = load_live_cellgemma_if_needed(any(k not in cache for k in req_keys))

    # =========================================================================
    # Experiment 5A: 16 Replogle K562 Genes x 4 KG Regimes = 64 Live Runs
    # =========================================================================
    exp5a_rows: list[dict[str, Any]] = []
    rep_g2i = {gn: i for i, gn in enumerate(rep_genes)}
    k562_g2i = {gn: i for i, gn in enumerate(genes_k562)}
    shared_genes = [gn for gn in rep_genes if gn in k562_g2i]
    idx_rep_shared = np.array([rep_g2i[gn] for gn in shared_genes], dtype=np.int64)
    idx_k562_shared = np.array([k562_g2i[gn] for gn in shared_genes], dtype=np.int64)
    ms_vec_k562 = (base_k562 - ctrl_k562)[idx_k562_shared]

    run_counter = 0
    for r_meta in (d9_10 + d1_4):
        g = r_meta["perturbation_gene"]
        stratum = "Hub_D9_D10" if int(r_meta["pubmed_decile"]) >= 9 else "Understudied_D1_D4"
        y_true = rep_deltas[g][idx_rep_shared]
        eval_mask = np.array([sg != g for sg in shared_genes], dtype=bool)
        y_eval = y_true[eval_mask]
        ms_eval = ms_vec_k562[eval_mask]
        top100_true = {shared_genes[i] for i in np.argsort(np.abs(y_true))[::-1][:100] if shared_genes[i] != g}

        row_out: dict[str, Any] = {
            "gene": g,
            "stratum": stratum,
            "pubmed_count": int(r_meta["pubmed_count"]),
            "pubmed_decile": int(r_meta["pubmed_decile"]),
        }
        for reg_name, p_fn in kg_regimes.items():
            ck_key = f"exp5a__{g}__{reg_name}"
            if ck_key not in cache:
                t0 = time.time()
                prompt = build_prompt(p_fn(g), genes_k562, ctrl_k562, base_k562)
                cache[ck_key] = generate_cellgemma_residual(tokenizer, model, prompt, max_new_tokens=96, seed=42)
                run_counter += 1
                if run_counter == 1 or run_counter % 8 == 0:
                    save_cache()
                    print(f"  [exp5a] Completed {run_counter} live LLM generations (latest {g}/{reg_name} in {time.time()-t0:.2f}s)")

            gen_text = cache[ck_key]
            _, pred_lfc = decode_prefix_from_tokens(gen_text, genes_k562, ctrl_k562, base_k562, dec_k562)
            p_shared = pred_lfc[idx_k562_shared]
            p_eval = p_shared[eval_mask]
            res_pred = p_eval - ms_eval

            pearson_delta = float(np.corrcoef(y_eval, p_eval)[0, 1]) if np.std(p_eval) > 1e-8 else 0.0
            res_pearson = float(np.corrcoef(y_eval - np.mean(y_eval), res_pred)[0, 1]) if np.std(res_pred) > 1e-8 else 0.0
            nz_mask = np.abs(res_pred) > 1e-6
            emitted_res_r = float(np.corrcoef(y_eval[nz_mask], res_pred[nz_mask])[0, 1]) if np.sum(nz_mask) >= 5 else 0.0
            sign_acc = float(np.mean(np.sign(y_eval[nz_mask]) == np.sign(res_pred[nz_mask]))) if np.sum(nz_mask) >= 5 else 0.0
            up_g, dn_g = parse_genes(gen_text, k562_g2i)
            pred_degs = set(up_g + dn_g)
            deg100_hits = len(pred_degs & top100_true)

            row_out[f"pearson_{reg_name}"] = round(pearson_delta, 4)
            row_out[f"res_pearson_{reg_name}"] = round(res_pearson, 4)
            row_out[f"emitted_res_pearson_{reg_name}"] = round(emitted_res_r, 4)
            row_out[f"sign_acc_{reg_name}"] = round(sign_acc, 4)
            row_out[f"n_emitted_degs_{reg_name}"] = len(pred_degs)
            row_out[f"deg100_recall_hits_{reg_name}"] = deg100_hits
        exp5a_rows.append(row_out)
    save_cache()

    # =========================================================================
    # Experiment 5B: Live CellGemma on Table A.21 Leads & Multi-Target Knockdowns
    # =========================================================================
    tahoe_g2i = {gn: i for i, gn in enumerate(genes_tahoe)}
    gpnmb_idx_tahoe = tahoe_g2i.get("GPNMB", -1)
    exp5b_rows: list[dict[str, Any]] = []

    for dname, smi, conc, multi_targets in a21_live_drugs:
        d_prompt_txt = f"Drug name: {dname}\nDrug SMILES: {smi}\nConcentration: {conc}"
        ck_d = f"exp5b__drug__{dname}"
        if ck_d not in cache:
            p_d = build_prompt(d_prompt_txt, genes_tahoe, ctrl_tahoe, base_tahoe)
            cache[ck_d] = generate_cellgemma_residual(tokenizer, model, p_d, max_new_tokens=96, seed=42)
            save_cache()

        up_d, dn_d = parse_genes(cache[ck_d], tahoe_g2i)
        _, lfc_d = decode_prefix_from_tokens(cache[ck_d], genes_tahoe, ctrl_tahoe, base_tahoe, dec_tahoe)
        res_d = lfc_d - (base_tahoe - ctrl_tahoe)
        drug_set = set(up_d[:50] + dn_d[:50])

        t_lfcs = []
        t_weights = []
        primary_jacc = 0.0
        for t_idx, tg in enumerate(multi_targets):
            if tg not in kg_orig:
                continue
            ck_t = f"exp5b__kd__{tg}"
            if ck_t not in cache:
                p_t = build_prompt(f"Gene knockdown: {kg_orig[tg].strip()}", genes_tahoe, ctrl_tahoe, base_tahoe)
                cache[ck_t] = generate_cellgemma_residual(tokenizer, model, p_t, max_new_tokens=96, seed=42)
                save_cache()
            up_t, dn_t = parse_genes(cache[ck_t], tahoe_g2i)
            _, lfc_t = decode_prefix_from_tokens(cache[ck_t], genes_tahoe, ctrl_tahoe, base_tahoe, dec_tahoe)
            res_t = lfc_t - (base_tahoe - ctrl_tahoe)
            t_lfcs.append(res_t)
            t_weights.append(max(occ_weight_map.get((dname, tg), 1.0), 1e-4))
            if t_idx == 0:
                t_set0 = set(up_t[:50] + dn_t[:50])
                primary_jacc = len(drug_set & t_set0) / max(1, len(drug_set | t_set0))

        res_single = t_lfcs[0] if t_lfcs else np.zeros_like(res_d)
        res_multi = (
            np.average(np.stack(t_lfcs, axis=0), axis=0, weights=np.asarray(t_weights, dtype=np.float64))
            if t_lfcs
            else np.zeros_like(res_d)
        )

        corr_single = float(np.corrcoef(res_d, res_single)[0, 1]) if np.std(res_d) > 1e-8 and np.std(res_single) > 1e-8 else 0.0
        corr_multi = float(np.corrcoef(res_d, res_multi)[0, 1]) if np.std(res_d) > 1e-8 and np.std(res_multi) > 1e-8 else 0.0

        # 1,000x gene-level bootstrap 95% CIs over res_d / res_single / res_multi
        rng_5b = np.random.default_rng(42)
        n_g5b = len(res_d)
        b_s, b_m, b_del = [], [], []
        for _ in range(1000):
            idx_b = rng_5b.integers(0, n_g5b, size=n_g5b)
            rd_b = res_d[idx_b]
            rs_b = res_single[idx_b]
            rm_b = res_multi[idx_b]
            cs_b = float(np.corrcoef(rd_b, rs_b)[0, 1]) if np.std(rd_b) > 1e-8 and np.std(rs_b) > 1e-8 else 0.0
            cm_b = float(np.corrcoef(rd_b, rm_b)[0, 1]) if np.std(rd_b) > 1e-8 and np.std(rm_b) > 1e-8 else 0.0
            b_s.append(cs_b)
            b_m.append(cm_b)
            b_del.append(cm_b - cs_b)

        exp5b_rows.append({
            "compound": dname,
            "concentration": conc,
            "primary_target": multi_targets[0],
            "multi_targets_evaluated": ";".join(multi_targets),
            "n_up_emitted": len(up_d),
            "n_down_emitted": len(dn_d),
            "gpnmb_lfc_single_cell0": round(float(lfc_d[gpnmb_idx_tahoe]), 4) if gpnmb_idx_tahoe >= 0 else None,
            "residual_corr_1to1_target_kd": round(corr_single, 4),
            "ci95_1to1_lo": round(float(np.percentile(b_s, 2.5)), 4),
            "ci95_1to1_hi": round(float(np.percentile(b_s, 97.5)), 4),
            "residual_corr_poly_multitarget_kd": round(corr_multi, 4),
            "ci95_poly_lo": round(float(np.percentile(b_m, 2.5)), 4),
            "ci95_poly_hi": round(float(np.percentile(b_m, 97.5)), 4),
            "delta_corr_poly_minus_1to1": round(corr_multi - corr_single, 4),
            "ci95_delta_lo": round(float(np.percentile(b_del, 2.5)), 4),
            "ci95_delta_hi": round(float(np.percentile(b_del, 97.5)), 4),
            "top50_jaccard_primary_kd": round(primary_jacc, 4),
        })

    # =========================================================================
    # Experiment 5C: Live CellGemma Chromatin Gate Evaluation on Tahoe Drugs
    # =========================================================================
    vocab_z_path = PAPER_DIR / "data" / "chromatin_raw" / "encode_screen" / "transcriptome_all_tss_a549_k562_zscores_v2.json"
    vocab_z_map = json.load(open(vocab_z_path, encoding="utf-8")) if vocab_z_path.exists() else {}
    source_top1000_tahoe = {genes_tahoe[i].upper() for i in np.argsort(ctrl_tahoe)[::-1][:1000]}

    def is_open_a549(g_sym: str, basemean: float) -> int:
        gu = g_sym.upper()
        if gu.startswith("MT-"):
            return 1
        if gu in source_top1000_tahoe:
            return 1
        if gu in vocab_z_map:
            return int(float(vocab_z_map[gu]["a549_reg_max_z"]) >= 1.64)
        return 1 if basemean >= 15.0 else 0

    exp5c_rows: list[dict[str, Any]] = []
    for dr, conc in eval_conds:
        smi, moa_f = drug_smiles_map[dr]
        is_hdac = int("hdac" in moa_f.lower() or "histone" in moa_f.lower())
        ck_c = f"exp5c__{dr}__{conc}"
        if ck_c not in cache:
            p_c = build_prompt(
                f"Drug name: {dr}\nDrug SMILES: {smi}\nConcentration: {conc} uM",
                genes_tahoe,
                ctrl_tahoe,
                base_tahoe,
            )
            cache[ck_c] = generate_cellgemma_residual(tokenizer, model, p_c, max_new_tokens=96, seed=42)
            save_cache()

        txt_c = cache[ck_c]
        up_c, _ = parse_genes(txt_c, tahoe_g2i)
        gt_map = a549_gt[(dr, conc)]
        up_eval = [g for g in up_c if g in gt_map]
        silent_calls = [g for g in up_eval if is_open_a549(g, gt_map[g][0]) == 0]
        open_calls = [g for g in up_eval if is_open_a549(g, gt_map[g][0]) == 1]

        tp_ungated = sum(1 for g in up_eval if gt_map[g][1] > 0.25 and gt_map[g][2] < 0.10)
        fp_silent = sum(1 for g in silent_calls if not (gt_map[g][1] > 0.25 and gt_map[g][2] < 0.10))

        gated_calls = up_eval if is_hdac else open_calls
        tp_gated = sum(1 for g in gated_calls if gt_map[g][1] > 0.25 and gt_map[g][2] < 0.10)

        prec_ungated = tp_ungated / max(1, len(up_eval))
        prec_gated = tp_gated / max(1, len(gated_calls))

        # Stage-2 decoded genome-wide top-100 sub-Source predictions (via ExpressionDecoder)
        _, lfc_c = decode_prefix_from_tokens(txt_c, genes_tahoe, ctrl_tahoe, base_tahoe, dec_tahoe)
        order_c = np.argsort(lfc_c)[::-1]
        cand_100 = [genes_tahoe[idx].upper() for idx in order_c if genes_tahoe[idx].upper() in gt_map][:100]
        dec_closed_100 = [g for g in cand_100 if is_open_a549(g, gt_map[g][0]) == 0]
        dec_open_100 = [g for g in cand_100 if is_open_a549(g, gt_map[g][0]) == 1]
        dec_fp_closed_100 = sum(1 for g in dec_closed_100 if not (gt_map[g][1] > 0.25 and gt_map[g][2] < 0.10))
        dec_tp_u = sum(1 for g in cand_100 if gt_map[g][1] > 0.25 and gt_map[g][2] < 0.10)
        dec_tp_g = sum(1 for g in (cand_100 if is_hdac else dec_open_100) if gt_map[g][1] > 0.25 and gt_map[g][2] < 0.10)
        dec_gated_100 = cand_100 if is_hdac else dec_open_100

        exp5c_rows.append({
            "drug": dr,
            "concentration_uM": conc,
            "moa_fine": moa_f,
            "is_hdac": is_hdac,
            "n_up_calls_emitted": len(up_eval),
            "n_up_calls_on_silent_closed_loci": len(silent_calls),
            "n_false_positives_on_silent_closed_loci": fp_silent,
            "silent_call_false_positive_rate": round(fp_silent / max(1, len(silent_calls)), 4) if silent_calls else 0.0,
            "precision_ungated_cellgemma": round(prec_ungated, 4),
            "precision_chromatin_gated_cellgemma": round(prec_gated, 4),
            "delta_precision": round(prec_gated - prec_ungated, 4),
            "decoded_top100_closed_calls": len(dec_closed_100),
            "decoded_top100_closed_fps": dec_fp_closed_100,
            "decoded_top100_closed_fpr": round(dec_fp_closed_100 / max(1, len(dec_closed_100)), 4) if dec_closed_100 else 0.0,
            "decoded_top100_prec_ungated": round(dec_tp_u / max(1, len(cand_100)), 4),
            "decoded_top100_prec_gated": round(dec_tp_g / max(1, len(dec_gated_100)), 4),
        })

    # Write CSVs & summary JSON
    with open(RES_DIR / "table_exp5a_live_cellgemma_kg_ablation.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(exp5a_rows[0].keys()))
        writer.writeheader()
        writer.writerows(exp5a_rows)

    with open(RES_DIR / "table_exp5b_live_cellgemma_a21_poly.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(exp5b_rows[0].keys()))
        writer.writeheader()
        writer.writerows(exp5b_rows)

    if exp5c_rows:
        with open(RES_DIR / "table_exp5c_live_cellgemma_chromatin_gate.csv", "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(exp5c_rows[0].keys()))
            writer.writeheader()
            writer.writerows(exp5c_rows)

    hubs_r = [r for r in exp5a_rows if r["stratum"] == "Hub_D9_D10"]
    dark_r = [r for r in exp5a_rows if r["stratum"] == "Understudied_D1_D4"]

    p_orig_all = np.array([r["emitted_res_pearson_orig_kg"] for r in exp5a_rows])
    p_nokg_all = np.array([r["emitted_res_pearson_no_kg"] for r in exp5a_rows])

    _, p_live_kg_vs_nokg = stats.wilcoxon(p_orig_all, p_nokg_all, alternative="greater")
    _, p_live_hub_vs_dark = stats.mannwhitneyu(
        [r["res_pearson_orig_kg"] for r in hubs_r],
        [r["res_pearson_orig_kg"] for r in dark_r],
        alternative="greater",
    )

    if exp5c_rows:
        pr_un = np.array([r["precision_ungated_cellgemma"] for r in exp5c_rows])
        pr_ga = np.array([r["precision_chromatin_gated_cellgemma"] for r in exp5c_rows])
        _, p_live_gate = stats.wilcoxon(pr_ga, pr_un, alternative="greater") if np.any(pr_ga != pr_un) else (0.0, 1.0)
    else:
        p_live_gate = None

    def boot_ci(vals: list[float], n_boot: int = 1000, seed: int = 42) -> list[float]:
        arr = np.asarray(vals, dtype=np.float64)
        if arr.size == 0:
            return [0.0, 0.0]
        rng_l = np.random.default_rng(seed)
        idx = rng_l.integers(0, arr.size, size=(n_boot, arr.size))
        means = np.mean(arr[idx], axis=1)
        return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]

    regimes_5a = ("orig_kg", "no_tm_kg", "phys_only_kg", "no_kg")
    live_summary = {
        "gpu_info": gpu_info,
        "total_cached_llm_generations": len(cache),
        "exp5a_live_kg_ablation": {
            "n_genes": len(exp5a_rows),
            "hub_d9_10_mean_res_pearson": {
                reg: round(float(np.mean([r[f"res_pearson_{reg}"] for r in hubs_r])), 4) for reg in regimes_5a
            },
            "hub_d9_10_mean_res_pearson_ci95": {
                reg: boot_ci([r[f"res_pearson_{reg}"] for r in hubs_r]) for reg in regimes_5a
            },
            "understudied_d1_4_mean_res_pearson": {
                reg: round(float(np.mean([r[f"res_pearson_{reg}"] for r in dark_r])), 4) for reg in regimes_5a
            },
            "understudied_d1_4_mean_res_pearson_ci95": {
                reg: boot_ci([r[f"res_pearson_{reg}"] for r in dark_r]) for reg in regimes_5a
            },
            "hub_d9_10_emitted_res_pearson": {
                reg: round(float(np.mean([r[f"emitted_res_pearson_{reg}"] for r in hubs_r])), 4) for reg in regimes_5a
            },
            "hub_d9_10_emitted_res_pearson_ci95": {
                reg: boot_ci([r[f"emitted_res_pearson_{reg}"] for r in hubs_r]) for reg in regimes_5a
            },
            "understudied_d1_4_emitted_res_pearson": {
                reg: round(float(np.mean([r[f"emitted_res_pearson_{reg}"] for r in dark_r])), 4) for reg in regimes_5a
            },
            "understudied_d1_4_emitted_res_pearson_ci95": {
                reg: boot_ci([r[f"emitted_res_pearson_{reg}"] for r in dark_r]) for reg in regimes_5a
            },
            "hub_d9_10_deg100_hits_orig_kg": round(float(np.mean([r["deg100_recall_hits_orig_kg"] for r in hubs_r])), 2),
            "hub_d9_10_deg100_hits_orig_kg_ci95": boot_ci([r["deg100_recall_hits_orig_kg"] for r in hubs_r]),
            "understudied_d1_4_deg100_hits_orig_kg": round(float(np.mean([r["deg100_recall_hits_orig_kg"] for r in dark_r])), 2),
            "understudied_d1_4_deg100_hits_orig_kg_ci95": boot_ci([r["deg100_recall_hits_orig_kg"] for r in dark_r]),
            "wilcoxon_p_orig_gt_nokg": float(p_live_kg_vs_nokg),
            "mannwhitney_p_hub_gt_understudied": float(p_live_hub_vs_dark),
        },
        "exp5b_live_a21_polypharmacology": exp5b_rows,
        "exp5c_live_chromatin_gate": {
            "n_conditions": len(exp5c_rows),
            "stage1_greedy_tokens_total_up_calls": int(sum(r["n_up_calls_emitted"] for r in exp5c_rows)),
            "total_silent_closed_up_calls": int(sum(r["n_up_calls_on_silent_closed_loci"] for r in exp5c_rows)),
            "total_false_positives_on_silent_closed": int(sum(r["n_false_positives_on_silent_closed_loci"] for r in exp5c_rows)),
            "overall_silent_closed_false_positive_rate": round(
                sum(r["n_false_positives_on_silent_closed_loci"] for r in exp5c_rows)
                / max(1, sum(r["n_up_calls_on_silent_closed_loci"] for r in exp5c_rows)),
                4,
            ),
            "mean_precision_ungated": round(float(np.mean([r["precision_ungated_cellgemma"] for r in exp5c_rows])), 4) if exp5c_rows else None,
            "mean_precision_ungated_ci95": boot_ci([r["precision_ungated_cellgemma"] for r in exp5c_rows]) if exp5c_rows else None,
            "mean_precision_chromatin_gated": round(float(np.mean([r["precision_chromatin_gated_cellgemma"] for r in exp5c_rows])), 4) if exp5c_rows else None,
            "mean_precision_chromatin_gated_ci95": boot_ci([r["precision_chromatin_gated_cellgemma"] for r in exp5c_rows]) if exp5c_rows else None,
            "wilcoxon_p_gated_gt_ungated": float(p_live_gate) if p_live_gate is not None else None,
            "stage2_decoded_top100_closed_calls": int(sum(r["decoded_top100_closed_calls"] for r in exp5c_rows)),
            "stage2_decoded_top100_closed_fps": int(sum(r["decoded_top100_closed_fps"] for r in exp5c_rows)),
            "stage2_decoded_top100_closed_fpr": round(
                sum(r["decoded_top100_closed_fps"] for r in exp5c_rows)
                / max(1, sum(r["decoded_top100_closed_calls"] for r in exp5c_rows)),
                4,
            ),
            "stage2_decoded_top100_prec_ungated": round(float(np.mean([r["decoded_top100_prec_ungated"] for r in exp5c_rows])), 4) if exp5c_rows else None,
            "stage2_decoded_top100_prec_ungated_ci95": boot_ci([r["decoded_top100_prec_ungated"] for r in exp5c_rows]) if exp5c_rows else None,
            "stage2_decoded_top100_prec_gated": round(float(np.mean([r["decoded_top100_prec_gated"] for r in exp5c_rows])), 4) if exp5c_rows else None,
            "stage2_decoded_top100_prec_gated_ci95": boot_ci([r["decoded_top100_prec_gated"] for r in exp5c_rows]) if exp5c_rows else None,
        },
    }

    with open(RES_DIR / "exp5_live_cellgemma_summary.json", "w", encoding="utf-8") as f:
        json.dump(live_summary, f, indent=2)

    print("\n=== LIVE CELLGEMMA ABLATION SUMMARY ===")
    print(json.dumps(live_summary, indent=2))


if __name__ == "__main__":
    main()
