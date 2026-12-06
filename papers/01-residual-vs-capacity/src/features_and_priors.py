"""Control-disjoint biological & chemical perturbation features, graph priors, and empirical Δ̄ anchors."""

from __future__ import annotations

import hashlib
import json
import pickle
import re
from pathlib import Path
from typing import Mapping, Sequence
import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD

ROOT = Path(__file__).resolve().parents[3]
HF_ASSETS = ROOT / "shared" / "hf_assets"
CACHE_DIR = ROOT / "shared" / "data_cache"


# ---------------------------------------------------------------------------
# 1. Pure-Python SMILES Parser + Weisfeiler-Lehman Radius-2 Circular FP (2560d)
# ---------------------------------------------------------------------------
_TOKEN_RE = re.compile(
    r"(\[[^\]]+\]|Br|Cl|Si|Se|Na|Li|Mg|Ca|Fe|Zn|Cu|Mn|Co|Ni|As|Sn|Te|@@|@|"
    r"=[0-9]|#[0-9]|%[0-9]{2}|[0-9]|[BCNOPSFIbcnops]|=|\#|-|\+|\\|/|\(|\)|\.)"
)


def parse_smiles_graph(smiles: str) -> tuple[list[str], list[tuple[int, int, str]]]:
    """Parse a SMILES string into heavy-atom labels and typed bond edges."""
    if not smiles or not isinstance(smiles, str):
        return [], []
    # Keep largest fragment if salt-separated ('.')
    frags = [f.strip() for f in smiles.strip().split(".") if f.strip()]
    smi = max(frags, key=len) if frags else ""
    tokens = _TOKEN_RE.findall(smi)
    atoms: list[str] = []
    edges: list[tuple[int, int, str]] = []
    stack: list[int] = []
    rings: dict[str, tuple[int, str]] = {}
    prev_atom: int | None = None
    pending_bond = "-"

    for tok in tokens:
        if tok == "(":
            if prev_atom is not None:
                stack.append(prev_atom)
        elif tok == ")":
            if stack:
                prev_atom = stack.pop()
        elif tok in {"-", "=", "#", "/", "\\"}:
            pending_bond = tok if tok in {"=", "#"} else "-"
        elif tok in {"@", "@@", "+"}:
            continue
        elif tok[0].isdigit() or tok.startswith("%") or (len(tok) == 2 and tok[0] in "=#'" and tok[1].isdigit()):
            ring_id = tok.lstrip("=#")
            btype = tok[0] if tok[0] in {"=", "#"} else pending_bond
            pending_bond = "-"
            if prev_atom is not None:
                if ring_id in rings:
                    other_atom, other_btype = rings.pop(ring_id)
                    bt = "=" if ("=" in (btype, other_btype)) else ("#" if "#" in (btype, other_btype) else "-")
                    edges.append((prev_atom, other_atom, bt))
                else:
                    rings[ring_id] = (prev_atom, btype)
        else:
            # Atom token
            is_arom = tok.islower() and tok not in {"si", "se"}
            clean = tok.strip("[]")
            elem_m = re.match(r"^(Br|Cl|Si|Se|[A-Za-z]+)", clean)
            elem = (elem_m.group(1).upper() if elem_m else clean.upper())
            label = f"{elem}:{'a' if is_arom else 's'}"
            cur_idx = len(atoms)
            atoms.append(label)
            if prev_atom is not None:
                bt = ":" if (is_arom and atoms[prev_atom].endswith(":a") and pending_bond == "-") else pending_bond
                edges.append((prev_atom, cur_idx, bt))
            prev_atom = cur_idx
            pending_bond = "-"
    return atoms, edges


def smiles_wl_fingerprint(smiles: str, n_bits: int = 2560, radius: int = 2) -> np.ndarray:
    """Compute a 2,560-bit Weisfeiler-Lehman circular substructure fingerprint (Morgan/ECFP4 analog)."""
    vec = np.zeros(n_bits, dtype=np.float32)
    atoms, edges = parse_smiles_graph(smiles)
    if not atoms:
        return vec
    n = len(atoms)
    adj: list[list[tuple[int, str]]] = [[] for _ in range(n)]
    for u, v, bt in edges:
        adj[u].append((v, bt))
        adj[v].append((u, bt))

    # Initial atom invariants: element + aromaticity + degree
    colors = [f"{atoms[i]}|d{len(adj[i])}" for i in range(n)]
    for r in range(radius + 1):
        for c in colors:
            digest = hashlib.blake2b(f"r{r}:{c}".encode("utf-8"), digest_size=8).digest()
            bit = int.from_bytes(digest[:4], "little") % n_bits
            vec[bit] = 1.0
        if r < radius:
            next_colors = []
            for i in range(n):
                nbrs = sorted(f"{bt}:{colors[j]}" for j, bt in adj[i])
                next_colors.append(f"{colors[i]}({','.join(nbrs)})")
            colors = next_colors
    return vec


def murcko_scaffold_key(smiles: str) -> str:
    """Compute a deterministic pure-Python Bemis-Murcko scaffold key (ring systems + linkers) from SMILES."""
    if not smiles or not isinstance(smiles, str) or len(smiles.strip()) < 2:
        raise ValueError(f"murcko_scaffold_key requires a valid SMILES string, got {smiles!r}")
    atoms, edges = parse_smiles_graph(smiles)
    if not atoms:
        raise ValueError(f"Could not parse SMILES graph for {smiles!r}")

    n = len(atoms)
    adj_set: list[set[int]] = [set() for _ in range(n)]
    edge_bt: dict[tuple[int, int], str] = {}
    for u, v, bt in edges:
        if u != v:
            adj_set[u].add(v)
            adj_set[v].add(u)
            edge_bt[(min(u, v), max(u, v))] = bt

    # Iteratively prune terminal degree <= 1 leaves to isolate the Bemis-Murcko core
    alive = [True] * n
    changed = True
    while changed:
        changed = False
        for i in range(n):
            if alive[i] and len(adj_set[i]) <= 1:
                alive[i] = False
                for nb in list(adj_set[i]):
                    adj_set[nb].discard(i)
                adj_set[i].clear()
                changed = True

    core_nodes = [i for i, a in enumerate(alive) if a]
    use_nodes = core_nodes if len(core_nodes) >= 3 else list(range(n))
    prefix = "MURCKO" if len(core_nodes) >= 3 else "ACYCLIC"
    node_map = {old: new for new, old in enumerate(use_nodes)}
    m = len(use_nodes)
    sub_adj: list[list[tuple[int, str]]] = [[] for _ in range(m)]
    for old_u in use_nodes:
        nu = node_map[old_u]
        iter_nbrs = adj_set[old_u] if len(core_nodes) >= 3 else {v for u2, v2, _ in edges for v in ([v2] if u2 == old_u else ([u2] if v2 == old_u else []))}
        for old_v in iter_nbrs:
            if old_v in node_map:
                nv = node_map[old_v]
                bt = edge_bt.get((min(old_u, old_v), max(old_u, old_v)), "-")
                sub_adj[nu].append((nv, bt))

    colors = [f"{atoms[use_nodes[i]]}|d{len(sub_adj[i])}" for i in range(m)]
    for _ in range(4):
        colors = [
            hashlib.blake2b(
                f"{colors[i]}({','.join(sorted(f'{bt}:{colors[j]}' for j, bt in sub_adj[i]))})".encode(),
                digest_size=8,
            ).hexdigest()
            for i in range(m)
        ]
    sig = hashlib.blake2b("|".join(sorted(colors)).encode(), digest_size=10).hexdigest()
    return f"{prefix}:{sig}"


def canonical_drug_key(drug_name: str, smiles: str | None = None) -> str:
    """Canonical compound key invariant to salt counterions and stereochemical string formatting."""
    if smiles and isinstance(smiles, str) and len(smiles.strip()) > 2:
        atoms, edges = parse_smiles_graph(smiles)
        if atoms:
            # Order-invariant Weisfeiler-Lehman 4-round graph signature for exact scaffold/connectivity grouping
            n = len(atoms)
            adj: list[list[tuple[int, str]]] = [[] for _ in range(n)]
            for u, v, bt in edges:
                adj[u].append((v, bt))
                adj[v].append((u, bt))
            colors = [f"{atoms[i]}|d{len(adj[i])}" for i in range(n)]
            for _ in range(4):
                colors = [
                    hashlib.blake2b(
                        f"{colors[i]}({','.join(sorted(f'{bt}:{colors[j]}' for j, bt in adj[i]))})".encode(),
                        digest_size=8,
                    ).hexdigest()
                    for i in range(n)
                ]
            sig = hashlib.blake2b("|".join(sorted(colors)).encode(), digest_size=10).hexdigest()
            return f"WL:{sig}"
    raise ValueError(f"canonical_drug_key requires valid SMILES for {drug_name!r}")


# ---------------------------------------------------------------------------
# 2. STRING v12 & GO Biological Networks + Gene Embeddings
# ---------------------------------------------------------------------------
def load_string_kg(genes_vocab: Sequence[str] | None = None) -> tuple[list[str], sp.csr_matrix]:
    """Parse shared/hf_assets/kg_sentences.json into a symmetric normalized adjacency over genes_vocab."""
    kg = json.loads((HF_ASSETS / "kg_sentences.json").read_text(encoding="utf-8"))
    if genes_vocab is None:
        genes = sorted(k.upper() for k in kg.keys())
    else:
        genes = [g.upper() for g in genes_vocab]
    g2i = {g: i for i, g in enumerate(genes)}
    rows, cols, vals = [], [], []
    for anchor, text in kg.items():
        a = anchor.upper()
        for line in text.splitlines()[1:]:
            parts = line.strip().split()
            if len(parts) == 3 and parts[1] == "functional":
                u, v = parts[0].upper(), parts[2].upper()
                if u in g2i and v in g2i and u != v:
                    w = 1.0 if (u == a or v == a) else 0.5
                    rows.extend([g2i[u], g2i[v]])
                    cols.extend([g2i[v], g2i[u]])
                    vals.extend([w, w])
    n = len(genes)
    mat = sp.coo_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32).tocsr()
    mat.data = np.minimum(mat.data, 2.0)
    # Add self-loops and symmetric D^{-1/2} A D^{-1/2} normalization
    mat = mat + sp.eye(n, dtype=np.float32, format="csr")
    deg = np.asarray(mat.sum(axis=1)).ravel()
    inv_sqrt = np.power(np.maximum(deg, 1e-6), -0.5)
    d_mat = sp.diags(inv_sqrt, format="csr")
    return genes, (d_mat @ mat @ d_mat).tocsr()


def load_go_graph(genes_vocab: Sequence[str], top_k: int = 20, min_jaccard: float = 0.1) -> sp.csr_matrix:
    """Build GEARS-style GO functional similarity graph (J > 0.1, top-k = 20) over genes_vocab."""
    pkl_path = CACHE_DIR / "gene2go_all.pkl"
    genes = [g.upper() for g in genes_vocab]
    n = len(genes)
    if not pkl_path.exists():
        return sp.eye(n, dtype=np.float32, format="csr")
    with open(pkl_path, "rb") as f:
        raw_g2go = pickle.load(f)
    g2go = {str(k).upper(): set(v) for k, v in raw_g2go.items() if v}

    # Build sparse gene x GO-term incidence matrix for fast exact intersection counts
    all_terms = sorted({t for g in genes for t in g2go.get(g, ())})
    if not all_terms:
        return sp.eye(n, dtype=np.float32, format="csr")
    t2j = {t: j for j, t in enumerate(all_terms)}
    r_idx, c_idx = [], []
    sizes = np.zeros(n, dtype=np.float32)
    for i, g in enumerate(genes):
        ts = [t2j[t] for t in g2go.get(g, ()) if t in t2j]
        if ts:
            r_idx.extend([i] * len(ts))
            c_idx.extend(ts)
            sizes[i] = float(len(ts))
    inc = sp.csr_matrix(
        (np.ones(len(r_idx), dtype=np.float32), (r_idx, c_idx)),
        shape=(n, len(all_terms)),
    )
    # Compute row-by-row Jaccard in chunks to stay <300 MB RAM
    rows, cols, vals = [], [], []
    chunk = 1024
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        inter = (inc[start:end] @ inc.T).toarray()
        for local_i in range(end - start):
            i = start + local_i
            if sizes[i] == 0:
                continue
            row_inter = inter[local_i]
            row_inter[i] = 0.0
            nz = np.flatnonzero(row_inter > 0)
            if len(nz) == 0:
                continue
            union = sizes[i] + sizes[nz] - row_inter[nz]
            jacc = row_inter[nz] / np.maximum(union, 1.0)
            keep = nz[jacc > min_jaccard]
            jacc_keep = jacc[jacc > min_jaccard]
            if len(keep) > top_k:
                top_idx = np.argpartition(jacc_keep, -top_k)[-top_k:]
                keep = keep[top_idx]
                jacc_keep = jacc_keep[top_idx]
            rows.extend([i] * len(keep))
            cols.extend(keep.tolist())
            vals.extend(jacc_keep.tolist())
    adj = sp.coo_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32).tocsr()
    adj = 0.5 * (adj + adj.T) + sp.eye(n, dtype=np.float32, format="csr")
    deg = np.asarray(adj.sum(axis=1)).ravel()
    d_mat = sp.diags(np.power(np.maximum(deg, 1e-6), -0.5), format="csr")
    return (d_mat @ adj @ d_mat).tocsr()


def build_coexpression_graph_train_only(
    ctrl_matrix_train: np.ndarray, top_k: int = 20, min_abs_r: float = 0.4
) -> sp.csr_matrix:
    """Build GEARS empirical co-expression graph (|r| > 0.4, top-k = 20) strictly on training controls."""
    n_cells, n_genes = ctrl_matrix_train.shape
    if n_cells < 5:
        return sp.eye(n_genes, dtype=np.float32, format="csr")
    # Standardize columns with non-zero variance
    mean = ctrl_matrix_train.mean(axis=0, dtype=np.float64)
    centered = ctrl_matrix_train.astype(np.float32) - mean.astype(np.float32)
    norms = np.linalg.norm(centered, axis=0)
    valid = norms > 1e-6
    normed = np.zeros_like(centered, dtype=np.float32)
    normed[:, valid] = centered[:, valid] / norms[valid]

    rows, cols, vals = [], [], []
    chunk = 1024
    for start in range(0, n_genes, chunk):
        end = min(n_genes, start + chunk)
        corr_block = normed[:, start:end].T @ normed  # (chunk, G)
        for local_i in range(end - start):
            i = start + local_i
            r_vec = corr_block[local_i]
            r_vec[i] = 0.0
            abs_r = np.abs(r_vec)
            mask = abs_r > min_abs_r
            cand = np.flatnonzero(mask)
            if len(cand) == 0:
                continue
            cand_w = abs_r[cand]
            if len(cand) > top_k:
                top_idx = np.argpartition(cand_w, -top_k)[-top_k:]
                cand = cand[top_idx]
                cand_w = cand_w[top_idx]
            rows.extend([i] * len(cand))
            cols.extend(cand.tolist())
            vals.extend(cand_w.tolist())
    adj = sp.coo_matrix((vals, (rows, cols)), shape=(n_genes, n_genes), dtype=np.float32).tocsr()
    adj = 0.5 * (adj + adj.T) + sp.eye(n_genes, dtype=np.float32, format="csr")
    deg = np.asarray(adj.sum(axis=1)).ravel()
    d_mat = sp.diags(np.power(np.maximum(deg, 1e-6), -0.5), format="csr")
    return (d_mat @ adj @ d_mat).tocsr()


def build_gene_network_embeddings(
    string_adj: sp.csr_matrix, go_adj: sp.csr_matrix, dim: int = 256, seed: int = 20261202
) -> np.ndarray:
    """Compute out-of-fold spectral/SVD embeddings of STRING v12 + GO biological graphs (for GATv2-lite)."""
    combined = sp.hstack([string_adj, go_adj], format="csr")
    k = min(dim, combined.shape[0] - 2)
    svd = TruncatedSVD(n_components=k, random_state=seed)
    emb = svd.fit_transform(combined).astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    return emb / np.maximum(norms, 1e-6)


def build_go_only_embeddings(
    go_adj: sp.csr_matrix, dim: int = 128, seed: int = 20261202
) -> np.ndarray:
    """Compute GO-only spectral/SVD gene embeddings (strictly zero STRING edges for GEARS-lite)."""
    k = min(dim, go_adj.shape[0] - 2)
    svd = TruncatedSVD(n_components=k, random_state=seed)
    emb = svd.fit_transform(go_adj).astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    return emb / np.maximum(norms, 1e-6)


# ---------------------------------------------------------------------------
# 3. Split-Dependent Empirical Priors Δ̄ (Eqs. M.3 - M.7, Strictly Train-Only)
# ---------------------------------------------------------------------------
class EmpiricalPriorBank:
    """Fits Δ̄_pert, Δ̄_cell, Δ̄_global, and Δ̄_additive strictly on training conditions."""

    def __init__(self) -> None:
        self.delta_pert: dict[str, np.ndarray] = {}
        self.delta_single_gene: dict[str, np.ndarray] = {}
        self.delta_cell: dict[str, np.ndarray] = {}
        self.delta_global: np.ndarray | None = None

    def fit(
        self,
        train_contexts: Sequence[str],
        train_perts: Sequence[str],
        train_deltas: np.ndarray,
        train_constituent_genes: Sequence[list[str]] | None = None,
    ) -> "EmpiricalPriorBank":
        """Fit condition-level mean shifts from training condition deltas (bar_y_{c,p} - bar_x_c)."""
        n_cond, n_genes = train_deltas.shape
        if n_cond == 0:
            raise ValueError("Cannot fit EmpiricalPriorBank on empty training set.")

        # Aggregate unique (c, p) pairs first
        by_cp: dict[tuple[str, str], list[np.ndarray]] = {}
        for idx, (c, p) in enumerate(zip(train_contexts, train_perts)):
            by_cp.setdefault((str(c), str(p)), []).append(train_deltas[idx])
        cp_means = {k: np.mean(v, axis=0).astype(np.float32) for k, v in by_cp.items()}

        by_p: dict[str, list[np.ndarray]] = {}
        by_c: dict[str, list[np.ndarray]] = {}
        all_list: list[np.ndarray] = []
        for (c, p), d_vec in cp_means.items():
            by_p.setdefault(p, []).append(d_vec)
            by_c.setdefault(c, []).append(d_vec)
            all_list.append(d_vec)

        self.delta_pert = {p: np.mean(vs, axis=0).astype(np.float32) for p, vs in by_p.items()}
        self.delta_cell = {c: np.mean(vs, axis=0).astype(np.float32) for c, vs in by_c.items()}
        self.delta_global = np.mean(all_list, axis=0).astype(np.float32)

        # Single-gene dictionary for combinatorial additive priors (Eq. M.7)
        if train_constituent_genes is not None:
            single_acc: dict[str, list[np.ndarray]] = {}
            for idx, gs in enumerate(train_constituent_genes):
                if len(gs) == 1:
                    single_acc.setdefault(gs[0], []).append(train_deltas[idx])
            self.delta_single_gene = {
                g: np.mean(vs, axis=0).astype(np.float32) for g, vs in single_acc.items()
            }
        return self

    def get_prior(
        self,
        context: str,
        pert: str,
        regime: str,
        constituent_genes: list[str] | None = None,
    ) -> np.ndarray:
        """Resolve split-dependent Δ̄ matching CellGemma Section M.1.1 (pp. 21-23)."""
        assert self.delta_global is not None
        c = str(context)
        p = str(pert)

        if regime in {"both_seen", "one_seen", "both_unseen"} and constituent_genes:
            seen_vecs = [self.delta_single_gene[g] for g in constituent_genes if g in self.delta_single_gene]
            if len(seen_vecs) == 2:
                # Eq. M.7: Δ̄_additive = Δ̄_{p1} + Δ̄_{p2}
                return seen_vecs[0] + seen_vecs[1]
            if len(seen_vecs) == 1 and len(constituent_genes) == 2:
                # One constituent seen + cellular reactivity fallback for unseen partner
                cell_fallback = self.delta_cell.get(c, self.delta_global)
                return 0.75 * seen_vecs[0] + 0.25 * cell_fallback
            if len(seen_vecs) == 1 and len(constituent_genes) == 1:
                return seen_vecs[0]
            return self.delta_cell.get(c, self.delta_global)

        if regime in {"unseen_pert_cell", "unseen_cell", "unseen_donor", "unseen_cell_type"}:
            if p in self.delta_pert:
                return self.delta_pert[p]
            if constituent_genes:
                seen_vecs = [self.delta_single_gene[g] for g in constituent_genes if g in self.delta_single_gene]
                if seen_vecs:
                    return np.sum(seen_vecs, axis=0).astype(np.float32)
            return self.delta_cell.get(c, self.delta_global)

        if regime in {"unseen_drug", "unseen_moa", "unseen_gene", "unseen_pert"}:
            return self.delta_cell.get(c, self.delta_global)

        return self.delta_global
