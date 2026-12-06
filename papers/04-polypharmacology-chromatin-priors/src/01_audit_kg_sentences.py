"""Step 1 (H1): Forensic Audit of CellGemma's STRING v12 kg_sentences.json & Dark-Genome Stratification.

Parses all 19,881 gene entries in shared/hf_assets/kg_sentences.json, cross-references every
serialized interaction against official STRING v12.0 detailed channel scores (neighborhood, fusion,
cooccurence, coexpression, experimental, database, textmining) and the official STRING v12.0
physical subnetwork, distinguishes direct target-partner edges (>=0.700 with <3 partners fallback
to >=0.400) from secondary partner-partner edges (>=0.400), integrates NCBI gene2pubmed citation
counts (D1 <= 8 papers defining the dark proteome), and constructs de-contaminated prompt
dictionaries (kg_sentences_physical_only.json and kg_sentences_no_textmining.json).
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import time
import urllib.request
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
PAPER_DIR = Path(__file__).resolve().parents[1]
HF_ASSETS = ROOT / "shared" / "hf_assets"
EXT_DIR = PAPER_DIR / "data" / "external"
PROC_DIR = PAPER_DIR / "data" / "processed"
RES_DIR = PAPER_DIR / "results"

STRING_URLS = {
    "info": "https://stringdb-downloads.org/download/protein.info.v12.0/9606.protein.info.v12.0.txt.gz",
    "aliases": "https://stringdb-downloads.org/download/protein.aliases.v12.0/9606.protein.aliases.v12.0.txt.gz",
    "links_detailed": "https://stringdb-downloads.org/download/protein.links.detailed.v12.0/9606.protein.links.detailed.v12.0.txt.gz",
    "physical_detailed": "https://stringdb-downloads.org/download/protein.physical.links.detailed.v12.0/9606.protein.physical.links.detailed.v12.0.txt.gz",
}
NCBI_GENE_INFO_URL = "https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz"
NCBI_GENE2PUBMED_URL = "https://ftp.ncbi.nlm.nih.gov/gene/DATA/gene2pubmed.gz"

STRING_PRIOR = 0.041


def ensure_dirs() -> None:
    for d in (EXT_DIR, PROC_DIR, RES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def download_if_missing(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"[cache] Found {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
        return dest
    print(f"[download] Fetching {url} -> {dest.name} ...")
    t0 = time.time()
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "CellGemma-Audit-Paper4/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)
    print(f"[download] Saved {dest.name} ({dest.stat().st_size / 1e6:.2f} MB in {time.time() - t0:.1f}s)")
    return dest


def build_human_pubmed_counts(gene_info_gz: Path, out_tsv: Path) -> dict[str, dict[str, Any]]:
    """Map human Entrez GeneIDs to HGNC symbols and stream NCBI gene2pubmed.gz for tax_id=9606."""
    if out_tsv.exists() and out_tsv.stat().st_size > 10_000:
        print(f"[cache] Loading cached human PubMed counts from {out_tsv.name}")
        records: dict[str, dict[str, Any]] = {}
        with open(out_tsv, encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                records[row["symbol"]] = {
                    "gene_id": row["gene_id"],
                    "pubmed_count": int(row["pubmed_count"]),
                    "type_of_gene": row["type_of_gene"],
                    "synonyms": [s for s in row["synonyms"].split("|") if s],
                }
        return records

    print("[ncbi] Parsing Homo_sapiens.gene_info.gz ...")
    gid_to_info: dict[str, dict[str, Any]] = {}
    with gzip.open(gene_info_gz, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 10 or parts[0] != "9606":
                continue
            gid, sym, syns, gtype = parts[1], parts[2].upper(), parts[4], parts[9]
            syn_list = [] if syns == "-" else [s.upper() for s in syns.split("|")]
            gid_to_info[gid] = {"symbol": sym, "synonyms": syn_list, "type_of_gene": gtype}

    print("[ncbi] Streaming gene2pubmed.gz for human (tax_id=9606) ...")
    t0 = time.time()
    gid_counts: dict[str, int] = defaultdict(int)
    req = urllib.request.Request(NCBI_GENE2PUBMED_URL, headers={"User-Agent": "CellGemma-Audit-Paper4/1.0"})
    decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
    tail = b""
    seen_9606 = False
    with urllib.request.urlopen(req, timeout=300) as resp:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            data = tail + decomp.decompress(chunk)
            lines = data.split(b"\n")
            tail = lines.pop()
            for raw in lines:
                if raw.startswith(b"9606\t"):
                    seen_9606 = True
                    tab2 = raw.find(b"\t", 5)
                    if tab2 != -1:
                        gid = raw[5:tab2].decode("ascii", errors="ignore")
                        gid_counts[gid] += 1
                elif seen_9606 and raw and not raw.startswith(b"#"):
                    # gene2pubmed.gz is sorted by tax_id ascending; once past 9606 we can stop early!
                    first_tab = raw.find(b"\t")
                    if first_tab != -1:
                        try:
                            tid = int(raw[:first_tab])
                            if tid > 9606:
                                print(f"[ncbi] Reached tax_id={tid} > 9606, early-stopping stream ({time.time() - t0:.1f}s)!")
                                break
                        except ValueError:
                            pass
            else:
                continue
            break

    records = {}
    with open(out_tsv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["symbol", "gene_id", "pubmed_count", "type_of_gene", "synonyms"])
        for gid, info in gid_to_info.items():
            sym = info["symbol"]
            cnt = gid_counts.get(gid, 0)
            # Keep protein-coding or highest citation entry if duplicate symbol
            if sym not in records or cnt > records[sym]["pubmed_count"]:
                records[sym] = {
                    "gene_id": gid,
                    "pubmed_count": cnt,
                    "type_of_gene": info["type_of_gene"],
                    "synonyms": info["synonyms"],
                }
        for sym in sorted(records):
            r = records[sym]
            writer.writerow([sym, r["gene_id"], r["pubmed_count"], r["type_of_gene"], "|".join(r["synonyms"])])

    print(f"[ncbi] Cached {len(records):,} human gene PubMed counts -> {out_tsv.name}")
    return records


def parse_kg_sentences(kg_path: Path) -> tuple[dict[str, dict[str, Any]], set[tuple[str, str]]]:
    """Parse all 19,881 entries in CellGemma's kg_sentences.json."""
    print(f"[kg] Loading {kg_path} ...")
    with open(kg_path, encoding="utf-8") as f:
        kg_raw: dict[str, str] = json.load(f)

    parsed: dict[str, dict[str, Any]] = {}
    unique_pairs: set[tuple[str, str]] = set()

    for gene_key, text in kg_raw.items():
        g = gene_key.strip().upper()
        lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
        words = text.split()
        direct_partners: list[str] = []
        direct_set: set[str] = set()
        secondary_edges: list[tuple[str, str]] = []
        all_edges: list[tuple[str, str]] = []

        # Line 0 is typically the gene symbol itself
        triple_lines = lines[1:] if lines and lines[0].upper() == g else lines
        for ln in triple_lines:
            parts = ln.split()
            if len(parts) == 3 and parts[1] == "functional":
                u, v = parts[0].upper(), parts[2].upper()
                if u == v:
                    continue
                pair = (u, v) if u < v else (v, u)
                unique_pairs.add(pair)
                all_edges.append(pair)
                if u == g:
                    if v not in direct_set:
                        direct_partners.append(v)
                        direct_set.add(v)
                elif v == g:
                    if u not in direct_set:
                        direct_partners.append(u)
                        direct_set.add(u)
                else:
                    secondary_edges.append(pair)

        d = len(direct_partners)
        max_sec = d * (d - 1) // 2
        sec_unique_list = list(dict.fromkeys(secondary_edges))
        sec_unique = len(sec_unique_list)
        local_density = (sec_unique / max_sec) if max_sec > 0 else 0.0

        parsed[g] = {
            "raw_key": gene_key,
            "n_words": len(words),
            "n_triples": len(all_edges),
            "n_direct_partners": d,
            "direct_partners": direct_partners,
            "secondary_edges": sec_unique_list,
            "n_secondary_edges": sec_unique,
            "local_density": local_density,
            "all_edges": list(dict.fromkeys(all_edges)),
        }

    print(f"[kg] Parsed {len(parsed):,} genes and {len(unique_pairs):,} unique undirected prompt pairs.")
    return parsed, unique_pairs


def map_string_proteins_to_kg(
    info_gz: Path, aliases_gz: Path, kg_genes: set[str]
) -> tuple[dict[str, str], dict[str, str]]:
    """Map STRING v12.0 9606.ENSP* IDs to canonical HGNC symbols in kg_sentences.json."""
    ensp_to_pref: dict[str, str] = {}
    with gzip.open(info_gz, "rt", encoding="utf-8", errors="replace") as f:
        header = f.readline()
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                ensp_to_pref[parts[0]] = parts[1].upper()

    ensp_to_sym: dict[str, str] = {}
    matched_syms: set[str] = set()
    for ensp, pref in ensp_to_pref.items():
        if pref in kg_genes:
            ensp_to_sym[ensp] = pref
            matched_syms.add(pref)

    # Resolve remaining unmapped ENSPs or unmapped kg_genes via official STRING aliases
    missing_kg = kg_genes - matched_syms
    if missing_kg:
        with gzip.open(aliases_gz, "rt", encoding="utf-8", errors="replace") as f:
            f.readline()
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                ensp, alias, source = parts[0], parts[1].upper(), parts[2]
                if ensp not in ensp_to_sym and alias in missing_kg:
                    if "HGNC" in source or "HUGO" in source or "BLAST_KEGG_NAME" in source or "Ensembl_HGNC" in source:
                        ensp_to_sym[ensp] = alias
                        matched_syms.add(alias)

    # Fallback pass for any remaining unmapped ENSPs using any alias in missing_kg
    missing_kg = kg_genes - matched_syms
    if missing_kg:
        with gzip.open(aliases_gz, "rt", encoding="utf-8", errors="replace") as f:
            f.readline()
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 2:
                    ensp, alias = parts[0], parts[1].upper()
                    if ensp not in ensp_to_sym and alias in missing_kg:
                        ensp_to_sym[ensp] = alias
                        matched_syms.add(alias)

    # For ENSPs whose gene isn't in the 19,881 vocab, keep preferred_name so degree counts are exact
    for ensp, pref in ensp_to_pref.items():
        if ensp not in ensp_to_sym:
            ensp_to_sym[ensp] = pref

    sym_to_ensp = {sym: ensp for ensp, sym in ensp_to_sym.items()}
    covered = len(kg_genes & set(ensp_to_sym.values()))
    print(f"[string] Mapped {len(ensp_to_sym):,} STRING v12 proteins; {covered:,}/{len(kg_genes):,} ({100*covered/len(kg_genes):.2f}%) KG genes matched.")
    return ensp_to_sym, sym_to_ensp


def combine_string_channels(scores_1000: list[int], prior: float = STRING_PRIOR) -> int:
    """Compute STRING Bayesian prior-corrected Noisy-OR combined score in [0, 1000]."""
    one_minus_prod = 1.0
    any_pos = False
    for s in scores_1000:
        if s > 0:
            p = s / 1000.0
            p_noprior = max(0.0, (p - prior) / (1.0 - prior))
            if p_noprior > 0.0:
                any_pos = True
                one_minus_prod *= (1.0 - p_noprior)
    if not any_pos:
        return 0
    p_tot = prior + (1.0 - prior) * (1.0 - one_minus_prod)
    return int(round(min(1.0, p_tot) * 1000.0))


def serialize_decontaminated_kg(
    kg_genes_raw_keys: dict[str, str],
    top_partners: dict[str, list[tuple[int, str]]],
    kept_edges_400: set[tuple[str, str]],
    max_partners: int = 20,
    high_thresh: int = 700,
    med_thresh: int = 400,
    min_high_partners: int = 3,
    word_budget: int = 500,
) -> dict[str, str]:
    """Reconstruct CellGemma-compatible KG sentences (Section M.1.1) from a decontaminated network."""
    out: dict[str, str] = {}
    for g, raw_key in kg_genes_raw_keys.items():
        cand = sorted(top_partners.get(g, []), key=lambda x: (-x[0], x[1]))
        high = [p for sc, p in cand if sc >= high_thresh]
        if len(high) >= min_high_partners:
            chosen = high[:max_partners]
            active_thresh = high_thresh
        else:
            med = [p for sc, p in cand if sc >= med_thresh]
            chosen = med[:max_partners]
            active_thresh = med_thresh

        lines = [raw_key]
        word_count = 1
        for p in chosen:
            if word_count + 3 > word_budget:
                break
            lines.append(f"{g} functional {p}")
            word_count += 3

        # Induced interactions among the chosen partners
        for i in range(len(chosen)):
            if word_count + 3 > word_budget:
                break
            u = chosen[i]
            for j in range(i + 1, len(chosen)):
                if word_count + 3 > word_budget:
                    break
                v = chosen[j]
                pair = (u, v) if u < v else (v, u)
                if pair in kept_edges_400:
                    lines.append(f"{u} functional {v}")
                    word_count += 3

        out[raw_key] = "\n".join(lines) + "\n"
    return out


def stream_string_networks(
    links_gz: Path,
    phys_gz: Path,
    ensp_to_sym: dict[str, str],
    kg_genes: set[str],
    unique_kg_pairs: set[tuple[str, str]],
) -> tuple[
    dict[tuple[str, str], tuple[int, int, int, int, int, int, int, int, int, int]],
    dict[tuple[str, str], tuple[int, int, int]],
    dict[str, dict[str, int]],
    dict[str, list[tuple[int, str]]],
    set[tuple[str, str]],
    dict[str, list[tuple[int, str]]],
    set[tuple[str, str]],
]:
    """Stream physical and full STRING v12.0 links once, extracting pair channels & decontaminated networks."""
    print("[string] Streaming 9606.protein.physical.links.detailed.v12.0.txt.gz ...")
    t0 = time.time()
    # pair -> (experimental, database, combined_physical)
    phys_pair_scores: dict[tuple[str, str], tuple[int, int, int]] = {}
    deg_stats: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    phys_top_partners: dict[str, list[tuple[int, str]]] = defaultdict(list)
    phys_edges_400: set[tuple[str, str]] = set()
    seen_phys_undir: set[tuple[str, str]] = set()

    with gzip.open(phys_gz, "rt", encoding="utf-8", errors="replace") as f:
        hdr = f.readline().strip().split()
        # protein1 protein2 experimental database textmining combined_score (in v12 physical detailed)
        idx_exp = hdr.index("experimental")
        idx_db = hdr.index("database")
        idx_comb = hdr.index("combined_score")
        for line in f:
            parts = line.split()
            u = ensp_to_sym.get(parts[0])
            v = ensp_to_sym.get(parts[1])
            if not u or not v or u == v:
                continue
            pair = (u, v) if u < v else (v, u)
            if pair in seen_phys_undir:
                continue
            seen_phys_undir.add(pair)

            exp_s = int(parts[idx_exp])
            db_s = int(parts[idx_db])
            comb_p = int(parts[idx_comb])

            if pair in unique_kg_pairs:
                phys_pair_scores[pair] = (exp_s, db_s, comb_p)

            if u in kg_genes and v in kg_genes and comb_p >= 400:
                phys_edges_400.add(pair)
                deg_stats[u]["phys_400"] += 1
                deg_stats[v]["phys_400"] += 1
                if comb_p >= 700:
                    deg_stats[u]["phys_700"] += 1
                    deg_stats[v]["phys_700"] += 1
                phys_top_partners[u].append((comb_p, v))
                phys_top_partners[v].append((comb_p, u))

    # Trim partner lists to top 30 to keep memory tiny
    for g in list(phys_top_partners.keys()):
        phys_top_partners[g] = sorted(phys_top_partners[g], key=lambda x: (-x[0], x[1]))[:30]
    seen_phys_undir.clear()
    print(f"[string] Physical links parsed in {time.time() - t0:.1f}s ({len(phys_edges_400):,} physical edges >=0.400).")

    print("[string] Streaming 9606.protein.links.detailed.v12.0.txt.gz ...")
    t1 = time.time()
    # pair -> (neigh, fus, coocc, coexpr, exp, db, tm, comb, score_no_tm, score_no_tm_coexpr)
    full_pair_scores: dict[tuple[str, str], tuple[int, int, int, int, int, int, int, int, int, int]] = {}
    notm_top_partners: dict[str, list[tuple[int, str]]] = defaultdict(list)
    notm_edges_400: set[tuple[str, str]] = set()

    with gzip.open(links_gz, "rt", encoding="utf-8", errors="replace") as f:
        hdr = f.readline().strip().split()
        # protein1 protein2 neighborhood fusion cooccurence coexpression experimental database textmining combined_score
        for line_idx, line in enumerate(f, 1):
            parts = line.split()
            p1, p2 = parts[0], parts[1]
            # Process each undirected pair once by ordering on raw ENSP IDs when symbols differ
            u = ensp_to_sym.get(p1)
            v = ensp_to_sym.get(p2)
            if not u or not v or u == v:
                continue
            if p1 > p2:
                continue

            neigh = int(parts[2])
            fus = int(parts[3])
            coocc = int(parts[4])
            coexpr = int(parts[5])
            exp_s = int(parts[6])
            db_s = int(parts[7])
            tm_s = int(parts[8])
            comb = int(parts[9])

            pair = (u, v) if u < v else (v, u)
            in_kg_vocab = (u in kg_genes) and (v in kg_genes)
            is_prompt_pair = pair in unique_kg_pairs

            if not in_kg_vocab and not is_prompt_pair:
                continue

            score_no_tm = combine_string_channels([neigh, fus, coocc, coexpr, exp_s, db_s])
            score_no_tm_co = combine_string_channels([neigh, fus, coocc, exp_s, db_s])

            if is_prompt_pair:
                prev = full_pair_scores.get(pair)
                if prev is None or comb > prev[7]:
                    full_pair_scores[pair] = (
                        neigh, fus, coocc, coexpr, exp_s, db_s, tm_s, comb, score_no_tm, score_no_tm_co
                    )

            if in_kg_vocab:
                if comb >= 400:
                    deg_stats[u]["full_400"] += 1
                    deg_stats[v]["full_400"] += 1
                if comb >= 700:
                    deg_stats[u]["full_700"] += 1
                    deg_stats[v]["full_700"] += 1
                if score_no_tm >= 400:
                    notm_edges_400.add(pair)
                    deg_stats[u]["notm_400"] += 1
                    deg_stats[v]["notm_400"] += 1
                    if score_no_tm >= 700:
                        deg_stats[u]["notm_700"] += 1
                        deg_stats[v]["notm_700"] += 1
                    notm_top_partners[u].append((score_no_tm, v))
                    notm_top_partners[v].append((score_no_tm, u))
                    if len(notm_top_partners[u]) > 80:
                        notm_top_partners[u] = sorted(notm_top_partners[u], key=lambda x: (-x[0], x[1]))[:30]
                    if len(notm_top_partners[v]) > 80:
                        notm_top_partners[v] = sorted(notm_top_partners[v], key=lambda x: (-x[0], x[1]))[:30]

    for g in list(notm_top_partners.keys()):
        notm_top_partners[g] = sorted(dict((p, sc) for sc, p in sorted(notm_top_partners[g])).items(), key=lambda x: (-x[1], x[0]))
        notm_top_partners[g] = [(sc, p) for p, sc in notm_top_partners[g][:30]]

    print(
        f"[string] Full links parsed in {time.time() - t1:.1f}s; matched {len(full_pair_scores):,}/{len(unique_kg_pairs):,} "
        f"({100*len(full_pair_scores)/max(1,len(unique_kg_pairs)):.2f}%) unique prompt edges."
    )
    return (
        full_pair_scores,
        phys_pair_scores,
        deg_stats,
        phys_top_partners,
        phys_edges_400,
        notm_top_partners,
        notm_edges_400,
    )


def gini_coefficient(x: np.ndarray) -> float:
    arr = np.sort(np.asarray(x, dtype=np.float64))
    n = arr.size
    if n == 0 or np.sum(arr) == 0:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((np.sum((2 * idx - n - 1) * arr)) / (n * np.sum(arr)))


def bootstrap_ci(arr: np.ndarray, stat_fn=np.mean, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(arr)
    if n == 0:
        return (float("nan"), float("nan"))
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = stat_fn(arr[idx])
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main() -> None:
    ensure_dirs()

    # 1. Fetch & cache external reference files
    info_gz = download_if_missing(STRING_URLS["info"], EXT_DIR / "9606.protein.info.v12.0.txt.gz")
    aliases_gz = download_if_missing(STRING_URLS["aliases"], EXT_DIR / "9606.protein.aliases.v12.0.txt.gz")
    phys_gz = download_if_missing(STRING_URLS["physical_detailed"], EXT_DIR / "9606.protein.physical.links.detailed.v12.0.txt.gz")
    links_gz = download_if_missing(STRING_URLS["links_detailed"], EXT_DIR / "9606.protein.links.detailed.v12.0.txt.gz")
    gene_info_gz = download_if_missing(NCBI_GENE_INFO_URL, EXT_DIR / "Homo_sapiens.gene_info.gz")

    pubmed_records = build_human_pubmed_counts(gene_info_gz, PROC_DIR / "human_gene_pubmed_counts.tsv")
    # Build synonym fallback map for PubMed counts
    syn_to_pubmed: dict[str, int] = {}
    for sym, rec in pubmed_records.items():
        for syn in rec["synonyms"]:
            if syn not in pubmed_records and syn not in syn_to_pubmed:
                syn_to_pubmed[syn] = rec["pubmed_count"]

    # Clean up any legacy Pharos files
    for stale_p in (RES_DIR / "table_h1_idg_tdl_summary.csv", PROC_DIR / "pharos_idg_tdl.json"):
        if stale_p.exists():
            stale_p.unlink()

    # 2. Parse kg_sentences.json
    kg_parsed, unique_kg_pairs = parse_kg_sentences(HF_ASSETS / "kg_sentences.json")
    kg_genes = set(kg_parsed.keys())
    kg_raw_keys = {g: info["raw_key"] for g, info in kg_parsed.items()}

    # 3. Map STRING v12 proteins & stream channel scores
    ensp_to_sym, _ = map_string_proteins_to_kg(info_gz, aliases_gz, kg_genes)
    (
        full_pair_scores,
        phys_pair_scores,
        deg_stats,
        phys_top_partners,
        phys_edges_400,
        notm_top_partners,
        notm_edges_400,
    ) = stream_string_networks(links_gz, phys_gz, ensp_to_sym, kg_genes, unique_kg_pairs)

    # 4. Write decontaminated KG prompt dictionaries for Step 5 live CellGemma ablations
    kg_phys_only = serialize_decontaminated_kg(kg_raw_keys, phys_top_partners, phys_edges_400)
    kg_no_tm = serialize_decontaminated_kg(kg_raw_keys, notm_top_partners, notm_edges_400)

    with open(PROC_DIR / "kg_sentences_physical_only.json", "w", encoding="utf-8") as f:
        json.dump(kg_phys_only, f)
    with open(PROC_DIR / "kg_sentences_no_textmining.json", "w", encoding="utf-8") as f:
        json.dump(kg_no_tm, f)
    print("[kg] Wrote kg_sentences_physical_only.json and kg_sentences_no_textmining.json")

    # 5. Edge-level channel audit across unique prompt edges AND directed target-partner edges
    edge_audit_counts = defaultdict(int)
    channel_sums = np.zeros(7, dtype=np.float64)  # neigh, fus, coocc, coexpr, exp, db, tm
    n_matched_unique = 0

    for pair in unique_kg_pairs:
        sc = full_pair_scores.get(pair)
        psc = phys_pair_scores.get(pair, (0, 0, 0))
        if sc is None:
            edge_audit_counts["unmapped_alias"] += 1
            continue
        n_matched_unique += 1
        neigh, fus, coocc, coexpr, exp_s, db_s, tm_s, comb, score_no_tm, score_no_tm_co = sc
        _, _, phys_comb = psc
        channel_sums += np.array([neigh, fus, coocc, coexpr, exp_s, db_s, tm_s], dtype=np.float64) / 1000.0

        thresh = 700 if comb >= 700 else 400
        if comb >= 700:
            edge_audit_counts["comb_ge_700"] += 1
        elif comb >= 400:
            edge_audit_counts["comb_400_699_fallback"] += 1
        else:
            edge_audit_counts["comb_lt_400"] += 1

        if phys_comb == 0:
            edge_audit_counts["zero_physical_subnetwork"] += 1
        if phys_comb < 400:
            edge_audit_counts["no_physical_ge_400"] += 1
        if phys_comb < 700:
            edge_audit_counts["no_physical_ge_700"] += 1
        if exp_s == 0:
            edge_audit_counts["zero_experimental"] += 1
        if exp_s == 0 and db_s == 0:
            edge_audit_counts["zero_exp_and_db"] += 1
        if tm_s > 0:
            edge_audit_counts["has_textmining"] += 1
        if tm_s > 0 and neigh == 0 and fus == 0 and coocc == 0 and coexpr == 0 and exp_s == 0 and db_s == 0:
            edge_audit_counts["pure_textmining_only"] += 1
        if (tm_s > 0 or coexpr > 0) and exp_s == 0 and db_s == 0 and neigh == 0 and fus == 0 and coocc == 0:
            edge_audit_counts["pure_tm_or_coexpr_only"] += 1
        if comb >= thresh and score_no_tm < thresh:
            edge_audit_counts["rescued_over_threshold_by_textmining"] += 1
        if comb >= thresh and score_no_tm_co < thresh:
            edge_audit_counts["rescued_over_threshold_by_tm_or_coexpr"] += 1

    # 6. Per-gene table across all 19,881 genes + direct vs secondary edge audits
    gene_rows: list[dict[str, Any]] = []
    direct_edge_stats: dict[str, dict[str, int]] = {
        "all_direct": defaultdict(int),
        "high_conf_tier_ge3_at_700": defaultdict(int),
        "fallback_tier_lt3_at_700": defaultdict(int),
    }
    secondary_edge_stats: dict[str, int] = defaultdict(int)

    for g in sorted(kg_genes):
        info = kg_parsed[g]
        d_partners = info["direct_partners"]
        n_dir = len(d_partners)
        is_fallback_gene = deg_stats[g]["full_700"] < 3
        tier_key = "fallback_tier_lt3_at_700" if is_fallback_gene else "high_conf_tier_ge3_at_700"
        active_gene_thresh = 400 if is_fallback_gene else 700

        # Direct partner edge properties
        n_dir_matched = 0
        n_dir_phys400 = 0
        n_dir_phys700 = 0
        n_dir_zero_phys = 0
        n_dir_rescued_tm = 0
        n_dir_pure_tm_co = 0
        min_comb = 1000
        tm_vals = []
        exp_vals = []
        phys_vals = []

        for p in d_partners:
            pair = (g, p) if g < p else (p, g)
            sc = full_pair_scores.get(pair)
            psc = phys_pair_scores.get(pair, (0, 0, 0))
            if sc is not None:
                n_dir_matched += 1
                neigh, fus, coocc, coexpr, exp_s, db_s, tm_s, comb, score_no_tm, score_no_tm_co = sc
                min_comb = min(min_comb, comb)
                tm_vals.append(tm_s / 1000.0)
                exp_vals.append(exp_s / 1000.0)
                phys_vals.append(psc[2] / 1000.0)
                thresh = 700 if comb >= 700 else 400
                if psc[2] >= 400:
                    n_dir_phys400 += 1
                if psc[2] >= 700:
                    n_dir_phys700 += 1
                if psc[2] == 0:
                    n_dir_zero_phys += 1
                if comb >= active_gene_thresh and score_no_tm < active_gene_thresh:
                    n_dir_rescued_tm += 1
                if exp_s == 0 and db_s == 0 and neigh == 0 and fus == 0 and coocc == 0:
                    n_dir_pure_tm_co += 1

                for bucket in ("all_direct", tier_key):
                    direct_edge_stats[bucket]["n_matched"] += 1
                    if tm_s > 0:
                        direct_edge_stats[bucket]["has_textmining"] += 1
                    if psc[2] == 0:
                        direct_edge_stats[bucket]["zero_physical_subnetwork"] += 1
                    if psc[2] < 400:
                        direct_edge_stats[bucket]["no_physical_ge_400"] += 1
                    if psc[2] < 700:
                        direct_edge_stats[bucket]["no_physical_ge_700"] += 1
                    if comb >= active_gene_thresh and score_no_tm < active_gene_thresh:
                        direct_edge_stats[bucket]["rescued_over_cutoff_by_tm"] += 1
                    if comb >= active_gene_thresh and score_no_tm_co < active_gene_thresh:
                        direct_edge_stats[bucket]["rescued_over_cutoff_by_tm_or_coexpr"] += 1
                    if exp_s == 0 and db_s == 0 and neigh == 0 and fus == 0 and coocc == 0:
                        direct_edge_stats[bucket]["pure_tm_or_coexpr_only"] += 1

        # Induced secondary partner-partner edges (always selected at >= 0.400)
        for pair in info["secondary_edges"]:
            sc = full_pair_scores.get(pair)
            psc = phys_pair_scores.get(pair, (0, 0, 0))
            if sc is None:
                continue
            neigh, fus, coocc, coexpr, exp_s, db_s, tm_s, comb, score_no_tm, score_no_tm_co = sc
            secondary_edge_stats["n_matched"] += 1
            if tm_s > 0:
                secondary_edge_stats["has_textmining"] += 1
            if psc[2] == 0:
                secondary_edge_stats["zero_physical_subnetwork"] += 1
            if psc[2] < 400:
                secondary_edge_stats["no_physical_ge_400"] += 1
            if comb >= 400 and score_no_tm < 400:
                secondary_edge_stats["rescued_over_400_by_tm"] += 1
            if comb >= 400 and score_no_tm_co < 400:
                secondary_edge_stats["rescued_over_400_by_tm_or_coexpr"] += 1
            if exp_s == 0 and db_s == 0 and neigh == 0 and fus == 0 and coocc == 0:
                secondary_edge_stats["pure_tm_or_coexpr_only"] += 1

        used_fallback_400 = int(n_dir > 0 and (is_fallback_gene or min_comb < 700))

        # Physical-only reconstructed partner count
        phys_lines = [ln for ln in kg_phys_only[info["raw_key"]].strip().splitlines()[1:] if f"{g} functional " in ln]
        notm_lines = [ln for ln in kg_no_tm[info["raw_key"]].strip().splitlines()[1:] if f"{g} functional " in ln]

        pm_cnt = (
            pubmed_records[g]["pubmed_count"]
            if g in pubmed_records
            else syn_to_pubmed.get(g, 0)
        )

        row = {
            "gene": g,
            "pubmed_count": pm_cnt,
            "prompt_words": info["n_words"],
            "prompt_triples": info["n_triples"],
            "n_direct_partners": n_dir,
            "n_secondary_edges": info["n_secondary_edges"],
            "local_density": round(info["local_density"], 4),
            "used_fallback_400": used_fallback_400,
            "n_direct_matched": n_dir_matched,
            "n_direct_phys_ge_400": n_dir_phys400,
            "n_direct_phys_ge_700": n_dir_phys700,
            "n_direct_zero_phys": n_dir_zero_phys,
            "n_direct_rescued_by_tm": n_dir_rescued_tm,
            "n_direct_pure_tm_or_coexpr": n_dir_pure_tm_co,
            "frac_direct_zero_phys": round(n_dir_zero_phys / n_dir_matched, 4) if n_dir_matched > 0 else float("nan"),
            "frac_direct_rescued_by_tm": round(n_dir_rescued_tm / n_dir_matched, 4) if n_dir_matched > 0 else float("nan"),
            "mean_direct_tm_score": round(float(np.mean(tm_vals)), 4) if tm_vals else 0.0,
            "mean_direct_exp_score": round(float(np.mean(exp_vals)), 4) if exp_vals else 0.0,
            "mean_direct_phys_score": round(float(np.mean(phys_vals)), 4) if phys_vals else 0.0,
            "n_partners_phys_only_kg": len(phys_lines),
            "n_partners_no_tm_kg": len(notm_lines),
            "words_phys_only_kg": len(kg_phys_only[info["raw_key"]].split()),
            "words_no_tm_kg": len(kg_no_tm[info["raw_key"]].split()),
            "string_deg_full_700": deg_stats[g]["full_700"],
            "string_deg_full_400": deg_stats[g]["full_400"],
            "string_deg_phys_700": deg_stats[g]["phys_700"],
            "string_deg_phys_400": deg_stats[g]["phys_400"],
            "string_deg_notm_700": deg_stats[g]["notm_700"],
            "string_deg_notm_400": deg_stats[g]["notm_400"],
        }
        gene_rows.append(row)

    # Assign PubMed citation deciles (1 = lowest citations / dark genome, 10 = highest citations / hubs)
    pm_arr = np.array([r["pubmed_count"] for r in gene_rows], dtype=np.float64)
    ranks = stats.rankdata(pm_arr, method="ordinal")
    deciles = np.clip(np.ceil(10.0 * ranks / len(gene_rows)).astype(int), 1, 10)
    for r, dec in zip(gene_rows, deciles):
        r["pubmed_decile"] = int(dec)

    # Save full 19,881-gene audit CSV
    out_genes_csv = RES_DIR / "table_h1_kg_gene_audit_19881.csv"
    with open(out_genes_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(gene_rows[0].keys()))
        writer.writeheader()
        writer.writerows(gene_rows)

    # Compute Decile summary table with 1,000x bootstrap 95% CIs
    decile_summary: list[dict[str, Any]] = []
    for d in range(1, 11):
        sub = [r for r in gene_rows if r["pubmed_decile"] == d]
        pm_v = np.array([r["pubmed_count"] for r in sub])
        w_orig = np.array([r["prompt_words"] for r in sub])
        w_phys = np.array([r["words_phys_only_kg"] for r in sub])
        p_orig = np.array([r["n_direct_partners"] for r in sub])
        p_phys = np.array([r["n_partners_phys_only_kg"] for r in sub])
        fb = np.array([r["used_fallback_400"] for r in sub])
        f_zphys = np.array([r["frac_direct_zero_phys"] for r in sub if not math.isnan(r["frac_direct_zero_phys"])])
        f_tm_resc = np.array([r["frac_direct_rescued_by_tm"] for r in sub if not math.isnan(r["frac_direct_rescued_by_tm"])])
        starv_phys_arr = (p_phys < 3).astype(np.float64)
        iso_phys_arr = (p_phys == 0).astype(np.float64)
        starved_orig = np.mean(p_orig < 3)
        starved_phys = np.mean(starv_phys_arr)
        zero_phys_kg = np.mean(iso_phys_arr)

        ci_zp = bootstrap_ci(f_zphys) if len(f_zphys) else (0.0, 0.0)
        ci_st = bootstrap_ci(starv_phys_arr)
        ci_is = bootstrap_ci(iso_phys_arr)

        decile_summary.append({
            "pubmed_decile": d,
            "n_genes": len(sub),
            "pubmed_min": int(np.min(pm_v)),
            "pubmed_median": float(np.median(pm_v)),
            "pubmed_max": int(np.max(pm_v)),
            "mean_prompt_words_orig": round(float(np.mean(w_orig)), 2),
            "mean_prompt_words_phys_only": round(float(np.mean(w_phys)), 2),
            "mean_partners_orig": round(float(np.mean(p_orig)), 2),
            "mean_partners_phys_only": round(float(np.mean(p_phys)), 2),
            "fallback_400_rate": round(float(np.mean(fb)), 4),
            "frac_direct_edges_zero_physical": round(float(np.mean(f_zphys)), 4) if len(f_zphys) else 0.0,
            "frac_direct_edges_zero_physical_ci_lo": round(ci_zp[0], 4),
            "frac_direct_edges_zero_physical_ci_hi": round(ci_zp[1], 4),
            "frac_direct_edges_rescued_by_tm": round(float(np.mean(f_tm_resc)), 4) if len(f_tm_resc) else 0.0,
            "starved_lt3_partners_orig": round(float(starved_orig), 4),
            "starved_lt3_partners_phys_only": round(float(starved_phys), 4),
            "starved_lt3_partners_phys_only_ci_lo": round(ci_st[0], 4),
            "starved_lt3_partners_phys_only_ci_hi": round(ci_st[1], 4),
            "isolated_zero_partners_phys_only": round(float(zero_phys_kg), 4),
            "isolated_zero_partners_phys_only_ci_lo": round(ci_is[0], 4),
            "isolated_zero_partners_phys_only_ci_hi": round(ci_is[1], 4),
        })

    with open(RES_DIR / "table_h1_pubmed_decile_summary.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(decile_summary[0].keys()))
        writer.writeheader()
        writer.writerows(decile_summary)

    # Global statistical tests & Gini inequality metrics
    words_orig_all = np.array([r["prompt_words"] for r in gene_rows], dtype=np.float64)
    deg_full700_all = np.array([r["string_deg_full_700"] for r in gene_rows], dtype=np.float64)
    deg_phys700_all = np.array([r["string_deg_phys_700"] for r in gene_rows], dtype=np.float64)
    partners_orig_all = np.array([r["n_direct_partners"] for r in gene_rows], dtype=np.float64)
    partners_phys_all = np.array([r["n_partners_phys_only_kg"] for r in gene_rows], dtype=np.float64)

    rho_pm_words, p_pm_words = stats.spearmanr(pm_arr, words_orig_all)
    rho_pm_deg700, p_pm_deg700 = stats.spearmanr(pm_arr, deg_full700_all)
    rho_pm_phys700, p_pm_phys700 = stats.spearmanr(pm_arr, deg_phys700_all)

    # Paired Wilcoxon on prompt partners before vs after stripping literature text-mining / non-physical channels
    w_stat_notm, p_val_notm = stats.wilcoxon(partners_orig_all, np.array([r["n_partners_no_tm_kg"] for r in gene_rows]))
    w_stat_phys, p_val_phys = stats.wilcoxon(partners_orig_all, partners_phys_all)

    zphys_valid = np.array([r["frac_direct_zero_phys"] for r in gene_rows if not math.isnan(r["frac_direct_zero_phys"])])
    ci_zphys = bootstrap_ci(zphys_valid)

    def prop_ci95(k_cnt: int, n_tot: int) -> list[float]:
        if n_tot <= 0:
            return [0.0, 0.0]
        p_hat = k_cnt / n_tot
        se = math.sqrt(p_hat * (1.0 - p_hat) / n_tot)
        return [round(max(0.0, p_hat - 1.96 * se), 5), round(min(1.0, p_hat + 1.96 * se), 5)]

    def format_edge_bucket(d_counts: dict[str, int]) -> dict[str, Any]:
        nm = max(1, d_counts.get("n_matched", 0))
        return {
            "n_matched": int(d_counts.get("n_matched", 0)),
            "counts": {k: int(v) for k, v in d_counts.items() if k != "n_matched"},
            "fractions": {k: round(v / nm, 4) for k, v in d_counts.items() if k != "n_matched"},
            "ci95": {k: prop_ci95(v, nm) for k, v in d_counts.items() if k != "n_matched"},
        }

    summary_json = {
        "n_vocab_genes": len(gene_rows),
        "n_unique_prompt_edges": len(unique_kg_pairs),
        "n_matched_unique_prompt_edges": n_matched_unique,
        "edge_channel_breakdown": {
            k: int(v) for k, v in edge_audit_counts.items()
        },
        "edge_channel_fractions_of_matched": {
            k: round(v / max(1, n_matched_unique), 4) for k, v in edge_audit_counts.items() if k != "unmapped_alias"
        },
        "edge_channel_fractions_ci95": {
            k: prop_ci95(v, n_matched_unique) for k, v in edge_audit_counts.items() if k != "unmapped_alias"
        },
        "direct_partner_edge_audit": {
            bucket: format_edge_bucket(d_cnt) for bucket, d_cnt in direct_edge_stats.items()
        },
        "secondary_partner_edge_audit": format_edge_bucket(secondary_edge_stats),
        "mean_channel_score_across_prompt_edges": {
            name: round(float(channel_sums[idx] / max(1, n_matched_unique)), 4)
            for idx, name in enumerate(
                ["neighborhood", "fusion", "cooccurence", "coexpression", "experimental", "database", "textmining"]
            )
        },
        "gene_level_summary": {
            "isolated_zero_partners_orig": int(np.sum(partners_orig_all == 0)),
            "isolated_zero_partners_no_tm": int(np.sum(np.array([r["n_partners_no_tm_kg"] for r in gene_rows]) == 0)),
            "isolated_zero_partners_phys_only": int(np.sum(partners_phys_all == 0)),
            "starved_lt3_partners_orig": int(np.sum(partners_orig_all < 3)),
            "starved_lt3_partners_no_tm": int(np.sum(np.array([r["n_partners_no_tm_kg"] for r in gene_rows]) < 3)),
            "starved_lt3_partners_phys_only": int(np.sum(partners_phys_all < 3)),
            "used_fallback_400_orig": int(np.sum([r["used_fallback_400"] for r in gene_rows])),
            "genes_lt3_full700_string": int(sum(1 for g in kg_genes if deg_stats[g]["full_700"] < 3)),
            "dark_proteome_definition": "NCBI gene2pubmed citation decile D1 (0-8 papers, median 4.0, n=1988); D1-D4 under-studied (<=36 papers)",
            "mean_frac_direct_zero_phys": round(float(np.mean(zphys_valid)), 4),
            "mean_frac_direct_zero_phys_ci95": [round(ci_zphys[0], 4), round(ci_zphys[1], 4)],
            "gini_pubmed_citations": round(gini_coefficient(pm_arr), 4),
            "gini_string_deg_full_700": round(gini_coefficient(deg_full700_all), 4),
            "gini_string_deg_phys_700": round(gini_coefficient(deg_phys700_all), 4),
            "gini_prompt_words_orig": round(gini_coefficient(words_orig_all), 4),
            "gini_prompt_words_phys_only": round(gini_coefficient([r["words_phys_only_kg"] for r in gene_rows]), 4),
        },
        "correlations_and_tests": {
            "spearman_pubmed_vs_prompt_words": {"rho": round(float(rho_pm_words), 4), "p": float(p_pm_words)},
            "spearman_pubmed_vs_string_deg700": {"rho": round(float(rho_pm_deg700), 4), "p": float(p_pm_deg700)},
            "spearman_pubmed_vs_phys_deg700": {"rho": round(float(rho_pm_phys700), 4), "p": float(p_pm_phys700)},
            "wilcoxon_partners_orig_vs_no_tm": {"stat": float(w_stat_notm), "p": float(p_val_notm)},
            "wilcoxon_partners_orig_vs_phys_only": {"stat": float(w_stat_phys), "p": float(p_val_phys)},
        },
        "decile_1_vs_10": {
            "decile_1": decile_summary[0],
            "decile_10": decile_summary[-1],
        },
    }

    with open(RES_DIR / "h1_kg_audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    print("\n=== H1 SUMMARY ===")
    print(json.dumps(summary_json["edge_channel_fractions_of_matched"], indent=2))
    print(json.dumps(summary_json["gene_level_summary"], indent=2))
    print(json.dumps(summary_json["correlations_and_tests"], indent=2))


if __name__ == "__main__":
    main()
