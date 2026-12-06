"""Build the clean, non-cherry-picked Cellosaurus + ECLA SNP-ancestry census for CellGemma
across three transparent, empirically verified corpus tiers (zero unprofiled Tahoe-Panel padding,
zero manual HEK293T cherry-picking, zero hallucinated cell lines):
  - Tier A (Verified_SingleCell_61): Exact union of Tahoe-100M (50: 49 cancer + 1 hTERT-HPNE),
    EmeraldBay (52), SciPlex 3 (3), Nadig/Replogle (4), Norman (1), and VCC (1 WA01/H1 hESC).
  - Tier B (Tahoe_100M_Weighted): Exact 50 Tahoe-100M cell lines weighted by 100,648,790 single cells
    (5.8M / 10.7M = 54.2% of Stage-2 SFT emitted examples per Fig. A.1).
  - Tier C (Verified_Plus_LINCS2020_195): Exact union of Tier A (61) plus all 150 unique Cellosaurus
    CVCLs documented in public LINCS2020_cellinfo_beta.txt (N = 195 unique CVCLs; stating explicitly
    that DeepMind did not release the exact LINCS L1000 subset manifest behind N=235 in Fig. A.2).
Reports BOTH discrete majority (>=50%) and continuous SNP-admixture ancestry weights, plus the 3
prospective CAR-T thyroid validation lines (B-CPAP, IHH-4, TPC-1).
"""
from __future__ import annotations

import csv
import json
import re
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[3] / "papers" / "05-donor-ancestry-clinical-generalization" / "data" / "raw_metadata"
OUT_DIR = Path(__file__).resolve().parents[3] / "papers" / "05-donor-ancestry-clinical-generalization" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Exact CellGemma Figure A.2 (p. 49) Stage-2 N=235 reported tissue lineage breakdown
FIG_A2_REPORTED_LINEAGES = {
    "Lung": 46,
    "Other / stem cells": 36,
    "Blood / leukaemia": 25,
    "Bowel / colorectal": 21,
    "Skin / melanoma": 17,
    "Breast": 16,
    "Ovary": 15,
    "Brain / CNS": 13,
    "Uterus": 11,
    "Pancreas": 10,
    "Liver": 9,
    "Kidney": 9,
    "Prostate": 7,
}


def fetch_json(url: str, timeout: int = 45) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "CellGemmaAudit/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def batch_fetch_cellosaurus(cvcls: list[str], batch_size: int = 40) -> dict[str, dict]:
    out: dict[str, dict] = {}
    uniq = sorted(set(cvcls))
    for i in range(0, len(uniq), batch_size):
        chunk = uniq[i : i + batch_size]
        q = urllib.parse.quote(" OR ".join(f"ac:{c}" for c in chunk))
        url = f"https://api.cellosaurus.org/search/cell-line?q={q}&rows={len(chunk) + 10}&format=json"
        data = fetch_json(url)
        for rec in data.get("Cellosaurus", {}).get("cell-line-list", []):
            accs = [a["value"] for a in rec.get("accession-list", [])]
            for c in chunk:
                if c in accs:
                    out[c] = rec
    return out


def parse_cellosaurus_record(cvcl: str, rec: dict) -> dict:
    primary_name = ""
    for nm in rec.get("name-list", []):
        if nm.get("type") == "identifier":
            primary_name = nm.get("value", "")
            break

    category = rec.get("category", "Unknown")
    sex = rec.get("sex", "Unknown")
    age_raw = rec.get("age", "Unknown")
    age_years = None
    if age_raw and age_raw not in ("Unknown", "Age unspecified", "Fetus", "Embryonic stage", "Blastocyst stage", "Adult", "Child"):
        m_y = re.match(r"^(\d+(?:\.\d+)?)Y", age_raw)
        m_range = re.match(r"^(\d+)-(\d+)Y", age_raw)
        m_m = re.match(r"^(\d+)M", age_raw)
        m_w = re.match(r"^(\d+)W", age_raw)
        if m_y:
            age_years = float(m_y.group(1))
        elif m_range:
            age_years = 0.5 * (float(m_range.group(1)) + float(m_range.group(2)))
        elif m_m:
            age_years = float(m_m.group(1)) / 12.0
        elif m_w:
            age_years = float(m_w.group(1)) / 52.0
    elif age_raw in ("Fetus", "Embryonic stage", "Blastocyst stage"):
        age_years = 0.0

    reported_pop = "Unspecified"
    msi_status = "Unspecified"
    for c in rec.get("comment-list", []):
        if c.get("category") == "Population":
            reported_pop = c.get("value", "Unspecified")
    for m in rec.get("microsatellite-instability-list", []):
        msi_status = m.get("value", "Unspecified")

    # Quantitative SNP genome-ancestry (Dutil et al., Cancer Res. 2019 [PMID 30894373] via Cellosaurus)
    ga = rec.get("genome-ancestry", {})
    anc_pct = {"EUR": None, "EAS": None, "AFR": None, "AMR": None, "SAS": None}
    has_snp_ancestry = False
    if ga and "population-list" in ga:
        has_snp_ancestry = True
        raw_p = {p["population-name"]: float(p["population-percentage"]) for p in ga["population-list"]}
        anc_pct["EUR"] = round(raw_p.get("European, North", 0.0) + raw_p.get("European, South", 0.0), 2)
        anc_pct["EAS"] = round(raw_p.get("East Asian, North", 0.0) + raw_p.get("East Asian, South", 0.0), 2)
        anc_pct["AFR"] = round(raw_p.get("African", 0.0), 2)
        anc_pct["AMR"] = round(raw_p.get("Native American", 0.0), 2)
        anc_pct["SAS"] = round(raw_p.get("South Asian", 0.0), 2)

    if has_snp_ancestry:
        top_grp, top_val = max(anc_pct.items(), key=lambda kv: kv[1] or 0.0)
        inferred_ancestry = top_grp if (top_val or 0.0) >= 50.0 else "Admixed"
        ancestry_source = "SNP_genome_ancestry"
    else:
        rp = reported_pop.lower()
        if any(w in rp for w in ["caucasian", "white", "european", "ashkenazi"]):
            inferred_ancestry = "EUR"
            ancestry_source = "Reported_population"
        elif any(w in rp for w in ["japanese", "chinese", "korean", "east asian", "asian", "vietnamese"]):
            inferred_ancestry = "EAS"
            ancestry_source = "Reported_population"
        elif any(w in rp for w in ["african", "black", "yoruba"]):
            inferred_ancestry = "AFR"
            ancestry_source = "Reported_population"
        elif any(w in rp for w in ["hispanic", "latino", "amerindian", "native american", "puerto rican"]):
            inferred_ancestry = "AMR"
            ancestry_source = "Reported_population"
        elif any(w in rp for w in ["indian", "south asian", "pakistani"]):
            inferred_ancestry = "SAS"
            ancestry_source = "Reported_population"
        else:
            inferred_ancestry = "Unannotated"
            ancestry_source = "None"

    diseases = [d.get("label", "") for d in rec.get("disease-list", [])]
    sites = [s.get("site", {}).get("value", "") for s in rec.get("derived-from-site-list", [])]
    depmap_id = ""
    for xr in rec.get("xref-list", []):
        if xr.get("database") == "DepMap":
            depmap_id = xr.get("accession", "")
            break

    return {
        "cvcl": cvcl,
        "name": primary_name,
        "category": category,
        "sex": sex,
        "age_raw": age_raw,
        "age_years": age_years,
        "reported_population": reported_pop,
        "has_snp_ancestry": has_snp_ancestry,
        "ancestry_source": ancestry_source,
        "inferred_ancestry": inferred_ancestry,
        "pct_EUR": anc_pct["EUR"],
        "pct_EAS": anc_pct["EAS"],
        "pct_AFR": anc_pct["AFR"],
        "pct_AMR": anc_pct["AMR"],
        "pct_SAS": anc_pct["SAS"],
        "depmap_id": depmap_id,
        "diseases": "; ".join(diseases),
        "derived_sites": "; ".join(sites),
        "msi_status": msi_status,
        "n_curated_seq_variants": len(rec.get("sequence-variation-list", [])),
    }


def map_to_fig_a2_lineage(parsed: dict, organ_hint: str) -> str:
    if parsed["category"] == "Embryonic stem cell":
        return "Other / stem cells"
    h = organ_hint.lower()
    if h == "lung":
        return "Lung"
    if h in ("blood", "haematopoietic_and_lymphoid_tissue", "lymphoid", "myeloid"):
        return "Blood / leukaemia"
    if h in ("bowel", "large_intestine"):
        return "Bowel / colorectal"
    if h == "skin":
        return "Skin / melanoma"
    if h == "breast":
        return "Breast"
    if h in ("ovary", "ovary/fallopian tube"):
        return "Ovary"
    if h in ("cns/brain", "central_nervous_system"):
        return "Brain / CNS"
    if h in ("uterus", "endometrium", "cervix"):
        return "Uterus"
    if h == "pancreas":
        return "Pancreas"
    if h == "liver":
        return "Liver"
    if h == "kidney":
        return "Kidney"
    if h == "prostate":
        return "Prostate"

    txt = (organ_hint + " " + parsed["diseases"] + " " + parsed["derived_sites"]).lower()
    if any(w in txt for w in ["leukemia", "lymphoma", "myeloma"]):
        return "Blood / leukaemia"
    if any(w in txt for w in ["colon", "colorectal", "rectal", "cecum"]):
        return "Bowel / colorectal"
    if "melanoma" in txt or "skin squamous" in txt:
        return "Skin / melanoma"
    if "breast" in txt or "mammary" in txt:
        return "Breast"
    if "ovarian" in txt or "ovary" in txt:
        return "Ovary"
    if any(w in txt for w in ["glioblastoma", "glioma", "astrocytoma", "medulloblastoma"]):
        return "Brain / CNS"
    if any(w in txt for w in ["endometrial", "uterine", "cervical"]):
        return "Uterus"
    if "pancrea" in txt:
        return "Pancreas"
    if "hepatocellular" in txt or "hepatoblastoma" in txt or "liver" in txt:
        return "Liver"
    if "renal" in txt or "kidney" in txt:
        return "Kidney"
    if "prostat" in txt:
        return "Prostate"
    if "lung" in txt:
        return "Lung"
    return "Other / stem cells"


def summarize_tier(rows: list[dict], weight_key: str | None = None) -> dict:
    tot_w = sum(float(r[weight_key]) for r in rows) if weight_key else float(len(rows))
    disc = defaultdict(float)
    cont_all = defaultdict(float)
    cont_snp_only = defaultdict(float)
    w_snp = 0.0
    w_resolved = 0.0
    cats = Counter(r["category"] for r in rows)
    sex = Counter(r["sex"] for r in rows)
    sex_w = defaultdict(float)
    ages = sorted(r["age_years"] for r in rows if r["age_years"] is not None)

    for r in rows:
        w = float(r[weight_key]) if weight_key else 1.0
        disc[r["inferred_ancestry"]] += w
        if r["inferred_ancestry"] != "Unannotated":
            w_resolved += w
        sex_w[r["sex"]] += w
        if r["has_snp_ancestry"]:
            w_snp += w
            for p in ("EUR", "EAS", "AFR", "AMR", "SAS"):
                frac = float(r[f"pct_{p}"] or 0.0) / 100.0
                cont_all[p] += w * frac
                cont_snp_only[p] += w * frac
        elif r["inferred_ancestry"] in ("EUR", "EAS", "AFR", "AMR", "SAS"):
            cont_all[r["inferred_ancestry"]] += w
        else:
            cont_all["Unannotated"] += w

    return {
        "n_lines": len(rows),
        "total_weight": int(tot_w) if weight_key else len(rows),
        "n_snp_resolved": sum(1 for r in rows if r["has_snp_ancestry"]),
        "n_ancestry_resolved": sum(1 for r in rows if r["inferred_ancestry"] != "Unannotated"),
        "pct_resolved": round(100.0 * w_resolved / tot_w, 2),
        "categories": dict(cats),
        "sex_counts": dict(sex),
        "sex_pct": {k: round(100.0 * v / tot_w, 2) for k, v in sex_w.items()},
        "age_n": len(ages),
        "age_median": float(ages[len(ages) // 2]) if ages else None,
        "age_iqr": [float(ages[len(ages) // 4]), float(ages[(3 * len(ages)) // 4])] if len(ages) >= 4 else None,
        "discrete_majority_pct": {k: round(100.0 * disc.get(k, 0.0) / tot_w, 2) for k in ("EUR", "EAS", "AFR", "AMR", "SAS", "Admixed", "Unannotated") if disc.get(k, 0.0) > 0 or k in ("EUR", "EAS", "AFR", "AMR", "SAS")},
        "continuous_snp_resolved_pct": {k: round(100.0 * cont_snp_only.get(k, 0.0) / max(w_snp, 1e-9), 2) for k in ("EUR", "EAS", "AFR", "AMR", "SAS")},
        "continuous_all_weighted_pct": {k: round(100.0 * cont_all.get(k, 0.0) / tot_w, 2) for k in ("EUR", "EAS", "AFR", "AMR", "SAS", "Unannotated") if cont_all.get(k, 0.0) > 0 or k in ("EUR", "EAS", "AFR", "AMR", "SAS")},
    }


def main() -> None:
    tahoe_50 = json.loads((DATA_DIR / "Tahoe-100M_50_cell_counts.json").read_text(encoding="utf-8"))
    ebay_52 = json.loads((DATA_DIR / "EmeraldBay_52_cell_counts.json").read_text(encoding="utf-8"))
    tahoe_meta = {r["Cell_ID_Cellosaur"]: r for r in json.loads((DATA_DIR / "Tahoe-100M_cell_line_metadata_full.json").read_text(encoding="utf-8"))}
    ebay_meta = {r["Cell_ID_Cellosaur"]: r for r in json.loads((DATA_DIR / "EmeraldBay_cell_line_metadata_full.json").read_text(encoding="utf-8"))}
    lincs = list(csv.DictReader((DATA_DIR / "LINCS2020_cellinfo_beta.txt").open(encoding="utf-8"), delimiter="\t"))

    cache_path = DATA_DIR / "cellosaurus_records_cache.json"
    raw_records = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    pool_sources: dict[str, set[str]] = defaultdict(set)
    organ_hints: dict[str, str] = {}

    # Exact Tier A sources (NO Tahoe-Panel unprofiled lines, NO manual HEK293T cherry-pick)
    for cv in tahoe_50:
        pool_sources[cv].add("Tahoe-100M")
        if cv in tahoe_meta:
            organ_hints[cv] = tahoe_meta[cv]["Organ"]
    for cv in ebay_52:
        pool_sources[cv].add("EmeraldBay")
        if cv in ebay_meta:
            organ_hints.setdefault(cv, ebay_meta[cv]["Organ"])

    for cv, org, src in [
        ("CVCL_0023", "Lung", "SciPlex_3"),
        ("CVCL_0004", "Blood", "SciPlex_3"),
        ("CVCL_0031", "Breast", "SciPlex_3"),
        ("CVCL_0027", "Liver", "Nadig_Replogle"),
        ("CVCL_0065", "Blood", "Nadig_Replogle"),
        ("CVCL_0004", "Blood", "Nadig_Replogle"),
        ("CVCL_4388", "Eye", "Nadig_Replogle"),
        ("CVCL_0004", "Blood", "Norman"),
        ("CVCL_9771", "Stem_Cell", "VCC"),
    ]:
        pool_sources[cv].add(src)
        organ_hints.setdefault(cv, org)

    verified_non_l1000_61 = sorted(pool_sources.keys())

    # Add exact CVCLs present in public LINCS2020_cellinfo_beta.txt
    for r in lincs:
        cv = r["cellosaurus_id"].strip()
        if cv.startswith("CVCL_"):
            pool_sources[cv].add("LINCS_L1000_Public")
            if r["cell_lineage"] and r["cell_lineage"] != "unknown":
                organ_hints.setdefault(cv, r["cell_lineage"])

    thyroid_val = ["CVCL_0153", "CVCL_2960", "CVCL_6298"]  # B-CPAP, IHH-4, TPC-1
    needed = set(pool_sources.keys()) | set(thyroid_val)
    missing = sorted(c for c in needed if c not in raw_records)
    if missing:
        print(f"Fetching {len(missing)} missing CVCLs from Cellosaurus API...")
        raw_records.update(batch_fetch_cellosaurus(missing))
        cache_path.write_text(json.dumps(raw_records), encoding="utf-8")

    all_rows = []
    for cv in sorted(pool_sources.keys()):
        p = parse_cellosaurus_record(cv, raw_records[cv])
        p["lineage_fig_a2"] = map_to_fig_a2_lineage(p, organ_hints.get(cv, ""))
        p["datasets"] = ";".join(sorted(pool_sources[cv]))
        p["tier"] = "Verified_SingleCell_61" if cv in verified_non_l1000_61 else "Public_LINCS2020_Only"
        p["in_tahoe_50"] = cv in tahoe_50
        p["tahoe_cell_count"] = int(tahoe_50.get(cv, 0))
        p["in_emeraldbay_52"] = cv in ebay_52
        all_rows.append(p)

    tier_a_rows = [r for r in all_rows if r["tier"] == "Verified_SingleCell_61"]
    tier_b_rows = [r for r in all_rows if r["in_tahoe_50"]]
    tier_c_rows = all_rows

    summary_a = summarize_tier(tier_a_rows)
    summary_b = summarize_tier(tier_b_rows, weight_key="tahoe_cell_count")
    summary_c = summarize_tier(tier_c_rows)
    val_rows = [parse_cellosaurus_record(cv, raw_records[cv]) for cv in thyroid_val if cv in raw_records]

    print(f"Tier A (Verified Single-Cell Non-L1000 Union, N={len(tier_a_rows)}):")
    print("  Categories:", summary_a["categories"])
    print("  Discrete (%):", summary_a["discrete_majority_pct"])
    print("  Continuous SNP-only (%):", summary_a["continuous_snp_resolved_pct"])
    print(f"Tier B (Tahoe-100M Cell-Weighted, N={len(tier_b_rows)}, {summary_b['total_weight']:,} cells):")
    print("  Categories:", summary_b["categories"])
    print("  Discrete (%):", summary_b["discrete_majority_pct"])
    print("  Continuous All-Weighted (%):", summary_b["continuous_all_weighted_pct"])
    print("  Continuous SNP-only (%):", summary_b["continuous_snp_resolved_pct"])
    print(f"Tier C (Verified Single-Cell U Public LINCS2020 CVCLs, N={len(tier_c_rows)}):")
    print("  Categories:", summary_c["categories"])
    print("  Discrete (%):", summary_c["discrete_majority_pct"])
    print("  Continuous All-Weighted (%):", summary_c["continuous_all_weighted_pct"])
    print("  Continuous SNP-only (%):", summary_c["continuous_snp_resolved_pct"])

    csv_path = OUT_DIR / "table_s1_235_cell_line_census.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    (OUT_DIR / "cell_line_census_summary.json").write_text(
        json.dumps(
            {
                "tier_a_verified_sc_61": summary_a,
                "tier_b_tahoe_100m_weighted": summary_b,
                "tier_c_verified_plus_lincs_195": summary_c,
                "fig_a2_reported_lineages_n235": FIG_A2_REPORTED_LINEAGES,
                "rows_195": all_rows,
                "thyroid_validation": val_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved clean 3-tier census -> {csv_path.name} and cell_line_census_summary.json")


if __name__ == "__main__":
    main()
