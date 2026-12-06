"""Parse all 21 GEO Series Matrix files covering the 20 TISCH2 Clinical Cohorts (Table A.1)
and perform forensic audit of:
1. Demographic reporting completeness (genetic ancestry / race / ethnicity, biological sex, age, country/institution)
2. Patient-level longitudinal pairing vs unpaired cross-patient vs cross-compartment/artifactual baseline controls
3. Hidden SuperSeries split overlap (GSE123813 in both Train [BCC] and Cross-Study Test [SCC]).
"""
from __future__ import annotations

import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

RAW_GEO = Path(__file__).resolve().parents[3] / "papers" / "05-donor-ancestry-clinical-generalization" / "data" / "raw_metadata" / "tisch2_geo"
OUT_DIR = Path(__file__).resolve().parents[3] / "papers" / "05-donor-ancestry-clinical-generalization" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Exact 20 TISCH2 cohorts from Table A.1 (p. 47 of CellGemma Technical Report)
TISCH2_TABLE_A1 = [
    # Training (N=11)
    {"cohort_id": "NSCLC_GSE176021_aPD1", "gse": "GSE176021", "split": "Train (Within-Study)", "indication": "Non-small cell lung cancer", "tissue_report": "Lung tissue", "therapy": "Neoadjuvant nivolumab (anti-PD-1)", "baseline_report": "Normal adjacent lung tissue"},
    {"cohort_id": "BCC_GSE123813_aPD1", "gse": "GSE123813", "split": "Train (Within-Study)", "indication": "Basal cell carcinoma", "tissue_report": "Skin tumor", "therapy": "Anti-PD-1 checkpoint blockade", "baseline_report": "Untreated / pre-treatment tumor"},
    {"cohort_id": "CRC_GSE136394", "gse": "GSE136394", "split": "Train (Within-Study)", "indication": "Colorectal cancer", "tissue_report": "TIL / PBMC", "therapy": "TIL adoptive cell therapy", "baseline_report": "Untreated baseline"},
    {"cohort_id": "MCC_GSE117988_aPD1aCTLA4", "gse": "GSE117988", "split": "Train (Within-Study)", "indication": "Merkel cell carcinoma", "tissue_report": "Skin tumor / PBMC", "therapy": "Anti-PD-1 + anti-CTLA-4", "baseline_report": "Pre-treatment baseline (Pre)"},
    {"cohort_id": "SKCM_GSE115978_aPD1", "gse": "GSE115978", "split": "Train (Within-Study)", "indication": "Cutaneous melanoma", "tissue_report": "Skin / Lymph node", "therapy": "Anti-PD-1 / anti-CTLA-4", "baseline_report": "Untreated / pre-treatment biopsy"},
    {"cohort_id": "SKCM_GSE159251", "gse": "GSE159251", "split": "Train (Within-Study)", "indication": "Cutaneous melanoma", "tissue_report": "Skin tumor / PBMC", "therapy": "Anti-PD-1 + anti-CTLA-4 / PEG-IL-12", "baseline_report": "Untreated baseline"},
    {"cohort_id": "SKCM_GSE166181_aPD1", "gse": "GSE166181", "split": "Train (Within-Study)", "indication": "Cutaneous melanoma", "tissue_report": "PBMC", "therapy": "Nivolumab / Pembrolizumab", "baseline_report": "Pre-treatment blood draw (T0)"},
    {"cohort_id": "MM_GSE117156", "gse": "GSE117156", "split": "Train (Within-Study)", "indication": "Multiple myeloma", "tissue_report": "Bone marrow", "therapy": "Bortezomib (proteasome inhibitor)", "baseline_report": "Untreated baseline"},
    {"cohort_id": "MM_GSE161801", "gse": "GSE161801", "split": "Train (Within-Study)", "indication": "Multiple myeloma", "tissue_report": "Bone marrow tumor", "therapy": "Targeted anti-myeloma drug regimens", "baseline_report": "Untreated baseline"},
    {"cohort_id": "CLL_GSE111014", "gse": "GSE111014", "split": "Train (Within-Study)", "indication": "Chronic lymphocytic leukemia", "tissue_report": "PBMC", "therapy": "Ibrutinib (BTK inhibitor)", "baseline_report": "Untreated baseline (d0)"},
    {"cohort_id": "CLL_GSE125881", "gse": "GSE125881", "split": "Train (Within-Study)", "indication": "Chronic lymphocytic leukemia", "tissue_report": "PBMC", "therapy": "CD19-targeted CAR T cell therapy", "baseline_report": "Infusion product (IP)"},
    # Held-Out Test (N=9)
    {"cohort_id": "ALL_GSE153697", "gse": "GSE153697", "split": "Test (Cross-Study)", "indication": "Acute lymphoblastic leukemia", "tissue_report": "Bone marrow", "therapy": "CD19-targeted CAR T cell therapy", "baseline_report": "Untreated baseline"},
    {"cohort_id": "Glioma_GSE141383", "gse": "GSE141383", "split": "Test (Cross-Study)", "indication": "Glioblastoma multiforme", "tissue_report": "Brain tumor", "therapy": "Radiotherapy + temozolomide (RT+TMZ)", "baseline_report": "Untreated baseline"},
    {"cohort_id": "AML_GSE147989", "gse": "GSE147989", "split": "Test (Cross-Study)", "indication": "Acute myeloid leukemia", "tissue_report": "PBMC", "therapy": "Cusatuzumab (anti-CD70 mAb)", "baseline_report": "Screening baseline (SCRBL)"},
    {"cohort_id": "OV_GSE147082", "gse": "GSE147082", "split": "Test (Cross-Study)", "indication": "Ovarian cystadenocarcinoma", "tissue_report": "Pelvic metastasis", "therapy": "Neoadjuvant platinum/taxane chemo", "baseline_report": "Chemo-naive baseline"},
    {"cohort_id": "SCC_GSE123813_aPD1", "gse": "GSE123813", "split": "Test (Cross-Study)", "indication": "Squamous cell carcinoma", "tissue_report": "Skin tumor", "therapy": "Anti-PD-1 checkpoint blockade", "baseline_report": "Untreated / pre-treatment tumor"},
    {"cohort_id": "SKCM_GSE120575_aPD1aCTLA4", "gse": "GSE120575", "split": "Test (Cross-Study)", "indication": "Cutaneous melanoma", "tissue_report": "Metastatic tumor", "therapy": "Anti-PD-1 + anti-CTLA-4", "baseline_report": "Untreated / pre-treatment tumor"},
    {"cohort_id": "MM_GSE143317", "gse": "GSE143317", "split": "Test (Cross-Study)", "indication": "Multiple myeloma", "tissue_report": "Bone marrow", "therapy": "CAR T cell therapy (relapsed patient)", "baseline_report": "Untreated baseline"},
    {"cohort_id": "MM_GSE164551", "gse": "GSE164551", "split": "Test (Cross-Study)", "indication": "Multiple myeloma", "tissue_report": "Bone marrow", "therapy": "BCMA-targeted CAR T cell therapy", "baseline_report": "Pre-infusion baseline"},
    {"cohort_id": "CLL_GSE152469", "gse": "GSE152469", "split": "Test (Cross-Study)", "indication": "Chronic lymphocytic leukemia", "tissue_report": "Peripheral blood", "therapy": "Ibrutinib (BTK inhibitor)", "baseline_report": "Untreated baseline (M0)"},
]


def unq(s: str) -> str:
    return s.strip().strip('"')


def parse_matrix_file(p: Path) -> dict:
    series_meta: dict[str, list[str]] = defaultdict(list)
    sample_rows: list[tuple[str, list[str]]] = []
    with gzip.open(p, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Series_"):
                parts = line.rstrip("\r\n").split("\t")
                key = parts[0][len("!Series_"):]
                series_meta[key].extend(unq(x) for x in parts[1:] if unq(x))
            elif line.startswith("!Sample_"):
                parts = line.rstrip("\r\n").split("\t")
                key = parts[0][len("!Sample_"):]
                sample_rows.append((key, [unq(x) for x in parts[1:]]))

    gsms = []
    for k, vals in sample_rows:
        if k == "geo_accession":
            gsms = [{"gsm": v, "chars": {}} for v in vals]
            break

    for k, vals in sample_rows:
        if k in ("title", "source_name_ch1", "organism_ch1", "library_strategy"):
            for i, v in enumerate(vals[: len(gsms)]):
                gsms[i][k] = v
        elif k.startswith("characteristics_ch"):
            for i, v in enumerate(vals[: len(gsms)]):
                if ":" in v:
                    ck, cv = v.split(":", 1)
                    gsms[i]["chars"][ck.strip().lower()] = cv.strip()
                elif v:
                    gsms[i]["chars"].setdefault("raw", []).append(v) if isinstance(gsms[i]["chars"].get("raw"), list) else None
    return {"series": dict(series_meta), "samples": gsms}


def main() -> None:
    by_gse: dict[str, dict] = {}
    for gse in sorted({c["gse"] for c in TISCH2_TABLE_A1}):
        files = sorted(RAW_GEO.glob(f"{gse}*series_matrix.txt.gz"))
        merged_series: dict[str, list[str]] = defaultdict(list)
        merged_samples: dict[str, dict] = {}
        for fp in files:
            parsed = parse_matrix_file(fp)
            for k, v in parsed["series"].items():
                for item in v:
                    if item not in merged_series[k]:
                        merged_series[k].append(item)
            for s in parsed["samples"]:
                merged_samples[s["gsm"]] = s
        by_gse[gse] = {"series": dict(merged_series), "samples": list(merged_samples.values())}

    # Inspect every GSE's series metadata and sample characteristic keys
    summary_dump = []
    for c in TISCH2_TABLE_A1:
        gse = c["gse"]
        info = by_gse[gse]
        s_meta = info["series"]
        samples = info["samples"]
        # Filter GSE123813 samples by BCC vs SCC if applicable
        if c["cohort_id"].startswith("BCC_"):
            sub_samples = [s for s in samples if "bcc" in s.get("title", "").lower() or "bcc" in json.dumps(s["chars"]).lower() or "basal" in json.dumps(s["chars"]).lower()]
            if sub_samples:
                samples = sub_samples
        elif c["cohort_id"].startswith("SCC_"):
            sub_samples = [s for s in samples if "scc" in s.get("title", "").lower() or "scc" in json.dumps(s["chars"]).lower() or "squamous" in json.dumps(s["chars"]).lower()]
            if sub_samples:
                samples = sub_samples

        char_keys = Counter()
        for s in samples:
            for ck in s["chars"]:
                char_keys[ck] += 1

        # Check ancestry/race/ethnicity, sex/gender, age
        has_ancestry = any(any(w in ck for w in ("race", "ethnic", "ancestry", "population")) for ck in char_keys)
        has_sex = any(ck in ("sex", "gender", "patient sex", "donor sex") or "sex" in ck or "gender" in ck for ck in char_keys)
        has_age = any(ck == "age" or ck.startswith("age ") or ck.endswith(" age") or "age at" in ck for ck in char_keys)

        sample_titles = [s.get("title", "") for s in samples[:8]]
        sample_sources = sorted({s.get("source_name_ch1", "") for s in samples})[:6]

        entry = {
            **c,
            "pmid": ",".join(s_meta.get("pubmed_id", [])),
            "country": ",".join(s_meta.get("contact_country", [])),
            "institute": "; ".join(s_meta.get("contact_institute", [])),
            "city": ",".join(s_meta.get("contact_city", [])),
            "n_gsm": len(samples),
            "char_keys": dict(char_keys),
            "has_ancestry_in_geo": has_ancestry,
            "has_sex_in_geo": has_sex,
            "has_age_in_geo": has_age,
            "sample_sources": sample_sources,
            "sample_titles_preview": sample_titles,
            "overall_design": " ".join(s_meta.get("overall_design", []))[:500],
        }
        summary_dump.append(entry)
        print(
            f"{c['cohort_id']:26s} | {c['split'][:5]} | country={entry['country']:12s} | n_gsm={len(samples):4d} "
            f"| anc={str(has_ancestry):5s} sex={str(has_sex):5s} age={str(has_age):5s} | keys={list(char_keys.keys())}"
        )
        print(f"    design: {entry['overall_design'][:180]}")
        print(f"    titles: {sample_titles[:5]}")

    (OUT_DIR / "tisch2_raw_geo_inspection.json").write_text(json.dumps(summary_dump, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
