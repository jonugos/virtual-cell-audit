"""Finalize Step 2 TISCH2 20-cohort STROBE/TRIPOD-AI audit table (table_s2_tisch2_20_cohort_audit.csv)
and inspect herandolph/IAV_population-variation repository contents for GSE162632 donor ancestry metadata.
"""
from __future__ import annotations

import csv
import json
import urllib.request
from collections import Counter
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parents[3] / "papers" / "05-donor-ancestry-clinical-generalization" / "results"
DATA_DIR = Path(__file__).resolve().parents[3] / "papers" / "05-donor-ancestry-clinical-generalization" / "data" / "raw_metadata"


def fetch_json(url: str) -> dict | list:
    req = urllib.request.Request(url, headers={"User-Agent": "CellGemmaAudit/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


# Complete verified 20-cohort forensic audit grounded in NCBI GEO Series Matrix files + Table A.1 + Figure A.2
TISCH2_AUDIT_ROWS = [
    # Training (N=11)
    {
        "cohort_id": "NSCLC_GSE176021_aPD1", "gse": "GSE176021", "pmid": "34290408", "split": "Train",
        "indication": "NSCLC", "enrollment_country": "USA", "institution": "Johns Hopkins / MSKCC",
        "n_gsm": 110, "n_patients_total": 16, "n_patients_paired_longitudinal": 0,
        "approx_cells_fig_a2": 817000,
        "control_class": "Class III (Cross-Compartment / Surrogate Tissue)",
        "true_control_description": "Resected normal adjacent lung parenchyma (0 pre-treatment tumor biopsies)",
        "clinperturb_clean_eligible": False,
        "exclusion_reason": "Normal-adjacent lung vs resected tumor confounds tissue identity with anti-PD-1 effect (817k/1.40M = 58.4% of total TISCH2 cells)",
        "geo_reports_ancestry": False, "geo_reports_sex": False, "geo_reports_age": False,
        "train_test_leakage": "None",
    },
    {
        "cohort_id": "BCC_GSE123813_aPD1", "gse": "GSE123813", "pmid": "31359002", "split": "Train",
        "indication": "BCC", "enrollment_country": "USA", "institution": "Stanford University",
        "n_gsm": 53, "n_patients_total": 11, "n_patients_paired_longitudinal": 11,
        "approx_cells_fig_a2": 53030,
        "control_class": "Class I (Longitudinal Paired Biopsy)",
        "true_control_description": "11 paired pre- vs post-anti-PD-1 BCC skin tumor patients (su001-su010, su012; 53,030 cells; su010 = 636 cells)",
        "clinperturb_clean_eligible": True,
        "exclusion_reason": "Clean paired design (quarantine overlapping donor su010 shared with SCC_GSE123813_aPD1 -> 10 clean BCC patients)",
        "geo_reports_ancestry": False, "geo_reports_sex": False, "geo_reports_age": False,
        "train_test_leakage": "Shares GEO SuperSeries GSE123813 AND patient su010 (636 BCC cells) with Test cohort SCC_GSE123813_aPD1",
    },
    {
        "cohort_id": "CRC_GSE136394", "gse": "GSE136394", "pmid": "31484655", "split": "Train",
        "indication": "CRC", "enrollment_country": "USA", "institution": "NCI / NIH",
        "n_gsm": 32, "n_patients_total": 5, "n_patients_paired_longitudinal": 0,
        "approx_cells_fig_a2": 67000,
        "control_class": "Class III (Cross-Compartment / Ex Vivo Product)",
        "true_control_description": "Ex vivo expanded TIL infusion product vs Day 12/40 KRAS-tetramer+ PBL in 1 treated patient (4095)",
        "clinperturb_clean_eligible": False,
        "exclusion_reason": "Compares ex vivo cultured TIL product + 4 untreated patients' TILs against post-ACT peripheral blood",
        "geo_reports_ancestry": False, "geo_reports_sex": False, "geo_reports_age": False,
        "train_test_leakage": "None",
    },
    {
        "cohort_id": "MCC_GSE117988_aPD1aCTLA4", "gse": "GSE117988", "pmid": "30250229", "split": "Train",
        "indication": "MCC", "enrollment_country": "USA", "institution": "Fred Hutchinson CRC",
        "n_gsm": 6, "n_patients_total": 1, "n_patients_paired_longitudinal": 1,
        "approx_cells_fig_a2": 10000,
        "control_class": "Class I-Single (N=1 Case Report, Mixed Tumor+PBMC)",
        "true_control_description": "Single discovery patient serial PreRx vs Day+27/376/614 PBMC and PreRx vs Day+615 tumor",
        "clinperturb_clean_eligible": False,
        "exclusion_reason": "Single-patient (N=1) case report mixing PBMC and late Day+615 acquired-resistance tumor",
        "geo_reports_ancestry": False, "geo_reports_sex": False, "geo_reports_age": False,
        "train_test_leakage": "None",
    },
    {
        "cohort_id": "SKCM_GSE115978_aPD1", "gse": "GSE115978", "pmid": "30388455", "split": "Train",
        "indication": "SKCM", "enrollment_country": "USA", "institution": "Broad Institute / DFCI",
        "n_gsm": 7186, "n_patients_total": 31, "n_patients_paired_longitudinal": 1,
        "approx_cells_fig_a2": 7200,
        "control_class": "Class II (Unpaired Cross-Patient Comparison)",
        "true_control_description": "Cross-sectional treatment-naive tumors (re-integrated Tirosh 2016) vs ICI-resistant tumors across different patients",
        "clinperturb_clean_eligible": False,
        "exclusion_reason": "97% unpaired cross-patient tumors (3,630 naive vs 3,556 post-ICI Smart-seq2 cells)",
        "geo_reports_ancestry": False, "geo_reports_sex": False, "geo_reports_age": False,
        "train_test_leakage": "None",
    },
    {
        "cohort_id": "SKCM_GSE159251", "gse": "GSE159251", "pmid": "33651880", "split": "Train",
        "indication": "SKCM", "enrollment_country": "USA", "institution": "Harvard Medical School",
        "n_gsm": 15, "n_patients_total": 4, "n_patients_paired_longitudinal": 2,
        "approx_cells_fig_a2": 15000,
        "control_class": "Class III/I (Mixed Naive Tumor+Blood vs Blood-Only Follow-up)",
        "true_control_description": "4 patients with naive LN/subcutaneous tumor + blood, but only N=2 (K411, K468) have post-ICI blood (0 post-ICI tumor)",
        "clinperturb_clean_eligible": False,
        "exclusion_reason": "Zero post-treatment tumor biopsies; only N=2 longitudinal blood draws",
        "geo_reports_ancestry": False, "geo_reports_sex": False, "geo_reports_age": False,
        "train_test_leakage": "None",
    },
    {
        "cohort_id": "SKCM_GSE166181_aPD1", "gse": "GSE166181", "pmid": "33723257", "split": "Train",
        "indication": "SKCM", "enrollment_country": "Italy", "institution": "Univ. of Modena and Reggio Emilia",
        "n_gsm": 183, "n_patients_total": 20, "n_patients_paired_longitudinal": 20,
        "approx_cells_fig_a2": 88000,
        "control_class": "Class I (Longitudinal Paired Blood CD8+ T)",
        "true_control_description": "20 melanoma patients (11R, 9NR) sorted peripheral CD8+ T cells paired at T0, T1, and T2 cycles",
        "clinperturb_clean_eligible": True,
        "exclusion_reason": "Clean multi-patient (N=20) longitudinal design",
        "geo_reports_ancestry": False, "geo_reports_sex": False, "geo_reports_age": False,
        "train_test_leakage": "None",
    },
    {
        "cohort_id": "MM_GSE117156", "gse": "GSE117156", "pmid": "30523328", "split": "Train",
        "indication": "MM", "enrollment_country": "Israel", "institution": "Weizmann Institute",
        "n_gsm": 135, "n_patients_total": 40, "n_patients_paired_longitudinal": 0,
        "approx_cells_fig_a2": 35000,
        "control_class": "Class II/III (Unpaired Patients + Healthy Hip-Replacement Controls)",
        "true_control_description": "29 newly diagnosed/treated plasma cell patients + 11 healthy control donors (113 untreated vs 22 treated plates)",
        "clinperturb_clean_eligible": False,
        "exclusion_reason": "Unpaired patients mixed with healthy non-myeloma bone marrow donors",
        "geo_reports_ancestry": False, "geo_reports_sex": False, "geo_reports_age": False,
        "train_test_leakage": "None",
    },
    {
        "cohort_id": "MM_GSE161801", "gse": "GSE161801", "pmid": "34845188", "split": "Train",
        "indication": "MM", "enrollment_country": "Germany", "institution": "DKFZ Heidelberg",
        "n_gsm": 87, "n_patients_total": 20, "n_patients_paired_longitudinal": 18,
        "approx_cells_fig_a2": 58000,
        "control_class": "Class I (Longitudinal Paired Bone Marrow)",
        "true_control_description": "Paired T1/T2 bone marrow aspirates (CD138+ tumor & CD138- microenvironment) before/after RRMM therapy",
        "clinperturb_clean_eligible": True,
        "exclusion_reason": "Clean multi-patient longitudinal bone marrow design",
        "geo_reports_ancestry": False, "geo_reports_sex": False, "geo_reports_age": False,
        "train_test_leakage": "None",
    },
    {
        "cohort_id": "CLL_GSE111014", "gse": "GSE111014", "pmid": "31996669", "split": "Train",
        "indication": "CLL", "enrollment_country": "Austria", "institution": "CeMM Vienna",
        "n_gsm": 12, "n_patients_total": 4, "n_patients_paired_longitudinal": 4,
        "approx_cells_fig_a2": 45000,
        "control_class": "Class I (Longitudinal Paired PBMC)",
        "true_control_description": "4 CLL patients (CLL1, CLL5, CLL6, CLL8) paired at Day 0 vs Days 30/120/150/280 of ibrutinib",
        "clinperturb_clean_eligible": True,
        "exclusion_reason": "Clean longitudinal paired PBMC design (small N=4)",
        "geo_reports_ancestry": False, "geo_reports_sex": False, "geo_reports_age": False,
        "train_test_leakage": "None",
    },
    {
        "cohort_id": "CLL_GSE125881", "gse": "GSE125881", "pmid": "31924795", "split": "Train",
        "indication": "CLL/NHL", "enrollment_country": "USA (GEO contact: South Africa)", "institution": "Fred Hutchinson CRC (NCT01865617)",
        "n_gsm": 32, "n_patients_total": 4, "n_patients_paired_longitudinal": 0,
        "approx_cells_fig_a2": 42000,
        "control_class": "Class III (Ex Vivo Infusion Product Artifact)",
        "true_control_description": "Ex vivo anti-CD3/CD28-activated CAR-T Infusion Product (IP) vs Day 12-112 in vivo blood CAR-T (2 CLL + 2 NHL patients)",
        "clinperturb_clean_eligible": False,
        "exclusion_reason": "Baseline is ex vivo manufactured CAR-T infusion product rather than pre-therapy patient tissue; mixes NHL into CLL label",
        "geo_reports_ancestry": False, "geo_reports_sex": False, "geo_reports_age": False,
        "train_test_leakage": "None",
    },
    # Held-Out Test (N=9)
    {
        "cohort_id": "ALL_GSE153697", "gse": "GSE153697", "pmid": "33558546", "split": "Test",
        "indication": "ALL", "enrollment_country": "France", "institution": "CRCM Marseille",
        "n_gsm": 2, "n_patients_total": 1, "n_patients_paired_longitudinal": 1,
        "approx_cells_fig_a2": 5000,
        "control_class": "Class I-Single (N=1 Relapse Clonal-Escape Case)",
        "true_control_description": "Single B-ALL patient before (T1) vs CD19-negative clonal relapse (T2) after anti-CD19 CAR-T",
        "clinperturb_clean_eligible": False,
        "exclusion_reason": "N=1 case report of somatic CD19-negative clonal selection rather than acute transcriptional response",
        "geo_reports_ancestry": False, "geo_reports_sex": False, "geo_reports_age": False,
        "train_test_leakage": "None",
    },
    {
        "cohort_id": "Glioma_GSE141383", "gse": "GSE141383", "pmid": "34011400", "split": "Test",
        "indication": "GBM", "enrollment_country": "USA", "institution": "Columbia University",
        "n_gsm": 9, "n_patients_total": 8, "n_patients_paired_longitudinal": 1,
        "approx_cells_fig_a2": 11000,
        "control_class": "Class II (Predominantly Unpaired Primary vs 1 Recurrent)",
        "true_control_description": "8 primary GBM resections (6M, 1F + 1 paired M/F discrepancy PW032) vs only 1 recurrent GBM specimen (PW032-706)",
        "clinperturb_clean_eligible": False,
        "exclusion_reason": "8 primary vs 1 single recurrent specimen; cross-patient IDH1-mutant + wildtype mix",
        "geo_reports_ancestry": False, "geo_reports_sex": True, "geo_reports_age": False,
        "train_test_leakage": "None",
    },
    {
        "cohort_id": "AML_GSE147989", "gse": "GSE147989", "pmid": "32601337", "split": "Test",
        "indication": "AML", "enrollment_country": "Switzerland", "institution": "University of Bern",
        "n_gsm": 4, "n_patients_total": 2, "n_patients_paired_longitudinal": 2,
        "approx_cells_fig_a2": 5000,
        "control_class": "Class I (Longitudinal Paired CD34+ AML, N=2)",
        "true_control_description": "2 AML patients (C8, C10) sorted blood CD34+ stem/progenitors at Day -14 vs C1D1 cusatuzumab",
        "clinperturb_clean_eligible": True,
        "exclusion_reason": "Clean paired pre/on-therapy design (underpowered N=2)",
        "geo_reports_ancestry": False, "geo_reports_sex": False, "geo_reports_age": False,
        "train_test_leakage": "None",
    },
    {
        "cohort_id": "OV_GSE147082", "gse": "GSE147082", "pmid": "34038734", "split": "Test",
        "indication": "OV", "enrollment_country": "USA", "institution": "UT Southwestern / Univ. of Chicago",
        "n_gsm": 6, "n_patients_total": 6, "n_patients_paired_longitudinal": 0,
        "approx_cells_fig_a2": 10000,
        "control_class": "Class II (100% Unpaired Cross-Patient, Race/Age Confounded)",
        "true_control_description": "2 chemo-naive patients (1 Asian 46y, 1 White 56y; 0% Black) vs 4 neoadjuvant-treated patients (2 Black 66y/71y, 1 White 62y, 1 Asian 66y)",
        "clinperturb_clean_eligible": False,
        "exclusion_reason": "Zero paired biopsies; 15.3-year age gap and 0% vs 50% Black ancestry imbalance between control and treated arms",
        "geo_reports_ancestry": True, "geo_reports_sex": False, "geo_reports_age": True,
        "train_test_leakage": "None",
    },
    {
        "cohort_id": "SCC_GSE123813_aPD1", "gse": "GSE123813", "pmid": "31359002", "split": "Test",
        "indication": "cSCC", "enrollment_country": "USA", "institution": "Stanford University",
        "n_gsm": 16, "n_patients_total": 4, "n_patients_paired_longitudinal": 4,
        "approx_cells_fig_a2": 26016,
        "control_class": "Class I (Longitudinal Paired Biopsy, Train-Leaked)",
        "true_control_description": "4 cSCC patients (su010 [10,475 cells], su011 [7,552], su013 [4,557], su014 [3,432]) paired pre/post anti-PD-1 skin biopsies",
        "clinperturb_clean_eligible": True,
        "exclusion_reason": "Clean longitudinal pairing after removing leaked patient su010 (40.3% of SCC cells / 56.5% post-Rx -> N=3 clean patients)",
        "geo_reports_ancestry": False, "geo_reports_sex": False, "geo_reports_age": False,
        "train_test_leakage": "Direct donor leakage (su010: 636 BCC Train cells & 10,475 SCC Test cells = 40.3% total / 56.5% post-Rx) + same GEO SuperSeries GSE123813",
    },
    {
        "cohort_id": "SKCM_GSE120575_aPD1aCTLA4", "gse": "GSE120575", "pmid": "30388456", "split": "Test",
        "indication": "SKCM", "enrollment_country": "USA", "institution": "Broad Institute / MGH",
        "n_gsm": 48, "n_patients_total": 32, "n_patients_paired_longitudinal": 11,
        "approx_cells_fig_a2": 16300,
        "control_class": "Class II/I (Mixed: 21 Unpaired + 11 Paired Patients)",
        "true_control_description": "48 CD45+ Smart-seq2 melanoma biopsies (19 Pre, 29 Post across 32 patients; 66% of patients lack matched pre/post pair)",
        "clinperturb_clean_eligible": True,
        "exclusion_reason": "Eligible ONLY after subsetting to the 11 longitudinally paired patients (P1,P2,P3,P4,P6,P7,P8,P12,P15,P20,P28)",
        "geo_reports_ancestry": False, "geo_reports_sex": False, "geo_reports_age": False,
        "train_test_leakage": "None",
    },
    {
        "cohort_id": "MM_GSE143317", "gse": "GSE143317", "pmid": "33619368", "split": "Test",
        "indication": "MM", "enrollment_country": "Germany", "institution": "Univ. of Wurzburg / Helmholtz",
        "n_gsm": 2, "n_patients_total": 1, "n_patients_paired_longitudinal": 1,
        "approx_cells_fig_a2": 12000,
        "control_class": "Class I-Single (N=1 Chr16p BCMA-Deletion Relapse Case)",
        "true_control_description": "Single RRMM patient before ide-cel vs 5-month relapse driven by homozygous TNFRSF17 (BCMA) deletion",
        "clinperturb_clean_eligible": False,
        "exclusion_reason": "N=1 somatic copy-number relapse case report rather than cohort therapy perturbation",
        "geo_reports_ancestry": False, "geo_reports_sex": False, "geo_reports_age": False,
        "train_test_leakage": "None",
    },
    {
        "cohort_id": "MM_GSE164551", "gse": "GSE164551", "pmid": "33558511", "split": "Test",
        "indication": "MM", "enrollment_country": "USA", "institution": "Dana-Farber Cancer Institute",
        "n_gsm": 8, "n_patients_total": 1, "n_patients_paired_longitudinal": 1,
        "approx_cells_fig_a2": 18000,
        "control_class": "Class I-Single (N=1 Biallelic BCMA-Loss Relapse Case)",
        "true_control_description": "Single RRMM patient across 8 bone marrow timepoints before/after anti-BCMA CAR-T relapse",
        "clinperturb_clean_eligible": False,
        "exclusion_reason": "N=1 longitudinal relapse case study",
        "geo_reports_ancestry": False, "geo_reports_sex": False, "geo_reports_age": False,
        "train_test_leakage": "None",
    },
    {
        "cohort_id": "CLL_GSE152469", "gse": "GSE152469", "pmid": "33298182", "split": "Test",
        "indication": "CLL", "enrollment_country": "France", "institution": "CRCT Toulouse",
        "n_gsm": 3, "n_patients_total": 1, "n_patients_paired_longitudinal": 1,
        "approx_cells_fig_a2": 17000,
        "control_class": "Class I-Single (N=1 27-Month Relapse Case)",
        "true_control_description": "Single CLL patient (CPT1) at M0, M3, and M27 ibrutinib escape",
        "clinperturb_clean_eligible": False,
        "exclusion_reason": "N=1 case study",
        "geo_reports_ancestry": False, "geo_reports_sex": False, "geo_reports_age": False,
        "train_test_leakage": "None",
    },
]


def main() -> None:
    out_csv = OUT_DIR / "table_s2_tisch2_20_cohort_audit.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(TISCH2_AUDIT_ROWS[0].keys()))
        w.writeheader()
        w.writerows(TISCH2_AUDIT_ROWS)
    (OUT_DIR / "clinperturb_clean_manifest.json").write_text(json.dumps(TISCH2_AUDIT_ROWS, indent=2), encoding="utf-8")
    print(f"Saved {len(TISCH2_AUDIT_ROWS)} TISCH2 audit rows -> {out_csv.name}")

    # Inspect herandolph/IAV_population-variation tree recursively to locate donor ancestry file!
    tree = fetch_json("https://api.github.com/repos/herandolph/IAV_population-variation/git/trees/main?recursive=1")
    if isinstance(tree, dict) and "tree" in tree:
        paths = [t["path"] for t in tree["tree"]]
        print(f"\nherandolph/IAV_population-variation ({len(paths)} files):")
        for p in paths:
            if any(w in p.lower() for w in ["meta", "ancestry", "donor", "info", "pop", "covar", "sample", ".txt", ".csv", ".tsv", ".rds"]):
                print(" ", p)
    else:
        # try master branch
        tree = fetch_json("https://api.github.com/repos/herandolph/IAV_population-variation/git/trees/master?recursive=1")
        paths = [t["path"] for t in tree.get("tree", [])]
        print(f"\nherandolph/IAV_population-variation [master] ({len(paths)} files):")
        for p in paths[:80]:
            print(" ", p)


if __name__ == "__main__":
    main()
