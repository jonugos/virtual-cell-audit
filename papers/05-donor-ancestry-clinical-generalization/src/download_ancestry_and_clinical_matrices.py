"""Download:
1. All GSE162632 platform series_matrix files (including GSM5149335.. donor characteristics: ancestry, age, batch!)
   + Zenodo 24534732 donor_centroids_index.json / table1_Randolph.json for cross-verification
2. Real TISCH2 clinical cohort expression & metadata matrices from NCBI GEO:
   - GSE120575 (SKCM anti-PD1/CTLA4: 11 paired longitudinal vs 21 unpaired cross-patient within same cohort!)
   - GSE123813 (BCC Train + SCC Test paired anti-PD1 skin biopsies, including leaked donor su010!)
   - GSE111014 (CLL paired ibrutinib PBMC Day 0 vs Day 30/120/150/280, Class I)
   - GSE125881 (CLL/NHL confounded Class III: ex vivo CAR-T Infusion Product IP vs in vivo PBMC)
   - GSE147082 (OV unpaired race/age-confounded neoadjuvant chemo, Class II)
"""
from __future__ import annotations

import gzip
import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parents[3] / "papers" / "05-donor-ancestry-clinical-generalization" / "data"
RAW_META = BASE / "raw_metadata"
CLIN_DIR = BASE / "clinical_cohorts"
CLIN_DIR.mkdir(parents=True, exist_ok=True)


def fetch_bytes(url: str, timeout: int = 90) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "CellGemmaAudit/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def main() -> None:
    # 1. Check all matrix files in GSE162632/matrix/ + GSM5149336 SOFT
    html_162 = fetch_bytes("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE162nnn/GSE162632/matrix/").decode("utf-8", errors="replace")
    mfiles = re.findall(r'href="([^"]+series_matrix\.txt\.gz)"', html_162)
    print("GSE162632 matrix files:", mfiles)
    for mf in mfiles:
        dest = RAW_META / mf
        if not dest.exists():
            dest.write_bytes(fetch_bytes(f"https://ftp.ncbi.nlm.nih.gov/geo/series/GSE162nnn/GSE162632/matrix/{mf}"))
        lines = gzip.decompress(dest.read_bytes()).decode("utf-8", errors="replace").splitlines()
        print(f"  {mf}: {len(lines)} lines")
        for ln in lines[:80]:
            if ln.startswith("!Sample_title") or ln.startswith("!Sample_characteristics"):
                print("   ", ln[:200])

    # Also check GSM5149336 SOFT text directly to see exact donor characteristic fields!
    gsm_soft = fetch_bytes("https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM5149336&targ=self&form=text&view=brief").decode("utf-8", errors="replace")
    print("\n=== GSM5149336 SOFT ===")
    print(gsm_soft[:1200])

    # Also extract donor_centroids_index.json & table1_Randolph.json from Zenodo 24534732
    zb = fetch_bytes("https://zenodo.org/api/records/24534732/files/scfm-audit-v1.0.zip/content")
    with zipfile.ZipFile(io.BytesIO(zb)) as zf:
        for name in ["data/donor_centroids_index.json", "code/table1_Randolph.json"]:
            if name in zf.namelist():
                out_p = RAW_META / ("zenodo24534732_" + Path(name).name)
                out_p.write_bytes(zf.read(name))
                txt = out_p.read_text(encoding="utf-8")
                print(f"\n=== {out_p.name} ({len(txt)} chars) ===")
                print(txt[:900])

    # 2. Download clinical cohort supplementary files (check sizes via HEAD first so we only pull clean fast files!)
    targets = [
        ("GSE111014", "GSE111nnn", "GSE111014_barcodes.tsv.gz"),
        ("GSE111014", "GSE111nnn", "GSE111014_genes.tsv.gz"),
        ("GSE111014", "GSE111nnn", "GSE111014_matrix.mtx.gz"),
        ("GSE125881", "GSE125nnn", "GSE125881_raw.expMatrix.csv.gz"),
        ("GSE120575", "GSE120nnn", "GSE120575_patient_ID_single_cells.txt.gz"),
        ("GSE120575", "GSE120nnn", "GSE120575_Sade_Feldman_melanoma_single_cells_TPM_GEO.txt.gz"),
        ("GSE123813", "GSE123nnn", "GSE123813_scc_metadata.txt.gz"),
        ("GSE123813", "GSE123nnn", "GSE123813_scc_scRNA_counts.txt.gz"),
        ("GSE123813", "GSE123nnn", "GSE123813_bcc_all_metadata.txt.gz"),
        ("GSE123813", "GSE123nnn", "GSE123813_bcc_scRNA_counts.txt.gz"),
        ("GSE147082", "GSE147nnn", "GSE147082_RAW.tar"),
    ]
    print("\n=== Clinical Cohort Matrix Sizes & Download ===")
    for gse, pref, fn in targets:
        url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{pref}/{gse}/suppl/{fn}"
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "CellGemmaAudit/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            sz_mb = int(resp.headers.get("Content-Length", "0")) / 1e6
        dest = CLIN_DIR / fn
        if sz_mb <= 180.0:
            if not dest.exists():
                dest.write_bytes(fetch_bytes(url, timeout=120))
            print(f"  DOWNLOADED {fn:62s} ({sz_mb:6.2f} MB)")
        else:
            print(f"  SKIPPED (large) {fn:57s} ({sz_mb:6.2f} MB)")


if __name__ == "__main__":
    main()
