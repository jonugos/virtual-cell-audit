"""Check PBMC donor metadata sources:
1. CZ CELLxGENE Discover API for Randolph et al. Science 2021 (African vs European ancestry flu PBMC scRNA-seq),
   OneK1K, Parse 10M PBMC (Oesinghaus 2025), and Dong PBMC (CINEMA-OT 2023).
2. Inspect GSE162632_bulk_PBMCs...ScaledTPM.txt.gz and GSE162632_time_course_PBMCs...ScaledTPM.txt.gz headers/columns!
3. Check Dong PBMC GEO accession (GSE232003 / GSE232004 / Dryad) and Parse 10M PBMC public metadata.
"""
from __future__ import annotations

import gzip
import json
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[3] / "papers" / "05-donor-ancestry-clinical-generalization" / "data" / "raw_metadata"


def fetch_bytes(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "CellGemmaAudit/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def main() -> None:
    # 1. CZ CELLxGENE Discover collections search
    try:
        cols = json.loads(fetch_bytes("https://api.cellxgene.cziscience.com/curation/v1/collections", timeout=30).decode("utf-8"))
        print(f"CELLxGENE total collections: {len(cols)}")
        for c in cols:
            title = (c.get("name") or "") + " " + (c.get("description") or "")
            doi = c.get("doi") or ""
            if any(k in title.lower() or k in doi.lower() for k in ["randolph", "abg0928", "cinema-ot", "cytokine dictionary", "oesinghaus", "ancestry", "influenza"]):
                print(f"  MATCH collection: id={c.get('collection_id')} | name={c.get('name')} | doi={doi}")
    except Exception as e:
        print("CELLxGENE err:", e)

    # 2. Download GSE162632 ScaledTPM matrices (small! let's check size & columns)
    for fname in [
        "GSE162632_bulk_PBMCs.Homo_sapiens_with_flu.GRCh38.kallisto.gene_level.ScaledTPM.txt.gz",
        "GSE162632_time_course_PBMCs.Homo_sapiens_with_flu.GRCh38.kallisto.gene_level.ScaledTPM.txt.gz",
    ]:
        url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/GSE162nnn/GSE162632/suppl/{fname}"
        dest = DATA_DIR / fname
        if not dest.exists():
            dest.write_bytes(fetch_bytes(url, timeout=45))
        with gzip.open(dest, "rt", encoding="utf-8", errors="replace") as f:
            hdr = f.readline().rstrip("\r\n").split("\t")
            row1 = f.readline().rstrip("\r\n").split("\t")
        print(f"\n{fname} ({dest.stat().st_size/1e6:.2f} MB): n_cols={len(hdr)}")
        print("  first 20 cols:", hdr[:20])
        print("  row1[:8]:", row1[:8])

    # 3. Check Randolph et al. GitHub repo (herandolph/IAA_scRNAseq) for donor ancestry & demographic metadata!
    for gh_url in [
        "https://api.github.com/repos/herandolph/IAA_scRNAseq/contents",
        "https://api.github.com/repos/herandolph/IAA_scRNAseq/contents/01_data",
    ]:
        try:
            items = json.loads(fetch_bytes(gh_url, timeout=20).decode("utf-8"))
            print(f"\nGitHub {gh_url}: {[it.get('name') for it in items if isinstance(it, dict)]}")
        except Exception as e:
            print(f"GitHub {gh_url} err:", e)


if __name__ == "__main__":
    main()
