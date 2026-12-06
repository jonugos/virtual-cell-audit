"""Probe public metadata sources for Paper 5:
1. GEO Series Matrix availability for all 19 unique TISCH2 GEO accessions + GSE162632 (Randolph 2021) + GSE92742/GSE70138 (L1000) + Dong PBMC
2. HuggingFace / Arc / DepMap / Cellosaurus API reachability and cell-line lists for Tahoe-100M, L1000, EmeraldBay, DepMap.
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

from huggingface_hub import HfApi


def head_or_json(url: str, timeout: int = 15) -> str:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "CellGemmaAudit/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read(1500)
            return f"HTTP {resp.status} ({len(body)}b preview): {body[:200]!r}"
    except Exception as e:
        return f"ERR: {e}"


def geo_matrix_url(gse: str) -> str:
    prefix = gse[:-3] + "nnn"
    return f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{gse}/matrix/{gse}_series_matrix.txt.gz"


def main() -> None:
    print("=== 1. Cellosaurus API test ===")
    print(head_or_json("https://api.cellosaurus.org/cell-line/CVCL_0023?format=json"))

    print("\n=== 2. GEO Series Matrix test (GSE176021, GSE123813, GSE162632) ===")
    for gse in ["GSE176021", "GSE123813", "GSE162632"]:
        print(gse, head_or_json(geo_matrix_url(gse)))

    print("\n=== 3. GSE162632 supplementary files listing ===")
    suppl_url = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE162nnn/GSE162632/suppl/"
    print("GSE162632 suppl:", head_or_json(suppl_url))

    print("\n=== 4. HuggingFace datasets search (Tahoe, EmeraldBay, Parse, DepMap) ===")
    api = HfApi()
    for query in ["tahoe", "emeraldbay", "EmeraldBay", "parse", "cellgemma"]:
        ds = list(api.list_datasets(search=query, limit=5))
        print(f"HF datasets '{query}': {[d.id for d in ds]}")

    print("\n=== 5. DepMap / CCLE public metadata check ===")
    # Figshare / DepMap portal API check
    print("DepMap API:", head_or_json("https://depmap.org/portal/api/download/files"))


if __name__ == "__main__":
    main()
