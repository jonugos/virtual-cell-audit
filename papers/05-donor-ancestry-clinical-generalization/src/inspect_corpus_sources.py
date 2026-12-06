"""Inspect exact file trees of tahoebio/Tahoe-100M, tahoebio/EmeraldBay, GEO L1000 cell_info,
GSE162632 (Randolph et al. Science 2021), and Cellosaurus JSON fields (including Genome ancestry!).
"""
from __future__ import annotations

import json
import re
import urllib.request
from huggingface_hub import HfApi


def fetch_text(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "CellGemmaAudit/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def main() -> None:
    api = HfApi()
    for repo in ["tahoebio/Tahoe-100M", "tahoebio/EmeraldBay"]:
        files = api.list_repo_files(repo, repo_type="dataset")
        meta_files = [f for f in files if "meta" in f.lower() or "cell" in f.lower() or "obs" in f.lower() or len(files) < 30]
        print(f"=== {repo} (total {len(files)} files) ===")
        for f in meta_files[:30]:
            print(" ", f)

    print("\n=== Cellosaurus CVCL_0023 (A549) & CVCL_0004 (K562) JSON structure ===")
    for cvcl in ["CVCL_0023", "CVCL_0004", "CVCL_9771"]:
        data = json.loads(fetch_text(f"https://api.cellosaurus.org/cell-line/{cvcl}?format=json"))
        rec = data["Cellosaurus"]["cell-line-list"][0]
        print(f"{cvcl}: category={rec.get('category')}, sex={rec.get('sex')}, age={rec.get('age')}")
        for c in rec.get("comment-list", []):
            if c.get("category") in ("Genome ancestry", "Population", "Derived from site", "Omics", "Characteristics"):
                print("  comment:", c)

    for gse, prefix in [
        ("GSE92742", "GSE92nnn"),
        ("GSE70138", "GSE70nnn"),
        ("GSE162632", "GSE162nnn"),
    ]:
        html = fetch_text(f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{gse}/suppl/")
        hrefs = re.findall(r'href="([^"]+)"', html)
        print(f"\n=== {gse} suppl files ===")
        for h in hrefs:
            if not h.startswith("?") and not h.startswith("/"):
                print(" ", h)


if __name__ == "__main__":
    main()
