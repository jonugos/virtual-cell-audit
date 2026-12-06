"""Pure-Python (zero pandas dependency) fetcher for:
1. Cellosaurus JSON schema (including genome-ancestry)
2. Tahoe-100M and EmeraldBay cell_line_metadata via HF Datasets Server REST API
3. LINCS L1000 (GSE92742 & GSE70138) cell_info TSVs
4. GSE162632 (Randolph et al., Science 2021) filelist & series_matrix header
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import urllib.parse
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[3] / "papers" / "05-donor-ancestry-clinical-generalization" / "data" / "raw_metadata"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def fetch_bytes(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "CellGemmaAudit/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_json(url: str, timeout: int = 30) -> dict:
    return json.loads(fetch_bytes(url, timeout=timeout).decode("utf-8"))


def main() -> None:
    # 1. Cellosaurus full keys check
    for cvcl in ["CVCL_0023", "CVCL_0004", "CVCL_0312", "CVCL_1056"]:
        raw_cvcl = fetch_json(f"https://api.cellosaurus.org/cell-line/{cvcl}?format=json")
        rec = raw_cvcl["Cellosaurus"]["cell-line-list"][0]
        print(f"Cellosaurus {cvcl} keys:", list(rec.keys()))
        for c in rec.get("comment-list", []):
            cat = c.get("category", "")
            if any(w in cat.lower() for w in ["ancestry", "popul", "derived", "omics"]):
                print(f"  [{cat}]: {c.get('value')}")
        if "genome-ancestry" in rec:
            print("  genome-ancestry:", rec["genome-ancestry"])

    # 2. HF Datasets Server API for Tahoe-100M & EmeraldBay configs & cell_line_metadata
    for ds in ["tahoebio/Tahoe-100M", "tahoebio/EmeraldBay"]:
        q = urllib.parse.quote(ds, safe="")
        splits_info = fetch_json(f"https://datasets-server.huggingface.co/splits?dataset={q}")
        print(f"\n=== {ds} splits ===")
        for s in splits_info.get("splits", []):
            print(" ", s)
            if "cell_line" in s["config"]:
                rows_url = (
                    f"https://datasets-server.huggingface.co/rows?dataset={q}"
                    f"&config={urllib.parse.quote(s['config'])}&split={urllib.parse.quote(s['split'])}&offset=0&length=100"
                )
                rows_data = fetch_json(rows_url)
                rows = [r["row"] for r in rows_data.get("rows", [])]
                out_json = DATA_DIR / f"{ds.split('/')[1]}_cell_line_metadata.json"
                out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
                print(f"  Saved {len(rows)} rows -> {out_json.name}; sample keys={list(rows[0].keys()) if rows else []}")
                if rows:
                    print("  row[0]:", rows[0])

    # 3. Download L1000 cell_info from GSE92742 and GSE70138
    for gse, prefix, fname in [
        ("GSE92742", "GSE92nnn", "GSE92742_Broad_LINCS_cell_info.txt.gz"),
        ("GSE70138", "GSE70nnn", "GSE70138_Broad_LINCS_cell_info_2017-04-28.txt.gz"),
    ]:
        out_f = DATA_DIR / fname
        if not out_f.exists():
            out_f.write_bytes(fetch_bytes(f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{gse}/suppl/{fname}"))
        txt = gzip.decompress(out_f.read_bytes()).decode("utf-8", errors="replace")
        reader = list(csv.DictReader(io.StringIO(txt), delimiter="\t"))
        print(f"\n{gse} cell_info: n_rows={len(reader)}, cols={list(reader[0].keys())}")
        print("  row[0]:", reader[0])

    # 4. Inspect GSE162632 filelist.txt and series_matrix header
    fl_txt = fetch_bytes("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE162nnn/GSE162632/suppl/filelist.txt").decode("utf-8", errors="replace")
    (DATA_DIR / "GSE162632_filelist.txt").write_text(fl_txt, encoding="utf-8")
    print("\n=== GSE162632 filelist.txt ===")
    print(fl_txt[:2000])

    sm_path = DATA_DIR / "GSE162632_series_matrix.txt.gz"
    if not sm_path.exists():
        sm_path.write_bytes(fetch_bytes("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE162nnn/GSE162632/matrix/GSE162632_series_matrix.txt.gz"))
    sm_lines = gzip.decompress(sm_path.read_bytes()).decode("utf-8", errors="replace").splitlines()
    print(f"\n=== GSE162632 series_matrix ({len(sm_lines)} lines) ===")
    for line in sm_lines[:80]:
        if any(line.startswith(p) for p in ("!Series_title", "!Series_summary", "!Series_relation", "!Sample_title", "!Sample_characteristics")):
            print(" ", line[:220])


if __name__ == "__main__":
    main()
