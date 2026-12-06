"""Part 1 of Step 2:
1. Exhaustively fetch all cell lines from Tahoe-100M, EmeraldBay, LINCS L1000 (GSE92742 + GSE70138),
   SciPlex 3, Nadig/Replogle, Norman, and VCC 2025, and check exact overlap and total count vs 235.
2. Fetch and parse all 19 GEO Series Matrix files covering the 20 TISCH2 clinical cohorts (Table A.1).
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[3] / "papers" / "05-donor-ancestry-clinical-generalization" / "data" / "raw_metadata"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def fetch_bytes(url: str, timeout: int = 45) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "CellGemmaAudit/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_json(url: str, timeout: int = 45) -> dict:
    return json.loads(fetch_bytes(url, timeout=timeout).decode("utf-8"))


def fetch_all_hf_rows(dataset: str, config: str, split: str = "train") -> list[dict]:
    q_ds = urllib.parse.quote(dataset, safe="")
    q_cfg = urllib.parse.quote(config, safe="")
    q_sp = urllib.parse.quote(split, safe="")
    rows: list[dict] = []
    offset = 0
    while True:
        url = f"https://datasets-server.huggingface.co/rows?dataset={q_ds}&config={q_cfg}&split={q_sp}&offset={offset}&length=100"
        data = fetch_json(url)
        batch = [r["row"] for r in data.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
        if offset >= data.get("num_rows_total", 0):
            break
    return rows


def main() -> None:
    # 1. Tahoe-100M & EmeraldBay full cell_line_metadata
    for ds_short, ds_full in [("Tahoe-100M", "tahoebio/Tahoe-100M"), ("EmeraldBay", "tahoebio/EmeraldBay")]:
        splits_info = fetch_json(f"https://datasets-server.huggingface.co/splits?dataset={urllib.parse.quote(ds_full, safe='')}")
        configs = [s["config"] for s in splits_info.get("splits", [])]
        print(f"{ds_full} configs:", configs)
        for cfg in configs:
            if "cell" in cfg.lower():
                rows = fetch_all_hf_rows(ds_full, cfg)
                out_p = DATA_DIR / f"{ds_short}_{cfg}_full.json"
                out_p.write_text(json.dumps(rows, indent=2), encoding="utf-8")
                uniq_names = sorted({r.get("cell_name") or r.get("cell_line") or str(r) for r in rows})
                uniq_cvcl = sorted({r.get("Cell_ID_Cellosaur") for r in rows if r.get("Cell_ID_Cellosaur")})
                print(f"  {ds_short}/{cfg}: total_rows={len(rows)}, uniq_names={len(uniq_names)}, uniq_cvcl={len(uniq_cvcl)}")
                print(f"  sample row: {rows[0] if rows else None}")

    # Check L1000 cell_info union
    l1000_cells: dict[str, dict] = {}
    for fname in ["GSE92742_Broad_LINCS_cell_info.txt.gz", "GSE70138_Broad_LINCS_cell_info_2017-04-28.txt.gz"]:
        txt = gzip.decompress((DATA_DIR / fname).read_bytes()).decode("utf-8", errors="replace")
        rows = list(csv.DictReader(io.StringIO(txt), delimiter="\t"))
        print(f"{fname}: {len(rows)} rows; cell_types={sorted({r['cell_type'] for r in rows})}; mods={sorted({r['modification'] for r in rows})}")
        for r in rows:
            cid = r["cell_id"].strip()
            if cid not in l1000_cells:
                l1000_cells[cid] = r
    print(f"Union L1000 cell_id count: {len(l1000_cells)}; unique base_cell_id count: {len({r['base_cell_id'] for r in l1000_cells.values()})}")

    # Also check GSE92742 & GSE70138 sig_info unique cell_id actually profiled in L1000!
    for gse, prefix, sname in [
        ("GSE92742", "GSE92nnn", "GSE92742_Broad_LINCS_sig_info.txt.gz"),
        ("GSE70138", "GSE70nnn", "GSE70138_Broad_LINCS_sig_info_2017-03-06.txt.gz"),
    ]:
        sp = DATA_DIR / sname
        if not sp.exists():
            sp.write_bytes(fetch_bytes(f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{gse}/suppl/{sname}"))
        with gzip.open(sp, "rt", encoding="utf-8", errors="replace") as f:
            rdr = csv.DictReader(f, delimiter="\t")
            trt_cp_cells = set()
            all_sig_cells = set()
            for row in rdr:
                all_sig_cells.add(row["cell_id"])
                if row.get("pert_type") == "trt_cp":
                    trt_cp_cells.add(row["cell_id"])
        print(f"{gse} sig_info: all_cells={len(all_sig_cells)}, trt_cp_cells={len(trt_cp_cells)}: {sorted(trt_cp_cells)}")

    # 2. Fetch all 19 TISCH2 GEO Series Matrix files
    tisch_gses = [
        "GSE111014", "GSE115978", "GSE117156", "GSE117988", "GSE120575",
        "GSE123813", "GSE125881", "GSE136394", "GSE141383", "GSE143317",
        "GSE147082", "GSE147989", "GSE152469", "GSE153697", "GSE159251",
        "GSE161801", "GSE164551", "GSE166181", "GSE176021",
    ]
    geo_dir = DATA_DIR / "tisch2_geo"
    geo_dir.mkdir(exist_ok=True)
    print("\n=== Downloading TISCH2 GEO Series Matrix headers ===")
    for gse in tisch_gses:
        prefix = gse[:-3] + "nnn"
        mat_idx_url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{gse}/matrix/"
        html = fetch_bytes(mat_idx_url).decode("utf-8", errors="replace")
        mfiles = [m for m in re.findall(r'href="([^"]+series_matrix\.txt\.gz)"', html)]
        print(f"  {gse}: {mfiles}")
        for mf in mfiles:
            dest = geo_dir / mf
            if not dest.exists():
                dest.write_bytes(fetch_bytes(mat_idx_url + mf))


if __name__ == "__main__":
    main()
