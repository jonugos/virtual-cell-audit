"""Reconcile the exact 235 cell lines across Tahoe-100M, EmeraldBay, LINCS L1000 (GSE92742 + GSE70138),
SciPlex 3, Nadig/Replogle, Norman, and VCC 2025 against Figure A.2 (234 immortalized + H1 hESC = 235).
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import re
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[3] / "papers" / "05-donor-ancestry-clinical-generalization" / "data" / "raw_metadata"


def norm(name: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", name.upper())


def main() -> None:
    tahoe = json.loads((DATA_DIR / "Tahoe-100M_cell_line_metadata_full.json").read_text(encoding="utf-8"))
    ebay = json.loads((DATA_DIR / "EmeraldBay_cell_line_metadata_full.json").read_text(encoding="utf-8"))

    tahoe_by_cvcl = {}
    for r in tahoe:
        tahoe_by_cvcl[r["Cell_ID_Cellosaur"]] = (r["cell_name"], r["Organ"], r.get("Cell_ID_DepMap"))
    ebay_by_cvcl = {}
    for r in ebay:
        ebay_by_cvcl[r["Cell_ID_Cellosaur"]] = (r["cell_name"], r["Organ"], r.get("Cell_ID_DepMap"))

    print(f"Tahoe unique CVCL: {len(tahoe_by_cvcl)}")
    print(f"EmeraldBay unique CVCL: {len(ebay_by_cvcl)}")
    te_union = {**tahoe_by_cvcl, **ebay_by_cvcl}
    print(f"Tahoe U EmeraldBay unique CVCL: {len(te_union)}")
    te_norms = {norm(v[0]): cvcl for cvcl, v in te_union.items()}

    # Load L1000 cell_info + sig_info
    l1000_info = {}
    for fname in ["GSE92742_Broad_LINCS_cell_info.txt.gz", "GSE70138_Broad_LINCS_cell_info_2017-04-28.txt.gz"]:
        txt = gzip.decompress((DATA_DIR / fname).read_bytes()).decode("utf-8", errors="replace")
        for r in csv.DictReader(io.StringIO(txt), delimiter="\t"):
            cid = r["cell_id"].strip()
            if cid not in l1000_info or l1000_info[cid]["donor_sex"] == "-666":
                l1000_info[cid] = r

    # Check sig_info trt_cp across GSE92742 and GSE70138
    trt_cp = set()
    all_sig = set()
    for sname in ["GSE92742_Broad_LINCS_sig_info.txt.gz", "GSE70138_Broad_LINCS_sig_info_2017-03-06.txt.gz"]:
        with gzip.open(DATA_DIR / sname, "rt", encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                all_sig.add(r["cell_id"].strip())
                if r.get("pert_type") == "trt_cp":
                    trt_cp.add(r["cell_id"].strip())

    print(f"L1000 cell_info={len(l1000_info)}, all_sig={len(all_sig)}, trt_cp={len(trt_cp)}")
    # Also check L1000 inst_info if needed!
    for label, pool in [
        ("L1000 trt_cp (all)", trt_cp),
        ("L1000 trt_cp (cell_type=='cell line')", {c for c in trt_cp if l1000_info.get(c, {}).get("cell_type") == "cell line"}),
        ("L1000 all_sig (all)", all_sig),
        ("L1000 all_sig (cell_type=='cell line')", {c for c in all_sig if l1000_info.get(c, {}).get("cell_type") == "cell line"}),
        ("L1000 cell_info (all)", set(l1000_info.keys())),
        ("L1000 cell_info (cell_type=='cell line')", {c for c, r in l1000_info.items() if r["cell_type"] == "cell line"}),
        ("L1000 cell_info base_cell_id (cell_type=='cell line')", {r["base_cell_id"] for r in l1000_info.values() if r["cell_type"] == "cell line"}),
    ]:
        extra = {norm(c) for c in pool} - set(te_norms.keys())
        # plus SciPlex (A549, K562, MCF7), Nadig/Replogle (HEPG2, JURKAT, K562, RPE1), Norman (K562), VCC (H1)
        genetic_extra = {norm(x) for x in ["A549", "K562", "MCF7", "HEPG2", "JURKAT", "RPE1", "H1"]} - set(te_norms.keys()) - extra
        total = len(te_union) + len(extra) + len(genetic_extra)
        print(f"  {label}: pool={len(pool)}, new_over_TE={len(extra)}, genetic_new={len(genetic_extra)} -> TOTAL={total}")


if __name__ == "__main__":
    main()
