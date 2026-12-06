"""Verify exact 50 Tahoe-100M + 52 EmeraldBay + LINCS L1000 + Genetic screens reconciliation to 235 cell lines."""
from __future__ import annotations

import csv
import json
import re
import urllib.request
from collections import Counter
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[3] / "papers" / "05-donor-ancestry-clinical-generalization" / "data" / "raw_metadata"


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "CellGemmaAudit/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def norm(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def main() -> None:
    d_t = fetch_json("https://datasets-server.huggingface.co/statistics?dataset=tahoebio%2FTahoe-100M&config=obs_metadata&split=train")
    tahoe_freqs = next(c["column_statistics"]["frequencies"] for c in d_t["statistics"] if c["column_name"] == "cell_line")
    (DATA_DIR / "Tahoe-100M_50_cell_counts.json").write_text(json.dumps(tahoe_freqs, indent=2), encoding="utf-8")

    d_e = fetch_json("https://datasets-server.huggingface.co/statistics?dataset=tahoebio%2FEmeraldBay&config=summary_statistics&split=train")
    ebay_freqs = next(c["column_statistics"]["frequencies"] for c in d_e["statistics"] if c["column_name"] == "cell_line")
    (DATA_DIR / "EmeraldBay_52_cell_counts.json").write_text(json.dumps(ebay_freqs, indent=2), encoding="utf-8")

    tahoe_meta = {r["Cell_ID_Cellosaur"]: r for r in json.loads((DATA_DIR / "Tahoe-100M_cell_line_metadata_full.json").read_text(encoding="utf-8"))}
    ebay_meta = {r["Cell_ID_Cellosaur"]: r for r in json.loads((DATA_DIR / "EmeraldBay_cell_line_metadata_full.json").read_text(encoding="utf-8"))}

    te50_52 = set(tahoe_freqs.keys()) | set(ebay_freqs.keys())
    print(f"Tahoe(50)={len(tahoe_freqs)}, EmeraldBay(52)={len(ebay_freqs)}, Union={len(te50_52)}, Overlap={len(set(tahoe_freqs) & set(ebay_freqs))}")

    te_names = set()
    for cv in te50_52:
        m = tahoe_meta.get(cv) or ebay_meta.get(cv)
        if m:
            te_names.add(norm(m["cell_name"]))

    lincs = list(csv.DictReader((DATA_DIR / "LINCS2020_cellinfo_beta.txt").open(encoding="utf-8"), delimiter="\t"))
    for label, pred in [
        ("non-pool (tumor+normal=211)", lambda r: r["cell_type"] != "pool"),
        ("tumor only (188)", lambda r: r["cell_type"] == "tumor"),
        ("with CVCL (151)", lambda r: r["cellosaurus_id"].startswith("CVCL_")),
        ("with CVCL or ccle_name", lambda r: r["cellosaurus_id"].startswith("CVCL_") or bool(r["ccle_name"].strip())),
        ("non-pool excluding IPS/MCLF/HIMG/AG primary", lambda r: r["cell_type"] != "pool" and not any(r["cell_iname"].startswith(p) for p in ("MCLF", "IPS-", "HIMG", "AG0"))),
    ]:
        sub = [r for r in lincs if pred(r)]
        cvs = set(te50_52)
        extra_names = set()
        for r in sub:
            cv = r["cellosaurus_id"].strip()
            nm = norm(r["cell_iname"])
            if cv.startswith("CVCL_"):
                cvs.add(cv)
            elif nm not in te_names:
                extra_names.add(nm)
        # Add SciPlex/Nadig/Replogle/Norman/VCC
        for cv in ["CVCL_0023", "CVCL_0004", "CVCL_0031", "CVCL_0027", "CVCL_0065", "CVCL_4388", "CVCL_9771"]:
            cvs.add(cv)
        print(f"  {label}: sub={len(sub)} -> cvs={len(cvs)} + extra_unmapped={len(extra_names)} = TOTAL {len(cvs)+len(extra_names)}")


if __name__ == "__main__":
    main()
