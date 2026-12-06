"""Inspect pre-staged Hugging Face assets in shared/hf_assets for Paper 5."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "shared" / "hf_assets"


def main() -> None:
    cs = json.loads((ROOT / "controls_sample.json").read_text(encoding="utf-8"))
    print("controls_sample keys:", list(cs.keys()))
    for k, c in cs.items():
        cells = c.get("cells", [])
        keys0 = list(cells[0].keys()) if cells else []
        print(f"=== {k}: n_genes={len(c['genes'])}, n_cells={len(cells)}, cell0_keys={keys0}")
        for i, cell in enumerate(cells[:5]):
            meta = {mk: mv for mk, mv in cell.items() if mk != "expression"}
            print(f"  cell[{i}]: {meta}")
        # summarize unique metadata across all cells in controls_sample
        meta_keys = [mk for mk in keys0 if mk != "expression"]
        for mk in meta_keys:
            vals = sorted({str(cell.get(mk)) for cell in cells})
            print(f"  unique {mk} ({len(vals)}): {vals[:15]}")

    for dec in ["parse", "dong", "tisch", "tahoe", "sciplex", "l1000", "emeraldbay"]:
        md_path = ROOT / "decoders" / dec / "mean_delta_global.json"
        cfg_path = ROOT / "decoders" / dec / "config.json"
        if md_path.exists():
            md = json.loads(md_path.read_text(encoding="utf-8"))
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            vals = list(md.values())
            top_pos = sorted(md.items(), key=lambda x: x[1], reverse=True)[:6]
            top_neg = sorted(md.items(), key=lambda x: x[1])[:6]
            print(
                f"decoder {dec}: cfg={cfg}, n_genes={len(md)}, "
                f"min={min(vals):.4f}, max={max(vals):.4f}"
            )
            print(f"  top+: {[(g, round(v, 4)) for g, v in top_pos]}")
            print(f"  top-: {[(g, round(v, 4)) for g, v in top_neg]}")


if __name__ == "__main__":
    main()
