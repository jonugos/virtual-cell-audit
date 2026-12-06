"""Fetch ground-truth donor ancestry & age for all 90 HMN* donors in GSE162632 (PRJNA682434 BioSamples + Zenodo 24534732)
and download GSE96583 (Kang et al. Nat Biotechnol 2018 recombinant IFN-beta stimulated Female vs Male human PBMCs).
"""
from __future__ import annotations

import io
import json
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parents[3] / "papers" / "05-donor-ancestry-clinical-generalization" / "data"
RAW_META = BASE / "raw_metadata"
PBMC_DIR = BASE / "pbmc_cohorts"
PBMC_DIR.mkdir(parents=True, exist_ok=True)


def fetch_bytes(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "CellGemmaAudit/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def main() -> None:
    # 1. Inspect Zenodo 24534732 README & round3_age.json
    zb = fetch_bytes("https://zenodo.org/api/records/24534732/files/scfm-audit-v1.0.zip/content")
    with zipfile.ZipFile(io.BytesIO(zb)) as zf:
        for fn in ["README.md", "code/run_benchmark.py", "data/round3_age.json"]:
            if fn in zf.namelist():
                txt = zf.read(fn).decode("utf-8", errors="replace")
                print(f"=== {fn} ===")
                print(txt[:1200])

    # 2. Fetch NCBI BioSample XML for BioProject PRJNA682434 (all GSE162632 HMN* donors!)
    es = json.loads(fetch_bytes("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=biosample&term=PRJNA682434[BioProject]&retmax=500&retmode=json").decode("utf-8"))
    bs_ids = es.get("esearchresult", {}).get("idlist", [])
    print(f"\nPRJNA682434 BioSample count: {len(bs_ids)}")
    donor_biosample = {}
    for i in range(0, len(bs_ids), 100):
        chunk = bs_ids[i : i + 100]
        xml_bytes = fetch_bytes(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=biosample&id={','.join(chunk)}&retmode=xml")
        root = ET.fromstring(xml_bytes)
        for bs in root.findall(".//BioSample"):
            title_el = bs.find(".//Description/Title")
            title = title_el.text if title_el is not None else ""
            attrs = {}
            for at in bs.findall(".//Attributes/Attribute"):
                aname = at.attrib.get("harmonized_name") or at.attrib.get("attribute_name") or ""
                attrs[aname] = at.text or ""
            if title.startswith("HMN"):
                donor_id = title.split("_")[0]
                donor_biosample[donor_id] = {"sample_title": title, **attrs}
    print(f"Parsed HMN* donors from BioSample: {len(donor_biosample)}")
    if donor_biosample:
        k0 = sorted(donor_biosample.keys())[0]
        print("Sample HMN BioSample:", k0, donor_biosample[k0])
        (RAW_META / "GSE162632_biosample_donors.json").write_text(json.dumps(donor_biosample, indent=2), encoding="utf-8")

    # 3. Check GSE96583 (IFN-beta PBMC 8 donors) file sizes and download
    for fn in ["GSE96583_batch2.genes.tsv.gz", "GSE96583_batch2.total.tsne.df.tsv.gz", "GSE96583_RAW.tar"]:
        url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96583/suppl/{fn}"
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "CellGemmaAudit/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            sz_mb = int(resp.headers.get("Content-Length", "0")) / 1e6
        print(f"GSE96583 {fn}: {sz_mb:.2f} MB")
        if sz_mb <= 120.0:
            dest = PBMC_DIR / fn
            if not dest.exists():
                dest.write_bytes(fetch_bytes(url, timeout=90))
                print(f"  Saved -> {dest.name}")


if __name__ == "__main__":
    main()
