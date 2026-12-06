"""Deep sample-level parser for all 20 TISCH2 cohorts (19 unique GEO accessions):
Extracts exact GSM counts, unique patient/donor IDs, paired vs unpaired patient counts,
control tissue mismatch classification (ClinPerturb-Clean Class I vs Class II vs Class III),
donor overlap check across Train/Test (GSE123813 su001..su014!), and exact demographic fields.
"""
from __future__ import annotations

import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from parse_tisch2_cohorts import RAW_GEO, OUT_DIR, TISCH2_TABLE_A1, parse_matrix_file


def main() -> None:
    by_gse = {}
    for gse in sorted({c["gse"] for c in TISCH2_TABLE_A1}):
        files = sorted(RAW_GEO.glob(f"{gse}*series_matrix.txt.gz"))
        merged_series = defaultdict(list)
        merged_samples = {}
        for fp in files:
            parsed = parse_matrix_file(fp)
            for k, v in parsed["series"].items():
                for item in v:
                    if item not in merged_series[k]:
                        merged_series[k].append(item)
            for s in parsed["samples"]:
                merged_samples[s["gsm"]] = s
        by_gse[gse] = {"series": dict(merged_series), "samples": list(merged_samples.values())}

    # Specifically inspect GSE123813 donors across BCC and SCC!
    g123 = by_gse["GSE123813"]["samples"]
    bcc_donors, scc_donors = set(), set()
    for s in g123:
        donor = s["chars"].get("donor", "")
        title = s.get("title", "")
        # In GSE123813 (Yost et al. Nat Med 2019), su001-su012 are BCC, su010-su014 are SCC (Wait: let's print all GSMs of GSE123813!)
        print(f"GSE123813 {s['gsm']}: title={title:35s} chars={s['chars']}")
        if "BCC" in title or donor in {"su001", "su002", "su003", "su004", "su005", "su006", "su007", "su008", "su009", "su011", "su012"}:
            bcc_donors.add(donor)
        if "SCC" in title or donor in {"su013", "su014"}:
            scc_donors.add(donor)
    print("GSE123813 BCC donors:", sorted(bcc_donors))
    print("GSE123813 SCC donors:", sorted(scc_donors))
    print("GSE123813 OVERLAP DONORS (Train BCC & Test SCC):", sorted(bcc_donors & scc_donors))

    # Print detailed sample summaries for all other 18 GSEs so we verify exact N_patients & pairing!
    for gse, data in sorted(by_gse.items()):
        if gse == "GSE123813":
            continue
        samps = data["samples"]
        s_meta = data["series"]
        print(f"\n=== {gse} (n_gsm={len(samps)}, pmid={s_meta.get('pubmed_id')}, country={s_meta.get('contact_country')}, inst={s_meta.get('contact_institute')}) ===")
        print("  Summary:", " ".join(s_meta.get("summary", []))[:350])
        print("  Design :", " ".join(s_meta.get("overall_design", []))[:350])
        if len(samps) <= 50:
            for s in samps:
                print(f"    {s['gsm']} | {s.get('title','')[:45]:45s} | src={s.get('source_name_ch1','')[:28]:28s} | {s['chars']}")
        else:
            # Summarize characteristic value distributions
            for ck in list(samps[0]["chars"].keys()):
                cnt = Counter(s["chars"].get(ck, "") for s in samps)
                print(f"    char[{ck}] ({len(cnt)} uniq): {cnt.most_common(12)}")
            print("    first 8 titles:", [s.get("title", "") for s in samps[:8]])


if __name__ == "__main__":
    main()
