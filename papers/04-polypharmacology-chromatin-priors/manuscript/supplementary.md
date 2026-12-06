# Supplementary Information: Polypharmacology and Cis-Regulatory Grounding of Virtual Perturbation Transcriptomics

**Author:** João Rocha-Gomes, MD, MSc (`jngomes@med.up.pt`)  
**Affiliation:** RISE-Health, Faculty of Medicine, University of Porto, Alameda Prof. Hernâni Monteiro, 4200-319 Porto, Portugal

> **Research Use Only Disclaimer:** All supplementary tables, AlphaGenome Atlas links, ChEMBL occupancy spectra, and live CellGemma-E4B ablations are strictly intended for pre-clinical research and benchmarking (Research Use Only).

---

## Supplementary Note S1: STRING v12 KG Audit, Decile Stratification, and Target-Disjoint Benchmarks (H1)

CellGemma's `kg_sentences.json` dictionary (29.4 MB) encodes 19,881 human genes totaling 298,777 unique undirected protein–protein edges across direct and secondary partner lists, of which **293,630** edges resolve cleanly to STRING v12 (`9606.protein.links.detailed.v12.0.txt.gz`). Across all matched edges:

- **Has text-mining evidence:** 274,223 / 293,630 = **93.39%** [95% CI: 93.30%, 93.48%]
- **Rescued over inclusion cutoff solely by text mining:** 160,405 / 293,630 = **54.63%** [54.45%, 54.81%]
- **Zero physical subnetwork score (`physical = 0`):** 143,874 / 293,630 = **49.00%** [48.82%, 49.18%]
- **No physical subnetwork >= 0.400:** 175,798 / 293,630 = **59.87%** [59.69%, 60.05%]
- **Pure text-mining or co-expression only:** 87,198 / 293,630 = **29.70%** [29.53%, 29.86%]

Stratifying the 270,170 matched direct partner edges by CellGemma's selection rule (up to 20 partners >= 0.700 when >= 3 exist, otherwise >= 0.400 fallback across 5,975 genes) reveals that text mining rescues **40.43%** [40.21%, 40.65%] (76,548 / 189,319) of high-confidence edges versus **70.71%** [70.39%, 71.02%] (57,167 / 80,851) of fallback-tier edges. Across 961,678 secondary partner edges (>= 0.400), **19.71%** [19.63%, 19.79%] are rescued by text mining alone.

### Supplementary Table S1: Human PubMed Citation Decile Stratification (*n* = 19,881 Genes)

| Decile | Genes (*n*) | PubMed Min–Median–Max | Fallback (<3 >=0.700) Rate | Zero-Physical Direct Edges [95% CI] | Physically Isolated (0 Partners) [95% CI] |
| :--- | :--- | :--- | :--- | :--- | :--- |
| D1 | 1,988 | 0–4–8 | 60.26% | 84.18% [82.48%, 85.71%] | 81.14% [79.58%, 82.80%] |
| D2 | 1,988 | 8–12–16 | 72.54% | 75.03% [73.59%, 76.42%] | 52.82% [50.55%, 55.18%] |
| D3 | 1,988 | 16–20–24 | 58.15% | 65.87% [64.34%, 67.30%] | 32.80% [30.63%, 35.01%] |
| D4 | 1,988 | 24–30–36 | 43.06% | 56.17% [54.71%, 57.83%] | 20.93% [19.21%, 22.69%] |
| D5 | 1,988 | 36–43–52 | 29.28% | 49.67% [48.18%, 51.15%] | 12.47% [11.02%, 13.93%] |
| D6 | 1,988 | 52–61–73 | 16.55% | 42.62% [41.18%, 44.18%] | 7.85% [6.74%, 9.05%] |
| D7 | 1,988 | 73–86–103 | 11.67% | 38.21% [36.85%, 39.57%] | 5.48% [4.53%, 6.54%] |
| D8 | 1,988 | 103–127–162 | 6.24% | 32.32% [30.90%, 33.70%] | 2.97% [2.21%, 3.72%] |
| D9 | 1,988 | 162–211.5–301 | 2.06% | 27.51% [26.27%, 28.75%] | 1.71% [1.11%, 2.26%] |
| D10 | 1,989 | 302–525–20,407 | 0.75% | 23.86% [22.77%, 24.97%] | 1.06% [0.65%, 1.51%] |

### Supplementary Table S2: Target-Disjoint Perturb-Seq Generalization & Citation Cliffs

| Dataset | Estimator | Original KG [95% CI] | No-TextMining KG [95% CI] | Physical-Only KG [95% CI] | D9–D10 (*n*) vs. D1–D4 (*n*) Orig KG |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Replogle K562 (*n*=1,092) | 1-Hop Rank-Weighted (*w_i* = 1/(1+rank)) | 0.4433 [0.4252, 0.4614] | 0.4328 [0.4143, 0.4509] | 0.4431 [0.4236, 0.4618] | 0.4570 vs. 0.1778 (2.57x, *p*=3.22e-10) |
| Replogle K562 (*n*=1,092) | 5-Fold Dual Kernel Ridge (alpha=10.0) | 0.4815 [0.4647, 0.4988] | 0.4674 [0.4499, 0.4857] | 0.4618 [0.4436, 0.4802] | 0.5030 vs. 0.1716 (2.93x, *p*=8.22e-13) |
| Norman K562 (*n*=105) | 1-Hop Rank-Weighted (*w_i* = 1/(1+rank)) | 0.0883 [0.0403, 0.1393] | 0.0938 [0.0410, 0.1493] | 0.0973 [0.0469, 0.1465] | 0.1233 vs. -0.0118 (*p*=0.288) |
| Norman K562 (*n*=105) | 5-Fold Dual Kernel Ridge (alpha=10.0) | 0.1399 [0.0785, 0.2026] | 0.0875 [0.0270, 0.1480] | 0.1091 [0.0490, 0.1740] | 0.1641 vs. -0.0140 (*p*=0.431) |

*(Replogle D9–D10 n = 465; D1–D4 n = 59. Q4 n = 274 vs. Q1 n = 275: 1-hop 0.4529 vs. 0.3695, p = 2.435e-4; Ridge 0.5026 vs. 0.4050, p = 5.01e-5.)*

---

## Supplementary Note S2: Single-Protein ChEMBL v37 Biochemical Protocol & Complete Assay Metrics (H2)

To eliminate affinity-pulldown co-precipitant noise (such as ribosomal/chaperone proteins co-eluted in cell-lysate Kinobeads), cellular NF-kappaB reporter artifacts, and multi-subunit proteasome complex expansion, all ChEMBL v37 queries fetched full multi-page `/activity.json` records restricted exclusively to:
- `target_organism == "Homo sapiens"`
- `target_type == "SINGLE PROTEIN"`
- `assay_type == "B"` and `standard_relation == "="`
- Purified biochemical kinase filtering excluding Kinobead / lysate / pull-down strings when tabulating purified counts (`n_targets_purified_no_kinobead_occ50`).

Across the 10 Table A.21 drugs, total assayed human single-protein targets and purified targets engaged at >= 50% Hill occupancy are archived in `results/table_h2_a21_polypharmacology_reaudit.csv` and `results/table_h2_a21_full_target_spectra.csv`. Key sheddase potencies for #7 marimastat (ChEMBL279785, 20 µM screen): *MMP1* 1.5 nM, *MMP2* 1.8 nM, *MMP14* 1.8 nM, *MMP13* 2.0 nM, *MMP8* 2.0 nM, *MMP9* 3.0 nM, *ADAM17* 6.3 nM, *MMP3* 25.0 nM (all theta >= 0.999 at 20 µM; 0 direct ChEMBL `assay_type = B` records exist for *ADAM10*, whose canonical *GPNMB* shedding activity was established experimentally by Rose et al., 2010). Across the 24 reference SciPlex-3 / Tahoe-100M compounds (`results/table_h2_sciplex_tahoe_moa_occupancy.csv`), proteasome inhibition by bortezomib engages 21/22 human single-protein targets at 10 µM and glucocorticoid agonist dexamethasone engages 4 curated single-protein targets (*NR3C1*, *NR3C2*, *PGR*, *PLA2G2A*).

---

## Supplementary Note S3: Non-Coding AlphaGenome AVI Scans, JASPAR 2024 Motifs, and Tahoe/Norman Evaluation Details (H3)

GENCODE v46 MANE_Select transcripts served as reference TSS positions for focal 301-bp AlphaGenome Variant Impact (AVI) scans (-250 bp to +50 bp strand-oriented), excluding any SNV overlapping any GENCODE v46 CDS exon of that gene, any nonzero (`abs > 1e-6`) protein-coding attribution (`PROTEIN_TERMINATION`, `START_LOST`, `STOP_LOST`, `ALPHAMISSENSE`, `FRAMESHIFT`, `INFRAME_INDEL`), or any variant whose dominant feature importance was `MERGED_SPLICING`, `SPLICE_DONOR`, or `SPLICE_ACCEPTOR`.

### Supplementary Table S3: Non-Coding Core-Promoter AlphaGenome AVI Summary

| Gene | MANE_Select TSS (Strand) | Region (GRCh38) | Total SNVs -> Non-Coding (Excluded) | Max Non-Coding AVI Phred (SNVs >= 15) | Top Non-Coding Hotspot (TSS Offset) | Atlas Link |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| *GPNMB* | 23,246,774 (+) | `chr7:23246524-23246824` | 903 -> 734 (169) | **20.839** (13) | `chr7:23246646:C>G` (-128 bp) | [GPNMB Atlas](https://deepmind.google.com/science/alphagenome/atlas?q=chr7%3A23246646%3AC%3EG&m=variant&f=BIOSAMPLE_NAME%3AK562%2CSCORER_MODALITY%3ARNA-seq%2CSCORER_MODALITY%3ADNase&lItems=avi%2Csection%3ARNA_SEQ%2Csection%3ADNASE%2Csection%3ACHIP_TF) |
| *CPT1A* | 68,841,916 (-) | `chr11:68841866-68842166` | 903 -> 829 (74) | **10.264** (0) | `chr11:68841918:G>A` (-2 bp) | [CPT1A Atlas](https://deepmind.google.com/science/alphagenome/atlas?q=chr11%3A68841918%3AG%3EA&m=variant&f=BIOSAMPLE_NAME%3AK562%2CSCORER_MODALITY%3ARNA-seq%2CSCORER_MODALITY%3ADNase&lItems=avi%2Csection%3ARNA_SEQ%2Csection%3ADNASE%2Csection%3ACHIP_TF) |
| *CDKN1A* | 36,678,713 (+) | `chr6:36678463-36678763` | 903 -> 751 (152) | **12.411** (0) | `chr6:36678651:C>A` (-62 bp) | [CDKN1A Atlas](https://deepmind.google.com/science/alphagenome/atlas?q=chr6%3A36678651%3AC%3EA&m=variant&f=BIOSAMPLE_NAME%3AK562%2CSCORER_MODALITY%3ARNA-seq%2CSCORER_MODALITY%3ADNase&lItems=avi%2Csection%3ARNA_SEQ%2Csection%3ADNASE%2Csection%3ACHIP_TF) |
| *ALB* | 73,404,286 (+) | `chr4:73404036-73404336` | 903 -> 798 (105) | **12.618** (0) | `chr4:73404167:C>T` (-119 bp) | [ALB Atlas](https://deepmind.google.com/science/alphagenome/atlas?q=chr4%3A73404167%3AC%3ET&m=variant&f=BIOSAMPLE_NAME%3AK562%2CSCORER_MODALITY%3ARNA-seq%2CSCORER_MODALITY%3ADNase&lItems=avi%2Csection%3ARNA_SEQ%2Csection%3ADNASE%2Csection%3ACHIP_TF) |

### Supplementary Table S4: JASPAR 2024 Motif Resolution & UniBind [-5 kb, +2 kb] Direct Occupancy

9 of 10 target TFs resolved human JASPAR profiles (*MITF* MA0620.2 18 bp; *TFE3* MA0831.1 10 bp; *PPARA::RXRA* MA1148.1 18 bp; *PPARG::RXRA* MA0065.1 20 bp; *NR3C1* MA0113.1 18 bp; *RARB* MA1552.1 14 bp; *SMAD3* MA0795.1 10 bp; *FOXO3* MA0157.1 8 bp; *FOS* MA0476.1 11 bp; standalone human *RXRA* has 0 separate profile beyond *PPARA::RXRA* / *PPARG::RXRA* heterodimers). Within strand-oriented [-5 kb, +2 kb] proximal promoter regions in UniBind Robust BED tracks:
- *GPNMB*: `['MITF', 'SMAD3']` (*PPARA::RXRA* and *PPARG::RXRA* = unbound)
- *CPT1A*: `['ESR1', 'GATA1', 'HNF4A', 'MITF', 'NR3C1', 'PPARA::RXRA', 'PPARG', 'PPARG::RXRA', 'RXRA', 'TFE3']`
- *PDK4*: `['ESR1', 'HNF4A', 'MITF', 'NR3C1', 'PPARA::RXRA', 'PPARG', 'PPARG::RXRA', 'RXRA', 'SMAD3']`
- *ANGPTL4*: `['ESR1', 'HNF4A', 'NR3C1', 'PPARA::RXRA', 'PPARG', 'PPARG::RXRA', 'RXRA', 'SMAD3', 'TFE3']`
- *ALB*: `['HNF4A', 'PPARA::RXRA', 'PPARG::RXRA', 'RXRA']`

### Supplementary Table S5: Live CellGemma-E4B Inference Benchmarks (`n = 99` Cached Runs)

| Regime | Condition / Compound | Metric 1 [95% CI] | Metric 2 [95% CI] | Comparison / Key Observation |
| :--- | :--- | :--- | :--- | :--- |
| KG Stratification (*n*=8 Hubs) | Orig KG / Phys-Only / No KG | Full *r*: 0.2179 [0.1100, 0.3148] | Phys-Only: 0.1593 [0.0751, 0.2329] | No KG: 0.1304 [0.0513, 0.2031]; emitted *r*=0.6784 (*p*=0.0877 vs No KG) |
| KG Stratification (*n*=8 Dark) | Orig KG / Phys-Only / No KG | Full *r*: 0.1406 [0.0814, 0.2099] | Phys-Only: 0.1283 [0.0598, 0.2026] | No KG: 0.1452 [0.0530, 0.2419]; 9.50 DEG100 hits vs. 14.75 (*p*=0.139 ns) |
| Polypharmacology (NVP-BHG712) | *EPHA2* vs. 5 ChEMBL Kinases | 1-to-1: 0.2151 [0.1077, 0.3284] | Multi (occ-wt): 0.1996 [0.1044, 0.2980] | Delta = -0.0156 [-0.0789, 0.0508] |
| Polypharmacology (Tesaglitazar) | *PPARA* vs. *PPARA/G* | 1-to-1: 0.1635 [0.0629, 0.2784] | Multi (occ-wt): 0.1476 [0.0528, 0.2568] | Delta = -0.0159 [-0.0753, 0.0581] |
| Polypharmacology (TGX-221) | *PIK3CB* (1 Verified Target) | 1-to-1: 0.0389 [-0.0000, 0.0972] | Verified: 0.0389 [-0.0000, 0.0972] | Single ChEMBL single-protein target at 2 uM (*PIK3CB*, theta=0.97) |
| Polypharmacology (Marimastat) | *MMP2* vs. 3 Sheddases/MMPs | 1-to-1: 0.0711 [0.0146, 0.1459] | Multi (occ-wt): 0.1541 [0.0778, 0.2439] | **Delta = +0.0831 [+0.0167, +0.1544]** |
| Polypharmacology (DMH-1) | *BMPR1B* vs. 4 BMP Receptors | 1-to-1: -0.0068 [-0.1298, 0.1100] | Multi (occ-wt): 0.1503 [0.0668, 0.2475] | **Delta = +0.1571 [+0.0632, +0.2586]** |
| Chromatin Gate (*n*=12 A549 Drugs) | Stage-1 Tokens vs. Stage-2 Top-100 | Stage-1 prec: 0.4549 [0.3264, 0.5729] | Stage-2 prec: 0.3383 [0.2683, 0.4008] | Nuclear closed calls (excl. `chrM`): 0/288 Stage-1; 0/1,200 Stage-2 |
