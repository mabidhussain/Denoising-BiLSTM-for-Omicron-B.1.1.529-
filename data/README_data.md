# Data Provenance, Access, and Licensing Guide

This repository distributes **only publicly redistributable reference sequences, AlphaFold 3 predictions of generated variants, public RCSB PDB structures, HADDOCK 2.4 docked poses, and aggregate benchmark tables**. Raw GISAID genomic assemblies are **not** redistributed in compliance with the [GISAID Database Access Agreement](https://gisaid.org).

---

## 1. Included Public Verification Data

| Path | Description | Provenance / License |
| :--- | :--- | :--- |
| `data/reference/P0DTC2.fasta` | Canonical Wuhan-Hu-1 Spike protein (`1,273` aa) | UniProt `P0DTC2` / NCBI `YP_009724390.1` (Public) |
| `data/reference/spike_21563_25384.bed` | 0-based BED coordinates (`21562–25384`) for `3,822` nt Spike CDS | NCBI `NC_045512.2` |
| `data/structures/alphafold_models/` | Top-ranked AlphaFold 3 models (`k2.cif`, `k4.cif`) for `K-2/T-1.0` and `K-4/T-1.7` | Generated in this study (MIT) |
| `data/structures/deposited_pdb/` | Crystallographic / cryo-EM templates (`6M0J.cif`, `6VXX.cif`, `8C0Y.cif`) | RCSB PDB (CC0 1.0 Public Domain) |
| `data/docking/poses/` | 16 scored HADDOCK 2.4 six-site glycosylated docked poses (4 clusters × 4 systems) | Generated in this study (MIT) |
| `data/docking/active_residues/` | PDBePISA-derived HADDOCK active restraint lists | Generated in this study (MIT) |
| `data/docking/cluster_map.json` | Mapping from system/rank to HADDOCK pose filename | Generated in this study (MIT) |
| `data/docking/prodigy_expected_contacts.json` | PRODIGY v2.4 server 6-class contact counts across all 16 poses | Verified in this study |
| `data/docking/prodigy_affinities.csv` | PRODIGY v2.4 predicted $\Delta G$ (kcal/mol) and $K_D$ (M) at 25 °C | Verified in this study |
| `data/benchmarks/per_run_metrics.csv` | Recovered multi-run training, validation, and held-out test accuracies | Thesis Colab benchmark logs |

---

## 2. Obtaining the Omicron (`B.1.1.529`) Training Corpus

### A. NCBI Virus (Publicly Open)
1. Visit [NCBI Virus SARS-CoV-2 Data Hub](https://www.ncbi.nlm.nih.gov/labs/virus/vssi/#/virus?SeqType_s=Nucleotide&VirusLineage_ss=taxid:2697049).
2. Filter by:
   - **Taxon:** `2697049` (SARS-CoV-2)
   - **Pango Lineage:** `B.1.1.529`
   - **Host:** `Homo sapiens`
   - **Collection Date:** `2021-11-01` to `2025-08-31`
   - **Nucleotide Completeness:** Complete
3. Download the Wuhan-Hu-1 reference genome (`NC_045512.2`) from NCBI RefSeq as `data/reference/wuhan_hu_1_NC_045512.2.fasta` and extract its spike CDS (`21563..25384`) as `data/reference/wuhan_hu_1_spike_NC_045512.2.fasta`.

### B. GISAID EpiCoV (Registered Access Required)
1. Log in to [GISAID EpiCoV](https://gisaid.org) with an academic account.
2. Search with matching filters:
   - **Lineage:** `B.1.1.529`
   - **Host:** `Human`
   - **Complete:** Yes
   - **Collection Dates:** `2021-11-01` to `2025-08-31`
3. Download the raw FASTA records into `data/raw/gisaid_raw.fasta` (git-ignored).

### C. Alignment, Spike Extraction, and Quality Filtration
```bash
# 1. Reference-anchored alignment against Wuhan-Hu-1 (NC_045512.2)
augur align \
    --sequences data/raw/raw_omicron.fasta \
    --reference-sequence data/reference/wuhan_hu_1_NC_045512.2.fasta \
    --output data/raw/aligned_full.fasta

# 2. Extract the 3,822-nt Spike coding sequence (1-based 21563..25384)
seqkit subseq --bed data/reference/spike_21563_25384.bed \
    data/raw/aligned_full.fasta > data/raw/spike_cds_aligned.fasta

# 3. Exact deduplication and <=10% ambiguous-base filtration (n = 6,873 on full cohort)
python src/preprocess.py \
    --input_fasta data/raw/spike_cds_aligned.fasta \
    --output_fasta data/raw/spike_dedup.fasta \
    --max_ambig_frac 0.10
```
