# Single-Stage Masked-Reconstruction BiLSTM for SARS-CoV-2 Omicron (B.1.1.529) Spike Variant Generation & Structural Validation

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](https://www.python.org/)
[![TensorFlow / Keras 3](https://img.shields.io/badge/Keras-3.13-D00000.svg)](https://keras.io/)
[![CI](https://github.com/mabidhussain/Denoising-BiLSTM-for-Omicron-B.1.1.529-/actions/workflows/ci.yml/badge.svg)](https://github.com/mabidhussain/Denoising-BiLSTM-for-Omicron-B.1.1.529-/actions)

> **Reproducible Research Repository:** Self-contained CLI scripts, YAML hyperparameter configuration, pinned environment files, automated `pytest` tests, and independent structural/statistical audit scripts reproducing all sequence benchmarks, three-tier gated variant libraries, Cα RMSDs, and six-site glycosylated HADDOCK 2.4 / PRODIGY docking results reported in the study.

---

## 1. Repository Structure

| Manuscript Component | Script / File | Input Data |
| :--- | :--- | :--- |
| Corpus deduplication & <=10% ambiguity filter | `src/preprocess.py` | Aligned spike CDS FASTA |
| BiLSTM (`169,841`), LSTM (`85,233`), GRU (`65,009`) | `src/train.py` + `config/default.yaml` | Curated `n = 6,873` FASTA (`80:10:10`) |
| Multi-run benchmark statistics & t-tests | `verification/stats.py` | `data/benchmarks/per_run_metrics.csv` |
| Three-tier gated variant generation (`2,000` seqs) | `src/inference.py --all_regimes` | `NC_045512.2` seed + `.keras` model |
| Substitutions, domain shift & `22/22` N-sequons | `verification/analyse.py` | `data/reference/P0DTC2.fasta`, `k2.cif`, `k4.cif` |
| 4-method Cα RMSD verification | `verification/rmsd_verify.py` | `k2.cif`, `k4.cif`, `6M0J.cif`, `6VXX.cif`, `8C0Y.cif` |
| PRODIGY 6-class contact audit (`16` poses) | `verification/analyse_dock.py` | `data/docking/poses/`, `prodigy_expected_contacts.json` |
| HADDOCK active-restraint recovery | `verification/declared.py` | `data/docking/poses/`, `cluster_map.json` |

---

## 2. Environment Setup & Automated Verification

Tested on Google Colab Pro (NVIDIA A100 40 GB, ~40 s/epoch for BiLSTM) and local Linux/Windows workstations (Python 3.12+).

```bash
git clone https://github.com/mabidhussain/Denoising-BiLSTM-for-Omicron-B.1.1.529-.git
cd Denoising-BiLSTM-for-Omicron-B.1.1.529-

python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -v tests/test_pipeline.py
```

For bioinformatics CLI preprocessing (`augur`, `mafft`, `seqkit`, `cd-hit`, `emboss`), use `conda env create -f environment.yml`.

---

## 3. Data Provenance & Preprocessing

See [`data/README_data.md`](data/README_data.md). Raw GISAID FASTA assemblies are excluded under the GISAID Database Access Agreement; public references, AlphaFold 3 CIFs, RCSB PDB templates, and HADDOCK 2.4 poses are included under `data/`.

```bash
augur align --sequences data/raw/raw_omicron.fasta --reference-sequence data/reference/wuhan_hu_1_NC_045512.2.fasta --output data/raw/aligned_full.fasta
seqkit subseq --bed data/reference/spike_21563_25384.bed data/raw/aligned_full.fasta > data/raw/spike_cds_aligned.fasta
python src/preprocess.py --input_fasta data/raw/spike_cds_aligned.fasta --output_fasta data/raw/spike_dedup.fasta --max_ambig_frac 0.10
```

---

## 4. Reproducing Model Training & Benchmarks

```bash
python src/train.py --config config/default.yaml --architecture bilstm --fasta_path data/raw/spike_dedup.fasta --run_dir runs/bilstm_run1 --seed 42
python src/train.py --config config/default.yaml --architecture lstm   --load_splits_dir runs/bilstm_run1 --run_dir runs/lstm_run1 --seed 42
python src/train.py --config config/default.yaml --architecture gru    --load_splits_dir runs/bilstm_run1 --run_dir runs/gru_run1 --seed 42
```

---

## 5. Reproducing Three-Tier Gated Variant Generation

```bash
python src/inference.py --config config/default.yaml --seed_fasta data/reference/wuhan_hu_1_spike_NC_045512.2.fasta --model_path runs/bilstm_run1/final_bilstm_model.keras --vocab_json runs/bilstm_run1/vocab_mapping.json --output_dir runs/generated --all_regimes
cd-hit-est -i runs/generated/generated_K2_T1.0.fasta -o runs/generated/rep_K2_T1.0.fasta -c 0.96 -n 10
cd-hit-est -i runs/generated/generated_K4_T1.7.fasta -o runs/generated/rep_K4_T1.7.fasta -c 0.96 -n 10
```

---

## 6. Independent Verification Suite

```bash
python verification/stats.py --metrics_csv data/benchmarks/per_run_metrics.csv
python verification/analyse.py
python verification/rmsd_verify.py
python verification/analyse_dock.py
python verification/declared.py
```

---

## 7. Citation & Contact

See [`CITATION.cff`](CITATION.cff) for machine-readable citation metadata.

* **First Author:** Muhammad Abid Hussain (`mabidhussain17@live.com`), Kauser Abdulla Malik (KAM) School of Life Sciences, Forman Christian College (A Chartered University), Lahore 54600, Pakistan.
* **Co-Authors:** Nabeeha Abid (`nabeeha.abid456@gmail.com`, KAM School of Life Sciences, FCCU, Lahore); Dr. Ashaq Ali (`thescholar786@mails.ucas.ac.cn`, ORCID: [0000-0003-3224-2891](https://orcid.org/0000-0003-3224-2891), Centre for Excellence in Science and Applied Technologies (CESAT), Islamabad 44000, Pakistan).
* **Corresponding Author:** Prof. Dr. Muhammad Zubair Yousaf (`mzubairyousaf@fccollege.edu.pk`, ORCID: [0000-0002-5087-7236](https://orcid.org/0000-0002-5087-7236)), Kauser Abdulla Malik (KAM) School of Life Sciences, Forman Christian College (A Chartered University), Lahore 54600, Pakistan.
