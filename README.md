# PAIRank

**PAIRank: A Model-Agnostic Reliability Plug-in for Protein–Ligand Binding Affinity Prediction**

## Overview

PAIRank ranks protein–ligand affinity predictions by their estimated risk of error without retraining the affinity predictor. Lower scores indicate more reliable predictions.

This repository provides training and inference code for PAIRank with TrustAffinity, along with archived predictions for TrustAffinity, BACPI, MGraphDTA and MMSG-DTA.

## Repository Structure

- `code/BindingAffinityModule/`: Frozen TrustAffinity predictor and embedding extraction utilities.
- `code/AnomalyDetection/`: Mahalanobis distance features, ranking head training and inference.
- `data/`: Pretrained models, evaluation data and examples.
- `evaluation.py`: Selective retention metrics and retrospective case analysis.

## Usage

Run from the repository root with Python 3.12.

```bash
python -m pip install -r requirements.txt
```

### 1. Reproduce the retention results

Recompute metrics for all four predictors from archived predictions. No additional downloads are required.

```bash
python evaluation.py
```

Results are saved to `results/evaluation/summary.csv`.

### 2. Run a pretrained PAIRank model

Score 64 ChEMBL examples using the included distance features and ranking head.

```bash
python code/AnomalyDetection/predict_uq.py \
  --input_md data/example/md.csv \
  --method_dir pairwise=data/pairwise_models_3x10/split_seed_0/head_seed_1001 \
  --device cpu --output results/example.csv
```

### 3. Train PAIRank

Extract [trustaffinity_features.zip](https://github.com/handsomeboy02/pairank/releases/download/v1.0.0/trustaffinity_features.zip) into the repository root. To train ten ranking heads on each of the three ChEMBL splits, run:

```bash
STAGE=heads EXISTING_MD_ROOT="$PWD/data/md_datasets" METHODS_STR=pairwise bash run_full_training.sh
```

## Data and Pretrained Models

The repository includes three TrustAffinity checkpoints and 30 PAIRank heads. Download additional models, embeddings, features and transforms from [Release v1.0.0](https://github.com/handsomeboy02/pairank/releases/tag/v1.0.0). See [checksums](data/SHA256SUMS) and [source acknowledgments](NOTICE.md).

### ChEMBL

We use the [scaffold splits](https://doi.org/10.5281/zenodo.17409086) released with [eMOSAIC](https://github.com/XieResearchGroup/eMOSAIC). To rebuild the features, extract `Scaffold Split.zip` into `data/datasets/scaffold/` and [protein_embeddings.zip](https://github.com/handsomeboy02/pairank/releases/download/v1.0.0/protein_embeddings.zip) into the repository root, then run `METHODS_STR=pairwise bash run_full_training.sh`.

### BindingDB

The [external test set](data/bindingdb/) includes model-specific exclusions. Convert molar pKi to the model scale by subtracting 9 once. Archived predictions and distance files already use this scale.
