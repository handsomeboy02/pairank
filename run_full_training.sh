#!/usr/bin/env bash
set -euo pipefail

# PAIRank with a frozen TrustAffinity predictor.
# Stages: embedding extraction -> K100 MD dataset generation -> UQ head training.

ROOT="${ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
if [[ -z "${DEVICE:-}" ]]; then
  if "${PYTHON_BIN}" -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)"; then
    DEVICE="cuda"
  else
    DEVICE="cpu"
  fi
fi
DATA_SPLIT="${DATA_SPLIT:-scaffold}"
PROTEIN_EMBEDDING_DIR="${PROTEIN_EMBEDDING_DIR:-${ROOT}/data/protein_embeddings/chembl}"
EXISTING_MD_ROOT="${EXISTING_MD_ROOT:-}"

SPLIT_SEEDS_STR="${SPLIT_SEEDS_STR:-0 11 42}"
HEAD_SEEDS_STR="${HEAD_SEEDS_STR:-1001 1002 1003 1004 1005 1006 1007 1008 1009 1010}"
METHODS_STR="${METHODS_STR:-regression pairwise}"

RUN_NAME="${RUN_NAME:-k100_dropout_mlp010_head10_$(date +%Y%m%d_%H%M%S)}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/results/${RUN_NAME}}"
STAGE="${STAGE:-all}"

NUM_CLUSTERS="${NUM_CLUSTERS:-100}"
ITERS="${ITERS:-50}"
SCALER_TYPE="${SCALER_TYPE:-minmax}"
PCA_DIM="${PCA_DIM:-0}"
PCA_WHITEN="${PCA_WHITEN:-False}"
CLUSTER_METHOD="${CLUSTER_METHOD:-kmeans}"
COVARIANCE_METHOD="${COVARIANCE_METHOD:-ledoitwolf}"

if [[ "${PCA_WHITEN}" == "True" || "${PCA_WHITEN}" == "true" ]]; then
  WHITEN_TAG="white"
else
  WHITEN_TAG="nowhite"
fi
CONFIG_TAG="${CLUSTER_METHOD}_${SCALER_TYPE}_pca${PCA_DIM}_${WHITEN_TAG}_k${NUM_CLUSTERS}_${COVARIANCE_METHOD}_iters${ITERS}"

HEAD_ARCHITECTURE="${HEAD_ARCHITECTURE:-dropout_mlp}"
HEAD_HIDDEN_SIZE="${HEAD_HIDDEN_SIZE:-128}"
HEAD_DROPOUT="${HEAD_DROPOUT:-0.1}"
EPOCHS="${EPOCHS:-1000}"
BATCH_SIZE="${BATCH_SIZE:-256}"
LR="${LR:-0.0001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}"
EARLY_STOPPING_PATIENCE="${EARLY_STOPPING_PATIENCE:-15}"
EARLY_STOPPING_MIN_DELTA="${EARLY_STOPPING_MIN_DELTA:-0.0}"
PAIR_DELTA="${PAIR_DELTA:-0.5}"
PAIR_MARGIN="${PAIR_MARGIN:-0.1}"
PAIR_BATCH_SIZE="${PAIR_BATCH_SIZE:-256}"

require_input() {
  if [[ ! -e "$1" ]]; then
    echo "Missing input: $1. See the data instructions in README.md." >&2
    exit 1
  fi
}

echo "ROOT=${ROOT}"
echo "OUT_ROOT=${OUT_ROOT}"
echo "CONFIG_TAG=${CONFIG_TAG}"
echo "PROTEIN_EMBEDDING_DIR=${PROTEIN_EMBEDDING_DIR}"
echo "EXISTING_MD_ROOT=${EXISTING_MD_ROOT}"
echo "STAGE=${STAGE}"

run_embeddings() {
  require_input "${PROTEIN_EMBEDDING_DIR}"
  for split_seed in ${SPLIT_SEEDS_STR}; do
    local checkpoint="${ROOT}/data/pretrained/model_seed_${split_seed}.pth"
    local embedding_dir="${OUT_ROOT}/model_embeddings/trustaffinity_seed${split_seed}"
    require_input "${checkpoint}"
    for part in train valid test; do
      require_input "${ROOT}/data/datasets/${DATA_SPLIT}/${part}_rs_${split_seed}_${DATA_SPLIT}.csv"
    done

    echo "[embedding] split_seed=${split_seed}"
    "${PYTHON_BIN}" "${ROOT}/code/AnomalyDetection/embedding_generator.py" \
      --mode chembl \
      --project_root "${ROOT}" \
      --data_split "${DATA_SPLIT}" \
      --split_seed "${split_seed}" \
      --pretrained_model_path "${checkpoint}" \
      --protein_embedding_dir "${PROTEIN_EMBEDDING_DIR}" \
      --output_dir "${embedding_dir}" \
      --batch_size_extractor 128 \
      --num_workers 0 \
      --device "${DEVICE}" \
      --resume
  done
}

run_md_generation() {
  for split_seed in ${SPLIT_SEEDS_STR}; do
    local embedding_dir="${OUT_ROOT}/model_embeddings/trustaffinity_seed${split_seed}"
    local md_root="${OUT_ROOT}/md_datasets/tuning/seed_${split_seed}"
    local artifact_dir="${OUT_ROOT}/md_datasets/tuning/artifacts/seed_${split_seed}/cluster_${CLUSTER_METHOD}_${SCALER_TYPE}_pca${PCA_DIM}_k${NUM_CLUSTERS}_${COVARIANCE_METHOD}"

    echo "[md] split_seed=${split_seed}"
    "${PYTHON_BIN}" "${ROOT}/code/AnomalyDetection/dataset_generator_tuning.py" \
      --mode fit_transform \
      --embedding_dir "${embedding_dir}" \
      --output_dir "${md_root}" \
      --artifact_dir "${artifact_dir}" \
      --data_split "${DATA_SPLIT}" \
      --split_seed "${split_seed}" \
      --num_clusters "${NUM_CLUSTERS}" \
      --iters "${ITERS}" \
      --scaler_type "${SCALER_TYPE}" \
      --pca_dim "${PCA_DIM}" \
      --pca_whiten "${PCA_WHITEN}" \
      --cluster_method "${CLUSTER_METHOD}" \
      --covariance_method "${COVARIANCE_METHOD}" \
      --chunk_size 512 \
      --device "${DEVICE}"
  done
}

run_head_training() {
  for split_seed in ${SPLIT_SEEDS_STR}; do
    local md_dir
    if [[ -n "${EXISTING_MD_ROOT}" ]]; then
      md_dir="${EXISTING_MD_ROOT}/seed_${split_seed}/${CONFIG_TAG}"
    else
      md_dir="${OUT_ROOT}/md_datasets/tuning/seed_${split_seed}/${CONFIG_TAG}"
    fi
    local train_csv="${md_dir}/md_dataset_train_${DATA_SPLIT}_seed_${split_seed}_${CONFIG_TAG}.csv"
    local valid_csv="${md_dir}/md_dataset_valid_${DATA_SPLIT}_seed_${split_seed}_${CONFIG_TAG}.csv"
    local test_csv="${md_dir}/md_dataset_test_${DATA_SPLIT}_seed_${split_seed}_${CONFIG_TAG}.csv"
    require_input "${train_csv}"
    require_input "${valid_csv}"
    require_input "${test_csv}"

    for head_seed in ${HEAD_SEEDS_STR}; do
      for method in ${METHODS_STR}; do
        local run_dir="${OUT_ROOT}/trustaffinity/chembl_head10/${HEAD_ARCHITECTURE}/${method}/split_seed_${split_seed}/head_seed_${head_seed}"
        local checkpoint="${run_dir}/${method}/head_seed_${head_seed}/best_head.pt"
        if [[ "${FORCE_HEAD:-0}" != "1" && -f "${checkpoint}" ]]; then
          echo "[head] skip existing ${checkpoint}"
          continue
        fi

        echo "[head] method=${method} split_seed=${split_seed} head_seed=${head_seed}"
        "${PYTHON_BIN}" "${ROOT}/code/AnomalyDetection/anomaly_detection.py" \
          --train_csv "${train_csv}" \
          --valid_csv "${valid_csv}" \
          --test_csv "${test_csv}" \
          --out_dir "${run_dir}" \
          --method "${method}" \
          --split_seed "${split_seed}" \
          --head_seed "${head_seed}" \
          --epochs "${EPOCHS}" \
          --batch_size "${BATCH_SIZE}" \
          --lr "${LR}" \
          --weight_decay "${WEIGHT_DECAY}" \
          --early_stopping_patience "${EARLY_STOPPING_PATIENCE}" \
          --early_stopping_min_delta "${EARLY_STOPPING_MIN_DELTA}" \
          --num_clusters "${NUM_CLUSTERS}" \
          --iters "${ITERS}" \
          --scaling True \
          --data_split "${DATA_SPLIT}" \
          --include_y_pred_flag False \
          --md_input_transform none \
          --md_scaler standard \
          --head_architecture "${HEAD_ARCHITECTURE}" \
          --head_hidden_size "${HEAD_HIDDEN_SIZE}" \
          --head_dropout "${HEAD_DROPOUT}" \
          --device "${DEVICE}" \
          --random_repeats 0 \
          --pair_delta "${PAIR_DELTA}" \
          --pair_margin "${PAIR_MARGIN}" \
          --pair_batch_size "${PAIR_BATCH_SIZE}" \
          --within_target_pair_fraction 0.0 \
          --pair_focus_top_fraction 1.0 \
          --pair_focus_pair_fraction 0.0
      done
    done
  done
}

case "${STAGE}" in
  all)
    if [[ -n "${EXISTING_MD_ROOT}" ]]; then
      echo "EXISTING_MD_ROOT is set; skip embedding and MD generation."
    else
      run_embeddings
      run_md_generation
    fi
    run_head_training
    ;;
  embeddings)
    run_embeddings
    ;;
  md)
    run_md_generation
    ;;
  heads)
    run_head_training
    ;;
  *)
    echo "Unknown STAGE=${STAGE}; use all, embeddings, md, or heads" >&2
    exit 2
    ;;
esac

echo "Done. Outputs are under ${OUT_ROOT}"
