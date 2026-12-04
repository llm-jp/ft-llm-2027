#!/bin/bash
#PBS -q rt_HG
#PBS -N convert
#PBS -l select=1
#PBS -l walltime=2:00:00
#PBS -o /dev/null
#PBS -e /dev/null
#PBS -m n

# Setup logs
cd $PBS_O_WORKDIR

JOBID=${PBS_JOBID%%.*}
mkdir -p ./logs
LOGFILE=./logs/convert-$JOBID.out
ERRFILE=./logs/convert-$JOBID.err
exec > $LOGFILE 2> $ERRFILE

set -eu -o pipefail

# TMPDIR setup
export TMPDIR=${HOME}/tmp
mkdir -p ${TMPDIR}
echo "Using TMPDIR=${TMPDIR}"

echo "Converting NeMo checkpoint to HF format"

# Setup environment
source scripts/abci/common/setup.sh


MODEL_ID=$(basename ${INPUT_NEMO_PATH}) # The lowest directory name in INPUT_NEMO_PATH is used as the model id.

if [ -d "${INPUT_NEMO_PATH}/checkpoints" ]; then
  INPUT_NEMO_PATH="${INPUT_NEMO_PATH}/checkpoints"
fi

if [ ! -f "${INPUT_NEMO_PATH}/model_config.yaml" ]; then
  echo "model_config.yaml not found in ${INPUT_NEMO_PATH}"
  exit 1
fi

# Convert the newest finished "-last" checkpoint (model_weights is a symlink to it; re-pointed on every run)
if [ ! -e "${INPUT_NEMO_PATH}/model_weights" ] || [ -L "${INPUT_NEMO_PATH}/model_weights" ]; then
  LATEST=""; LATEST_STEP=-1
  for d in "${INPUT_NEMO_PATH}"/step=*-last; do
    [ -d "$d" ] && [ ! -e "$d-unfinished" ] || continue
    step=$(basename "$d" | sed -E 's/^step=([0-9]+).*/\1/')
    if [ "$step" -gt "$LATEST_STEP" ]; then LATEST=$d; LATEST_STEP=$step; fi
  done
  [ -n "$LATEST" ] || { echo "no finished step=*-last checkpoint in ${INPUT_NEMO_PATH}"; exit 1; }
  echo "Converting ${LATEST}"
  ln -sfn "$LATEST" "${INPUT_NEMO_PATH}/model_weights"
fi


python scripts/ckpt/convert_llama_nemo_to_hf.py \
  --input-name-or-path ${INPUT_NEMO_PATH} \
  --output-hf-path ${OUTPUT_HF_PATH} \
  --precision bf16 \
  --cpu-only \
  --n-jobs ${NCPUS:-16}
