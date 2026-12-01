#!/bin/bash
#PBS -P gch51701
#PBS -q rt_HG
#PBS -N convert
#PBS -l select=1:ncpus=96:ngpus=1
#PBS -l walltime=5:00:00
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

if [ ! -d "${INPUT_NEMO_PATH}/model_weights" ]; then
  ln -s $(ls -d ${INPUT_NEMO_PATH}/step=*-last) ${INPUT_NEMO_PATH}/model_weights
fi


python scripts/ckpt/convert_llama_nemo_to_hf.py \
  --input-name-or-path ${INPUT_NEMO_PATH} \
  --output-hf-path ${OUTPUT_HF_PATH} \
  --precision bf16 \
  --cpu-only \
  --n-jobs 96
