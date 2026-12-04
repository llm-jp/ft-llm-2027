#!/bin/bash
# Submit an SFT job. Run from tuning/. Options after the 4 arguments go to qsub (e.g. -P <group>, -l walltime=...).
# Set SFT_NAME=<name> to name the run (and to resume an interrupted run of that name); ENV_DIR is forwarded if set.

set -eu -o pipefail

if [ $# -lt 4 ]; then
    >&2 echo "Usage: $0 <param-name> <num-nodes> <model-path> <seed> [qsub options...]"
    >&2 echo "Example: SFT_NAME=sample-sft $0 llmjp4_8b_sample 1 /path/to/nemo_model 42 -P <group> -l walltime=2:00:00"
    exit 1
fi

param_name=$1; shift
num_nodes=$1; shift
model_path=$1; shift
seed=$1; shift

qsub -l select=${num_nodes} \
  -v "RTYPE=${RTYPE:-rt_HF},USE_SSH=1,PARAM_NAME=${param_name},MODEL_PATH=${model_path},SEED=${seed}${ENV_DIR:+,ENV_DIR=${ENV_DIR}}${SFT_NAME:+,SFT_NAME=${SFT_NAME}}" \
  -m n \
  "$@" \
  scripts/abci/train/qsub_sft.sh
