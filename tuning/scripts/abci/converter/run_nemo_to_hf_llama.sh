#!/bin/bash
# Submit a NeMo -> HF conversion job. Run from tuning/. Options after the arguments go to qsub (e.g. -P <group>).
# <input-nemo-path> is the run directory (result/<SFT_NAME>); its newest finished step=*-last checkpoint is converted.

set -eu -o pipefail

if [ $# -lt 2 ]; then
    >&2 echo "Usage: $0 <input-nemo-path> <output-hf-path> [qsub options...]"
    >&2 echo "Example: $0 result/sample-sft /path/to/hf_model -P <group>"
    exit 1
fi

input_nemo_path=$(realpath "$1"); shift
output_hf_path=$1; shift

qsub \
  -v "INPUT_NEMO_PATH=${input_nemo_path},OUTPUT_HF_PATH=${output_hf_path}${RTYPE:+,RTYPE=${RTYPE}}${ENV_DIR:+,ENV_DIR=${ENV_DIR}}" \
  -m n \
  "$@" \
  scripts/abci/converter/qsub_nemo_to_hf_llama.sh
