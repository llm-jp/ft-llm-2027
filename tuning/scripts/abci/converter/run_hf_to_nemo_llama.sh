#!/bin/bash
# Submit an HF -> NeMo conversion job. Run from tuning/. Options after the arguments go to qsub (e.g. -P <group>).

set -eu -o pipefail

if [ $# -lt 2 ]; then
    >&2 echo "Usage: $0 <input-hf-path> <output-nemo-path> [hparams-file] [qsub options...]"
    >&2 echo "Example: $0 /path/to/llm-jp-4.1-8b-thinking-interleaved-sft /path/to/nemo_model megatron_configs/llmjp4/8b.yaml -P <group>"
    exit 1
fi

input_hf_path=$1; shift
output_nemo_path=$1; shift
hparams_file=megatron_configs/llmjp4/8b.yaml
if [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; then hparams_file=$1; shift; fi

qsub \
  -v "INPUT_HF_PATH=${input_hf_path},OUTPUT_NEMO_PATH=${output_nemo_path},HPARAMS_FILE=${hparams_file}${RTYPE:+,RTYPE=${RTYPE}}${ENV_DIR:+,ENV_DIR=${ENV_DIR}}" \
  -m n \
  "$@" \
  scripts/abci/converter/qsub_hf_to_nemo_llama.sh
