#!/bin/bash

set -eu -o pipefail

# Run from tuning/installers/abci. Options after <env-dir> go to qsub (e.g. -P <group>).
if [ $# -lt 1 ]; then
    >&2 echo "Usage: $0 <env-dir> [qsub options...]"
    >&2 echo "Example: $0 /groups/<group>/<you>/ftllm-env -P <group>"
    exit 1
fi

env_dir=$1; shift

qsub \
  -v ENV_DIR=${env_dir},RTYPE=${RTYPE:-rt_HG} \
  -m n \
  "$@" \
  qsub_setup.sh
