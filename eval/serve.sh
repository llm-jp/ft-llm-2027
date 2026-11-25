#!/usr/bin/env bash
# 提出するモデルを vLLM + llm-jp-vllm で OpenAI 互換 API として配信する (ABCI の計算ノードで実行。jobs/eval.pbs が呼ぶ)。
# 使い方: MODEL=<HF のリポジトリ名 or ローカルのディレクトリ> [SERVED_NAME=model] [PORT=8000] bash serve.sh [追加の vllm serve 引数...]
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd); source "$ROOT/env.sh"
: "${MODEL:?MODEL (HF のリポジトリ名かローカルのディレクトリ) を指定する}"
source /etc/profile.d/modules.sh 2>/dev/null && module load cuda/13.0/13.0.1 2>/dev/null || true   # vLLM の JIT カーネルのビルドに nvcc が要る
export PATH="$VLLM_VENV/bin:$PATH"
if [ -z "${CUDA_HOME:-}" ] && command -v nvcc >/dev/null 2>&1; then export CUDA_HOME=$(dirname "$(dirname "$(command -v nvcc)")"); fi
# ABCI の PBS は CUDA_VISIBLE_DEVICES を GPU の UUID で設定するが、vLLM は整数のインデックスしか受け付けない
case "${CUDA_VISIBLE_DEVICES:-}" in
  *GPU-*) export CUDA_VISIBLE_DEVICES=$(for u in ${CUDA_VISIBLE_DEVICES//,/ }; do nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v u="$u" '$2==u{print $1}'; done | paste -sd,) ;;
esac
export HF_HOME=${HF_HOME:-$FTLLM_HOME/hf-cache}
# --reasoning-parser / --tool-call-parser: LLM-jp-4 系の出力 (Harmony 形式) を reasoning_content と tool_calls に変換する。
# mini-swe-agent は tool_calls で bash を実行するので、tool call のパーサーが無いとコマンドを一つも実行できない
exec vllm serve "$MODEL" \
  --served-model-name "${SERVED_NAME:-model}" \
  --trust-remote-code \
  --reasoning-parser llmjp4 --reasoning-parser-plugin llm_jp_vllm.llmjp4 \
  --enable-auto-tool-choice --tool-call-parser llmjp4 --tool-parser-plugin llm_jp_vllm.llmjp4 \
  --host 127.0.0.1 --port "${PORT:-8000}" \
  "$@"
