#!/usr/bin/env bash
# vLLM と llm-jp-vllm (LLM-jp-4 系の reasoning / tool call パーサー) の venv を $VLLM_VENV に作る (ログインノード、ネットワーク使用、冪等)。
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); source "$ROOT/env.sh"
if [ -x "$VLLM_VENV/bin/vllm" ] && "$VLLM_VENV/bin/python" -I -c "import vllm, llm_jp_vllm.llmjp4; assert vllm.__version__ == '$VLLM_VERSION'" 2>/dev/null; then
  echo "present  vllm $VLLM_VERSION + llm-jp-vllm $LLM_JP_VLLM_VERSION ($VLLM_VENV)"; exit 0
fi
echo "install  vllm==$VLLM_VERSION llm-jp-vllm==$LLM_JP_VLLM_VERSION -> $VLLM_VENV"
uv venv -q --allow-existing -p 3.12 "$VLLM_VENV"
VIRTUAL_ENV=$VLLM_VENV uv pip install -q "vllm==$VLLM_VERSION" "llm-jp-vllm==$LLM_JP_VLLM_VERSION"
"$VLLM_VENV/bin/python" -I -c "import vllm, llm_jp_vllm.llmjp4; print('vllm', vllm.__version__, '+ llm-jp-vllm ok')"
