# FT-LLM 2027 評価環境の共通設定 (bash から source する)。全パスを FTLLM_HOME 1 つから解決する。
#   FTLLM_HOME : インストール先。SIF だけで約 66 GB になるので、ABCI ではグループ領域 (/groups/<グループ名>/...) を指定する。
#                既定はこのディレクトリの work/
# 配置 ($FTLLM_HOME 配下):
#   bin/ (uv, harbor)  uv-tools/harbor (Harbor 本体 + パッチ)  uv-python/  vllm-env/ (vLLM venv)
#   datasets/tb21/ (タスク定義)  sif/tb21/ (焼き込み済み SIF)  sif/base/ (alpine)  runs/ (評価出力)
FTLLM_EVAL_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export FTLLM_EVAL_ROOT
export FTLLM_HOME=${FTLLM_HOME:-$FTLLM_EVAL_ROOT/work}

# 評価で固定するバージョン。最終評価の設定が公開されたら、それに合わせて更新する
export UV_VERSION=${UV_VERSION:-0.12.9}
export HARBOR_VERSION=${HARBOR_VERSION:-0.25.0}
export VLLM_VERSION=${VLLM_VERSION:-0.31.0}           # llm-jp-vllm 0.1.1 は vLLM 0.32.0 以降では読み込めない
export LLM_JP_VLLM_VERSION=${LLM_JP_VLLM_VERSION:-0.1.1}
export MSA_VERSION=${MSA_VERSION:-2.4.6}              # mini-swe-agent
export LITELLM_VERSION=${LITELLM_VERSION:-1.103.1}    # mini-swe-agent と一緒に SIF に焼き込む

# uv: ツール (Harbor) と管理 Python を FTLLM_HOME に置く
export UV_TOOL_DIR=$FTLLM_HOME/uv-tools
export UV_TOOL_BIN_DIR=$FTLLM_HOME/bin
export UV_PYTHON_INSTALL_DIR=$FTLLM_HOME/uv-python
export HARBOR_HOME=$UV_TOOL_DIR/harbor
export HARBOR_PY=$HARBOR_HOME/bin/python
export VLLM_VENV=${VLLM_VENV:-$FTLLM_HOME/vllm-env}

# Terminal-Bench 2.1
export DATASET_ID=terminal-bench/terminal-bench-2-1
export TASKS_DIR=${TASKS_DIR:-$FTLLM_HOME/datasets/tb21/terminal-bench-2-1}
# 焼き込み済み SIF の置き場所。コンペのグループ (gci51848) のメンバーは、主催者が共有する
# /groups/gci51848/ft-llm-2027/sif/tb21 を指定すれば install/sif.sh を実行しなくてよい
export SIF_CACHE=${SIF_CACHE:-$FTLLM_HOME/sif/tb21}
# サンドボックスの削除に使う小さなイメージ。SIF_CACHE と同じ階層の base/ に置く (共有の SIF にも同梱している)
export HARBOR_ALPINE_SIF=${HARBOR_ALPINE_SIF:-$(dirname "$SIF_CACHE")/base/alpine_latest.sif}
export IMAGES_FILE=${IMAGES_FILE:-$FTLLM_EVAL_ROOT/tasks/tb21-images.txt}
export EXCLUDE_FILE=${EXCLUDE_FILE:-$FTLLM_EVAL_ROOT/tasks/tb21-exclude.txt}
export OUT_ROOT=${OUT_ROOT:-$FTLLM_HOME/runs}

export PATH="$FTLLM_HOME/bin:$PATH"
