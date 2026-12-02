#!/usr/bin/env bash
# Terminal-Bench 2.1 のタスク定義 (89 タスク、軽量) を $TASKS_DIR に取得する (ログインノード、ネットワーク使用、冪等)。
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); source "$ROOT/env.sh"
if [ -n "$(ls -d "$TASKS_DIR"/*/ 2>/dev/null)" ]; then echo "present  $TASKS_DIR ($(ls -d "$TASKS_DIR"/*/ | wc -l) tasks)"; exit 0; fi
umask 022   # タスク定義 (tests/ solution/) はコンテナにコピーされ、非 root からも読まれる
mkdir -p "$(dirname "$TASKS_DIR")"
harbor download "$DATASET_ID" -o "$(dirname "$TASKS_DIR")"
echo "done     $TASKS_DIR ($(ls -d "$TASKS_DIR"/*/ | wc -l) tasks)"
