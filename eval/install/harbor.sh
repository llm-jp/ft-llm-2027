#!/usr/bin/env bash
# uv と Harbor を $FTLLM_HOME に入れ、harbor/patches/ のパッチを当てる (ログインノード、ネットワーク使用、冪等)。
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); source "$ROOT/env.sh"
mkdir -p "$FTLLM_HOME"/{bin,uv-tools,uv-python}

if [ -x "$FTLLM_HOME/bin/uv" ] && "$FTLLM_HOME/bin/uv" --version | grep -q " $UV_VERSION"; then
  echo "present  uv $UV_VERSION"
else
  echo "install  uv $UV_VERSION -> $FTLLM_HOME/bin"
  curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_INSTALL_DIR="$FTLLM_HOME/bin" UV_NO_MODIFY_PATH=1 INSTALLER_NO_MODIFY_PATH=1 sh
fi
hash -r

if [ -x "$HARBOR_HOME/bin/harbor" ] && [ "$("$HARBOR_HOME/bin/harbor" --version 2>/dev/null | tail -1)" = "$HARBOR_VERSION" ]; then
  echo "present  harbor $HARBOR_VERSION"
else
  echo "install  harbor==$HARBOR_VERSION -> $HARBOR_HOME"
  uv tool install --force --python 3.13 "harbor==$HARBOR_VERSION"
fi

# パッチ名は <site-packages/harbor からの相対パスの / を _ にしたもの>.patch。元ファイルは .orig として残す
H=$(ls -d "$HARBOR_HOME"/lib/python*/site-packages/harbor)
for p in "$ROOT"/harbor/patches/*.patch; do
  rel=$(grep -m1 '^+++' "$p" | awk '{print $2}' | sed 's#^harbor/##')
  f="$H/$rel"
  [ -f "$f.orig" ] || cp "$f" "$f.orig"
  if patch --dry-run -s -N "$f" "$p" >/dev/null 2>&1; then patch -s -N "$f" "$p"; echo "patched  $rel"
  elif patch --dry-run -s -R "$f" "$p" >/dev/null 2>&1; then echo "present  $rel (patched)"
  else echo "ERROR    $rel: パッチが当たらない (Harbor のバージョンを確認)" >&2; exit 1; fi
done
echo "harbor: $(command -v harbor) ($(harbor --version | tail -1))"
