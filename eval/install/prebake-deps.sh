#!/bin/bash
# コンテナ内 (fakeroot の root) で実行し、Harbor の Singularity 環境と mini-swe-agent が実行時に入れるものを事前に入れる。
# install/sif.sh がサンドボックス展開した各イメージの中で呼ぶ。配置は bootstrap.sh / Harbor の install() と同じにする
# (どちらも存在確認して既存のものを使う)。
#   /usr/bin/python3 + venv, /opt/harbor-server (uvicorn, fastapi), tmux, asciinema, curl, git, ca-certificates, build-essential,
#   uv と mini-swe-agent (/root/.local/bin)
set -u
export DEBIAN_FRONTEND=noninteractive HOME=/root
log() { echo "[prebake] $*" >&2; }
retry() { local n=0; until "$@"; do n=$((n+1)); [ $n -ge 3 ] && return 1; sleep 5; done; }

if command -v apt-get >/dev/null 2>&1; then
  # サポートの終わった Debian (bullseye 以前) は security リポジトリが消えて 404 になるので snapshot.debian.org に切り替える
  if [ -r /etc/os-release ] && grep -q '^ID=debian' /etc/os-release && grep -qE '^VERSION_CODENAME=(stretch|buster|bullseye)$' /etc/os-release; then
    SNAP=${DEBIAN_SNAPSHOT:-20260801T000000Z}
    sed -i -E "s#https?://(deb|security|httpredir)\.debian\.org/debian-security#http://snapshot.debian.org/archive/debian-security/$SNAP#; s#https?://(deb|httpredir)\.debian\.org/debian#http://snapshot.debian.org/archive/debian/$SNAP#" /etc/apt/sources.list /etc/apt/sources.list.d/*.list 2>/dev/null
    printf 'Acquire::Check-Valid-Until "false";\nAcquire::Retries "3";\n' > /etc/apt/apt.conf.d/99snapshot
    log "debian EOL release: apt sources switched to snapshot.debian.org/$SNAP"
  fi
  retry apt-get update -qq || true
  retry apt-get install -y -qq --no-install-recommends ca-certificates curl git tmux asciinema python3 python3-venv python3-pip build-essential procps || log "apt install partially failed"
  apt-get clean; rm -rf /var/lib/apt/lists/*
elif command -v apk >/dev/null 2>&1; then
  # coreutils: BusyBox の timeout は Harbor server の --signal=TERM を受け付けない
  retry apk add --no-cache python3 py3-pip tmux asciinema curl git bash ca-certificates coreutils build-base || true
elif command -v dnf >/dev/null 2>&1; then
  retry dnf install -y -q python3 python3-pip tmux curl git ca-certificates || true
fi

# Harbor server の venv (bootstrap.sh は /opt/harbor-server/bin/python3 が uvicorn / fastapi を import できればそのまま使う)
if [ ! -x /opt/harbor-server/bin/python3 ]; then
  /usr/bin/python3 -m venv --without-pip /opt/harbor-server || log "venv failed"
  if ! /opt/harbor-server/bin/python3 -m ensurepip --default-pip >/dev/null 2>&1; then
    curl -sSL https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py && /opt/harbor-server/bin/python3 /tmp/get-pip.py -q; rm -f /tmp/get-pip.py
  fi
fi
PIP_CONFIG_FILE=/dev/null retry /opt/harbor-server/bin/python3 -m pip install -q --index-url https://pypi.org/simple uvicorn fastapi || log "pip uvicorn/fastapi failed"
/opt/harbor-server/bin/python3 -c "import uvicorn, fastapi; print('[prebake] harbor server deps ok')" >&2

# uv と mini-swe-agent (Harbor の install() と同じく uv 管理の Python 3.12 で入れる)
[ -x /root/.local/bin/uv ] || retry sh -c 'curl -LsSf https://astral.sh/uv/install.sh | sh' || log "uv install failed"
export PATH="/root/.local/bin:$PATH"
retry uv python install 3.12 || log "uv python 3.12 failed"
retry uv tool install --python 3.12 "mini-swe-agent==${MSA_VERSION:?}" --with "litellm==${LITELLM_VERSION:?}" --with orjson --with fastapi || log "mini-swe-agent install failed"
grep -q 'export PATH="$HOME/.local/bin:$PATH"' /root/.bashrc 2>/dev/null || echo 'export PATH="$HOME/.local/bin:$PATH"' >> /root/.bashrc
# --help だけでは litellm の import 失敗を拾えないので、モデル呼び出しの経路も import する
/root/.local/bin/mini-swe-agent --help >/dev/null 2>&1 && "$(dirname "$(readlink -f /root/.local/bin/mini-swe-agent)")/python" -c "import litellm" && log "mini-swe-agent ok" || log "mini-swe-agent check failed"
rm -rf /root/.cache/uv /root/.cache/pip
log "done"
