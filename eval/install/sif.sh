#!/usr/bin/env bash
# Terminal-Bench 2.1 の Docker イメージ (89 枚) を SIF に変換し、Harbor と mini-swe-agent の依存を焼き込んで $SIF_CACHE に置く
# (ログインノード、ネットワーク使用、合計約 66 GB、数時間。冪等: できているものは飛ばす)。
# 主催者が共有する焼き込み済み SIF を使う場合は、このスクリプトを実行せず SIF_CACHE にそのディレクトリを指定する。
# 使い方: bash install/sif.sh [並列数=3]
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); source "$ROOT/env.sh"
PAR=${1:-3}
source /etc/profile.d/modules.sh 2>/dev/null && module load singularity-ce/4.4.1 2>/dev/null
command -v singularity >/dev/null || { echo "singularity が無い (module load singularity-ce/4.4.1)" >&2; exit 1; }
export TMPDIR=${TMPDIR:-/tmp/ftllm-$USER}
umask 022   # 共有する場合に他のユーザーからも読めるように
LOGS=$FTLLM_HOME/logs/sif; mkdir -p "$TMPDIR" "$SIF_CACHE" "$LOGS" "$(dirname "$HARBOR_ALPINE_SIF")"

# サンドボックス削除用の小さなイメージ (harbor/bin/singularity とこのスクリプトが使う)
[ -s "$HARBOR_ALPINE_SIF" ] || singularity pull --disable-cache "$HARBOR_ALPINE_SIF" docker://alpine:latest || exit 1

# Harbor の命名規則 (environments/singularity/singularity.py): タグが無ければ :latest を補い、'/' と ':' を '_' に置換
# fakeroot の singularity は /groups のファイルを (所有者であっても) 読み書きできないことがあるので、変換と焼き込みは
# すべてノードローカルの $TMPDIR で行い、できあがった SIF だけを $SIF_CACHE に移す
bake_one() {
  local task=$1 img=$2 name out work rc
  case "$img" in *:*) ;; *) img="$img:latest";; esac
  name=$(echo "$img" | tr '/:' '__').sif; out=$SIF_CACHE/$name
  [ -s "$out" ] && { echo "present $task"; return 0; }
  work=$TMPDIR/bake-$task-$$; rm -rf "$work"; mkdir -p "$work"
  # 非 root の `singularity pull` は、書き込み不可のディレクトリ配下のファイルなどを黙って落とすので、fakeroot で変換する
  if singularity build --fakeroot --disable-cache "$work/plain.sif" "docker://$img" >/dev/null 2>"$LOGS/$task.err" \
     && singularity build --fakeroot --sandbox "$work/sb" "$work/plain.sif" >/dev/null 2>>"$LOGS/$task.err"; then
    rm -f "$work/plain.sif"
    cp /etc/resolv.conf "$work/sb/etc/resolv.conf" 2>/dev/null || true
    mkdir -p "$work/sb/prebake"; cp "$ROOT/install/prebake-deps.sh" "$work/sb/prebake/"
    singularity exec --fakeroot --writable --containall --no-mount home,tmp,bind-paths --pwd / \
      --env MSA_VERSION="$MSA_VERSION",LITELLM_VERSION="$LITELLM_VERSION" "$work/sb" bash /prebake/prebake-deps.sh > "$LOGS/$task.install.log" 2>&1
    rm -rf "$work/sb/prebake"
    singularity build --fakeroot -F "$work/out.sif" "$work/sb" >/dev/null 2>>"$LOGS/$task.err" \
      && chmod 644 "$work/out.sif" && mv -f "$work/out.sif" "$out.tmp" && mv -f "$out.tmp" "$out"; rc=$?
  else
    rc=1
  fi
  # サンドボックスには subuid 所有のファイルが残るので fakeroot で消す
  singularity exec --fakeroot --containall -B "$TMPDIR:/mnt" "$HARBOR_ALPINE_SIF" rm -rf "/mnt/$(basename "$work")" >/dev/null 2>&1 || rm -rf "$work"
  [ "$rc" = 0 ] || { rm -f "$out.tmp"; echo "FAILED  $task (see $LOGS/$task.err)"; return 1; }
  rm -f "$LOGS/$task.err"
  grep -q 'mini-swe-agent ok' "$LOGS/$task.install.log" && grep -q 'harbor server deps ok' "$LOGS/$task.install.log" \
    && echo "baked   $task $(du -h "$out" | cut -f1)" || echo "WARN    $task: 焼き込みの確認に失敗 (see $LOGS/$task.install.log)"
}
export -f bake_one; export ROOT LOGS
awk '$3=="environment"{print $1, $4}' "$IMAGES_FILE" | xargs -P "$PAR" -L 1 bash -c 'bake_one "$@"' _
n=$(ls "$SIF_CACHE"/*.sif 2>/dev/null | wc -l)
echo "done: $n / $(awk '$3=="environment"' "$IMAGES_FILE" | wc -l) SIF in $SIF_CACHE ($(du -sh "$SIF_CACHE" | cut -f1))。失敗したものは再実行で続きから作り直す"
