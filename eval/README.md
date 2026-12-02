# FT-LLM 2027 評価環境

提出するモデルを、主催者の評価と同じ構成（Harbor + mini-swe-agent + Terminal-Bench 2.1）で実行するためのスクリプトです。
ABCI 3.0 の計算ノードで、モデルを vLLM で配信し、課題の実行環境を Singularity のコンテナとして起動します。

Docker が使える環境では、このディレクトリのスクリプトは不要です。
[コンペティションページ](https://llm-jp.github.io/tuning-competition/2027/feature.html#evaluation)の手順で、Harbor から直接実行できます。

## 構成とバージョン

| 要素 | バージョン | 役割 |
|---|---|---|
| [Harbor](https://github.com/harbor-framework/harbor) | 0.27.0 | 課題の実行環境の起動、エージェントの実行、採点 |
| [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) | 2.4.6 | エージェントのハーネス。モデルの `tool_calls` を通じて bash コマンドを実行する |
| [vLLM](https://github.com/vllm-project/vllm) | 0.31.0 | モデルを OpenAI 互換 API として配信する |
| [llm-jp-vllm](https://github.com/llm-jp/llm-jp-vllm) | 0.1.1 | LLM-jp-4 系のツール呼び出し（Harmony 形式）を `tool_calls` に変換するパーサー |
| Terminal-Bench 2.1 | Harbor レジストリ `terminal-bench/terminal-bench-2-1` | 89 タスク（ABCI では 86 タスク、後述） |

バージョンは `env.sh` で固定しています。
最終評価で使用するバージョンと設定が公開されたら、このリポジトリも更新します。

## ABCI での準備

準備はログインノードで行います（ネットワークを使います）。
`FTLLM_HOME` には、グループ領域のディレクトリを指定してください。
Harbor、vLLM、課題の実行環境（SIF）などをここに置きます。
SIF を自分で作る場合は、合計で約 70 GB を使います。

```bash
git clone https://github.com/llm-jp/ft-llm-2027.git
cd ft-llm-2027/eval
export FTLLM_HOME=/groups/<グループ名>/<任意のディレクトリ>

bash install/harbor.sh    # uv と Harbor を入れ、ABCI 向けのパッチを当てる (1 分)
bash install/vllm.sh      # vLLM と llm-jp-vllm の venv を作る (10 分程度)
bash install/dataset.sh   # Terminal-Bench 2.1 のタスク定義を取得する (1 分)
```

課題の実行環境（SIF）は、主催者が共有するものを使うか、自分で作ります。

- **共有の SIF を使う場合**: コンペのグループ（`gci51848`）のメンバーは、主催者が作成した SIF を使えます。`export SIF_CACHE=/groups/gci51848/ft-llm-2027/sif/tb21` を設定し、`install/sif.sh` は実行しません。
- **自分で作る場合**: `bash install/sif.sh` を実行します。89 枚の Docker イメージを SIF に変換し、Harbor と mini-swe-agent の依存を焼き込みます。数時間かかるので、`nohup` などで実行してください。途中で失敗したタスクは、再実行すると続きから作り直します。変換の作業はログインノードのローカルディスク（`$TMPDIR`、既定は `/tmp/ftllm-$USER`）で行います。fakeroot の Singularity は `/groups` 上のファイルを読み書きできないことがあるためです。1 タスクあたり数 GB を使うので、並列数（引数、既定 3）はローカルディスクの空きに合わせてください。

## ABCI での実行

`eval/` ディレクトリで `qsub` します。
`FTLLM_HOME` と `SIF_CACHE` は、`-v` で計算ノードに渡します。SIF を自分で作った場合、`SIF_CACHE` は省略できます。
`MODEL` には、Hugging Face のリポジトリ名か、モデルを置いたディレクトリを指定します。

まず 1 タスクで動作を確認します。

```bash
qsub -P <グループ名> -l walltime=1:00:00 \
  -v FTLLM_HOME=$FTLLM_HOME,SIF_CACHE=$SIF_CACHE,MODEL=<HF のユーザー名>/<リポジトリ名>,TASKS=fix-git,NAME=smoke \
  jobs/eval.pbs
```

動作を確認できたら、全タスクを実行します（H200 1 枚で数時間かかります）。

```bash
qsub -P <グループ名> -v FTLLM_HOME=$FTLLM_HOME,SIF_CACHE=$SIF_CACHE,MODEL=<HF のユーザー名>/<リポジトリ名>,NAME=<出力名> jobs/eval.pbs
```

`jobs/eval.pbs` は、次の変数を受け付けます。

| 変数 | 既定 | 内容 |
|---|---|---|
| `MODEL` | （必須） | Hugging Face のリポジトリ名、またはモデルのディレクトリ |
| `NAME` | `eval-<ジョブ ID>` | 出力ディレクトリ名 |
| `TASKS` | 除外リスト以外の全タスク | 実行するタスク名（空白区切り） |
| `NCONC` | 8 | 並行して実行する試行の数 |
| `AGENT_TIMEOUT_SEC` | 7200 | 1 試行あたりのエージェントの制限時間（秒） |
| `EXTRA` | なし | `harbor run` への追加の引数 |

エージェントの制限時間は、最終評価と同じく 1 試行あたり 2 時間です。
Terminal-Bench 2.1 の課題ごとの制限時間（`task.toml` の `[agent] timeout_sec`）は使いません。

既定では各課題を 1 回ずつ試行します。
最終評価では各課題を 3 回ずつ試行するので、同じ条件で実行するには `EXTRA=--n-attempts=3` を渡します（実行時間は約 3 倍になります）。

## 結果の確認

結果は `$FTLLM_HOME/runs/<NAME>/` に出力されます。

- `harbor/result.json`: 全体の結果（試行数、平均報酬、例外の内訳）
- `harbor/<タスク名>__<ID>/`: 試行ごとの結果。`agent/` にエージェントの軌跡（`mini-swe-agent.trajectory.json`）、`verifier/` に採点の出力があります
- `vllm.log`: vLLM のログ

`harbor view $FTLLM_HOME/runs/<NAME>` で、ブラウザから結果を確認することもできます。

## 確認しておくこと

mini-swe-agent は、モデルの応答の `tool_calls` を通じてコマンドを実行します。
`tool_calls` を含まない応答は形式エラーとしてモデルに差し戻され、3 回続くとその試行は終了します。
チャットテンプレートやツール呼び出しの形式を変更した場合は、vLLM のパーサーで `tool_calls` に変換できることを確認してください。
軌跡ファイルで、assistant のメッセージに `tool_calls` が含まれていれば正しく変換できています。

## ABCI と Docker の違い

ABCI では Docker を使えないため、Harbor の Singularity 環境を使います。
Docker で実行した場合と同じ結果になるように、次の対処をしています。

- **3 タスクの除外**: Singularity のコンテナはホストとネットワーク名前空間を共有し、特権ポート（22 / 25 / 80 / 443）を使えません。そのため、`configure-git-webserver`、`git-multibranch`、`mailman` の 3 タスクは ABCI では実行できず、除外しています（`tasks/tb21-exclude.txt`）。ABCI で実行できないタスクは、最終評価でも使用しません。
- **Singularity のラッパー**（`harbor/bin/singularity`）: ABCI の fakeroot では SIF のファイルシステムが読み取り専用になるため、SIF をノードローカルの領域に展開して書き込み可能にします。
- **Harbor へのパッチ**（`harbor/patches/`）: 長時間のコマンド実行が 10 分で打ち切られる問題、ポートの二重割り当て、CA 証明書の無いイメージでの起動の失敗などに対処します。各パッチの理由は、パッチ内のコメントに書いています。
- **メモリの上限を超えたときの扱い**: Harbor の Singularity 環境は、課題のメモリの上限を超えるとコンテナごと止めます。Docker と同じく最大のプロセスだけを止めるように、`jobs/eval.pbs` で `HARBOR_MEMORY_KILL=process` を設定しています（パッチで追加した設定です）。
- **依存の焼き込み**（`install/sif.sh`）: 計算ノードでのダウンロードを減らすため、Harbor のサーバーと mini-swe-agent を SIF に事前に入れます。
