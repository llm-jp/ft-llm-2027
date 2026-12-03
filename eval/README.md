# FT-LLM 2027 ABCI 評価手順

FT-LLM 2027 ベンチマーク部門の主催者評価と同じ構成で、学習したモデルを ABCI 3.0 上で評価するためのスクリプトです。

- **評価構成**: Harbor `0.27.0` / mini-swe-agent `2.4.6` / vLLM `0.31.0` / llm-jp-vllm `0.1.1` / NVIDIA H200 × 1
- **対象タスク**: Terminal-Bench 2.1 の 86 タスク。ABCI の Singularity 制約により [`tasks/tb21-exclude.txt`](tasks/tb21-exclude.txt) の 3 タスクを除外しています。除外タスクは最終評価でも使用しません。
- **Docker が使える環境**: このスクリプトは不要です。[コンペティションページ](https://llm-jp.github.io/tuning-competition/2027/feature.html#evaluation)の手順で直接実行してください。

## 1. 初回セットアップ

### 1-1. ツールとデータセットのインストール

ABCI を利用する全員が最初に実行します。ログインノードで各自の作業ディレクトリ `FTLLM_HOME` を指定し、ツールとタスク定義をインストールします。所要時間は約 15 分です。

```bash
git clone https://github.com/llm-jp/ft-llm-2027.git
cd ft-llm-2027/eval

export FTLLM_HOME=/groups/<グループ名>/<任意のディレクトリ>

bash install/harbor.sh   # uv・Harbor
bash install/vllm.sh     # vLLM・llm-jp-vllm の venv
bash install/dataset.sh  # Terminal-Bench 2.1 のタスク定義
```

### 1-2. SIF イメージの準備

ABCI ではグループ間でストレージを共有できないため、所属グループに応じて以下を行います。

- **自身の ABCI グループを使う場合**
  `install/sif.sh` で 89 タスク分の Docker イメージを `$FTLLM_HOME/sif/tb21` へ変換・焼き込みします。容量は約 70 GB、所要時間は数時間かかります。途中で失敗しても再実行で続きから再開できます。
  ```bash
  nohup bash install/sif.sh > sif.log 2>&1 &
  ```
  変換作業にはログインノードのローカルディスク `$TMPDIR` を使います。空き容量が不足する場合は `bash install/sif.sh 2` のように引数で並列数を下げてください。既定の並列数は 3 です。

- **計算資源の配布を受けた `gci51848` グループ所属の場合**
  主催者が作成済みの共有 SIF を利用できるため、**`install/sif.sh` は不要**です。実行時の `qsub` で `SIF_CACHE=/groups/gci51848/ft-llm-2027/sif/tb21` を指定してください。

## 2. 評価の実行

`eval/` ディレクトリから `qsub` で計算ノードへジョブを投入します。`MODEL` には **ローカルのモデルディレクトリ** または **Hugging Face リポジトリ名** を指定してください。

`gci51848` の共有 SIF を使う場合は、以下の `-v` に `,SIF_CACHE=/groups/gci51848/ft-llm-2027/sif/tb21` を追加してください。SIF を自作した場合は不要です。

### 1 タスクで動作確認

まずは 1 タスクだけでモデルが正常に動作するか確認します。

```bash
qsub -P <グループ名> -l walltime=1:00:00 \
  -v FTLLM_HOME=/groups/<グループ名>/<ディレクトリ>,MODEL=<モデルパス or HFリポジトリ名>,TASKS=fix-git,NAME=smoke \
  jobs/eval.pbs
```

### 全 86 タスクの評価

動作確認できたら全タスクを実行します。既定では各課題 1 回試行し、H200 1 枚で数時間かかります。

```bash
qsub -P <グループ名> \
  -v FTLLM_HOME=/groups/<グループ名>/<ディレクトリ>,MODEL=<モデルパス or HFリポジトリ名>,NAME=<出力名> \
  jobs/eval.pbs
```

最終評価と同じ **各課題 3 回試行** で評価する場合は、`EXTRA=--n-attempts=3` を追加します。実行時間は約 3 倍になるため、必要に応じて `-l walltime` も延ばしてください。

```bash
qsub -P <グループ名> -l walltime=24:00:00 \
  -v FTLLM_HOME=/groups/<グループ名>/<ディレクトリ>,MODEL=<モデルパス or HFリポジトリ名>,NAME=<出力名>,EXTRA=--n-attempts=3 \
  jobs/eval.pbs
```

### 主なジョブ変数

| 変数 | 既定値 | 説明 |
|---|---|---|
| `FTLLM_HOME` | `eval/work` | ツール・データ・結果の保存先。ABCI ではグループ領域を指定 |
| `SIF_CACHE` | `$FTLLM_HOME/sif/tb21` | SIF の保存先。`gci51848` 所属者は `/groups/gci51848/ft-llm-2027/sif/tb21` を指定 |
| `MODEL` | 必須 | ローカルのモデルディレクトリ、または Hugging Face リポジトリ名 |
| `NAME` | `eval-<ジョブID>` | 結果の出力ディレクトリ名 |
| `TASKS` | 除外以外の全 86 タスク | 実行するタスク名を空白区切りで指定。複数指定時は `-v` 全体をクォート |
| `TASKS_DIR` | `$FTLLM_HOME/datasets/tb21/terminal-bench-2-1` | タスク定義ディレクトリ。[ja-terminal-bench-2-1](https://github.com/llm-jp/ja-terminal-bench-2-1) 等の互換データセットを使う場合に指定 |
| `NCONC` | `8` | 並行して実行する試行数 |
| `AGENT_TIMEOUT_SEC` | `7200` | 1 試行あたりの制限秒数。既定は最終評価と同じ 2 時間 |
| `EXTRA` | なし | `harbor run` への追加オプション。例: `--n-attempts=3` |

## 3. 結果の確認

結果は `$FTLLM_HOME/runs/<NAME>/` に保存されます。

- `harbor/result.json`: 平均報酬・試行数・例外の内訳
- `harbor/<タスク名>__<ID>/agent/mini-swe-agent.trajectory.json`: エージェントの実行軌跡
- `harbor/<タスク名>__<ID>/verifier/`: 採点結果
- `vllm.log`: vLLM サーバーのログ

`$FTLLM_HOME/bin/harbor view $FTLLM_HOME/runs/<NAME>` で結果をブラウザ表示することもできます。

## 提出前の確認事項

- **`tool_calls` の動作**: `mini-swe-agent` は OpenAI 互換 API の `tool_calls` を通じてコマンドを実行します。`tool_calls` を含まない応答が 3 回続くとその試行は終了し、この構成で動作しないモデルは最終評価で 0 点になります。チャットテンプレートや出力形式を変更した場合は、`mini-swe-agent.trajectory.json` の assistant メッセージに `tool_calls` が記録されているか確認してください。
- **デコーディング設定**: 推論時はモデルリポジトリ内の `generation_config.json` が使用されます。
- **提出形式での確認**: 提出は Hugging Face リポジトリで行います。ローカルチェックポイントで開発・評価した後は、Hugging Face に公開したリポジトリ名を `MODEL` に指定して動作を確認しておくことを推奨します。
