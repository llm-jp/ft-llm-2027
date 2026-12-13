# SFT（教師ありファインチューニング）

LLM-jp-4.1 8B を NeMo（NeMo-Aligner）で SFT し、Hugging Face 形式で出力するコードです。ABCI 3.0（H200 x 8 の `rt_HF` ノード）で実行します。

ModalでGPUの種類と枚数を指定して学習する場合は、[Modalで LoRA / QLoRA SFT](#modal-sft)を参照してください。
最短の手順はリポジトリ直下の [README](../README.md#クイックスタート) にあります。ここでは各手順の詳細を説明します。

コマンドはすべて `tuning/` で実行します（インストールだけは `tuning/installers/abci/`）。
`$GROUP`（ABCI のグループ名）、`$WORK`（作業ディレクトリ）、`$ENV_DIR`（学習環境）はクイックスタートと同じ意味です。

## 全体の流れ

```
HF モデル ──(変換)──> NeMo モデル ──(SFT)──> result/<SFT_NAME>/checkpoints ──(変換)──> HF モデル ──> 評価 (eval/) / 提出
HF データセット ──(convert_hf_dataset.py)──> datasets/<data_version>/tuning/train/<name>.jsonl ──┘
```

測定した所要時間（8B、1 ノード）:

| 手順 | 時間 | 備考 |
|---|---|---|
| インストール | 40 分（`rt_HF`）〜 1.5 時間（`rt_HG`） | 12 GB |
| HF → NeMo | 5 分 | メモリを 110 GB ほど使う（`rt_HG` の 160 GB で足りる） |
| SFT | 1 ステップ 6 秒（8K トークン x 32 窓）、4.5 秒（32K トークン x 4 窓）。約 3〜4 万トークン/秒/ノード | 最初のステップまで 1.5〜3 分。チェックポイントは 1 個 113 GB（optimizer の状態を含む） |
| NeMo → HF | 5〜6.5 分 | 16 GB |

## ABCI でのジョブの投入

- `run_*.sh` は `qsub` のラッパーです。決められた引数の後ろに書いたオプションは、そのまま `qsub` に渡されます。グループ（`-P $GROUP`）は毎回指定してください。実行時間を短くしたいときは `-l walltime=2:00:00` のように指定します（SFT の既定は 24 時間で、ポイントは walltime の分だけ先に確保されます）。
- `ENV_DIR` を `export` しておくと、ラッパーがジョブに渡します。
- ジョブの出力は投入したディレクトリの `logs/<種類>-<ジョブ ID>.{out,err}` に書かれます（`qsub` 自体の出力ファイルは作りません）。
- `qsub -v` でスクリプト内の `#PBS -v` は上書きされます。ラッパーを使わずに `qsub` するときは、必要な変数をすべて `-v` に書いてください。

## 1. 学習環境

```bash
cd installers/abci
bash run_setup.sh $ENV_DIR -P $GROUP      # rt_HG で 1.5 時間。logs/install-<ジョブ ID>.out の最後が "Done" なら完了
```

Python、PyTorch、NeMo（パッチ済み）、Apex、TransformerEngine、FlashAttention などを `$ENV_DIR` に入れます。
途中で失敗したときは、`rm -rf $ENV_DIR` してから投入し直してください（同じディレクトリへの再実行はできません）。

ログインノードでも、この環境の Python で CPU だけを使う処理（データの変換、`check_data.py`、`huggingface-cli`）を実行できます。

```bash
source $ENV_DIR/scripts/environment.sh && source $ENV_DIR/venv/bin/activate
```

NeMo と TransformerEngine はログインノードでは読み込めません（GPU のドライバが無いため）。学習と変換はジョブで実行します。

> `transformers` は環境に入る 4.47.0 を使ってください。transformers 5.x では `apply_chat_template(tokenize=True)` の戻り値が変わり、`check_data.py` や学習が "prompt render is not a prefix of the full render" ですべての例を捨てます。

## 2. 設定

設定は Hydra で、`configs/sft.yaml`（データの組み合わせとハイパーパラメータ）が `configs/base_template.yaml`（パス）、`configs/model/llmjp4-8b.yaml`、`configs/trainer/sft.yaml`、`configs/exp_manager/sft.yaml` を読み込みます。
既定値のままでクイックスタートが動きます。変えることが多いのは次の項目です。

| 項目 | 既定 | 内容 |
|---|---|---|
| `data_dir` / `data_version` | `tuning/datasets` / `sample` | データは `${data_dir}/${data_version}/tuning/train/<name>.jsonl` から読む |
| `datasets:`（`sft.yaml`） | サンプルデータのみ | 学習に使うデータセットの一覧（後述） |
| `chat_template_kwargs`（`sft.yaml`） | `reasoning_history: toolloop` | 学習データの描画に使うチャットテンプレートの引数（後述） |
| `TMPDIR`（`base_template.yaml`） | `$HOME/tmp` | **短いパスにすること**。ここにソケットが作られ、100 文字を超えるパスではチェックポイントの保存が `OSError: AF_UNIX path too long` で失敗する |
| `HF_HOME` | `$HF_HOME` か `~/.cache/huggingface` | Hugging Face のキャッシュ |
| wandb | 無効 | 使うときは `wandb login` してから、`exp_manager.create_wandb_logger=True`（と必要なら `entity=<チーム名>`）を指定 |

設定は、`scripts/abci/train/params/sft/<名前>.sh` の `MODEL_PARAMS` に Hydra の上書きとして書くのが簡単です（後述）。

## 3. データ

### 学習データの形式

学習データは 1 行 1 会話の JSONL です。OpenAI の chat 形式に、推論（`thinking`）とチャットテンプレートの引数（`chat_template_kwargs`）を加えたものです。

```json
{"messages": [
   {"role": "developer", "content": "You are a helpful assistant that can interact with a computer."},
   {"role": "user", "content": "..."},
   {"role": "assistant", "thinking": "推論", "tool_calls": [{"function": {"name": "bash", "arguments": "{\"command\": \"ls\"}", "content_type": "<|constrain|> json"}}]},
   {"role": "tool", "name": "bash", "content": "..."},
   {"role": "assistant", "thinking": "推論", "content": "最終的な回答"}],
 "tools": [{"type": "function", "function": {"name": "bash", "description": "Execute a bash command", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}],
 "chat_template_kwargs": {"model_identity": "You are LLM-jp-4, a large language model trained by LLM-jp.", "reasoning_effort": "Medium", "knowledge_cutoff": "2025-12", "conversation_start_date": "2028-03-14"},
 "id": "..."}
```

- `content` または `tool_calls` を持つ assistant のメッセージがすべて学習対象です。文脈としてだけ使うメッセージには `"loss": false` を付けます。
- 1 つの assistant メッセージに複数の `tool_calls` を書くと、並列のツール呼び出しになります。`tool` のメッセージは呼び出しと同じ順に並べ、`name` に関数名を書きます。
- `chat_template_kwargs` はチャットテンプレートの system ブロック（推論の量、日付など）になります。省略すると `reasoning_effort` は `medium`、日付は学習した日になります。

### Hugging Face のデータセットからの変換

[`llm-jp/ft-llm-2027-sft-sample`](https://huggingface.co/datasets/llm-jp/ft-llm-2027-sft-sample)（サンプル）と [`llm-jp/llm-jp-4.1-thinking-sft-data`](https://huggingface.co/datasets/llm-jp/llm-jp-4.1-thinking-sft-data)（LLM-jp-4.1 の SFT データ）は、モデルの学習に使った harmony 形式（`channel` で推論、ツール呼び出し、回答を区別する形式）で配布しています。
`convert_hf_dataset.py` で学習データの形式に変換してください。変換は llm-jp-4.1-8b-thinking-interleaved-sft の学習と同じで、変換したデータのトークン列は学習時のものと一致します。

```bash
# サンプル（ローカルのファイル。.jsonl / .jsonl.gz / .parquet）-> datasets/sample/tuning/train/ft_llm_2027_sft_sample.jsonl
huggingface-cli download llm-jp/ft-llm-2027-sft-sample --repo-type dataset --local-dir $WORK/hf_data/ft-llm-2027-sft-sample
python convert_hf_dataset.py --source $WORK/hf_data/ft-llm-2027-sft-sample/data/train.jsonl --name ft_llm_2027_sft_sample --out datasets/sample

# LLM-jp-4.1 の SFT データ: サブセットとその一覧
python convert_hf_dataset.py --list
python convert_hf_dataset.py --out datasets/sample --subsets llmjp_extraction_wiki_ja_v0.2 --splits reasoning_medium --max-examples 2000
```

- 4.1 のデータはサブセットごとに 1 ファイル（`<サブセット名>.jsonl`）になります。`--splits` で推論の量（`reasoning_low` / `reasoning_medium` / `reasoning_high`、既定はすべて）、`--max-examples` で件数を選べます。必要なファイルだけをダウンロードします（`--revision` でデータセットの版を固定できます）。
- 同じ `--out` に書けば、サンプルと 4.1 のデータを組み合わせて学習できます。
- 変換できない会話（回答の無い推論で終わるものなど）は、学習時と同じく飛ばし、件数を表示します。

### データの確認

```bash
python check_data.py --tokenizer $WORK/models/llm-jp-4.1-8b-thinking-interleaved-sft \
  --data datasets/sample/tuning/train/ft_llm_2027_sft_sample.jsonl --max-seq-length 32768 --build-cache
```

最初の例の描画（学習するトークンを `[[ ]]` で囲む）、飛ばした例の数と理由、トークン数の分布、`--max-seq-length` で捨てられる系列の数を表示します。
`--build-cache` を付けると、学習と同じトークン化のキャッシュを作ります（付けなければ、学習の最初にジョブの中で作ります）。
特殊トークンの後に空白が表示されますが、表示だけの問題です。

### 組み合わせの指定

`configs/sft.yaml` の `datasets:` に、使うデータセットを `<name>`（ファイル名から `.jsonl` を除いたもの）で並べます。

```yaml
datasets:
  ft_llm_2027_sft_sample:
    max_train_samples: -1   # 使う系列の数。-1 ですべて、0 で使わない
    split_dev: true         # 一部を検証用に分ける (max_dev_samples と max_dev_ratio の小さい方)
    upsampling_factor: 1    # 学習用の部分を何回繰り返すか
  llmjp_extraction_wiki_ja_v0.2:
    max_train_samples: -1
    split_dev: true
    upsampling_factor: 1
```

## 4. ベースモデルの変換（HF → NeMo）

```bash
huggingface-cli download llm-jp/llm-jp-4.1-8b-thinking-interleaved-sft --local-dir $WORK/models/llm-jp-4.1-8b-thinking-interleaved-sft
bash scripts/abci/converter/run_hf_to_nemo_llama.sh $WORK/models/llm-jp-4.1-8b-thinking-interleaved-sft $WORK/nemo/llm-jp-4.1-8b-thinking-interleaved-sft -P $GROUP
```

出力は `$WORK/nemo/llm-jp-4.1-8b-thinking-interleaved-sft/{model_config.yaml,model_weights/}` です。3 番目の引数で設定ファイルを指定できます（既定は `megatron_configs/llmjp4/8b.yaml`）。
学習は、トークナイザとチャットテンプレートを変換元の HF のディレクトリ（`model_config.yaml` の `tokenizer.type`）から読みます。このディレクトリは消さないでください。

## 5. SFT

```bash
SFT_NAME=<実行名> bash scripts/abci/train/run_sft.sh <パラメータ名> <ノード数> <NeMo モデル> <シード> -P $GROUP [-l walltime=...]
```

- `<パラメータ名>` は `scripts/abci/train/params/sft/<パラメータ名>.sh` です。`MODEL_PARAMS` に Hydra の上書きを並べます。`llmjp4_8b_sample.sh`（サンプル用、1 ノードで 18 ステップ。32K トークンを超える 2 件は捨てられ、その警告が出ますが想定どおりです）と `llmjp4_8b.sh`（一般的な設定）を用意しています。
- 結果は `result/<SFT_NAME>/` に出力されます（`SFT_NAME` を省略すると `sft-<乱数>`）。ログは `logs/train-<ジョブ ID>.out`（設定、データの件数と窓の数、捨てた系列の数、再開したチェックポイント）と `.err`（進捗バーの loss、grad_norm、lr。全 GPU のプロセスが出力し、エポックごとに表示がやり直されます）です。

### 主な設定

| 項目 | 内容 |
|---|---|
| `model.tensor_model_parallel_size` x `model.pipeline_model_parallel_size` | モデル並列（既定 4 x 2）。GPU 数（8 x ノード数）を割り切ること。データ並列の数 = GPU 数 / (TP x PP) |
| `model.max_seq_length` | パッキングの窓の長さ（最大 65536）。複数の会話を 1 つの窓に詰めて学習し、窓より長い会話は捨てる（ログに数が出る）。エージェントの軌跡は長いので `check_data.py` で確認すること |
| `gbs` / `mbs` | グローバルバッチ（窓の数）とマイクロバッチ。`gbs` は `mbs` x データ並列の倍数 |
| `trainer.sft.max_epochs` / `trainer.sft.max_steps` | ステップ数は `min(max_steps, 窓の数 / gbs x max_epochs)`（`max_steps=-1` でエポック数だけで決まる） |
| `trainer.sft.val_check_interval` | このステップ数ごとに検証とチェックポイントの保存（最後のステップでも保存） |
| `lr` / `min_lr` / `model.optim.sched.warmup_steps` / `model.optim.sched.constant_steps` | コサイン減衰。`constant_steps` は**最後に** `min_lr` で学習するステップ数で、`warmup_steps + constant_steps` が全ステップ数より大きいと、warmup の直後から `min_lr` になる。短い学習では 0 にすること |

検証用の窓の数がグローバルバッチに満たないときは、検証のバッチを小さくして続けます（ログに警告が出ます）。

### 再開

同じ `SFT_NAME` で投入し直すと、最後に保存したチェックポイントから再開します（optimizer の状態とデータの位置も戻ります。ログに "Resuming from checkpoint" と出ます）。
チェックポイントは `result/<SFT_NAME>/checkpoints/step=<N>-consumed_samples=<M>-epoch=<E>-last` です。最新の 1 個だけを残し（新しく保存すると古いものは消えます）、1 個 113 GB です。保存の途中は新旧の 2 個（226 GB）になるので、ディスクの空きに注意してください。

## 6. 学習済みモデルの変換（NeMo → HF）

```bash
bash scripts/abci/converter/run_nemo_to_hf_llama.sh result/<SFT_NAME> $WORK/hf/<SFT_NAME> -P $GROUP
```

最後に保存したチェックポイント（`step=*-last`）を変換します。トークナイザ（`tokenizer.json` など）、チャットテンプレート（`chat_template.jinja`）、トークナイザのコード（`llmjp4_*.py`）はベースモデルからコピーします（チャットテンプレートは `chat_template.jinja` だけに置きます）。`config.json` と `generation_config.json` はベースモデルの値を引き継ぎます。評価ではデコーディングの設定に `generation_config.json` が使われるので、変えるときはこのファイルを編集します。
`eos_token_id` は `[2, 13]`（`<|return|>` と `<|call|>`）である必要があり、違うときは警告が出ます。

## 7. 動作確認と評価

評価（Terminal-Bench 2.1）は [`../eval/README.md`](../eval/README.md) の手順で行います。`MODEL` に変換したディレクトリを指定できます。

### チャットテンプレートの `reasoning_history`

> **何も指定する必要はありません。** llm-jp-4.1-8b-thinking-interleaved-sft のチャットテンプレートは `reasoning_history="toolloop"` が既定で、学習（`sft.yaml` の既定）も同じ設定です。変換したモデルはこのテンプレートを引き継ぐので、評価（引数を指定せずに配信する）でもそのまま `toolloop` になります。

`reasoning_history` は、モデルが以前に書いた推論（analysis）のうち、どれをプロンプトに残すかを決めるチャットテンプレートの引数です。

| 値 | 残す推論 | 使うモデル |
|---|---|---|
| `"toolloop"`（interleaved） | 実行中のツール呼び出しのループ内の推論。最終的な回答を書くとそのターンの推論は消える | llm-jp-4.1-8b-thinking-interleaved-sft（このテンプレートの既定） |
| `"none"`（drop-all） | 残さない。ツールを呼ぶたびに、それまでの推論を消す | llm-jp-4.1-8b-thinking、llm-jp-4.1-8b-thinking-sft と同じ扱い |
| `"keepall"` | 以前のターンの推論もすべて残す | どのモデルもこの設定では学習していない |

ツールを 2 回呼んだ後、3 回目の推論を書くときのプロンプト:

```text
none:      user  -----------  call 1  result 1  -----------  call 2  result 2  → 推論 3
toolloop:  user  推論 1       call 1  result 1  推論 2       call 2  result 2  → 推論 3
```

ツールを呼ばない会話では、どちらも同じ描画になります。
推論は、クライアントが assistant のメッセージの `reasoning_content`（または `reasoning`、`thinking`）として送り返したものが使われます。評価の mini-swe-agent は、vLLM が返した `reasoning_content` をそのまま送り返します（プロンプトのトークン数で確認済み）。

明示的に指定することもできます（既定と同じ値なら結果は変わりません）。

- 学習: `configs/sft.yaml` の `chat_template_kwargs.reasoning_history`
- transformers: `tokenizer.apply_chat_template(..., reasoning_history="toolloop")`
- vLLM: サーバー全体は `vllm serve ... --default-chat-template-kwargs '{"reasoning_history": "toolloop"}'`、リクエストごとは `"chat_template_kwargs": {"reasoning_history": "toolloop"}`

ただし評価ではこれらの指定は使われず、**提出するモデルの `chat_template.jinja` の既定値**だけが効きます。

- 2026-12-02 より前にダウンロードしたベースモデルは既定が `"none"` です。`huggingface-cli download llm-jp/llm-jp-4.1-8b-thinking-interleaved-sft chat_template.jinja README.md --local-dir <ベースモデルのディレクトリ>` で更新してから変換してください（変換済みのモデルは、そのディレクトリの `chat_template.jinja` を差し替えます）。
- 学習で `reasoning_history` を変えたときは、提出するモデルの `chat_template.jinja` の既定値（`{%- set reasoning_history = "toolloop" %}` の行）も同じ値にしてください。

手元で配信して動作を確認するときは、評価と同じ次のコマンドを使います（vLLM と llm-jp-vllm の入れ方は `eval/README.md` を参照）。

```bash
vllm serve $WORK/hf/<SFT_NAME> --trust-remote-code \
  --reasoning-parser llmjp4 --reasoning-parser-plugin llm_jp_vllm.llmjp4 \
  --enable-auto-tool-choice --tool-call-parser llmjp4 --tool-parser-plugin llm_jp_vllm.llmjp4
```

## ほかのベースモデルを使うとき

| ベースモデル | `chat_template_kwargs.reasoning_history` | チャットテンプレートの既定 |
|---|---|---|
| llm-jp-4.1-8b-thinking-interleaved-sft（推奨、既定） | `toolloop` | `toolloop` |
| llm-jp-4.1-8b-thinking、llm-jp-4.1-8b-thinking-sft（drop-all） | `none` | drop-all のみ（`reasoning_history` を受け付けず、指定しても無視される） |

drop-all のモデルでは `configs/sft.yaml` の `chat_template_kwargs` を `reasoning_history: none` にしておくと、設定が明確になります（テンプレートがこの引数を無視するので、学習結果は変わりません）。
interleaved で学習したいときは、llm-jp-4.1-8b-thinking-interleaved-sft のチャットテンプレートを使います（`tokenizer_path` で指定）。
どのモデルも、学習の設定とチャットテンプレートの既定が一致していれば、推論で引数を指定する必要はありません。
変換に使う設定ファイル（`megatron_configs/llmjp4/8b.yaml`）は、どの 8B モデルにも使えます。

## うまくいかないとき

| 症状 | 原因と対処 |
|---|---|
| `OSError: AF_UNIX path too long`（チェックポイントの保存時） | `TMPDIR` が長い。`base_template.yaml` の `TMPDIR` を短いパスにする |
| 全例が "prompt render is not a prefix of the full render" で捨てられる | transformers 5.x を使っている。環境の Python（transformers 4.47.0）を使う |
| `ValueError: the dev split packs into N windows ...` | 検証用のデータが 1 バッチにも満たない。`split_dev: true` のデータセットを増やすか、`max_dev_samples` / `max_dev_ratio` を上げる |
| ジョブが Exit 271 で終わる | SIGTERM（`qdel`、walltime 超過など）。同じ `SFT_NAME` で投入し直せば再開する |
| インストールの再実行が `git clone` で失敗する | `rm -rf $ENV_DIR` してから投入し直す |
| `ModuleNotFoundError: No module named 'transformers_modules.llm-jp-4'`（ローカルのディレクトリを `trust_remote_code=True` で読み込んだとき） | ディレクトリ名に `.` が含まれる（transformers 4.47）。`.` を含まない名前のディレクトリにする（学習と変換は `trust_remote_code` を使わないので影響なし） |
| `... sequences dropped: raise model.max_seq_length` | 窓より長い会話を捨てている。`model.max_seq_length` を上げる |

## Modal SFT

以下はリポジトリルートから実行します。Modalアカウントと、指定するGPUを利用できるワークスペースが必要です。Modalは公式Dockerイメージ `axolotlai/axolotl:0.12.2` でAxolotlを起動し、ベースモデルをHugging Face形式のまま読み込みます。

```bash
uv venv
source .venv/bin/activate
uv pip install huggingface-hub
uv tool install 'modal>=1.7,<2' --with 'PyYAML>=6,<7'
modal setup
modal volume create ft-llm-2027-sft
```

`--with` を指定すると、`modal` が使う環境に PyYAML が入ります。

### 学習データの変換とアップロード

Hugging Face のサンプルデータをダウンロードし、[変換スクリプト](convert_hf_dataset.py) で OpenAI 形式の `messages` を持つ JSONL に変換します。

```bash
hf download llm-jp/ft-llm-2027-sft-sample data/train.jsonl --repo-type dataset \
  --local-dir tuning/datasets/hf/ft-llm-2027-sft-sample
python tuning/convert_hf_dataset.py \
  --source tuning/datasets/hf/ft-llm-2027-sft-sample/data/train.jsonl \
  --name ft_llm_2027_sft_sample --out tuning/datasets/sample
```

変換した JSONL を、既定の設定ファイルの `data.train_file` に合わせて Modal のボリュームにアップロードします。変換済みの JSONL がある場合は、ここから実行できます。

```bash
modal volume put ft-llm-2027-sft \
  tuning/datasets/sample/tuning/train/ft_llm_2027_sft_sample.jsonl \
  /data/ft_llm_2027_sft_sample.jsonl
```

[tuning/configs/modal_sft.yaml](configs/modal_sft.yaml) をコピーして実験ごとの設定を作れます。`axolotl.adapter` に `qlora`（NF4の4ビット量子化）または `lora` を指定します。学習率、エポック数、バッチサイズ、勾配累積、LoRAのランク、精度、最大系列長も `axolotl` セクションにAxolotlの設定名で記述します。検証を有効にする場合は別のJSONLを同じVolumeに置き、`data.validation_file` にVolumeルートからの相対パスを指定します。Hugging Faceの認証が必要なモデルでは、`HF_TOKEN` を登録したModal Secretを `--hf-secret <名前>` で渡します。

Modal クライアントは旧イメージビルダー `2024.10` に対応していません。各起動コマンドで `MODAL_IMAGE_BUILDER_VERSION=2025.06` を指定すると、その実行に限ってイメージビルダーのバージョンを上書きできます。

```bash
# リポジトリの設定ファイルでGPUを1枚使う例
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run tuning/modal_sft.py --gpu-type H100 --gpu-count 1 \
  --config tuning/configs/modal_sft.yaml

# axolotl.adapter: lora に変更したYAMLで2枚のGPUを使用する例
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run tuning/modal_sft.py --gpu-type H100 --gpu-count 2 \
  --config /path/to/modal-lora.yaml
```

複数GPUでは、1台のModalコンテナ内でGPUごとにモデルを1つ複製し、DDPで学習します。各GPUにモデル1つと学習時のメモリが必要です。実効学習バッチサイズは `micro_batch_size × gradient_accumulation_steps × GPU枚数` です。既定の精度はBF16です。BF16非対応のGPUでは、YAMLで `bf16: false` と `fp16: true` を指定します。

前処理はベースモデルのチャットテンプレートと既存の `tokenize_example()` を使います。既定の `reasoning_history: toolloop` と、行ごとの `chat_template_kwargs`、`thinking`、`tools`、`tool_calls` をテンプレートに渡します。学習対象のassistantターンにだけ損失を付け、`loss: false` のターンは文脈として扱います。連続するターンはトークン列が完全に一致する接頭辞を共有できる場合にまとめます。事前に整形した `input_ids`、`attention_mask`、`labels` をAxolotlに渡し、再トークン化とサンプルパッキングを無効にします。`axolotl.sequence_len` を超える系列は途中で切らずに除外します。除外理由と件数はジョブログに出ます。

### Modal で LoRA をマージする

以下はリポジトリのルートで実行します。マージは Modal の CPU コンテナで実行します。LoRA と QLoRA のどちらも、ベースモデルを量子化せずに読み込み、アダプターを反映した BF16 の重みを `safetensors` 形式で保存します。トークナイザー、チャットテンプレート、生成設定はベースモデルから引き継ぎます。8B のマージ済み重みは約 17 GB です。

訓練の完了ログ `Saved adapter to /runs/…/adapter` に表示された実行 ID を入力します。マージ処理は同じボリューム上の学習設定とアダプターを読み込み、`/runs/$RUN_ID/merged` に保存します。

```bash
printf 'Modal の実行 ID: '
read -r RUN_ID
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run tuning/modal_merge_lora.py \
  --run-id "$RUN_ID"
modal volume ls ft-llm-2027-sft "/runs/$RUN_ID/merged"
```

保存された `config.yaml` の `revision_of_model` が `main` の場合、マージ時点の `main` を取得します。訓練時のコミットが分かっている場合は `--base-revision` を渡してください。認証が必要なベースモデルの取得には、訓練時と同様に `HF_TOKEN` を登録した Modal シークレットを `--hf-secret` で渡します。

### Modal から Hugging Face の組織に直接アップロードする

アップロードはマージ完了後に別のコマンドで実行します。Modal がボリュームの `/runs/$RUN_ID/merged` を読み込み、重みとトークナイザーを Hugging Face に直接転送します。

#### 1. アップロード用の Modal シークレットを登録する

1. Hugging Face の [アクセストークン設定](https://huggingface.co/settings/tokens) で、対象組織のモデルリポジトリに書き込めるトークンを用意します。新規リポジトリへ送る場合は、組織内でリポジトリを作成できるアカウントを使います。
2. Modal のダッシュボードで、訓練に使った環境の **Secrets** を開き、`hf-model-upload` という名前のシークレットを作成します。キーを `HF_TOKEN` にして、値に用意したトークンを登録します。条件を満たすシークレットを登録済みなら、その名前を使えます。

#### 2. アップロードする

リポジトリのルートから実行します。マージに使った実行 ID、Hugging Face の組織名、その組織内のモデルリポジトリ名を入力します。既定では非公開リポジトリを作成します。公開する場合は `--public` を追加してください。作成済みのリポジトリを使う場合は、その公開設定とコマンドの指定を一致させます。

```bash
printf 'Modal の実行 ID: '
read -r RUN_ID
printf 'Hugging Face の組織名: '
read -r HF_ORG
printf 'モデルリポジトリ名: '
read -r HF_REPO
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run tuning/modal_upload_lora.py \
  --run-id "$RUN_ID" \
  --organization "$HF_ORG" \
  --repo-name "$HF_REPO" \
  --hf-secret hf-model-upload
```

完了時に表示されるモデルページの **Files and versions** で、重み、`config.json`、トークナイザーを確認します。アップロードを再試行するときは、同じアップロードコマンドを実行します。

### 前処理の単体テスト

前処理の単体テストはGPUやモデルのダウンロードなしで実行できます。

```bash
PYTHONPATH=tuning python -m unittest discover -s tuning/tests -v
```
