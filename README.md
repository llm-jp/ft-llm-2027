# FT-LLM 2027 開発用コード

[FT-LLM 2027 チューニングコンペティション](https://llm-jp.github.io/tuning-competition/2027/feature.html)の参加者向けのサンプルコードです。

| ディレクトリ | 内容 |
|---|---|
| [`tuning/`](tuning/README.md) | ベースモデルの教師ありファインチューニング（SFT）。ABCI上のNeMo SFTと、[Modal上のAxolotl LoRA・QLoRA](tuning/README.md#modal-sft)に対応します |
| [`eval/`](eval/README.md) | 主催者の評価と同じ構成（Harbor + mini-swe-agent + Terminal-Bench 2.1）でモデルを評価するスクリプト |

推奨ベースモデルは [`llm-jp/llm-jp-4.1-8b-thinking-interleaved-sft`](https://huggingface.co/llm-jp/llm-jp-4.1-8b-thinking-interleaved-sft) です。
このモデルは、同じターン内のツール呼び出しの間で推論を引き継ぐ設定（interleaved、チャットテンプレートの `reasoning_history="toolloop"`）で学習されています。
`tuning/` の既定値はこのモデルに合わせてあります。

## クイックスタート

サンプルデータ [`llm-jp/ft-llm-2027-sft-sample`](https://huggingface.co/datasets/llm-jp/ft-llm-2027-sft-sample) で推奨ベースモデルを SFT し、Terminal-Bench 2.1 の一部の課題で評価するまでの流れです。
コマンドはすべて ABCI 3.0 のログインノードで実行します（`qsub` で計算ノードにジョブを投入します）。
`<グループ名>` は ABCI のグループ名に置き換えてください。

| 手順 | 内容 | 目安の時間 |
|---|---|---|
| 1 | 学習環境のインストール | 40 分（`rt_HF`）〜 1.5 時間（`rt_HG`）（ジョブ） |
| 2 | ベースモデルのダウンロード（17 GB）と NeMo 形式への変換 | 数分 + 変換 5 分（ジョブ） |
| 3 | サンプルデータのダウンロードと学習形式への変換 | 数分 |
| 4 | SFT（1 ノード、18 ステップ） | 5 分（ジョブ） |
| 5 | 学習済みモデルの Hugging Face 形式への変換 | 5 分（ジョブ） |
| 6 | 評価（Terminal-Bench 2.1 の一部の課題） | `eval/README.md` を参照 |

ジョブの待ち時間は含みません。混雑時は実行時間より長くなることがあります。

チェックポイントはクローンした `tuning/result/` に書かれる（1 個 113 GB）ので、クローンもグループ領域に置いてください（ホームディレクトリは容量が足りません）。

```bash
export GROUP=<グループ名>
export WORK=/groups/$GROUP/<任意のディレクトリ>   # 環境・モデル・チェックポイントをすべてここに置く（合計 200 GB 程度）
export ENV_DIR=$WORK/env                          # 以降のジョブにも自動で渡される
mkdir -p $WORK && cd $WORK
git clone https://github.com/llm-jp/ft-llm-2027.git
cd ft-llm-2027/tuning

# 1. 学習環境 (ログ: installers/abci/logs/install-<ジョブ ID>.out の最後に "Done")
(cd installers/abci && bash run_setup.sh $ENV_DIR -P $GROUP)

# --- 以降は 1 のジョブが終わってから ---
source $ENV_DIR/scripts/environment.sh && source $ENV_DIR/venv/bin/activate

# 2. ベースモデル (ログ: logs/convert-<ジョブ ID>.out)
huggingface-cli download llm-jp/llm-jp-4.1-8b-thinking-interleaved-sft --local-dir $WORK/models/llm-jp-4.1-8b-thinking-interleaved-sft
bash scripts/abci/converter/run_hf_to_nemo_llama.sh $WORK/models/llm-jp-4.1-8b-thinking-interleaved-sft $WORK/nemo/llm-jp-4.1-8b-thinking-interleaved-sft -P $GROUP

# 3. サンプルデータ -> datasets/sample/tuning/train/ft_llm_2027_sft_sample.jsonl
huggingface-cli download llm-jp/ft-llm-2027-sft-sample --repo-type dataset --local-dir $WORK/hf_data/ft-llm-2027-sft-sample
python convert_hf_dataset.py --source $WORK/hf_data/ft-llm-2027-sft-sample/data/train.jsonl --name ft_llm_2027_sft_sample --out datasets/sample
python check_data.py --tokenizer $WORK/models/llm-jp-4.1-8b-thinking-interleaved-sft \
  --data datasets/sample/tuning/train/ft_llm_2027_sft_sample.jsonl --max-seq-length 32768 --build-cache

# 4. SFT (2 の変換ジョブが終わってから。ログ: logs/train-<ジョブ ID>.out (設定、データ、再開) と .err (進捗と loss)、結果: result/sample-sft/)
SFT_NAME=sample-sft bash scripts/abci/train/run_sft.sh llmjp4_8b_sample 1 $WORK/nemo/llm-jp-4.1-8b-thinking-interleaved-sft 42 -P $GROUP -l walltime=2:00:00

# 5. Hugging Face 形式へ (ログ: logs/convert-<ジョブ ID>.out)
bash scripts/abci/converter/run_nemo_to_hf_llama.sh result/sample-sft $WORK/hf/sample-sft -P $GROUP
```

6. 評価は [`eval/README.md`](eval/README.md) の手順で行います。`MODEL` には 5 の出力ディレクトリを絶対パスで指定できます（`-v ...,MODEL=$WORK/hf/sample-sft,...`）。

7. 提出するときは、モデルを Hugging Face に公開します（`huggingface-cli upload <HF のユーザー名>/<リポジトリ名> $WORK/hf/sample-sft`）。
   評価ではリポジトリの `chat_template.jinja` と `generation_config.json` がそのまま使われます。

各手順の詳細、データの形式、学習の設定、うまくいかないときの対処は [`tuning/README.md`](tuning/README.md) にあります。
