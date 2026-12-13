"""lego-v5.jsonl を学習用のディレクトリ構成に書き出す。"""

import argparse
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

DATASETS = Path(__file__).resolve().parent / "datasets"
SOURCE = DATASETS / "hf" / "JINIAC-2027" / "ft-llm-2027-sft-lego-v5" / "lego-v5.jsonl"
OUTPUT = DATASETS / "lego-v5" / "tuning" / "train" / SOURCE.name
TRAINING_FIELDS = ("messages", "chat_template_kwargs", "id", "tools")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0, help="並べ替えに使う乱数のシード")
    args = parser.parse_args()

    if OUTPUT.resolve() == SOURCE.resolve():
        parser.error("入力と出力には別のファイルが必要です。")

    rows = []
    with SOURCE.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                # 会話は変換済みなので、既存の変換スクリプトが出力する項目だけを取り出す。
                row = json.loads(line)
                rows.append({key: row[key] for key in TRAINING_FIELDS})

    random.Random(args.seed).shuffle(rows)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    # 書き込みが完了してから出力先に移し、途中までのファイルが残るのを防ぐ。
    with TemporaryDirectory(dir=OUTPUT.parent) as directory:
        temporary_output = Path(directory) / OUTPUT.name
        with temporary_output.open("w", encoding="utf-8") as output:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
        temporary_output.replace(OUTPUT)

    print(f"{len(rows)} 件を書き出しました。 {OUTPUT}")


if __name__ == "__main__":
    main()
