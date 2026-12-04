"""Convert SFT data in the harmony layout (the format of the Hugging Face datasets `llm-jp/ft-llm-2027-sft-sample` and
`llm-jp/llm-jp-4.1-thinking-sft-data`) into the training format of this repo.

Each conversation is a row with `ID` and `messages` (a list, or a JSON string of the list in the parquet files of
llm-jp-4.1-thinking-sft-data), in the harmony layout the model was trained from:

    {"role": "system", "content": [{"model_identity": ..., "reasoning_effort": "Low"|"Medium"|"High",
                                    "knowledge_cutoff": ..., "channel_config": ...}]}
    {"role": "developer", "content": [{"tools": {"functions": {"tools": [<function schema>, ...]}}}]}     # optional
    {"role": "user", "content": [{"type": "text", "text": ...}]}
    {"role": "assistant", "channel": "analysis", "content": [{"text": <reasoning>}]}
    {"role": "assistant", "channel": "commentary", "recipient": "functions.<name>",
     "content_type": "<|constrain|> json", "content": [{"text": <arguments json>}]}                         # tool call
    {"role": "tool", "name": "functions.<name>", "channel": "commentary", "content": [{"text": <result>}]}
    {"role": "assistant", "channel": "final", "content": [{"text": <answer>}]}

This script turns each one into the plain `messages` format that `sft_dataset.py` reads (one JSON object per line):

    {"messages": [{"role": "user", ...}, {"role": "assistant", "thinking": ..., "tool_calls": [...]},
                  {"role": "tool", "name": ..., "content": ...}, {"role": "assistant", "thinking": ..., "content": ...}],
     "tools": [{"type": "function", "function": {...}}],                                      # only with tools
     "chat_template_kwargs": {"model_identity": ..., "reasoning_effort": ..., "knowledge_cutoff": ...,
                              "conversation_start_date": ...},
     "id": <ID of the release>}

The mapping is the one used to train llm-jp-4.1-8b-thinking-interleaved-sft:
  - analysis -> `thinking` of the assistant turn; commentary -> `tool_calls` (consecutive calls without a result in
    between form one parallel turn); final -> `content`; tool results are named after the call they answer (in order).
  - system block -> `chat_template_kwargs`; `conversation_start_date` is a random date within 5 years after 2025-12,
    seeded by the example ID (reproducible).
  - developer tools -> `tools`; developer free-text instructions -> a leading developer message.
  - conversations that cannot be converted (raw `<|channel|>` tags in a text, a trailing analysis without an answer,
    a tool result without a call) are skipped, as in training.

Output: `<out>/tuning/train/<name>.jsonl`, so `<out>` = `<data_dir>/<data_version>` of configs/base_template.yaml and
`<name>` goes under `datasets:` in configs/sft.yaml.

Local files (.jsonl, .jsonl.gz or .parquet), e.g. the sample data, become one dataset named by --name:

    python convert_hf_dataset.py --out ./datasets/sample --name ft_llm_2027_sft_sample --source hf_data/ft-llm-2027-sft-sample/data/train.jsonl

llm-jp-4.1-thinking-sft-data (a local copy or the HF repo id) is read per subset: `<name>` = subset, the selected
reasoning-effort splits of a subset are shuffled together.

    python convert_hf_dataset.py --out ./datasets/my_data --subsets llmjp_extraction_wiki_ja_v0.2 llmjp_extraction_wiki_ja_v0.3
    python convert_hf_dataset.py --out ./datasets/small --subsets flan --splits reasoning_medium --max-examples 2000
    python convert_hf_dataset.py --list                    # subsets and splits of the release
"""

import argparse
import glob
import gzip
import json
import os
import random
import sys
from collections import Counter
from datetime import datetime, timedelta

REPO = "llm-jp/llm-jp-4.1-thinking-sft-data"
SPLITS = ("reasoning_low", "reasoning_medium", "reasoning_high")


# ------------------------------------------------------------------------------------- conversion
def random_date(rng: random.Random, knowledge_cutoff: str = "2025-12") -> str:
    """A date within 5 years after the knowledge cutoff (what training used for `conversation_start_date`)."""
    start = (datetime.strptime(knowledge_cutoff, "%Y-%m").date().replace(day=1) + timedelta(days=32)).replace(day=1)
    end = start + timedelta(days=365 * 5)
    return (start + timedelta(days=rng.randint(0, (end - start).days))).strftime("%Y-%m-%d")


def _text(content) -> str:
    return content if isinstance(content, str) else content[0]["text"]


def _developer(raw: list[dict], i: int) -> tuple[list, str | None, int]:
    """-> (tools, free-text instructions, index of the first conversation message)."""
    if i >= len(raw) or raw[i]["role"] != "developer":
        return [], None, i
    tools, instructions = [], None
    content = raw[i]["content"]
    for item in content if isinstance(content, list) else [content]:
        if isinstance(item, str):
            instructions = item or instructions
        elif isinstance(item, dict):
            if "tools" in item:
                tools = [{"type": "function", "function": t} for t in item["tools"]["functions"]["tools"]]
            if item.get("instructions"):
                instructions = item["instructions"]
            elif item.get("text"):
                instructions = item["text"]
    return tools, instructions, i + 1


def _pending(messages: list[dict], *absent: str) -> bool:
    """The last message is an assistant turn that has none of the given keys yet."""
    return bool(messages) and messages[-1].get("role") == "assistant" and all(k not in messages[-1] for k in absent)


def convert_messages(raw: list[dict]) -> tuple[list[dict], str | None]:
    """harmony messages (without system/developer) -> chat messages, or (partial, reason) if unconvertible."""
    messages: list[dict] = []
    call_names: list[str] = []  # calls of the open tool-call group, answered by the following tool results in order
    results_started, result_idx = False, 0
    for m in raw:
        role, text = m["role"], _text(m["content"])
        if "<|channel|>" in text:
            return messages, "content contains raw <|channel|> tags"
        if role == "user":
            messages.append({"role": "user", "content": text})
            call_names, results_started, result_idx = [], False, 0
        elif role == "tool":
            if result_idx >= len(call_names):
                return messages, "tool result without a matching tool call"
            messages.append({"role": "tool", "name": call_names[result_idx], "content": text})
            results_started, result_idx = True, result_idx + 1
        elif role == "assistant":
            channel = m.get("channel")
            if channel == "analysis":
                messages.append({"role": "assistant", "thinking": text})
                call_names, results_started, result_idx = [], False, 0
            elif channel == "commentary":
                name = m.get("recipient", "").removeprefix("functions.")
                call = {"function": {"name": name, "arguments": text, "content_type": m.get("content_type", "<|constrain|> json")}}
                last = messages[-1] if messages else None
                if last and last.get("role") == "assistant" and "tool_calls" in last and not results_started:
                    last["tool_calls"].append(call)  # another call of the same parallel turn
                    call_names.append(name)
                else:
                    if _pending(messages, "tool_calls", "content"):
                        messages[-1]["tool_calls"] = [call]  # the call follows its reasoning
                    else:
                        messages.append({"role": "assistant", "tool_calls": [call]})
                    call_names, results_started, result_idx = [name], False, 0
            elif channel == "final":
                if _pending(messages, "content", "tool_calls"):
                    messages[-1]["content"] = text
                else:
                    messages.append({"role": "assistant", "content": text})
                call_names, results_started, result_idx = [], False, 0
            else:
                return messages, f"unknown channel: {channel}"
        else:
            return messages, f"unknown role: {role}"
        if m.get("loss") is False and messages and messages[-1]["role"] == "assistant":
            messages[-1]["loss"] = False
    if _pending(messages, "content", "tool_calls") and "thinking" in messages[-1]:
        return messages, "trailing analysis without final"
    return messages, None


def convert_row(example_id: str, messages: str | list) -> tuple[dict | None, str | None]:
    raw = json.loads(messages) if isinstance(messages, str) else messages
    if not raw or raw[0]["role"] != "system":
        return None, "no system message"
    system = raw[0]["content"][0]
    tools, instructions, start = _developer(raw, 1)
    messages, reason = convert_messages(raw[start:])
    if reason:
        return None, reason
    if instructions:
        messages = [{"role": "developer", "content": instructions}] + messages
    kwargs = {k: system[k] for k in ("model_identity", "reasoning_effort", "knowledge_cutoff") if k in system}
    kwargs["conversation_start_date"] = random_date(random.Random(example_id))
    row = {"messages": messages, "chat_template_kwargs": kwargs, "id": example_id}
    if tools:
        row["tools"] = tools
    return row, None


# ------------------------------------------------------------------------------------- I/O
def parquet_files(source: str, subset: str, splits: list[str], revision: str | None) -> list[str]:
    """Local directory (a download of the release) or the Hugging Face repo id (downloads only what is needed)."""
    if os.path.isdir(source):
        root = source
    else:
        from huggingface_hub import snapshot_download

        root = snapshot_download(source, repo_type="dataset", revision=revision,
                                 allow_patterns=[f"{subset}/{s}-*.parquet" for s in splits])
    files = sorted(f for s in splits for f in glob.glob(os.path.join(root, subset, f"{s}-*.parquet")))
    if not files:
        sys.exit(f"no parquet files for {subset} / {splits} under {root} (see --list)")
    return files


def read_rows(files: list[str]):
    """(ID, messages) of every row of .jsonl / .jsonl.gz / .parquet files."""
    for f in files:
        if f.endswith(".parquet"):
            import pyarrow.parquet as pq

            for batch in pq.ParquetFile(f).iter_batches(columns=["ID", "messages"], batch_size=4096):
                yield from zip(batch.column("ID").to_pylist(), batch.column("messages").to_pylist())
        else:
            with (gzip.open(f, "rt", encoding="utf-8") if f.endswith(".gz") else open(f, encoding="utf-8")) as fi:
                for line in fi:
                    if line.strip():
                        row = json.loads(line)
                        yield row["ID"], row["messages"]


def list_release(source: str, revision: str | None) -> None:
    if os.path.isdir(source):
        names = [os.path.relpath(f, source) for f in glob.glob(os.path.join(source, "*", "*.parquet"))]
    else:
        from huggingface_hub import HfApi

        names = [s.rfilename for s in HfApi().dataset_info(source, revision=revision).siblings]
    found: dict[str, set] = {}
    for n in names:
        if n.endswith(".parquet") and "/" in n:
            sub, f = n.split("/", 1)
            found.setdefault(sub, set()).add(f.split("-")[0])
    for sub in sorted(found):
        print(f"{sub:55s} {' '.join(s for s in SPLITS if s in found[sub])}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", nargs="+", default=[REPO],
                    help=f"local .jsonl/.jsonl.gz/.parquet file(s) (one dataset, see --name), or the HF dataset id "
                         f"(default {REPO}) / a local copy of it (per subset, see --subsets)")
    ap.add_argument("--name", help="dataset name (output file name) for local files; default: the first file's stem")
    ap.add_argument("--revision", default=None, help="HF revision (commit) to pin, recommended for reproducibility")
    ap.add_argument("--out", help="data directory = <data_dir>/<data_version>; writes <out>/tuning/train/<subset>.jsonl")
    ap.add_argument("--subsets", nargs="+", help="subset (config) names of llm-jp-4.1-thinking-sft-data, see --list")
    ap.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS, help="reasoning-effort splits to use (default: all)")
    ap.add_argument("--max-examples", type=int, default=-1, help="random sample of at most N converted examples per subset (-1: all)")
    ap.add_argument("--seed", type=int, default=0, help="seed for shuffling / sampling")
    ap.add_argument("--list", action="store_true", help="list the subsets and splits of the release and exit")
    a = ap.parse_args()
    files_mode = all(os.path.isfile(s) for s in a.source)
    if a.list:
        return list_release(a.source[0], a.revision)
    if not a.out or not (files_mode or a.subsets):
        ap.error("--out and either local --source files or --subsets are required (or --list)")
    if files_mode:
        name = a.name or os.path.basename(a.source[0]).split(".")[0]
        jobs = [(name, a.source)]
    else:
        jobs = [(sub, parquet_files(a.source[0], sub, a.splits, a.revision)) for sub in a.subsets]

    out_dir = os.path.join(a.out, "tuning", "train")
    os.makedirs(out_dir, exist_ok=True)
    for subset, files in jobs:
        rows, skipped = [], Counter()
        for ex_id, msgs in read_rows(files):
            row, reason = convert_row(ex_id, msgs)
            if row is None:
                skipped[reason] += 1
            else:
                rows.append(row)
        rng = random.Random(a.seed)
        rng.shuffle(rows)  # mixes the effort splits; the first rows become the dev split when split_dev is true
        if a.max_examples >= 0:
            rows = rows[: a.max_examples]
        path = os.path.join(out_dir, f"{subset}.jsonl")
        with open(path, "w") as fo:
            for row in rows:
                fo.write(json.dumps(row, ensure_ascii=False) + "\n")
        tools = sum("tools" in r for r in rows)
        print(f"{subset}: wrote {len(rows)} examples ({tools} with tools) -> {path}; skipped {sum(skipped.values())} "
              f"{dict(skipped) if skipped else ''}")


if __name__ == "__main__":
    main()
