"""Check SFT data on a CPU before training: how examples render, which tokens are trained, how long they are.

    python check_data.py --tokenizer /path/to/hf_model --data datasets/.../train/my_data.jsonl
    python check_data.py --tokenizer ... --data ... --max-seq-length 8192 --build-cache   # also write the cache

Prints the first example with the trained part marked, the number of skipped examples (and why), token
length percentiles and how many sequences a given --max-seq-length would drop. --build-cache writes the
same cache file train_sft.py would read, so tokenization does not run on the GPU nodes.
"""

import argparse
import os
import json
from pathlib import Path

from transformers import AutoTokenizer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from sft_tokenization import _init_worker, _tokenize_line, build_cache, cache_path_for, tokenize_example


def show(tokenizer, sequence: dict) -> str:
    """Render one sequence with every trained span wrapped in [[ ]]."""
    ids, mask = sequence["input_ids"], sequence["loss_mask"]
    out, start = [], 0
    for i in range(1, len(ids) + 1):
        if i == len(ids) or mask[i] != mask[start]:
            text = tokenizer.decode(ids[start:i], skip_special_tokens=False)
            out.append(f"[[{text}]]" if mask[start] else text)
            start = i
    return "".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True, help="HF model directory of the model to be tuned")
    ap.add_argument("--data", required=True, type=Path, help="a .jsonl file in the training format")
    ap.add_argument("--chat-template-kwargs", default='{"reasoning_history": "toolloop"}',
                    help="JSON, same as chat_template_kwargs in configs/sft.yaml")
    ap.add_argument("--show-chars", type=int, default=4000, help="characters of the first example to print (0: all)")
    ap.add_argument("--max-seq-length", type=int, default=8192)
    ap.add_argument("--build-cache", action="store_true")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    kwargs = json.loads(args.chat_template_kwargs)

    with args.data.open(encoding="utf-8") as f:
        first = json.loads(next(line for line in f if line.strip()))
    sequences, reason = tokenize_example(first, tokenizer, kwargs)
    print("=" * 100)
    print("first example (trained tokens in [[ ]]):" if sequences else f"first example skipped: {reason}")
    for seq in sequences:
        text = show(tokenizer, seq)
        if len(text) > args.show_chars > 0:  # long agent trajectories: head and tail only
            half = args.show_chars // 2
            text = f"{text[:half]}\n... ({len(text) - args.show_chars} characters omitted, --show-chars 0 for all) ...\n{text[-half:]}"
        print(text)
        print("-" * 100)

    cache = cache_path_for(args.data, tokenizer, kwargs)
    if args.build_cache:
        payload = build_cache(args.data, cache, args.tokenizer, kwargs, args.workers)
    else:
        _init_worker(args.tokenizer, kwargs)
        with args.data.open(encoding="utf-8") as f:
            results = [_tokenize_line(line) for line in f if line.strip()]
        payload = {"sequences": [s for seqs, _ in results for s in seqs], "num_examples": len(results),
                   "skipped": {}}
        for _, r in results:
            if r:
                payload["skipped"][r] = payload["skipped"].get(r, 0) + 1

    lengths = sorted(len(s["input_ids"]) for s in payload["sequences"])
    trained = sum(sum(s["loss_mask"]) for s in payload["sequences"])
    print(f"examples {payload['num_examples']}  sequences {len(lengths)}  skipped {payload['skipped'] or 0}")
    if lengths:
        pct = {p: lengths[min(len(lengths) - 1, int(p / 100 * len(lengths)))] for p in (50, 90, 99)}
        too_long = sum(1 for n in lengths if n > args.max_seq_length + 1)
        print(f"tokens per sequence: p50 {pct[50]}  p90 {pct[90]}  p99 {pct[99]}  max {lengths[-1]}")
        print(f"trained tokens {trained} of {sum(lengths)} ({100 * trained / sum(lengths):.1f}%)")
        print(f"max_seq_length {args.max_seq_length}: {too_long} sequences would be dropped")
    print(f"cache {'written' if args.build_cache else 'would be'}: {cache}")


if __name__ == "__main__":
    main()
