"""Prepare open-ended chat examples for causal-LM adapter training."""

import json
from collections import Counter
from pathlib import Path

from sft_tokenization import tokenize_example

IGNORE_INDEX = -100


def iter_training_rows(path, tokenizer, chat_template_kwargs, max_seq_length):
    """Render a JSONL file, keeping each complete prompt with its target tokens."""
    skipped = Counter()
    kept = 0
    path = Path(path)
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                sequences, reason = tokenize_example(
                    json.loads(line), tokenizer, chat_template_kwargs
                )
            except Exception as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            if reason:
                skipped[reason] += 1
            for sequence in sequences:
                ids = sequence["input_ids"]
                mask = sequence["loss_mask"]
                if len(ids) > max_seq_length:
                    skipped["sequence exceeds max_seq_length"] += 1
                    continue
                # AutoModelForCausalLM shifts labels internally and drops position zero.
                if not any(mask[1:]):
                    skipped["no trainable tokens after label shift"] += 1
                    continue
                kept += 1
                yield {
                    "input_ids": ids,
                    "attention_mask": [1] * len(ids),
                    "labels": [IGNORE_INDEX] + [
                        token if train else IGNORE_INDEX
                        for token, train in zip(ids[1:], mask[1:])
                    ],
                }
    print(f"{path}: kept {kept} sequences, skipped {dict(skipped)}", flush=True)
    if kept == 0:
        raise ValueError(f"{path}: no trainable sequences (skipped: {dict(skipped)})")
