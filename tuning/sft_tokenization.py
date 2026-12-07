"""Tokenization and token cache for SFT (no NeMo dependency, so check_data.py runs on any CPU).

See sft_dataset.py for the data format."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
from multiprocessing import Pool
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

# Bump when the tokenization logic changes: old caches are then ignored instead of silently reused.
TOKENIZATION_VERSION = "chat-template-v1"


# ----------------------------------------------------------------------------------- tokenization
def _is_trained_turn(message: dict) -> bool:
    return (
        message.get("role") == "assistant"
        and ("content" in message or "tool_calls" in message)
        and message.get("loss", True) is not False
    )


def _clean(message: dict) -> dict:
    return {k: v for k, v in message.items() if k != "loss"}


def merge_prefix_examples(examples: list[dict]) -> list[dict]:
    """Fold example k into k+1 when k's tokens are an exact prefix of k+1's (lossless: every target keeps
    exactly the context it had)."""
    merged: list[dict] = []
    for example in examples:
        if merged:
            prev = merged[-1]
            n = len(prev["input_ids"])
            ids, mask = example["input_ids"], example["loss_mask"]
            if len(ids) > n and ids[:n] == prev["input_ids"] and not any(mask[:n]):
                merged[-1] = {"input_ids": ids, "loss_mask": prev["loss_mask"] + mask[n:]}
                continue
        merged.append(example)
    return merged


def tokenize_example(
    example: dict, tokenizer: PreTrainedTokenizerBase, chat_template_kwargs: dict
) -> tuple[list[dict], Optional[str]]:
    """-> (token sequences, reason the example was skipped or None)."""
    messages = [_clean(m) for m in example["messages"]]
    kwargs = {**chat_template_kwargs, **example.get("chat_template_kwargs", {})}
    if example.get("tools"):
        kwargs["tools"] = example["tools"]

    targets = [i for i, m in enumerate(example["messages"]) if _is_trained_turn(m)]
    if not targets:
        return [], "no trained assistant turn"

    sequences: list[dict] = []
    for i in targets:
        full = tokenizer.apply_chat_template(messages[: i + 1], tokenize=True, **kwargs)
        prompt = tokenizer.apply_chat_template(messages[:i], tokenize=True, add_generation_prompt=True, **kwargs)
        if full[: len(prompt)] != prompt:
            return [], "prompt render is not a prefix of the full render"
        sequences.append({"input_ids": full, "loss_mask": [0] * len(prompt) + [1] * (len(full) - len(prompt))})
    return merge_prefix_examples(sequences), None


_WORKER: dict = {}


def _init_worker(tokenizer_path: str, chat_template_kwargs: dict) -> None:
    from transformers import AutoTokenizer

    _WORKER["tokenizer"] = AutoTokenizer.from_pretrained(tokenizer_path)
    _WORKER["kwargs"] = chat_template_kwargs


def _tokenize_line(line: str) -> tuple[list[dict], Optional[str]]:
    try:
        return tokenize_example(json.loads(line), _WORKER["tokenizer"], _WORKER["kwargs"])
    except Exception as e:  # noqa: BLE001 -- one bad example must not stop the run
        return [], f"error: {type(e).__name__}: {str(e)[:200]}"


# ----------------------------------------------------------------------------------- cache
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cache_path_for(data_path: Path, tokenizer: PreTrainedTokenizerBase, chat_template_kwargs: dict) -> Path:
    """The cache name depends on everything that changes the tokens: the data file's content, the tokenizer
    vocabulary, the chat template, the template kwargs and the tokenization code version."""
    h = hashlib.sha256()
    for part in (
        TOKENIZATION_VERSION,
        _sha256_file(data_path),
        json.dumps(tokenizer.get_vocab(), sort_keys=True, ensure_ascii=False),
        str(tokenizer.chat_template),
        json.dumps(chat_template_kwargs, sort_keys=True, ensure_ascii=False),
    ):
        h.update(part.encode("utf-8"))
        h.update(b"\0")
    return data_path.with_name(f"{data_path.stem}.{h.hexdigest()[:16]}.tokens.pkl")


def build_cache(
    data_path: Path, cache_path: Path, tokenizer_path: str, chat_template_kwargs: dict, num_workers: int
) -> dict:
    with data_path.open(encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]
    with Pool(num_workers, initializer=_init_worker, initargs=(tokenizer_path, chat_template_kwargs)) as pool:
        results = pool.map(_tokenize_line, lines, chunksize=64)

    sequences: list[dict] = []
    skipped: dict[str, int] = {}
    for seqs, reason in results:
        if reason is not None:
            skipped[reason] = skipped.get(reason, 0) + 1
        sequences.extend(seqs)
    payload = {"sequences": sequences, "num_examples": len(lines), "skipped": skipped}
    tmp = cache_path.with_suffix(f".tmp{os.getpid()}")
    with tmp.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, cache_path)  # atomic: other ranks never see a half-written cache
    return payload
