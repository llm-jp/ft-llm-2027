"""SFT data: chat-template tokenization, a content-addressed token cache, and whole-example packing.

Data format (one JSON object per line, OpenAI-style ``messages``):

    {"messages": [
        {"role": "system", "content": "..."},                       # optional
        {"role": "user", "content": "..."},
        {"role": "assistant", "thinking": "...", "content": "..."}, # thinking optional
        ...],
     "tools": [...],                                                # optional (function calling)
     "chat_template_kwargs": {...}}                                 # optional, per example

Assistant turns may also carry ``tool_calls`` and be followed by ``{"role": "tool", ...}`` messages.
Set ``"loss": false`` on an assistant message to keep it as context without training on it.

Tokenization uses the model's own chat template (``tokenizer.apply_chat_template``), so training renders
exactly what ``vllm.LLM.chat`` renders at inference. Each trained assistant turn becomes one example: the
loss covers the tokens between the prompt rendered with ``add_generation_prompt=True`` and the prompt +
that turn. Consecutive examples are merged into one sequence when the earlier one is an exact token
prefix of the later one (e.g. the steps of one tool-calling loop), so shared context is not repeated.
"""

import pickle
import random
import time
from pathlib import Path
from typing import Callable, Optional

import torch
from megatron.core import parallel_state
from nemo.collections.nlp.data.language_modeling.megatron.megatron_batch_samplers import (
    MegatronPretrainingBatchSampler,
    MegatronPretrainingRandomBatchSampler,
)
from nemo.core.classes import Dataset
from nemo.utils import logging
from nemo.utils.get_rank import is_global_rank_zero
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizerBase

from sft_tokenization import build_cache, cache_path_for


def load_or_build_cache(
    data_path: Path, tokenizer: PreTrainedTokenizerBase, tokenizer_path: str, chat_template_kwargs: dict,
    num_workers: int, wait_seconds: int = 6 * 3600,
) -> dict:
    cache_path = cache_path_for(data_path, tokenizer, chat_template_kwargs)
    if not cache_path.exists():
        if is_global_rank_zero():
            logging.info(f"Tokenizing {data_path} -> {cache_path.name} ({num_workers} workers)")
            build_cache(data_path, cache_path, tokenizer_path, chat_template_kwargs, num_workers)
        else:
            deadline = time.time() + wait_seconds
            while not cache_path.exists():
                if time.time() > deadline:
                    raise TimeoutError(f"rank 0 did not finish {cache_path}")
                time.sleep(10)
    with cache_path.open("rb") as f:
        return pickle.load(f)


# ----------------------------------------------------------------------------------- datasets
def load_sft_datasets(
    cfg: DictConfig, tokenizer: PreTrainedTokenizerBase, tokenizer_path: str
) -> tuple[list[dict], list[dict]]:
    chat_template_kwargs = OmegaConf.to_container(cfg.chat_template_kwargs, resolve=True) or {}
    num_workers = int(cfg.get("tokenize_workers", 32))
    summary: dict[str, dict] = {}
    train_all: list[dict] = []
    dev_all: list[dict] = []
    for data_name, info in cfg.datasets.items():
        if info.max_train_samples == 0:
            continue
        data_path = Path(f"{cfg.data_dir}/{cfg.data_version}/tuning/train/{data_name}.jsonl")
        if not data_path.exists():
            raise FileNotFoundError(f"{data_path} does not exist.")
        payload = load_or_build_cache(data_path, tokenizer, tokenizer_path, chat_template_kwargs, num_workers)
        sequences = payload["sequences"]

        n_dev = min(cfg.max_dev_samples, int(len(sequences) * cfg.max_dev_ratio)) if info.split_dev else 0
        n_train = len(sequences) - n_dev if info.max_train_samples == -1 else info.max_train_samples
        train = sequences[n_dev : n_dev + n_train] * info.upsampling_factor
        dev = sequences[:n_dev]
        train_all.extend(train)
        dev_all.extend(dev)
        summary[data_name] = {
            "examples": payload["num_examples"], "skipped": payload["skipped"], "sequences": len(sequences),
            "train": len(train), "dev": len(dev), "upsampling_factor": info.upsampling_factor,
        }

    if is_global_rank_zero():
        logging.info("------------------------------ dataset summary")
        for name, s in summary.items():
            logging.info(f"{name}: {s}")
        logging.info(f"Total sequences: train {len(train_all)} / dev {len(dev_all)}")
    return train_all, dev_all


class SFTModelDataset(Dataset):
    """Packs whole sequences into windows of ``max_seq_length + 1`` tokens (input + shifted label).

    A sequence never crosses a window boundary, so every trained token sees its full prompt. The rest of
    a window is padding with loss 0. Sequences longer than a window are dropped and counted. Attention is
    plain causal over the window (sequences in one window can attend to earlier ones; position ids run
    0..max_seq_length-1), as in last year's script.
    """

    def __init__(self, sequences: list[dict], pad_id: int, max_seq_length: int, seed: int = 0, name: str = ""):
        self.max_seq_length = max_seq_length
        window = max_seq_length + 1
        order = list(range(len(sequences)))
        random.Random(seed).shuffle(order)  # mix datasets inside windows

        self.windows: list[tuple[list[int], list[int]]] = []
        ids: list[int] = []
        mask: list[int] = []
        dropped = 0
        for i in order:
            seq = sequences[i]
            if len(seq["input_ids"]) > window:
                dropped += 1
                continue
            if len(ids) + len(seq["input_ids"]) > window:
                self._close(ids, mask, pad_id, window)
                ids, mask = [], []
            ids += seq["input_ids"]
            mask += seq["loss_mask"]
        if ids:
            self._close(ids, mask, pad_id, window)

        if is_global_rank_zero():
            used = sum(sum(1 for t in m if t) for _, m in self.windows)
            logging.info(
                f"[{name}] {len(sequences)} sequences -> {len(self.windows)} windows of {window} tokens; "
                f"{dropped} longer than a window dropped; {used} trained tokens"
            )
            if dropped > 0.01 * max(1, len(sequences)):
                logging.warning(f"[{name}] {dropped} sequences dropped: raise model.max_seq_length")

    def _close(self, ids: list[int], mask: list[int], pad_id: int, window: int) -> None:
        if any(mask):
            pad = window - len(ids)
            self.windows.append((ids + [pad_id] * pad, mask + [0] * pad))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> dict:
        ids, mask = self.windows[idx]
        return {"input_ids": ids, "loss_mask": mask}

    def collate_fn(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        ids = torch.LongTensor([item["input_ids"] for item in batch])
        mask = torch.LongTensor([item["loss_mask"] for item in batch])
        return {
            "tokens": ids[:, :-1],
            "labels": ids[:, 1:],
            "loss_mask": mask[:, 1:],
            "position_ids": torch.arange(self.max_seq_length).unsqueeze(0).repeat(len(batch), 1),
            "attention_mask": None,  # causal attention inside the fused kernel; no L x L mask tensor
        }


def create_sft_dataloader(
    dataset: Dataset,
    consumed_samples: int,
    micro_batch_size: int,
    global_batch_size: int,
    collate_fn: Optional[Callable] = None,
    seed: Optional[int] = None,
) -> DataLoader:
    common = {
        "total_samples": len(dataset),
        "consumed_samples": consumed_samples,
        "micro_batch_size": micro_batch_size,
        "global_batch_size": global_batch_size,
        "data_parallel_rank": parallel_state.get_data_parallel_rank(),
        "data_parallel_size": parallel_state.get_data_parallel_world_size(),
        "drop_last": True,
        "pad_samples_to_global_batch_size": False,
    }
    if seed is not None and seed >= 0:
        sampler = MegatronPretrainingRandomBatchSampler(**common, seed=seed)
    else:
        sampler = MegatronPretrainingBatchSampler(**common)
    return DataLoader(dataset, batch_sampler=sampler, num_workers=0, pin_memory=True, collate_fn=collate_fn)
