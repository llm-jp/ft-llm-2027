"""Modal entry point for single-node LoRA and QLoRA SFT."""

import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import modal
import yaml

SOURCE_DIR = Path(__file__).resolve().parent
REMOTE_SOURCE = Path("/opt/modal-sft")
VOLUME_DIR = Path("/sft")
DEFAULT_CONFIG = SOURCE_DIR / "configs" / "modal_sft.yaml"

app = modal.App("ft-llm-2027-modal-sft")
volume = modal.Volume.from_name("ft-llm-2027-sft")
image = modal.Image.from_registry("axolotlai/axolotl:0.12.2").env(
    {"PYTHONPATH": str(REMOTE_SOURCE), "TOKENIZERS_PARALLELISM": "false"}
)
for filename in ("modal_sft_data.py", "sft_tokenization.py"):
    image = image.add_local_file(SOURCE_DIR / filename, str(REMOTE_SOURCE / filename))


def volume_file(relative_path):
    relative_path = Path(relative_path)
    volume_root = VOLUME_DIR.resolve()
    path = (volume_root / relative_path).resolve()
    if relative_path.is_absolute() or not path.is_relative_to(volume_root):
        raise ValueError(f"Data path must be relative to the Modal Volume: {relative_path}")
    if not path.is_file():
        raise FileNotFoundError(f"Upload {relative_path} to the ft-llm-2027-sft Volume")
    return path


def axolotl_runtime_config(config, prepared_dir, output_dir, has_validation):
    settings = config["axolotl"]
    runtime = {
        **settings,
        "load_in_4bit": settings["adapter"] == "qlora",
        "tokenizer_config": str(prepared_dir / "tokenizer"),
        "datasets": [{"path": str(prepared_dir / "train")}],
        "test_datasets": None,
        "val_set_size": 0,
        "eval_strategy": "no",
        "skip_prepare_dataset": True,
        "sample_packing": False,
        "output_dir": str(output_dir),
    }
    if has_validation:
        runtime["test_datasets"] = [{"path": str(prepared_dir / "validation")}]
        runtime["eval_strategy"] = "epoch"
    return runtime


@app.function(image=image, volumes={str(VOLUME_DIR): volume}, cpu=4, memory=16384, timeout=86400)
def run_sft(config_yaml, gpu_count, run_id):
    from datasets import Dataset, Features, Sequence, Value
    from modal_sft_data import iter_training_rows
    from transformers import AutoTokenizer

    config = yaml.safe_load(config_yaml)
    data_config = config["data"]
    paths = {"train": volume_file(data_config["train_file"])}
    if data_config["validation_file"]:
        paths["validation"] = volume_file(data_config["validation_file"])

    settings = config["axolotl"]
    tokenizer = AutoTokenizer.from_pretrained(
        settings["base_model"], revision=settings.get("revision_of_model")
    )
    if not tokenizer.chat_template:
        raise ValueError("The base model tokenizer must provide a chat template")
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("The tokenizer must provide a pad or EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    features = Features({
        key: Sequence(Value("int32")) for key in ("input_ids", "attention_mask", "labels")
    })
    output_dir = VOLUME_DIR / "runs" / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "config.yaml").write_text(config_yaml, encoding="utf-8")

    with TemporaryDirectory() as workdir:
        prepared_dir = Path(workdir)
        tokenizer.save_pretrained(prepared_dir / "tokenizer")
        for split, path in paths.items():
            dataset = Dataset.from_generator(
                iter_training_rows,
                gen_kwargs={
                    "path": path,
                    "tokenizer": tokenizer,
                    "chat_template_kwargs": data_config.get("chat_template_kwargs") or {},
                    "max_seq_length": settings["sequence_len"],
                },
                features=features,
                cache_dir=str(prepared_dir / "cache"),
            )
            dataset.save_to_disk(str(prepared_dir / split))

        runtime_config = prepared_dir / "axolotl.yaml"
        runtime = axolotl_runtime_config(
            config, prepared_dir, output_dir / "adapter", "validation" in paths
        )
        runtime_config.write_text(yaml.safe_dump(runtime), encoding="utf-8")
        command = [sys.executable]
        if gpu_count > 1:
            command += [
                "-m", "torch.distributed.run", "--standalone",
                f"--nproc-per-node={gpu_count}", "--module",
            ]
        else:
            command.append("-m")
        command.extend(["axolotl.cli.train", str(runtime_config)])
        subprocess.run(command, check=True)

    volume.commit()
    return str(output_dir.relative_to(VOLUME_DIR))


@app.local_entrypoint()
def main(
    gpu_type: str,
    gpu_count: int,
    config: str = str(DEFAULT_CONFIG),
    hf_secret: str = "",
):
    if gpu_count < 1 or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*", gpu_type):
        raise ValueError("Use a GPU type such as H100 or A100-80GB and a positive GPU count")

    config_yaml = Path(config).read_text(encoding="utf-8")
    settings = yaml.safe_load(config_yaml)
    if settings["axolotl"]["adapter"] not in {"lora", "qlora"}:
        raise ValueError("axolotl.adapter must be lora or qlora")
    sequence_len = settings["axolotl"]["sequence_len"]
    if type(sequence_len) is not int or sequence_len < 2:
        raise ValueError("axolotl.sequence_len must be an integer of at least 2")

    run_id = uuid4().hex
    options = {"gpu": f"{gpu_type}:{gpu_count}"}
    if hf_secret:
        options["secrets"] = [modal.Secret.from_name(hf_secret)]
    print(f"Modal Volume output: /runs/{run_id}", flush=True)
    result = run_sft.with_options(**options).remote(config_yaml, gpu_count, run_id)
    print(f"Saved adapter to /{result}/adapter")
