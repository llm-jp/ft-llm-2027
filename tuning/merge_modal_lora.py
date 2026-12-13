"""Merge a Modal SFT LoRA adapter and upload the resulting model to the Hub."""

import argparse
import json
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory


BASE_ASSETS = (
    "tokenizer*", "special_tokens_map.json", "added_tokens.json", "*.model",
    "vocab.*", "merges.txt", "chat_template.jinja", "chat_templates/*.jinja",
    "generation_config.json", "*.py", "LICENSE*", "NOTICE*",
)


def merge(args):
    import torch
    import yaml
    from huggingface_hub import ModelCard, snapshot_download
    from peft import PeftConfig, PeftModel
    from transformers import AutoModelForCausalLM

    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if not (args.adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {args.adapter_dir}")

    training = yaml.safe_load(args.config.read_text(encoding="utf-8"))["axolotl"]
    base_model = training["base_model"]
    adapter = PeftConfig.from_pretrained(args.adapter_dir)
    if adapter.peft_type != "LORA":
        raise ValueError(f"Expected a LoRA adapter, got {adapter.peft_type}")
    if adapter.base_model_name_or_path != base_model:
        raise ValueError(
            f"Adapter base {adapter.base_model_name_or_path!r} differs from {base_model!r} in {args.config}"
        )
    revision = args.base_revision or training.get("revision_of_model") or adapter.revision
    assets = Path(base_model)
    if not assets.is_dir():
        assets = Path(snapshot_download(
            base_model, revision=revision, allow_patterns=[*BASE_ASSETS, "README.md"]
        ))
        revision = assets.name  # Load weights from the same Hub commit as the tokenizer.

    if not (assets / "tokenizer_config.json").is_file():
        raise FileNotFoundError(f"Missing tokenizer_config.json for {base_model}")

    print(f"Loading {base_model} ({revision or 'local'}) on {args.device}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        revision=revision,
        torch_dtype=getattr(torch, args.dtype),
        device_map={"": args.device},
        use_safetensors=True,
    )
    if getattr(model, "is_quantized", False):
        raise ValueError("Use the unquantized base checkpoint to merge the adapter")
    model = PeftModel.from_pretrained(model, args.adapter_dir)
    model = model.merge_and_unload(progressbar=True, safe_merge=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        merged = Path(staging) / "model"
        model.save_pretrained(merged, safe_serialization=True, max_shard_size="5GB")
        for pattern in BASE_ASSETS:
            for source in assets.glob(pattern):
                if source.is_file():
                    target = merged / source.relative_to(assets)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    copy2(source, target)

        metadata = {"library_name": "transformers", "pipeline_tag": "text-generation"}
        if not Path(base_model).is_dir():
            metadata.update(base_model=base_model, base_model_relation="finetune")
        upstream_card = assets / "README.md"
        if upstream_card.is_file():
            license_name = ModelCard.load(upstream_card).data.license
            if license_name:
                metadata["license"] = license_name
        header = yaml.safe_dump(metadata, sort_keys=False)
        (merged / "README.md").write_text(
            f"---\n{header}---\n\n# Merged LoRA model\n\n"
            f"LoRA adapter merged into `{base_model}` (revision `{revision or 'local'}`).\n",
            encoding="utf-8",
        )
        merged.rename(output)
    print(f"Saved merged model to {output}")


def upload(args) -> str:
    from huggingface_hub import HfApi
    from huggingface_hub.utils import validate_repo_id

    if "/" in args.organization or "/" in args.repo_name:
        raise ValueError("Pass the organization and repository name separately")
    repo_id = f"{args.organization}/{args.repo_name}"
    validate_repo_id(repo_id)

    model_dir = args.model_dir.resolve()
    required = {"config.json", "tokenizer_config.json", "README.md"}
    index = model_dir / "model.safetensors.index.json"
    if index.is_file():
        required.add(index.name)
        required.update(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
    else:
        required.add("model.safetensors")
    missing = sorted(name for name in required if not (model_dir / name).is_file())
    if missing or (model_dir / "adapter_config.json").exists():
        raise ValueError(f"Expected a complete merged model directory: {model_dir}; missing: {missing}")

    api = HfApi(token=True)
    repo = api.create_repo(repo_id, repo_type="model", private=not args.public, exist_ok=True)
    info = api.model_info(repo_id)
    if info.private != (not args.public):
        raise ValueError(f"Visibility of {repo_id} does not match the requested visibility")
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=model_dir,
        parent_commit=info.sha,
        commit_message="Upload merged LoRA model",
    )
    return str(repo)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)

    merge_parser = commands.add_parser("merge", help="Save a merged model locally")
    merge_parser.add_argument("--adapter-dir", type=Path, required=True)
    merge_parser.add_argument("--config", type=Path, required=True, help="Config saved by the Modal run")
    merge_parser.add_argument("--base-revision", help="Override the base model revision in the saved config")
    merge_parser.add_argument("--output-dir", type=Path, required=True)
    merge_parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    merge_parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu or cuda:0")
    merge_parser.set_defaults(command=merge)

    upload_parser = commands.add_parser("upload", help="Upload the merged model to a Hub organization")
    upload_parser.add_argument("--model-dir", type=Path, required=True)
    upload_parser.add_argument("--organization", required=True)
    upload_parser.add_argument("--repo-name", required=True)
    upload_parser.add_argument("--public", action="store_true", help="Use a public model repository")
    upload_parser.set_defaults(command=upload)

    args = parser.parse_args()
    result = args.command(args)
    if result is not None:
        print(result)


if __name__ == "__main__":
    main()
