"""Merge a completed SFT run's LoRA adapter on Modal."""

import re
from argparse import Namespace
from pathlib import Path

import modal

VOLUME_DIR = Path("/sft")
app = modal.App("ft-llm-2027-modal-merge-lora")
volume = modal.Volume.from_name("ft-llm-2027-sft")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.8.0+cpu", index_url="https://download.pytorch.org/whl/cpu")
    .uv_pip_install(
        "transformers==4.55.2", "peft==0.17.0", "accelerate==1.10.0",
        "huggingface-hub>=0.34,<1", "PyYAML>=6,<7",
    )
    .add_local_python_source("merge_modal_lora")
)


@app.function(image=image, volumes={VOLUME_DIR: volume}, cpu=4, memory=49152, timeout=7200)
def merge_run(run_id: str, base_revision: str = "") -> str:
    from merge_modal_lora import merge

    if not re.fullmatch(r"[0-9a-f]{32}", run_id):
        raise ValueError("Pass the 32-character run ID printed by Modal SFT")

    run_dir = Path("runs") / run_id
    config = VOLUME_DIR / run_dir / "config.yaml"
    if not config.is_file():
        raise FileNotFoundError(f"Missing /{run_dir}/config.yaml on the Modal Volume")

    output = run_dir / "merged"
    merge(Namespace(
        adapter_dir=VOLUME_DIR / run_dir / "adapter",
        config=config,
        output_dir=VOLUME_DIR / output,
        base_revision=base_revision,
        device="cpu",
        dtype="bfloat16",
    ))
    volume.commit()
    return f"/{output}"


@app.local_entrypoint()
def main(run_id: str, base_revision: str = "", hf_secret: str = ""):
    merge_function = merge_run
    if hf_secret:
        merge_function = merge_run.with_options(secrets=[modal.Secret.from_name(hf_secret)])
    output = merge_function.remote(run_id, base_revision)
    print(f"Merged model saved to {output} on the ft-llm-2027-sft Volume")
