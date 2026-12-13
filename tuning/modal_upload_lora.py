"""Upload a merged model directly from the Modal Volume to the Hub."""

import re
from argparse import Namespace
from pathlib import Path

import modal

VOLUME_DIR = Path("/sft")
app = modal.App("ft-llm-2027-modal-upload-lora")
volume = modal.Volume.from_name("ft-llm-2027-sft").with_mount_options(read_only=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("huggingface-hub>=0.34,<1")
    .add_local_python_source("merge_modal_lora")
)


@app.function(image=image, volumes={VOLUME_DIR: volume}, cpu=2, memory=4096, timeout=14400)
def upload_run(run_id: str, organization: str, repo_name: str, public: bool = False) -> str:
    from merge_modal_lora import upload

    if not re.fullmatch(r"[0-9a-f]{32}", run_id):
        raise ValueError("Pass the 32-character run ID printed by Modal SFT")

    model_dir = VOLUME_DIR / "runs" / run_id / "merged"
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Missing {model_dir.relative_to(VOLUME_DIR)} on the Modal Volume. Run the merge first.")

    return upload(Namespace(
        model_dir=model_dir,
        organization=organization,
        repo_name=repo_name,
        public=public,
    ))


@app.local_entrypoint()
def main(run_id: str, organization: str, repo_name: str, hf_secret: str, public: bool = False):
    secret = modal.Secret.from_name(hf_secret, required_keys=["HF_TOKEN"])
    url = upload_run.with_options(secrets=[secret]).remote(run_id, organization, repo_name, public)
    print(url)
