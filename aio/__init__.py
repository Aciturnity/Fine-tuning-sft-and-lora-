import unsloth
import os
import subprocess
from pathlib import Path
from transformers import TRANSFORMERS_CACHE
from huggingface_hub import login, snapshot_download, HfFolder

os.environ["TORCH_DYNAMO_DISABLE"] = "0"
os.environ["UNSLOTH_FULLGRAPH"] = "1"
os.environ["UNSLOTH_COMPILE_MAXIMUM"] = "0"
os.environ["UNSLOTH_DISABLE_AUTO_UPDATES"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["VLLM_DISABLE_COMPILE_CACHE"] = "0"
#os.environ["VLLM_LOGGING_LEVEL"] = "DEBUG"


def hf_get_or_download(
    repo_id: str,
    repo_type: str = "model",
    force_download: bool = False,
    rename: str = None,
) -> None:
    # download model to ~/.cache/huggingface/hub
    if rename is None:
        rename = repo_id.split("/")[-1]

    env = "MODEL-{}".format(rename.upper())
    print("{} --> Using default HF cache directory".format(env))

    token = HfFolder.get_token()
    if not token:
        login(token=os.environ["HF_TOKEN"])

    model_cache = '/{}s--{}/snapshots'.format(repo_type, repo_id.replace('/', '--'))
    repo_default_cache = TRANSFORMERS_CACHE + model_cache

    if force_download:
        subprocess.run(['rm', '-rf', repo_default_cache])

    local_files_only = False
    if Path(repo_default_cache).exists():
        local_files_only = True

    local_dir = snapshot_download(repo_id=repo_id, repo_type=repo_type, local_files_only=local_files_only)

    return local_dir
