"""Halo on Modal: smoke SFT runs for the Halo Competition (team Felipe + Collin).

Based on whitecircle/halo human-docs/modal.md, pinned to whitehalo / image 1.3.0.

    modal run train_halo_modal.py::smoke_h100      # cheapest check (~$3.95/GPU-hr)
    modal run train_halo_modal.py::smoke_b200      # Blackwell check (~$6.25/GPU-hr)
    modal volume ls halo-runs /checkpoints

Nothing runs locally: Modal pulls Halo's prebuilt image from ECR Public and
runs it on its GPUs. Checkpoints land on the Modal Volume `halo-runs`.
"""

from pathlib import Path

import modal

HALO_VERSION = "1.3.0"
VOLUME_PATH = "/mnt/halo"

app = modal.App("halo-smoke")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def halo_image(arch: str) -> modal.Image:
    """arch: 'hopper' for H100/H200, 'blackwell' for B200/B300."""
    return (
        modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{arch}-{HALO_VERSION}")
        .entrypoint([])  # drop the NGC entrypoint script; Modal doesn't need it
        .run_commands(
            "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' "
            f"'whitehalo=={HALO_VERSION}'"
        )
        .env(
            {
                "HALO_IN_CONTAINER": "1",  # run halo directly, never look for a Docker daemon
                "PYTHONPATH": "/workspace",
                "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "HF_HOME": f"{VOLUME_PATH}/hf",
                "HF_DATASETS_CACHE": f"{VOLUME_PATH}/hf/datasets",
                "TMPDIR": f"{VOLUME_PATH}/tmp",
                "HALO_DATA_ROOT": VOLUME_PATH,
            }
        )
    )


def _smoke(run_name: str, max_steps: int) -> int:
    """Tiny Qwen3-4B LoRA SFT on a 2k-row UltraChat slice: proves GPU, image, data, checkpoint."""
    import os

    import whitehalo as wh

    for sub in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path(VOLUME_PATH) / sub).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")

    cfg = wh.InlineConfig(
        model_name_or_path="Qwen/Qwen3-4B-Instruct-2507",
        output_dir=Path(f"{VOLUME_PATH}/checkpoints/{run_name}"),
        dataset=("HuggingFaceH4/ultrachat_200k@train_sft[:2000]",),
        extra=(
            wh.ConfigEntry(key="conversation_field", value="messages"),
            wh.ConfigEntry(key="assistant_message_template", value="<|im_start|>assistant\n"),
            wh.ConfigEntry(key="use_peft", value=True),
            wh.ConfigEntry(key="lora_r", value=64),
            wh.ConfigEntry(key="lora_alpha", value=128),
            wh.ConfigEntry(key="per_device_train_batch_size", value=4),
            wh.ConfigEntry(key="gradient_accumulation_steps", value=4),
            wh.ConfigEntry(key="learning_rate", value=1.0e-4),
            wh.ConfigEntry(key="max_steps", value=max_steps),
            wh.ConfigEntry(key="max_length", value=4096),
            wh.ConfigEntry(key="packing", value=True),
            wh.ConfigEntry(key="logging_steps", value=1),
            wh.ConfigEntry(key="save_strategy", value="steps"),
            wh.ConfigEntry(key="save_steps", value=max_steps),
            wh.ConfigEntry(key="save_only_model", value=True),
            wh.ConfigEntry(key="report_to", value="none"),
        ),
    )
    result = wh.sft(cfg)
    volume.commit()
    return result.returncode


@app.function(
    image=halo_image("hopper"),
    gpu="H100",
    volumes={VOLUME_PATH: volume},
    timeout=60 * 60,
)
def smoke_h100(max_steps: int = 30) -> int:
    return _smoke("smoke-qwen3-4b-lora-h100", max_steps)


@app.function(
    image=halo_image("blackwell"),
    gpu="B200",
    volumes={VOLUME_PATH: volume},
    timeout=60 * 60,
)
def smoke_b200(max_steps: int = 30) -> int:
    return _smoke("smoke-qwen3-4b-lora-b200", max_steps)


@app.local_entrypoint()
def main(gpu: str = "h100", max_steps: int = 30) -> None:
    fn = {"h100": smoke_h100, "b200": smoke_b200}[gpu.lower()]
    rc = fn.remote(max_steps=max_steps)
    print(f"halo smoke ({gpu}) exit code: {rc}")
    if rc != 0:
        raise SystemExit(rc)
