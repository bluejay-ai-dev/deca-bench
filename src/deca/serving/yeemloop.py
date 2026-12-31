"""YeemLoop looped decision adapters on Dialog-DCN-1-30B-A3B and DuplexJev-27B."""

import sys
from pathlib import Path

import modal

from .common import GPU, app, ask_served, measure, serve, weights

WEIGHTS = {
    "30B-A3B": (
        "nayeemrahman13/YeemLoop-Dialog-DCN-30B",
        "b46d28c122cce20c78630112ff6e38d0583d76c7",
        "yeemloop/30B-A3B",
    ),
    "DuplexJev-27B": (
        "nayeemrahman13/YeemLoop-DuplexJev-27B",
        "a3f7ef24d80810cec1b9218170046c745e7e725a",
        "yeemloop/DuplexJev-27B",
    ),
}
BASES = {
    "30B-A3B": (
        "PolyAI/Dialog-DCN-1-30B-A3B",
        "8aedfdd55304aa4915ed6fdc6633183274bf004e",
        "yeemloop/base-dialog-dcn-30b",
    ),
    # Reuses Bluejay's existing /w/duplexjev cache when already downloaded.
    "DuplexJev-27B": (
        "adventists-ai/DuplexJev-27B",
        "6ab434d9ec7708280ff7b0ca1d4212201686f962",
        "duplexjev",
    ),
}
DUPLEXJEV_GIT_SHA = "0317460742c343150b8d3d9f0531eaa85463e623"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libsndfile1", "git")
    .uv_pip_install(
        "torch==2.13.0",
        "torchvision",
        "transformers==5.27.1",
        "accelerate",
        "safetensors",
        "soundfile",
        "librosa",
        "numpy",
        "pillow",
        "huggingface_hub",
        "scipy",
        "peft",
        "einops",
        "flash-linear-attention==0.6.2",
    )
    .run_commands(
        f"pip install --no-deps git+https://github.com/adventists-ai/duplexjev.git@{DUPLEXJEV_GIT_SHA}"
    )
)


@app.function(image=image, name="yeemloop", **GPU)
def run(variant, requests, tries, timed):
    from huggingface_hub import snapshot_download

    _, _, adapter_folder = WEIGHTS[variant]
    base_repo, base_rev, base_folder = BASES[variant]
    adapter_dir = f"/w/{adapter_folder}"
    base_dir = f"/w/{base_folder}"

    if not (Path(base_dir) / "config.json").exists():
        snapshot_download(base_repo, revision=base_rev, local_dir=base_dir)
        weights.commit()

    sys.path.insert(0, adapter_dir)
    import load_yeemloop

    _, answer = load_yeemloop.load_model(adapter_dir, base_dir)
    serve(answer)
    return measure(
        ask_served,
        requests,
        tries,
        timed,
        served_by=f"yeemloop-{variant.lower()}",
    )
