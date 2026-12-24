"""Decibel-30B-A3B (Decagon), through the loader and prompt helper the model ships with (INFERENCE.md).

Decagon quotes lower latencies from a faster runtime that it has not released.
"""

import io
import json
import sys
from pathlib import Path

import modal

from .common import GPU, app, ask_served, measure, options, serve

WEIGHTS = {"30B-A3B": ("decagon-ai/Decibel-30B-A3B-v0", "297fd7ec42fc98f6a480e2348e3f002f86ad409b", "decibel")}
# The model's requirements.txt, on the Python version its guide names.
image = modal.Image.debian_slim(python_version="3.11").apt_install("libsndfile1").uv_pip_install(
    "torch==2.8.0", "torchvision==0.23.0", "transformers==4.57.5", "accelerate==1.10.1", "safetensors==0.6.2",
    "librosa==0.11.0", "soundfile==0.13.1", "numpy==2.2.6", "scipy==1.15.3", "pillow==11.3.0", "huggingface_hub==0.36.0",
    extra_options="--exclude-newer 2026-12-21")
MAX_TOKENS = 8192  # the longest prompt it was trained on


@app.function(image=image, name="decibel", **GPU)
def run(variant, requests, tries, timed):
    import soundfile as sf
    import torch
    sys.path.insert(0, "/w/decibel")
    from decision_adapter import install_decision_head, prompt_text
    from load_model import load_model
    config = json.loads(Path("/w/decibel/decision_config.json").read_text())
    letters, token_ids = config["labels"], config["token_ids"]
    model, processor = load_model("/w/decibel", device="cuda:0", verify_files=False)

    def answer(req):
        labels, texts = options(req["question"])
        n, content, audio = len(labels), [], {}
        if req["audio"]:
            wave, rate = sf.read(io.BytesIO(req["audio"]), dtype="float32")
            content, audio = [{"type": "audio"}], {"audio": [wave], "sampling_rate": rate}
        prompt = prompt_text({"input": {"instruction": req["question"]["instructions"], "context": req["state"], "options": [{"text": t} for t in texts]}}, letters[:n])
        text = processor.apply_chat_template([{"role": "user", "content": content + [{"type": "text", "text": prompt}]}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        inputs = {k: v.to("cuda:0") for k, v in processor(text=text, return_tensors="pt", padding=False, truncation=False, **audio).items()
                  if isinstance(v, torch.Tensor) and v.numel()}
        size = inputs["input_ids"].shape[-1]
        if size > MAX_TOKENS:
            raise ValueError(f"the prompt is {size} tokens and the model takes {MAX_TOKENS}")
        install_decision_head(model, token_ids[:n])
        model.rope_deltas = None
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            logits = model(**inputs, use_cache=False, return_dict=True).logits[0, -1].float()
        return dict(zip(labels, logits.softmax(-1).tolist(), strict=True)), size

    serve(answer)
    return measure(ask_served, requests, tries, timed, served_by="load_model.py")
