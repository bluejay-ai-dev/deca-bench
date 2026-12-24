"""Nemotron 3.5 Decision 8B (NVIDIA), in the vLLM container and with the launch command on its model cards."""

import modal

from .common import GPU, app, measure, post_json, reset_vllm, start_server

WEIGHTS = {"BF16": ("nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16", "cb83b363e8cbef0b2345a5f656eee0c5fc820146", "nemotron/BF16"),
           "NVFP4": ("nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4", "c6b695cf42f0130b159163e580d1af765c9fd804", "nemotron/NVFP4")}
image = modal.Image.from_registry("vllm/vllm-openai:nemotron-3.5-decision-8b@sha256:63551efc48aedc623bfc6e9fbb99a5d6a4db385aed8e50b10a5f425b5af51979",
                                  add_python="3.12").entrypoint([])


def ask(url, req):
    out, ms = post_json(url + "/v1/systemone", {"model": "m", "state": req["state"], "questions": {"q": req["question"]}})
    return out["answers"]["q"]["probabilities"], ms, out.get("usage", {}).get("input_tokens")


@app.function(image=image, name="nemotron", **GPU)
def run(variant, requests, tries, timed):
    server = start_server(["vllm", "serve", f"/w/nemotron/{variant}", "--served-model-name", "m", "--host", "0.0.0.0", "--port", "8000",
                           *(["--dtype", "bfloat16"] if variant == "BF16" else []), "--max-model-len", "32768", "--max-num-batched-tokens", "32768"],
                          env={"VLLM_SERVER_DEV_MODE": "1"})
    out = measure(ask, requests, tries, timed, reset=reset_vllm, served_by="NVIDIA's vLLM container")
    server.terminate()
    return out
