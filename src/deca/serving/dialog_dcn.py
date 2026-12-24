"""Dialog-DCN-1 (PolyAI), on PolyAI's own vLLM server with the 4-bit weights it recommends."""

import base64
import sys

import modal

from ..shapes import as_polyai_messages
from .common import GPU, LOCAL, app, measure, options, post_json, start_server

WEIGHTS = {"30B-A3B-W4A16": ("PolyAI/Dialog-DCN-1-30B-A3B-W4A16", "6596f425241a3f5e6a2eff502905d1413bdd2169", "polyai/30B-A3B-W4A16"),
           "7B-W4A16": ("PolyAI/Dialog-DCN-1-7B-W4A16", "25e91de99be193d04ddb28eda43f84f7b8ffabc9", "polyai/7B-W4A16")}
SERVER_COMMIT = "8ddbe262661352a960d804e97622bae68aba41e8"
image = (
    modal.Image.from_registry("vllm/vllm-openai:v0.34.0@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484").entrypoint([])
    .apt_install("git")
    .run_commands(
        "ln -s $(command -v python3) /usr/local/bin/python",  # Modal's installer looks for `python`
        f"git clone https://github.com/PolyAI-LDN/dialog-dcn-1 /dcn && cd /dcn && git checkout {SERVER_COMMIT}",
        # The model was trained on text-only decisions too, but this code refuses a request with no audio. Dropping that check lets them run.
        "cd /dcn/dialog_dcn && sed -i 's/ or n_audio == 0:/:/' prompt.py && ! grep -q 'n_audio == 0' prompt.py")
    .uv_pip_install("/dcn[server]", "transformers==5.22.2", extra_options="--exclude-newer 2026-12-21")
    # Compile vLLM's B200 attention kernel here instead of on the GPU. Loading it needs a GPU, so check that the file exists.
    .env({"FLASHINFER_CUDA_ARCH_LIST": "10.0a"})
    .run_commands("python3 -c 'from flashinfer.prefill import get_trtllm_gen_fmha_module as build; build()'; "
                  "ls /root/.cache/flashinfer/*/*/cached_ops/fmha_gen/fmha_gen.so"))
# PolyAI's server with its defaults, plus /reset: it caches prompts and audio, so a repeated question would look several times faster.
SERVER = """
import sys, uvicorn
from dialog_dcn.engine import Engine
from dialog_dcn.server import create_app
engine = Engine(sys.argv[1])
app = create_app(engine)

@app.post("/reset")
def reset():
    e = engine.llm.llm_engine
    e.reset_mm_cache()
    e.reset_encoder_cache()
    assert e.reset_prefix_cache()

uvicorn.run(app, host="0.0.0.0", port=8000)
"""


def ask(url, req):
    q = req["question"]
    labels, texts = options(q)
    if q["type"] == "noul":
        texts = ["Yes.", "No."]  # the wording PolyAI asks for
    messages = as_polyai_messages(req["state"])
    if req["audio"]:
        messages.append({"role": "user", "audio": base64.b64encode(req["audio"]).decode()})
    out, ms = post_json(url + "/v1/ask", {"messages": messages, "questions": [{"id": "q", "text": q["instructions"], "options": texts}]})
    probs = out["answers"][0]["probs"]
    return {label: probs[text] for label, text in zip(labels, texts)}, ms, None


@app.function(image=image, name="dialog-dcn", **GPU)
def run(variant, requests, tries, timed):
    server = start_server([sys.executable, "-c", SERVER, f"/w/polyai/{variant}"], ready="/openapi.json")
    out = measure(ask, requests, tries, timed, reset=lambda: post_json(LOCAL + "/reset", {}), served_by=f"dialog-dcn-1@{SERVER_COMMIT[:7]}")
    server.terminate()
    return out
