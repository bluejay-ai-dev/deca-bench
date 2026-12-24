"""Clef-Omni (Cloudflare), through systemone() in the model's own joint_schema_model.py, as its card shows."""

import base64
import sys

from .common import GPU, app, ask_served, measure, serve, slim

WEIGHTS = {"30B-A3B": ("Cloudflare/clef-omni", "189097bdeaaaea246bd876310d4ae30f9a50415a", "clef-omni")}
# The torch and transformers versions the card was tested with.
image = slim.uv_pip_install("torch==2.11.0", "torchvision", "transformers==5.10.2", "accelerate", "safetensors", "pillow", "av", "numpy", "huggingface_hub",
                            extra_options="--exclude-newer 2026-12-21")


@app.function(image=image, name="clef-omni", **GPU)
def run(variant, requests, tries, timed):
    sys.path.insert(0, "/w/clef-omni")
    from joint_schema_model import load_release_model, systemone
    model, processor = load_release_model("/w/clef-omni", device="cuda")

    def answer(req):
        body = {"model": "clef-omni", "state": req["state"], "questions": {"q": req["question"]}}
        if req["audio"]:
            body["audio"] = ["data:audio/wav;base64," + base64.b64encode(req["audio"]).decode()]
        out = systemone(model, processor, body)
        a = out["answers"]["q"]
        return {"yes": a["noul"], "no": 1 - a["noul"]} if a["type"] == "noul" else a["probabilities"], out["usage"]["input_tokens"]

    serve(answer)
    return measure(ask_served, requests, tries, timed, served_by="joint_schema_model.py")
