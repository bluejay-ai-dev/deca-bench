"""d1-Omni-2B (Liquid AI), through the model's own system_one() in Transformers, compiled as in the card's speed table."""

import io

from .common import GPU, app, ask_served, measure, serve, slim

WEIGHTS = {"2B": ("LiquidAI/d1-Omni-2B", "a0b7ef8eb06a45718a171cf08ac774a5d34432b8", "d1-omni-2b")}
image = slim.uv_pip_install("transformers==5.23.0", "torch==2.15.0", "torchvision==0.29.2", "soundfile==0.14.0", "pillow==13.0.0", "huggingface_hub==2.8.0")


@app.function(image=image, name="d1-omni", **GPU)
def run(variant, requests, tries, timed):
    import soundfile as sf
    import torch
    from transformers import AutoModel
    model = AutoModel.from_pretrained("/w/d1-omni-2b", trust_remote_code=True, dtype=torch.bfloat16).to("cuda")
    model.compile()

    def shape(req):
        media = None
        if req["audio"]:
            wave, rate = sf.read(io.BytesIO(req["audio"]), dtype="float32")
            media = [{"type": "audio", "audio": wave, "sampling_rate": rate}]
        return req["state"], {"q": req["question"]}, media

    def answer_all(group):
        out = []
        for r in model.system_one_batch([shape(req) for req in group]):
            a = r["answers"]["q"]
            out.append(({"yes": a["noul"], "no": 1 - a["noul"]} if a["type"] == "noul" else a["probabilities"], r["usage"]["input_tokens"]))
        return out

    serve(lambda req: answer_all([req])[0])
    return measure(ask_served, requests, tries, timed, batch=answer_all, served_by="system_one(), compiled")
