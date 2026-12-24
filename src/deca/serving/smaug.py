"""Smaug-Decisions 4B (Abacus.AI), through the smaug_decide.py it ships with.

The script keeps its prompt under 3,072 tokens by cutting the middle out of a long input. That is left as it is.
"""

import io
import sys

from .common import GPU, app, ask_served, measure, serve, slim

WEIGHTS = {"4B": ("abacusai/Smaug-Decisions", "659438c0ed99ef5736cd09f01efcd476d6baab30", "smaug-decisions")}
image = slim.uv_pip_install("transformers==5.23.0", "torch==2.15.0", "torchvision==0.29.2", "soundfile==0.14.0", "pillow==13.0.0", "huggingface_hub==2.8.0")


@app.function(image=image, name="smaug", **GPU)
def run(variant, requests, tries, timed):
    import soundfile as sf
    sys.path.insert(0, "/w/smaug-decisions")
    from smaug_decide import SmaugDecide
    model = SmaugDecide.from_pretrained("/w/smaug-decisions")

    def answer(req):
        q, about = req["question"], None
        if q["type"] == "noul":
            labels, names = ["yes", "no"], ["Yes", "No"]
        elif q["type"] == "choice":
            labels = names = list(q["criteria"])
            about = list(q["criteria"].values())
        else:
            labels, names = [str(i) for i in range(len(q["criteria"]))], q["criteria"]
        given, context = (sf.read(io.BytesIO(req["audio"]), dtype="float32"), req["state"]) if req["audio"] else (req["state"], None)
        probs = model(given, q["instructions"], names, about, context=context)
        return dict(zip(labels, probs.values(), strict=True)), None

    serve(answer)
    return measure(ask_served, requests, tries, timed, served_by="smaug_decide.py")
