"""DuplexJev-27B (Adventists AI), on vLLM with the maker's plugin, chat template and context length."""

import base64
import math

import modal

from .common import GPU, LOCAL, app, measure, options, post_json, reset_vllm, start_server

WEIGHTS = {"27B": ("adventists-ai/DuplexJev-27B", "6ab434d9ec7708280ff7b0ca1d4212201686f962", "duplexjev")}
LETTERS = "ABCDEFGHIJ"  # the maker's client stops at 10 options
image = (
    modal.Image.from_registry("vllm/vllm-openai:v0.34.0-x86_64@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484", add_python="3.12")
    .entrypoint([])
    .run_commands("uv pip install --python /usr/bin/python3 --exclude-newer 2026-12-21 'vllm[audio]==0.34.0' duplexjev-vllm==0.5.1"))


def ask(url, req, letter_ids):
    """The prompt from the maker's package: duplexjev/decider.py for the context, examples/vllm_client.py for the rest."""
    labels, texts = options(req["question"])
    prompt = [f"Context:\n{req['state']}"] + (["The user said: <|audio|>"] if req["audio"] else [])
    prompt += [f"Question: {req['question']['instructions']}", "Options:\n" + "\n".join(f"{a}. {t}" for a, t in zip(LETTERS, texts)),
               "Answer with only the letter of the correct option."]
    content = [{"type": "text", "text": "\n\n".join(prompt)}]
    if req["audio"]:
        content.append({"type": "input_audio", "input_audio": {"data": base64.b64encode(req["audio"]).decode(), "format": "wav"}})
    out, ms = post_json(url + "/v1/chat/completions", {
        "model": "m", "max_tokens": 1, "temperature": 0, "logprobs": True, "top_logprobs": 20, "allowed_token_ids": letter_ids[:len(labels)],
        "chat_template_kwargs": {"enable_thinking": False}, "messages": [{"role": "user", "content": content}]})
    seen = {x["token"]: math.exp(x["logprob"]) for x in out["choices"][0]["logprobs"]["content"][0]["top_logprobs"]}
    p = [seen.get(a, 0.0) for a in LETTERS[:len(labels)]]
    if not sum(p):
        raise RuntimeError("no option letter in the top 20 tokens")
    return {label: x / sum(p) for label, x in zip(labels, p)}, ms, out["usage"]["prompt_tokens"]


@app.function(image=image, name="duplexjev", **GPU)
def run(variant, requests, tries, timed):
    server = start_server(["vllm", "serve", "/w/duplexjev", "--served-model-name", "m", "--host", "0.0.0.0", "--max-model-len", "4096",
                           "--chat-template", "/w/duplexjev/chat_template_cowork.jinja", "--chat-template-content-format", "string"], env={"VLLM_SERVER_DEV_MODE": "1"})
    ids = [post_json(LOCAL + "/tokenize", {"model": "m", "prompt": a, "add_special_tokens": False})[0]["tokens"][0] for a in LETTERS]
    out = measure(ask, requests, tries, timed, args=(ids,), reset=reset_vllm, served_by="vllm 0.34.0, duplexjev-vllm 0.5.1")
    server.terminate()
    return out
