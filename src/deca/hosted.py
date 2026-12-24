"""Hosted models: decision APIs in the request shape each guide recommends, and the general-purpose references."""

import asyncio
import base64
import json
import os
import time

import aiohttp

from .models import MODELS
from .shapes import as_object, as_openai_messages
from .tasks import AUDIO_NOTE

PARALLEL = 16
KEYS = ["GEMINI_API_KEY", "LIQUID_API_KEY", "SUBQ_API_KEY", "OPENAI_API_KEY", "AZURE_DECISION_ENDPOINT", "AZURE_DECISION_KEY", "TYPESAFE_API_KEY", "GROQ_API_KEY"]
SYSTEM_ONE = {"typesafe": ("https://api.typesafe.ai/v1/systemone", "TYPESAFE_API_KEY"), "subq": ("https://api.subq.ai/v1/systemone", "SUBQ_API_KEY"),
              "liquid": ("https://api.liquid.ai/decisions/v1/systemone", "LIQUID_API_KEY")}
CHAT = {"openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"), "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY")}
SYSTEM = ("You are the decision step inside a customer-service AI agent. Read the business, its rules, the records "
          "and the conversation so far, then answer the question with exactly one of the listed options. "
          'Reply with JSON only: {"answer": "<option>"}.')
SYSTEM_AUDIO = ("You are the decision step inside a business's AI voice agent. Read the business, its rules, the records and the call so far, "
                'listen to the attached clip, then answer the question with exactly one of the listed options. Reply with JSON only: {"answer": "<option>"}.')
TRANSCRIPT_NOTE = "(Live transcript of the latest part of the call, both sides:)"


class RequestFailed(Exception):
    """The provider refused the request or its answer. Counts as a wrong answer."""


def bearer(key):
    return {"Authorization": f"Bearer {os.environ[key]}"}


async def post(session, url, headers, tries=8, **payload):
    """(reply, milliseconds of the attempt that worked). Rate limits, server errors and dropped connections are tried again."""
    for n in range(tries):
        wait = 2 ** n
        start = time.perf_counter()
        try:
            async with session.post(url, headers=headers, **payload) as r:
                text = await r.text()
                ms = (time.perf_counter() - start) * 1000
                if r.status == 200:
                    return json.loads(text), ms
                problem = f"{r.status} {text[:300]}"
                if r.status != 429 and r.status < 500:
                    raise RequestFailed(problem)
                wait = float(r.headers.get("retry-after", wait))
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            problem = f"{type(e).__name__} {e}"[:300]
        await asyncio.sleep(wait)
    raise RequestFailed(problem)


def decision_request(provider, model_id, req):
    """(url, headers, body) for one question."""
    state, q = req["state"], req["question"]
    clip = base64.b64encode(req["audio"]).decode() if req["audio"] else None
    if provider == "openai":
        ask = {"name": "q", "instructions": q["instructions"], "type": "predicate"}
        if q["type"] == "choice":
            ask |= {"type": "choice", "choices": [{"value": k, "description": v} for k, v in q["criteria"].items()]}
        elif q["type"] == "score":
            ask |= {"type": "score", "levels": [{"label": level} for level in q["criteria"]]}
        return "https://api.openai.com/v1/decisions", bearer("OPENAI_API_KEY"), {"model": model_id, "input": as_openai_messages(state), "questions": [ask]}
    body = {"model": model_id, "questions": {"q": q}}
    if provider == "gemini":
        # Text first: the clip is the latest part of the call.
        body["input"] = [{"type": "text", "text": state}, {"type": "audio", "data": clip, "mime_type": "audio/wav"}] if clip else state
        return "https://generativelanguage.googleapis.com/v1beta/decisions", {"x-goog-api-key": os.environ["GEMINI_API_KEY"]}, body
    body["state"] = as_object(state) if provider == "typesafe" else state
    if clip:
        body["audio"] = [f"data:audio/wav;base64,{clip}"]
    if provider == "azure":
        return f"{os.environ['AZURE_DECISION_ENDPOINT'].rstrip('/')}/providers/microsoft/v1/systemone", {"api-key": os.environ["AZURE_DECISION_KEY"]}, body
    url, key = SYSTEM_ONE[provider]
    return url, bearer(key), body


def probabilities(provider, reply):
    """Probability of each answer label."""
    if provider == "openai":
        a = reply["answers"][0]
        if a["type"] == "refusal":
            raise RequestFailed("refusal")
        return ({"yes": a["probability"], "no": 1 - a["probability"]} if a["type"] == "predicate" else {str(p["value"]): p["probability"] for p in a["probabilities"]})
    a = reply["answers"]["q"]
    return {"yes": a["noul"], "no": 1 - a["noul"]} if a["type"] == "noul" else a["probabilities"]


async def ask_decision(session, model, req):
    provider, model_id = model.target
    url, headers, body = decision_request(provider, model_id, req)
    reply, ms = await post(session, url, headers, json=body)
    probs, usage = probabilities(provider, reply), reply.get("usage", {})
    return {"answer": max(probs, key=probs.get), "probs": probs, "latency_ms": ms, "tokens_in": usage.get("input_tokens", usage.get("total_input_tokens"))}


def written(q):
    """The question and its options as text, for models that take a prompt."""
    if q["type"] == "noul":
        options = ["- yes", "- no"]
    else:
        options = [f"- {k}: {v}" for k, v in (q["criteria"].items() if q["type"] == "choice" else enumerate(q["criteria"]))]
    return "\n".join(["## Question", q["instructions"], "", "Options:", *options])


async def ask_reference(session, model, req):
    provider, model_id, settings = model.target
    q, prompt = req["question"], req["state"] + "\n\n" + written(req["question"])
    if provider == "transcribe":
        start, form = time.perf_counter(), aiohttp.FormData()
        form.add_field("file", req["audio"], filename="clip.wav", content_type="audio/wav")
        form.add_field("model", "gpt-transcribe")
        heard, _ = await post(session, CHAT["openai"][0] + "/audio/transcriptions", bearer("OPENAI_API_KEY"), tries=1, data=form)
        out = await ask(session, model_id, {**req, "audio": None, "state": req["state"].removesuffix(AUDIO_NOTE) + f"{TRANSCRIPT_NOTE}\n{heard['text']}"})
        return {**out, "latency_ms": (time.perf_counter() - start) * 1000}
    allowed = ["yes", "no"] if q["type"] == "noul" else [str(k) for k in (q["criteria"] if q["type"] == "choice" else range(len(q["criteria"])))]
    body = {"model": model_id, **settings}
    if req["audio"]:
        clip = {"type": "input_audio", "input_audio": {"data": base64.b64encode(req["audio"]).decode(), "format": "wav"}}
        body |= {"modalities": ["text"], "messages": [{"role": "system", "content": SYSTEM_AUDIO}, {"role": "user", "content": [clip, {"type": "text", "text": prompt}]}]}
    else:
        schema = {"type": "object", "properties": {"answer": {"type": "string", "enum": allowed}}, "required": ["answer"], "additionalProperties": False}
        body |= {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                 "response_format": {"type": "json_schema", "json_schema": {"name": "out", "strict": True, "schema": schema}}}
    url, key = CHAT[provider]
    reply, ms = await post(session, url + "/chat/completions", bearer(key), json=body)
    text = reply["choices"][0]["message"]["content"] or ""
    answer = json.JSONDecoder().raw_decode(text[text.find("{"):])[0].get("answer")
    answer = {True: "yes", False: "no"}[answer] if isinstance(answer, bool) else str(answer)
    return {"answer": answer, "latency_ms": ms, "tokens_in": reply["usage"]["prompt_tokens"], "tokens_out": reply["usage"]["completion_tokens"]}


async def ask(session, slug, req):
    """One question, one answer. References get three attempts, since a schema failure on their side is not repeatable."""
    model = MODELS[slug]
    if model.via == "api":
        return await ask_decision(session, model, req)
    for left in (2, 1, 0):
        try:
            return await ask_reference(session, model, req)
        except (RequestFailed, ValueError, KeyError, AttributeError) as e:
            if not left:
                raise RequestFailed(str(e)[:300]) from e


async def run(slug, requests, tries, timed):
    """Every question `tries` times, 16 at once. Then the timed questions one at a time, after a warm-up."""
    limit = asyncio.Semaphore(PARALLEL)

    async def one(session, req, phase, attempt=0):
        row = {"id": req["id"], "phase": phase, "try": attempt}
        try:
            return {**row, **await ask(session, slug, req)}
        except RequestFailed as e:
            return {**row, "error": str(e)}

    async def limited(*a):
        async with limit:
            return await one(*a)

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as session:
        rows = await asyncio.gather(*(limited(session, r, "accuracy", n) for n in range(tries) for r in requests))
        for r in timed[:PARALLEL]:
            await one(session, r, "warm-up")
        rows += [await one(session, r, "latency") for r in timed]
    return {"rows": rows}
