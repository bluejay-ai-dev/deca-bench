"""What every self-hosted model shares: weights, a server to talk to, and the three passes that measure it.

The machine with the GPU runs the model. Latency is timed from a second machine in the same region, over a direct connection
about 3 ms away, so a model is never timed by a client that shares its CPU.
"""

import base64
import http.client
import importlib
import json
import os
import socket
import statistics
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import modal

app = modal.App("deca")
weights = modal.Volume.from_name(os.environ.get("DECA_VOLUME", "deca-weights"), create_if_missing=True)
GPU = {"gpu": "B200", "region": "us-east", "volumes": {"/w": weights}, "timeout": 4 * 3600}
slim = modal.Image.debian_slim(python_version="3.12")
LOCAL, PARALLEL, MAX_ROUND_TRIP_MS = "http://127.0.0.1:8000", 16, 5
_open = threading.local()


@app.function(image=slim.uv_pip_install("huggingface_hub==2.8.0"), volumes={"/w": weights}, timeout=4 * 3600)
def download(repo, revision, folder):
    from huggingface_hub import snapshot_download
    snapshot_download(repo, revision=revision, local_dir=f"/w/{folder}")
    weights.commit()


def post(url, body):
    """(status, reply) over a connection that stays open, as an agent's client would keep it."""
    to = urllib.parse.urlsplit(url)
    for fresh in (False, True):
        if fresh or getattr(_open, "to", None) != to.netloc:
            _open.connection, _open.to = http.client.HTTPConnection(to.hostname, to.port, timeout=300), to.netloc
        try:
            _open.connection.request("POST", to.path or "/", body, {"Content-Type": "application/json"})
            reply = _open.connection.getresponse()
            return reply.status, reply.read()
        except (http.client.HTTPException, ConnectionError):  # the server closed an idle connection
            if fresh:
                raise


def post_json(url, body):
    """(reply, milliseconds)"""
    body = json.dumps(body).encode()
    start = time.perf_counter()
    status, reply = post(url, body)
    ms = (time.perf_counter() - start) * 1000
    if status != 200:
        raise RuntimeError(f"{status} {reply.decode()[:300]}")
    return json.loads(reply), ms


def start_server(command, ready="/health", env=None):
    server = subprocess.Popen(command, env={**os.environ, **(env or {})})
    for _ in range(1200):
        try:
            urllib.request.urlopen(LOCAL + ready, timeout=2)
            return server
        except Exception:
            if server.poll() is not None:
                raise RuntimeError("the server exited during startup")
            time.sleep(1)
    raise RuntimeError("the server did not start")


def serve(answer):
    """Puts a maker's Python class behind HTTP. answer(request) returns (probabilities, input tokens) and runs one request at a time."""
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version, disable_nagle_algorithm, wbufsize = "HTTP/1.1", True, -1

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            req["audio"] = base64.b64decode(req["audio"]) if req["audio"] else None
            try:
                with lock:
                    probs, tokens = answer(req)
                status, out = 200, {"probs": probs, "tokens_in": tokens}
            except Exception as e:
                status, out = 500, {"error": f"{type(e).__name__}: {e}"[:300]}
            out = json.dumps(out).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    threading.Thread(target=ThreadingHTTPServer(("0.0.0.0", 8000), Handler).serve_forever, daemon=True).start()


def ask_served(url, req):
    out, ms = post_json(url, {**req, "audio": base64.b64encode(req["audio"]).decode() if req["audio"] else None})
    return out["probs"], ms, out["tokens_in"]


def row(ask, url, req, args, **about):
    """ask(url, request, *args) returns (probabilities, milliseconds, input tokens)."""
    try:
        probs, ms, tokens = ask(url, req, *args)
        return {"id": req["id"], **about, "answer": max(probs, key=probs.get), "probs": probs, "latency_ms": ms, "tokens_in": tokens}
    except RuntimeError as e:
        return {"id": req["id"], **about, "error": str(e)}


def warm_up(requests):
    """Requests with other text and other clip bytes, so the timed questions stay unseen by the server's caches."""
    some = [r for r in requests if r["audio"]][:8] + [r for r in requests if not r["audio"]][:8]
    return [{**r, "state": f"Warm-up {i}.\n{r['state']}", "audio": r["audio"][:-2] + bytes([i, 1]) if r["audio"] else None} for i, r in enumerate(some * 2)]


@app.function(image=slim, cpu=4, memory=4096, region="us-east", single_use_containers=True, timeout=2 * 3600)
def time_from_here(module, function, address, requests, args):
    """Asks each question once, one at a time. Returns no rows if this machine is too far from the server."""
    trips = []
    for _ in range(9):
        start = time.perf_counter()
        socket.create_connection(tuple(address), timeout=5).close()
        trips.append((time.perf_counter() - start) * 1000)
    out = {"round_trip_ms": statistics.median(trips), "rows": []}
    if out["round_trip_ms"] <= MAX_ROUND_TRIP_MS:
        ask, url = getattr(importlib.import_module(module), function), f"http://{address[0]}:{address[1]}"
        for r in warm_up(requests)[:4]:
            row(ask, url, r, args)
        out["rows"] = [row(ask, url, r, args, phase="latency") for r in requests]
    return out


def measure(ask, requests, tries, timed, args=(), reset=None, batch=None, served_by=""):
    """Latency first, on questions the server hasn't seen. Then every question `tries` times, one at a time. Then 16 at once, for cost."""
    fresh = reset or (lambda: None)
    for r in warm_up([*requests, *timed]):
        row(ask, LOCAL, r, args)
    fresh()
    with modal.forward(8000, unencrypted=True) as tunnel:
        for _ in range(6):
            out = time_from_here.remote(ask.__module__, ask.__name__, tunnel.tcp_socket, timed, args)
            if out["rows"]:
                break
        else:
            raise RuntimeError(f"no client machine within {MAX_ROUND_TRIP_MS} ms of the server")
    for n in range(tries):
        fresh()
        out["rows"] += [row(ask, LOCAL, r, args, phase="accuracy", **{"try": n}) for r in requests]
    if batch:  # the first batch of a new size compiles, so that happens before the clock starts
        for _ in range(2):
            batch(warm_up(requests)[:min(PARALLEL, len(requests))])
    fresh()
    start = time.perf_counter()
    if batch:
        for i in range(0, len(requests), PARALLEL):
            batch(requests[i:i + PARALLEL])
    else:
        with ThreadPoolExecutor(PARALLEL) as pool:
            list(pool.map(lambda r: row(ask, LOCAL, r, args), requests))
    out["parallel"] = {"seconds": time.perf_counter() - start, "questions": len(requests)}
    return {**out, "served_by": served_by}


def reset_vllm():
    """Empties vLLM's caches. The server needs VLLM_SERVER_DEV_MODE=1."""
    for cache in ("mm", "encoder", "prefix"):
        urllib.request.urlopen(urllib.request.Request(f"{LOCAL}/reset_{cache}_cache", method="POST"), timeout=60).read()


def options(q):
    """(answer labels, text shown for each) for makers whose code takes a plain list of options."""
    if q["type"] == "noul":
        return ["yes", "no"], ["Yes", "No"]
    if q["type"] == "choice":
        return list(q["criteria"]), [f"{k}: {v}" for k, v in q["criteria"].items()]
    return [str(i) for i in range(len(q["criteria"]))], q["criteria"]
