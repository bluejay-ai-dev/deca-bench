"""Hosted models called from a cloud machine in US East, so latency doesn't depend on your own connection."""

import os

import modal

from ..hosted import KEYS, run as run_hosted
from .common import app

image = modal.Image.debian_slim(python_version="3.12").uv_pip_install("aiohttp")


@app.function(image=image, cpu=4, memory=8192, region="us-east", timeout=3 * 3600, secrets=[modal.Secret.from_dict({k: os.environ.get(k, "") for k in KEYS})])
async def run(slug, requests, tries, timed):
    return await run_hosted(slug, requests, tries, timed)
