"""deca models | show <question> | run <model> | download <model> | score"""

import argparse
import asyncio
import importlib
import json
import random
import time

from . import hosted, score, tasks
from .models import MODELS

TIMED = 100


def run(args):
    model = MODELS[args.model]
    assert args.set in model.sets, f"{model.name} doesn't take {args.set} questions"
    requests = [tasks.request(t) for t in tasks.load(args.set).values()]
    timed = random.Random(1).sample(requests, min(TIMED, len(requests)))
    tries = args.tries or model.tries
    if model.via == "self":
        from .serving.common import app
        module, variant = model.target
        serve = importlib.import_module(f"deca.serving.{module}").run
        with app.run():
            out = serve.remote(variant, requests, tries, timed)
    elif args.cloud:
        from .serving.cloud import app, run as run_in_us_east
        with app.run():
            out = run_in_us_east.remote(args.model, requests, tries, timed)
    else:
        out = asyncio.run(hosted.run(args.model, requests, tries, timed))
    path = tasks.ROOT / "results" / args.set / f"{args.model}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"model": args.model, "set": args.set, "date": time.strftime("%Y-%m-%d"), "tries": tries, **out}, indent=1))
    failed = [r["error"] for r in out["rows"] if "error" in r]
    print(f"{path}: {len(out['rows'])} rows, {len(failed)} failed", *failed[:1])


def show(args):
    task = next(t for kind in ("text", "audio") for t in tasks.load(kind).values() if t["id"] == args.question)
    req = tasks.request(task)
    print(req["state"], hosted.written(req["question"]), f"Answer: {task['answer']}\nTrap: {task['trap']}\nWhy: {task['why']}", sep="\n\n")


def main():
    parser = argparse.ArgumentParser(prog="deca", description="Decision Evals for Conversational Agents")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("models", help="list the models")
    p = commands.add_parser("show", help="print a question as a model sees it, with its answer")
    p.add_argument("question")
    p = commands.add_parser("run", help="ask one model every question and save its answers")
    p.add_argument("model", choices=MODELS, metavar="model")
    p.add_argument("--set", choices=("text", "audio"), default="text")
    p.add_argument("--tries", type=int, help="tries per question (default: the leaderboard's)")
    p.add_argument("--cloud", action="store_true", help="call a hosted model from a Modal machine in US East, as the leaderboard does")
    p = commands.add_parser("download", help="put a self-hosted model's weights in your Modal volume")
    p.add_argument("model", choices=[s for s, m in MODELS.items() if m.via == "self"], metavar="model")
    p = commands.add_parser("score", help="score every saved run")
    p.add_argument("--set", choices=("text", "audio"), default="text")
    p.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.command == "models":
        for slug, m in MODELS.items():
            print(f"{slug:30}{m.name:42}{m.via:12}{', '.join(m.sets)}")
    elif args.command == "download":
        from .serving.common import app, download
        module, variant = MODELS[args.model].target
        with app.run():
            download.remote(*importlib.import_module(f"deca.serving.{module}").WEIGHTS[variant])
    elif args.command == "score":
        questions = tasks.load(args.set)
        rows = score.score(questions, score.saved(args.set), args.set)
        print(json.dumps(rows, indent=1) if args.json else f"{score.table(rows)}\n\n{len(questions)} questions. Random guess: {100 * score.chance(questions, args.set):.1f}%")
    else:
        {"run": run, "show": show}[args.command](args)


if __name__ == "__main__":
    main()
