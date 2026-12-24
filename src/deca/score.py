"""Scores saved runs. Scoring is an exact comparison with the key: a failed request is a wrong answer, and no model judges anything."""

import json
import random
from statistics import fmean

from .models import B200_PER_HOUR, MODELS
from .tasks import DECISIONS, ROOT, labels

RESAMPLES, SEED = 2000, 20261222


def percentile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else None


def groups(tasks, kind):
    """What the bootstrap draws from. Text: questions within each decision type. Audio: single questions, and pairs that stay together."""
    if kind == "text":
        by_type = [[(i,) for i in sorted(tasks) if tasks[i]["decision"] == d] for d in DECISIONS]
    else:
        by_type = [[(i,) for i in sorted(tasks) if not tasks[i]["pair"]], sorted({tuple(sorted((i, t["pair"]))) for i, t in tasks.items() if t["pair"]})]
    return [g for g in by_type if g]


def overall(share, drawn, kind):
    """Text weighs the decision types equally. Audio has the same number of questions for each type, so it weighs questions equally."""
    means = [[share[i] for unit in g for i in unit] for g in drawn]
    return fmean(fmean(g) for g in means) if kind == "text" else fmean(x for g in means for x in g)


def cost_per_1000(model, run, accuracy_rows):
    if model.via == "self":
        return B200_PER_HOUR * run["parallel"]["seconds"] / 3600 / run["parallel"]["questions"] * 1000
    used = [r for r in accuracy_rows if r.get("tokens_in") is not None]
    return fmean(r["tokens_in"] * model.price_in + (r.get("tokens_out") or 0) * model.price_out for r in used) / 1000 if used and model.price_in else None


def score(tasks, runs, kind):
    """runs: model slug -> saved run. Returns one row per model, best first, references after the ranked models."""
    pool, rng = groups(tasks, kind), random.Random(SEED)
    draws = [[[rng.choice(g) for _ in g] for g in pool] for _ in range(RESAMPLES)]
    out, resampled = [], {}
    for slug, run in runs.items():
        model, answers = MODELS[slug], {i: {} for i in tasks}
        rows = [r for r in run["rows"] if r["phase"] == "accuracy" and r["id"] in tasks]
        for r in rows:
            answers[r["id"]][r["try"]] = r.get("answer")
        assert len({len(a) for a in answers.values()}) == 1 and rows, f"{slug}: every question needs the same number of tries"
        right = {i: {n: a == tasks[i]["answer"] for n, a in tries.items()} for i, tries in answers.items()}
        share = {i: fmean(v.values()) for i, v in right.items()}
        resampled[slug] = [overall(share, d, kind) for d in draws]
        spread, wrong = sorted(resampled[slug]), [r for r in rows if r.get("answer") != tasks[r["id"]]["answer"]]
        pairs = [(i, t["pair"]) for i, t in tasks.items() if t["pair"] in tasks and i < t["pair"]]
        ms = [r["latency_ms"] for r in run["rows"] if r["phase"] == "latency" and "error" not in r]
        out.append({
            "slug": slug, "name": model.name, "ranked": model.via != "reference", "accuracy": overall(share, pool, kind),
            "interval": [spread[int(0.025 * RESAMPLES)], spread[int(0.975 * RESAMPLES) - 1]],
            "by_decision": {d: fmean(share[i] for i in tasks if tasks[i]["decision"] == d) for d in DECISIONS if any(t["decision"] == d for t in tasks.values())},
            "pairs": fmean(right[a][n] and right[b][n] for a, b in pairs for n in right[a]) if pairs else None,
            "trap_rate": fmean(r.get("answer") == tasks[r["id"]]["trap"] for r in wrong) if wrong else None,
            "same_answer": fmean(len(set(a.values())) == 1 for a in answers.values()), "failed": fmean("error" in r for r in rows),
            "latency_p50": percentile(ms, 0.5), "latency_p90": percentile(ms, 0.9), "cost_per_1000": cost_per_1000(model, run, rows)})
    out.sort(key=lambda m: (not m["ranked"], -m["accuracy"]))
    for m in out:
        if m["ranked"]:
            gap = sorted(a - b for a, b in zip(resampled[out[0]["slug"]], resampled[m["slug"]]))
            m["tied_with_leader"] = m is out[0] or gap[int(0.025 * RESAMPLES)] <= 0
    return out


def chance(tasks, kind):
    """Expected accuracy of a random guess."""
    return overall({i: 1 / len(labels(t["question"])) for i, t in tasks.items()}, groups(tasks, kind), kind)


def saved(kind):
    found = {p.stem: json.loads(p.read_text()) for p in sorted((ROOT / "results" / kind).glob("*.json"))}
    return {slug: run for slug, run in found.items() if slug in MODELS}


def table(rows):
    pct = lambda v: "-" if v is None else f"{100 * v:.1f}%"
    lines = [f"{'':40}{'accuracy':>10}{'95% interval':>18}{'pairs':>8}{'traps':>8}{'p50':>10}{'$/1,000':>10}"]
    for m in rows:
        low, high = m["interval"]
        lines.append(f"{m['name']:40}{pct(m['accuracy']):>10}{f'{100 * low:.1f} to {100 * high:.1f}':>18}{pct(m['pairs']):>8}{pct(m['trap_rate']):>8}"
                     f"{'-' if m['latency_p50'] is None else format(m['latency_p50'], '.0f') + ' ms':>10}{'-' if m['cost_per_1000'] is None else format(m['cost_per_1000'], '.3f'):>10}")
    return "\n".join(lines)
