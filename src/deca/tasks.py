"""Loads questions and writes out the one context every model sees."""

import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("DECA_DATA", Path(__file__).resolve().parents[2]))
DECISIONS = ["routing", "model_routing", "escalation", "next_action", "policy", "conversation_state", "triage", "evaluation", "call_ending"]
SPEAKER = {"user": "Caller", "agent": "Agent", "tool": "Tool"}
AUDIO_NOTE = ("(The call continues in the attached audio clip, which ends at this moment. The agent's voice in it is the business's AI "
              "voice agent. Every other voice is on the caller's side.)")


def load(kind):
    """The questions in tasks/text or tasks/audio, by id."""
    tasks = [json.loads(p.read_text()) for p in sorted((ROOT / "tasks" / kind).glob("*.json"))]
    return {t["id"]: t for t in tasks}


def labels(question):
    """Every answer is compared as one string: an option name, yes or no, or a level index."""
    if question["type"] == "choice":
        return list(question["options"])
    return ["yes", "no"] if question["type"] == "yesno" else [str(i) for i in range(len(question["options"]))]


def context(task):
    """Business, teams, rules, records and the call so far. Audio questions get the extra rules about what can be heard."""
    b, audio = json.loads((ROOT / "businesses" / f"{task['business']}.json").read_text()), "clip" in task
    lines = [f"# {b['name']}", b["description"], "", "## Teams"] + [f"- {k}: {v}" for k, v in b["teams"].items()]
    lines += ["", "## Rules"] + [f"{r['id']}. {r['text']}" for r in b["rules"] + (b["audio_rules"] if audio else [])]
    lines += ["", "## Records", json.dumps(task["records"], indent=2), "", "## Conversation"]
    lines += [f"{SPEAKER[t['role']]}: {t['text']}" for t in task["conversation"]]
    return "\n".join(lines + ([AUDIO_NOTE] if audio else []))


def request(task):
    """What a model is given. The answer, trap, reason and transcript never leave this file."""
    q = task["question"]
    question = {"type": "noul" if q["type"] == "yesno" else q["type"], "instructions": q["instructions"]}
    if q["type"] != "yesno":
        question["criteria"] = q["options"]
    clip = (ROOT / "tasks" / "audio" / task["clip"]).read_bytes() if "clip" in task else None
    return {"id": task["id"], "state": context(task), "question": question, "audio": clip}
