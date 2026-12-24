"""The one context, split back into its parts for providers whose guides ask for more than a string."""

import json
import re

TITLES = ["Teams", "Rules", "Records", "Conversation"]


def parts(state):
    """Business, teams, rules, records and the call as (speaker, text) turns. The note about an attached clip has no speaker."""
    head, *rest = re.split(r"\n\n## (\w+)\n", state)
    assert rest[::2] == TITLES, rest[::2]
    teams, rules, records, call = rest[1::2]
    turns = [m.groups() if (m := re.match(r"(Caller|Agent|Tool): (.*)", line)) else (None, line) for line in call.split("\n")]
    return {"business": head.removeprefix("# "), "teams": dict(t.removeprefix("- ").split(": ", 1) for t in teams.split("\n")),
            "rules": rules.split("\n"), "records": json.loads(records), "turns": turns}


def before_call(state):
    return state.split("\n\n## Conversation\n")[0]


def as_object(state):
    """TypeSafe: "Use an object for most requests so each part of the state has a descriptive name"."""
    p = parts(state)
    return {**{k: p[k] for k in ("business", "teams", "rules", "records")}, "conversation": [{"from": who.lower(), "text": text} for who, text in p["turns"]]}


def as_openai_messages(state):
    """OpenAI, "Evaluate a conversation": the call as messages, in order. There are tool results but no tool calls, so those are developer text."""
    role = {"Caller": ("user", "input_text"), "Agent": ("assistant", "output_text"), "Tool": ("developer", "input_text")}
    turns = [("developer", "input_text", before_call(state))]
    turns += [(*role[who], f"Tool result: {text}" if who == "Tool" else text) for who, text in parts(state)["turns"]]
    return [{"type": "message", "role": r, "content": [{"type": kind, "text": text}]} for r, kind, text in turns]


def as_polyai_messages(state):
    """PolyAI: "system prompts, the agent's turns as text, and user turns"."""
    role = {"Caller": "user", "Agent": "assistant", "Tool": "system", None: "system"}
    return [{"role": "system", "text": before_call(state)}] + [{"role": role[who], "text": text} for who, text in parts(state)["turns"]]
