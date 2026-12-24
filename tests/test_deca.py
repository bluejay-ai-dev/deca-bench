"""Offline checks: no keys, no GPU."""

import io
import json
import wave

import pytest

from deca import hosted, score, shapes, tasks
from deca.models import MODELS

TEXT, AUDIO = tasks.load("text"), tasks.load("audio")
EVERY = [*TEXT.values(), *AUDIO.values()]
by_id = lambda t: t["id"]


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    for k in hosted.KEYS:
        monkeypatch.setenv(k, "https://example.com" if k.endswith("ENDPOINT") else "key")


@pytest.mark.parametrize("task", EVERY, ids=by_id)
def test_question_is_well_formed(task):
    allowed = tasks.labels(task["question"])
    assert task["answer"] in allowed and task["trap"] in allowed and task["answer"] != task["trap"]
    assert task["decision"] in tasks.DECISIONS and task["why"]
    if task["pair"]:
        other = {**TEXT, **AUDIO}[task["pair"]]
        assert other["pair"] == task["id"] and other["answer"] != task["answer"] and other["question"] == task["question"]


@pytest.mark.parametrize("task", AUDIO.values(), ids=by_id)
def test_clip_is_16k_mono(task):
    with wave.open(io.BytesIO(tasks.request(task)["audio"])) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2) and w.getnframes() < 30 * 16000


@pytest.mark.parametrize("slug", [s for s, m in MODELS.items() if m.via == "api"])
def test_no_model_sees_the_answer_or_a_transcript(slug):
    for task in EVERY if "audio" in MODELS[slug].sets else TEXT.values():
        sent = json.dumps(hosted.decision_request(*MODELS[slug].target, tasks.request(task))[2])
        assert task["why"] not in sent and '"trap"' not in sent
        assert not any(json.dumps(t["text"])[1:-1] in sent for t in task.get("transcript", []))


@pytest.mark.parametrize("task", EVERY, ids=by_id)
def test_every_shape_carries_the_whole_context(task):
    state = tasks.context(task)
    p, said = shapes.parts(state), [t["text"] for t in task["conversation"]]
    assert p["records"] == task["records"] and [text for who, text in p["turns"] if who] == said
    if "clip" not in task:
        assert [t["text"] for t in shapes.as_object(state)["conversation"]] == said
        assert [m["content"][0]["text"].removeprefix("Tool result: ") for m in shapes.as_openai_messages(state)[1:]] == said
    assert [m["text"] for m in shapes.as_polyai_messages(state)][1:len(said) + 1] == said


def saved_run(questions, answer):
    return {"rows": [{"id": i, "phase": "accuracy", "try": n, **answer(t)} for i, t in questions.items() for n in range(2)]}


@pytest.mark.parametrize("kind, questions", [("text", TEXT), ("audio", AUDIO)])
def test_scoring(kind, questions):
    runs = {"gemini-decision-2": saved_run(questions, lambda t: {"answer": t["answer"], "tokens_in": 1000}),
            "gemini-decision-1": saved_run(questions, lambda t: {"answer": t["trap"]}),
            "liquid-d1.3": saved_run(questions, lambda t: {"error": "refused"})}
    right, trapped, failed = score.score(questions, runs, kind)
    assert (right["accuracy"], right["pairs"], right["trap_rate"], right["interval"], right["tied_with_leader"]) == (1, 1, None, [1, 1], True)
    assert right["cost_per_1000"] == pytest.approx(0.1)
    assert (trapped["accuracy"], trapped["trap_rate"], trapped["tied_with_leader"]) == (0, 1, False)
    assert (failed["accuracy"], failed["failed"]) == (0, 1)


def test_same_answer_to_both_halves_scores_no_pairs():
    halves = {i: t for i, t in AUDIO.items() if t["pair"]}
    row, = score.score(halves, {"gemini-decision-2": saved_run(halves, lambda t: {"answer": "yes"})}, "audio")
    assert (row["accuracy"], row["pairs"]) == (0.5, 0)


def test_uneven_tries_are_refused():
    run = saved_run(TEXT, lambda t: {"answer": t["answer"]})
    run["rows"].pop()
    with pytest.raises(AssertionError):
        score.score(TEXT, {"gemini-decision-2": run}, "text")
