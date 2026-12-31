# DECA Bench

**DECA (Decision Evals for Conversational Agents)** is a Bluejay Labs benchmark for decision models: models that read a
situation once and return a probability for each possible answer, without writing any text.

Voice and chat agents make many small decisions in the middle of a call. Which team should take this caller? Is this refund
allowed? Can the call end now? Each DECA question freezes one moment of a customer-service call and asks for one of those
decisions. The model gets the business's rules, the customer's records and the conversation so far, and exactly one answer
is right under the rules.

[Leaderboard](https://research.getbluejay.ai/benchmarks/deca/leaderboard) ·
[Methodology](https://research.getbluejay.ai/benchmarks/deca/methodology) ·
[White paper](https://research.getbluejay.ai/whitepapers/deca-bench)

This repo is the harness behind the leaderboard: the prompts, the request each provider gets, how each open-weight model is
served, and the scoring. It ships **9 sample questions**, 6 text and 3 audio. The 300 text and 90 audio questions on the
leaderboard are held out, because decision models are built to be post-trained and public questions end up in training data.

The samples come from an earlier version of the benchmark. They and their rule books are not part of the leaderboard, so a
score on them is a check that your setup works, not a DECA score.

## Quick start

You need [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/bluejay-ai-dev/deca-bench && cd deca-bench
uv sync
uv run deca show clinic-policy            # a question as a model sees it, with its answer
export GEMINI_API_KEY=...
uv run deca run gemini-decision-2         # ask it the text samples, 5 tries each
uv run deca run gemini-decision-2 --set audio
uv run deca score                         # accuracy, interval, pairs, latency, cost
```

`uv run deca models` lists all 26 setups. Answers are saved in `results/`, one file per model.

## The samples

| Question | Decision | Answer type | Why it's tricky |
|---|---|---|---|
| `text/clinic-routing` | Routing | choice | Two needs, and the rules say which comes first |
| `text/clinic-policy` | Policy | yes/no | The caller remembers a date that the records contradict |
| `text/insurance-next-action-a`, `-b` | Next action | choice | A pair: the last two turns change, and so does the answer |
| `text/retail-triage` | Triage | score | Two urgent-sounding facts that don't meet the bar |
| `text/bank-call-ending` | Call ending | choice | The caller is happy, but one closing step is missing |
| `audio/retail-routing` | Routing | choice | The caller drops one request partway through the clip |
| `audio/clinic-handover-a`, `-b` | Policy | yes/no | A pair with the same words. Only who is speaking changes |

A question file holds the records, the conversation, the question, the `answer`, the `trap` (the tempting wrong answer), and
one sentence on `why`. Audio questions add a clip of the last part of the call. Their `transcript` is there for people to read
and is never sent to a model.

## How a question runs

1. **Render.** `tasks.py` writes one context for every model: business, teams, rules, records, conversation.
2. **Adapt.** `hosted.py` and `serving/` put that same content in the request each provider documents. Most take it as one
   text. Jev gets a JSON object, GPT-6 Luna gets messages, and Dialog-DCN-1 gets conversation turns.
3. **Ask.** One question per request.
4. **Score.** `score.py` compares the answer with the key. A failed request is a wrong answer. No model judges anything.

**Every model runs the way its provider recommends**, through its API or its published hosting recipe. Nothing is tuned for
one model, and a slow recipe shows up as slow latency.

## Folder structure

```
deca-bench/
├── businesses/          four fictional businesses: teams, rules, and extra rules for what can be heard
├── tasks/text, audio    the sample questions, one JSON file each, with a WAV next to each audio question
├── src/deca/
│   ├── tasks.py         loads questions and renders the context
│   ├── models.py        every model: how it's reached, what it accepts, what it costs
│   ├── shapes.py        the context as an object, as messages, or as turns
│   ├── hosted.py        decision APIs and the general-purpose references
│   ├── score.py         accuracy, bootstrap intervals, pairs, trap rate, latency, cost
│   ├── cli.py           the `deca` command
│   └── serving/         one file per open-weight model, on Modal
└── tests/               offline checks
```

## Hosted models

Set the key for the provider you want:

| Models | Variables |
|---|---|
| Gemini Decision 1 and 2 | `GEMINI_API_KEY` |
| Liquid d1.3 and d1.3-ultra | `LIQUID_API_KEY` |
| SubQ Snap 1.3 | `SUBQ_API_KEY` |
| Microsoft Decision 1.1 | `AZURE_DECISION_ENDPOINT`, `AZURE_DECISION_KEY` |
| Jev 1.14 | `TYPESAFE_API_KEY` |
| GPT-6 Luna, GPT-6.1 Sol, gpt-audio-1.5 | `OPENAI_API_KEY` |
| gpt-oss | `GROQ_API_KEY` |

Latency measured from a laptop is mostly your own connection. `--cloud` calls the model from a
[Modal](https://modal.com) machine in US East instead, which is how the leaderboard is timed.

## Open-weight models

Each runs on one B200 in your own Modal account, which costs money while it runs.

```bash
uv run modal setup                        # once
uv run deca download duplexjev-27b        # weights go to a Modal volume called deca-weights
uv run deca run duplexjev-27b
```

| Model | Served with |
|---|---|
| Nemotron 3.5 Decision 8B | NVIDIA's vLLM container and the launch command on its model cards |
| Dialog-DCN-1 | PolyAI's server, with the 4-bit weights PolyAI recommends |
| DuplexJev-27B | vLLM with the maker's plugin, chat template and context length |
| Clef-Omni | `joint_schema_model.py` from Cloudflare's model card |
| Decibel-30B-A3B | the loader Decagon ships. Decagon quotes faster times from a runtime it hasn't released |
| Smaug-Decisions 4B | the script Abacus.AI ships, which cuts the middle out of long inputs |
| d1-Omni-2B | Liquid's `system_one()`, compiled |
| YeemLoop | `load_yeemloop.py` on `Dialog-DCN-1-30B-A3B` (`K=2`) / `DuplexJev-27B` (`K=3`, reuses `/w/duplexjev`) with weight-shared looped LoRA adapters |

PolyAI's code refuses a request without audio, although the model was trained on text-only decisions too. We remove that one
check so it can answer the text questions.

A second machine in the same region times every request, so a model never shares a CPU with the client that times it. Cost is
B200 time with 16 requests in parallel.

## Scoring

- **Accuracy** on text is the mean over the nine decision types. The audio set has the same number of questions for each type.
- **Intervals** are 95% bootstraps over questions, and all tries of a question stay together.
- **Pairs** counts a pair only when both halves are right, so a model that ignores the detail that changed scores zero.
- **Traps** is how often a wrong answer was the question's tempting one.

## Your own questions or model

- **Questions.** Add a file to `tasks/text` or `tasks/audio`, and a rule book to `businesses/` if you need one. `uv run pytest`
  checks the format. Set `DECA_DATA` to keep them in another folder with the same layout.
- **Models.** Add a line to `models.py`. A hosted model that speaks the System One format needs nothing else. An open-weight
  one needs a file in `serving/` with a `run` function.

## Checks

```bash
uv run pytest                             # offline: question format, prompts, scoring
```

## License and credits

Code and text are under the [MIT License](LICENSE). The businesses, people and calls are fictional.

The audio clips are not covered by it. They use synthetic ElevenLabs voices and are for evaluation, not for training models. Background sound in
`clinic-handover-a` and `-b` is from [DEMAND](https://zenodo.org/records/1227121) by J. Thiemann, N. Ito and E. Vincent
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), trimmed and mixed under the speech. Street sound in
`retail-routing` is from [Mixkit](https://mixkit.co).

Each model is covered by its own provider's license and terms.
