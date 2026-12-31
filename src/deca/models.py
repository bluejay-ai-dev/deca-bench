"""Every model on the leaderboard and how it is reached. Prices are dollars per million tokens, December 2026."""

from dataclasses import dataclass

BOTH, TEXT, AUDIO = ("text", "audio"), ("text",), ("audio",)
B200_PER_HOUR = 6.25


@dataclass(frozen=True)
class Model:
    name: str
    via: str  # "api": hosted decision model; "self": open weights we serve; "reference": general-purpose model, not ranked
    target: tuple  # api: (provider, model id); self: (module in deca.serving, variant); reference: (provider, model id, settings)
    sets: tuple = BOTH
    price_in: float = 0.0
    price_out: float = 0.0
    tries: int = 5


MODELS = {
    "gemini-decision-2": Model("Gemini Decision 2", "api", ("gemini", "gemini-decision-2"), price_in=0.10),
    "gemini-decision-1": Model("Gemini Decision 1", "api", ("gemini", "gemini-decision-1"), price_in=0.10),
    "liquid-d1.3-ultra": Model("Liquid d1.3-ultra", "api", ("liquid", "d1.3-ultra"), price_in=0.042),
    "liquid-d1.3": Model("Liquid d1.3", "api", ("liquid", "d1.3"), price_in=0.02),
    "subq-snap-1.3": Model("SubQ Snap 1.3", "api", ("subq", "subq-snap-1.3"), TEXT, 0.04),
    "gpt-6-luna-decisions": Model("GPT-6 Luna Decisions", "api", ("openai", "gpt-6-luna"), TEXT, 0.10),
    "microsoft-decision-1.1": Model("Microsoft Decision 1.1", "api", ("azure", "decision-1.1"), TEXT, 0.042),
    "jev-1.14": Model("Jev 1.14", "api", ("typesafe", "jev-1.14.0"), TEXT, 0.042),
    # Nemotron and Decibel give the same answer every time at one request at a time, so one try is enough.
    "nemotron-3.5-decision-bf16": Model("Nemotron 3.5 Decision 8B BF16", "self", ("nemotron", "BF16"), TEXT, tries=1),
    "nemotron-3.5-decision-nvfp4": Model("Nemotron 3.5 Decision 8B NVFP4", "self", ("nemotron", "NVFP4"), TEXT, tries=1),
    "decibel-30b": Model("Decibel-30B-A3B", "self", ("decibel", "30B-A3B"), tries=1),
    "dialog-dcn-1-30b": Model("Dialog-DCN-1 30B-A3B", "self", ("dialog_dcn", "30B-A3B-W4A16")),
    "dialog-dcn-1-7b": Model("Dialog-DCN-1 7B", "self", ("dialog_dcn", "7B-W4A16")),
    "duplexjev-27b": Model("DuplexJev-27B", "self", ("duplexjev", "27B")),
    "smaug-decisions-4b": Model("Smaug-Decisions 4B", "self", ("smaug", "4B")),
    "clef-omni": Model("Clef-Omni", "self", ("clef_omni", "30B-A3B")),
    "d1-omni-2b": Model("Liquid d1-Omni-2B", "self", ("d1_omni", "2B")),
    "yeemloop-30b-a3b": Model("YeemLoop-Dialog-DCN-30B", "self", ("yeemloop", "30B-A3B"), tries=1),
    "yeemloop-duplexjev-27b": Model("YeemLoop-DuplexJev-27B", "self", ("yeemloop", "DuplexJev-27B"), tries=1),
    # GPT-6.1 Sol can't turn reasoning off; low is its lowest setting.
    "gpt-6.1-sol-high": Model("GPT-6.1 Sol (high)", "reference", ("openai", "gpt-6.1-sol", {"reasoning_effort": "high"}), TEXT, 2.0, 10.0),
    "gpt-6.1-sol-low": Model("GPT-6.1 Sol (low)", "reference", ("openai", "gpt-6.1-sol", {"reasoning_effort": "low"}), TEXT, 2.0, 10.0),
    **{f"gpt-oss-{size}-{effort}": Model(f"gpt-oss-{size} ({effort})", "reference", ("groq", f"openai/gpt-oss-{size}", {"reasoning_effort": effort, "temperature": 0}), TEXT, i, o)
       for size, i, o in (("120b", 0.15, 0.60), ("20b", 0.075, 0.30)) for effort in ("medium", "low")},
    "gpt-audio-1.5": Model("gpt-audio-1.5", "reference", ("openai", "gpt-audio-1.5", {}), AUDIO),
    "stt-gpt-6.1-sol": Model("Speech-to-text, then GPT-6.1 Sol (low)", "reference", ("transcribe", "gpt-6.1-sol-low", {}), AUDIO),
    "stt-d1.3-ultra": Model("Speech-to-text, then Liquid d1.3-ultra", "reference", ("transcribe", "liquid-d1.3-ultra", {}), AUDIO),
}
