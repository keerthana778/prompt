"""Minimal Option-B prototype comparing a naive LLM baseline vs. the SynIndic pipeline."""

import getpass
import json
import os
from pathlib import Path
import sys

from google import genai
from google.genai import errors, types


def load_dotenv(env_path: str | Path = Path(__file__).resolve().parent / ".env") -> None:
    """Populate os.environ from a local .env file without overwriting existing vars."""
    path = Path(env_path)
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_dotenv()

DEFAULT_MODELS = [
    m
    for m in [
        os.environ.get("GEMINI_MODEL"),
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
    ]
    if m
]

SYNINDIC_SCHEMA = {
    "type": "OBJECT",
    "required": [
        "module_d_normalization",
        "module_a_sister_examples",
        "module_b_cross_lingual_thought",
        "module_c_final_response",
    ],
    "properties": {
        "module_d_normalization": {
            "type": "OBJECT",
            "required": [
                "detected_language",
                "language_family",
                "normalized_text",
                "intent_and_tone",
            ],
            "properties": {
                "detected_language": {"type": "STRING"},
                "language_family": {"type": "STRING"},
                "normalized_text": {"type": "STRING"},
                "intent_and_tone": {"type": "STRING"},
            },
        },
        "module_a_sister_examples": {
            "type": "ARRAY",
            "items": {"type": "STRING"},
        },
        "module_b_cross_lingual_thought": {"type": "STRING"},
        "module_c_final_response": {"type": "STRING"},
    },
}

SYNINDIC_INSTRUCTION = (
    "You are the SynIndic (Synthesized Indic) intent-preserving pipeline. "
    "Process the user's input strictly through these four modules:\n"
    "1. Module D (Robust Input Normalization): Detect the language/code-mix and "
    "language family (e.g., Indo-Aryan or Dravidian), normalize Romanized/noisy "
    "spelling without losing meaning, and extract the underlying intent and social tone.\n"
    "2. Module A (Multi-Source Contextual Retrieval): Dynamically synthesize 2 short "
    "parallel examples from sister languages in the same language family plus English "
    "that carry a similar idiom, cultural nuance, or pragmatic intent.\n"
    "3. Module B (Semantic Alignment & Cross-Lingual Thought): Reason step-by-step "
    "about non-literal idioms, cultural context, and user intent so nothing is distorted.\n"
    "4. Module C (Cultural & Pragmatic Refinement): Write the final reply in the user's "
    "preferred language, script mix, and politeness register."
)


def get_client(interactive: bool = True) -> genai.Client:
    """Create a Gemini API client using GEMINI_API_KEY or an optional hidden prompt."""
    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key and interactive:
        api_key = getpass.getpass("Paste your GEMINI_API_KEY (input hidden): ").strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY is required (set it in .env or environment).")
    return genai.Client(api_key=api_key)


def generate_with_fallback(
    client: genai.Client, contents: str, config: types.GenerateContentConfig | None = None
) -> tuple[str, str]:
    """Call Gemini and fall back across Flash models on transient 5xx errors."""
    last_err = None
    for model in DEFAULT_MODELS:
        try:
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
            return (response.text or "").strip(), model
        except errors.ServerError as exc:
            last_err = exc
    raise last_err


def run_baseline(client: genai.Client, query: str) -> tuple[str, str]:
    """Run a direct single-prompt baseline without intent normalization."""
    return generate_with_fallback(client, query)


def run_synindic(client: genai.Client, query: str) -> tuple[dict, str]:
    """Run the 4-module SynIndic pipeline and return structured module outputs."""
    text, model = generate_with_fallback(
        client,
        f"{SYNINDIC_INSTRUCTION}\n\nUser input: {query}",
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_json_schema=SYNINDIC_SCHEMA,
        ),
    )
    return json.loads(text), model


def print_comparison(query: str, baseline: str, synindic: dict) -> None:
    """Display Baseline vs. SynIndic module outputs in the terminal."""
    mod_d = synindic["module_d_normalization"]
    print("\n" + "=" * 60)
    print(f"INPUT: {query}")
    print("=" * 60)

    print("\n--- [1] NAIVE BASELINE (Direct Prompt) ---")
    print(baseline)

    print("\n--- [2] SYNINDIC FRAMEWORK ---")
    print(f"[Module D - Normalization]")
    print(f"  Language / Family : {mod_d['detected_language']} ({mod_d['language_family']})")
    print(f"  Normalized Text   : {mod_d['normalized_text']}")
    print(f"  Intent & Tone     : {mod_d['intent_and_tone']}")

    print(f"\n[Module A - Dynamic Sister-Language Context]")
    for idx, ex in enumerate(synindic["module_a_sister_examples"], start=1):
        print(f"  {idx}. {ex}")

    print(f"\n[Module B - Cross-Lingual Thought]")
    print(f"  {synindic['module_b_cross_lingual_thought']}")

    print(f"\n[Module C - Culturally Refined Response]")
    print(f"  {synindic['module_c_final_response']}")
    print("=" * 60 + "\n")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    query = " ".join(sys.argv[1:]).strip()
    if not query:
        query = input("Enter a prompt (e.g., Hinglish, Kannada, Hindi, Tamil): ").strip()
    if not query:
        print("No prompt entered. Exiting.")
        return

    client = get_client()
    print("\nRunning Baseline + SynIndic...")
    baseline, base_model = run_baseline(client, query)
    synindic, syn_model = run_synindic(client, query)
    print(f"(Models used -> Baseline: {base_model}, SynIndic: {syn_model})")
    print_comparison(query, baseline, synindic)


if __name__ == "__main__":
    main()
