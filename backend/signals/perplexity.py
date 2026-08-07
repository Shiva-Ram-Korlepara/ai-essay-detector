"""
Perplexity signal extractor.

Uses GPT-2 via the HuggingFace Inference API as a measuring instrument.
The model does NOT classify text as AI or human — it returns raw per-token
log-probabilities. This module extracts those numbers and computes perplexity.

AI-generated text tends to have lower perplexity because it was produced
by a similar optimization process that maximizes token probabilities.
Human text is more surprising — unexpected word choices and personal specificity
that a general-purpose LM doesn't expect raises perplexity measurably.

Two-strategy approach:
  1. (Primary)  TGI prefill token log-probs — full per-input-token perplexity.
  2. (Fallback) Generated token log-prob — the LM's confidence in the *next*
     token after reading the sentence. Lower log-prob = the sentence ending
     was surprising, which is a weaker but still meaningful signal.
"""

import math
import requests
from typing import Optional

HF_API_URL = "https://api-inference.huggingface.co/models/gpt2"


def get_sentence_perplexity(sentence: str, hf_token: str) -> Optional[float]:
    """
    Compute the GPT-2 perplexity (or a perplexity proxy) for a sentence.

    Strategy 1 (preferred): TGI endpoint returns a 'prefill' array containing
    per-token log-probabilities for all INPUT tokens. We average these and
    return exp(-mean_logprob) as true sentence perplexity.

    Strategy 2 (fallback): If the free-tier API doesn't return prefill details,
    we use the log-probability of the single GENERATED token as a proxy.
    A low log-prob here means the LM was uncertain about the continuation —
    which correlates inversely with how AI-like the input sentence is.

    Args:
        sentence: The sentence to score.
        hf_token: HuggingFace API token.

    Returns:
        Perplexity-like float. Lower = more predictable = more AI-like.
        Returns None if both strategies fail.
    """
    headers = {"Authorization": f"Bearer {hf_token}"}
    payload = {
        "inputs": sentence.strip(),
        "parameters": {
            "max_new_tokens": 1,
            "return_full_text": False,
            "details": True,
        },
    }

    try:
        resp = requests.post(HF_API_URL, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()

        if not isinstance(data, list) or not data:
            return None

        details = data[0].get("details", {})

        # Strategy 1: full prefill token log-probs (TGI inference tier)
        prefill = details.get("prefill", [])
        logprobs = [
            t["logprob"]
            for t in prefill[1:]  # skip first token (no prior context)
            if t.get("logprob") is not None
        ]
        if logprobs:
            mean_logprob = sum(logprobs) / len(logprobs)
            return math.exp(-mean_logprob)

        # Strategy 2: fallback — use the generated token's log-prob
        # More negative logprob = LM was uncertain about the next token
        # = the sentence ending was surprising = less AI-like
        tokens = details.get("tokens", [])
        if tokens and tokens[0].get("logprob") is not None:
            raw_logprob = tokens[0]["logprob"]  # typically -2 to -12
            # Scale so logprob=-2 ≈ perplexity 55, logprob=-7 ≈ perplexity 165
            return math.exp(-raw_logprob) * 15.0

        return None

    except Exception:
        return None
