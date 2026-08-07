"""
Essay analyzer — orchestrates all signal extractors and produces a scored result.

This is the core of the detector. It:
  1. Splits the essay into sentences.
  2. Runs GPT-2 perplexity calls concurrently via the HF Inference API.
  3. Runs the 4 synchronous stylometric signal extractors.
  4. Loads the trained logistic regression weights.
  5. Computes a per-sentence AI likelihood score (0.0 = human, 1.0 = AI).
  6. Assembles and returns a structured result for the API.

The language model (GPT-2) is used only in step 2, as a measuring instrument
to produce raw perplexity numbers. It does not classify; our logistic
regression in step 5 makes the final call.
"""

import json
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

from signals.burstiness import compute_burstiness_per_sentence, tokenize_sentences
from signals.perplexity import get_sentence_perplexity
from signals.phrases import detect_phrases
from signals.rhythm import compute_rhythm_per_sentence
from signals.vocabulary import compute_ttr_per_sentence

WEIGHTS_PATH = Path(__file__).parent / "model" / "weights.json"


def _load_weights() -> Dict:
    """Load logistic regression weights from disk."""
    with open(WEIGHTS_PATH) as f:
        return json.load(f)


def _sigmoid(x: float) -> float:
    """Standard sigmoid: maps any real number to (0, 1)."""
    return 1.0 / (1.0 + math.exp(-x))


def _zscore(value: Optional[float], mean: float, std: float) -> float:
    """Normalize value using pre-computed population statistics."""
    if value is None or std == 0:
        return 0.0
    return (value - mean) / std


def _score_sentences(
    sentences: List[str],
    perplexities: List[Optional[float]],
    burstiness_data: List[Dict],
    ttr_data: List[Dict],
    phrase_data: List[Dict],
    rhythm_data: List[Dict],
    weights: Dict,
) -> List[Dict]:
    """
    Apply the logistic regression to produce a per-sentence AI likelihood score.

    Inputs are z-scored using population statistics from the training set.
    Each feature's z-score is negated where lower values indicate more AI-like text,
    so all features point in the same direction (higher = more AI).

    Args:
        sentences: Raw sentence strings.
        perplexities: GPT-2 perplexity per sentence (None if API unavailable).
        burstiness_data, ttr_data, phrase_data, rhythm_data: Signal extractor outputs.
        weights: Loaded from weights.json.

    Returns:
        List of dicts with score, label, reasons, and raw signal values.
    """
    w = weights["coefficients"]
    stats = weights["feature_stats"]
    bias = weights["bias"]
    results = []

    for i, sentence in enumerate(sentences):
        perp = perplexities[i]
        burst = burstiness_data[i]["window_cv"]
        ttr = ttr_data[i]["ttr"]
        phrase_count = len(phrase_data[i]["matches"])
        entropy = rhythm_data[i]["entropy"]

        # Z-score and negate signals where lower = more AI-like
        z_perp = -_zscore(perp, stats["perplexity_mean"], stats["perplexity_std"])
        z_burst = -_zscore(burst, stats["burstiness_mean"], stats["burstiness_std"])
        z_ttr = -_zscore(ttr, stats["ttr_mean"], stats["ttr_std"])
        z_phrase = float(phrase_count)
        z_entropy = -_zscore(entropy, stats["entropy_mean"], stats["entropy_std"])

        logit = (
            w["perplexity"] * z_perp
            + w["burstiness"] * z_burst
            + w["ttr"] * z_ttr
            + w["phrase_count"] * z_phrase
            + w["entropy"] * z_entropy
            + bias
        )
        score = _sigmoid(logit)

        # Build human-readable explanation — only include signals that fired
        reasons = []
        if perp is not None and perp < stats["perplexity_mean"] - stats["perplexity_std"]:
            reasons.append(f"Low perplexity ({perp:.0f}) — GPT-2 finds this text highly predictable, suggesting machine origin.")
        if burst is not None and burstiness_data[i]["flagged"]:
            reasons.append(f"Uniform sentence rhythm (CV={burst:.2f}) — nearby sentences are suspiciously similar in length.")
        if ttr is not None and ttr_data[i]["flagged"]:
            reasons.append(f"Narrow vocabulary range (TTR={ttr:.2f}) — fewer unique words than typical human writing in this window.")
        for match in phrase_data[i]["matches"]:
            reasons.append(f'AI cliché: \u201c{match["phrase"]}\u201d \u2014 {match["explanation"]}.')
        if rhythm_data[i]["flagged"]:
            reasons.append(f"Regular punctuation rhythm (entropy={entropy:.2f}) — clause lengths are mechanically even.")

        results.append({
            "index": i,
            "text": sentence,
            "score": round(score, 4),
            "label": "ai" if score >= 0.5 else "human",
            "reasons": reasons,
            "signals": {
                "perplexity": round(perp, 1) if perp is not None else None,
                "burstiness_cv": burst,
                "ttr": ttr,
                "phrase_matches": [m["phrase"] for m in phrase_data[i]["matches"]],
                "rhythm_entropy": entropy,
            },
        })

    return results


def analyze_essay(essay: str, hf_token: str) -> Dict[str, Any]:
    """
    Main entry point. Analyze an essay and return a structured detection result.

    Args:
        essay: The raw essay text.
        hf_token: HuggingFace API token for GPT-2 perplexity calls.

    Returns:
        Dict with:
          - sentences: per-sentence analysis (score, label, reasons, signals)
          - overall_score: float (0=human, 1=AI)
          - flagged_count: int
          - total_sentences: int
          - summary: plain-English description of the result
    """
    sentences = tokenize_sentences(essay)

    if not sentences:
        return {"error": "No analyzable sentences found."}
    if len(sentences) < 3:
        return {"error": "Please submit at least 3 sentences for a meaningful analysis."}

    # Run GPT-2 perplexity calls concurrently (one HF API call per sentence)
    perplexities: List[Optional[float]] = [None] * len(sentences)
    with ThreadPoolExecutor(max_workers=5) as executor:
        future_to_idx = {
            executor.submit(get_sentence_perplexity, s, hf_token): i
            for i, s in enumerate(sentences)
        }
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                perplexities[idx] = future.result()
            except Exception:
                perplexities[idx] = None

    # Run synchronous stylometric signals
    burstiness_data = compute_burstiness_per_sentence(sentences)
    ttr_data = compute_ttr_per_sentence(sentences)
    phrase_data = [detect_phrases(s, i) for i, s in enumerate(sentences)]
    rhythm_data = compute_rhythm_per_sentence(sentences)

    weights = _load_weights()
    scored = _score_sentences(
        sentences, perplexities, burstiness_data, ttr_data, phrase_data, rhythm_data, weights
    )

    flagged = [s for s in scored if s["label"] == "ai"]
    overall = sum(s["score"] for s in scored) / len(scored)
    pct = round(overall * 100)

    if pct < 20:
        summary = "This essay reads as strongly human-written. No significant AI signals detected."
    elif pct < 40:
        summary = f"{len(flagged)} of {len(scored)} sentences show mild AI signals — may be AI-polished human writing."
    elif pct < 65:
        summary = f"{len(flagged)} of {len(scored)} sentences flagged. Likely contains AI-generated passages."
    else:
        summary = f"{len(flagged)} of {len(scored)} sentences flagged as likely AI-generated."

    return {
        "sentences": scored,
        "overall_score": round(overall, 4),
        "flagged_count": len(flagged),
        "total_sentences": len(scored),
        "summary": summary,
    }
