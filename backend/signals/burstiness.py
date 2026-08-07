"""
Burstiness signal extractor.

Measures variation in sentence lengths across the essay using a sliding window.

Human writers naturally alternate between short, punchy sentences and long,
clause-heavy ones. AI models produce sentences of suspiciously similar lengths.
The coefficient of variation (σ/μ) of sentence word counts in a local window
is measurably lower in AI text than in human writing.
"""

import re
from typing import Dict, List, Optional

WINDOW_SIZE = 5
LOW_BURSTINESS_THRESHOLD = 0.20  # CV below this is suspiciously uniform


def tokenize_sentences(text: str) -> List[str]:
    """Split text into sentences on sentence-ending punctuation."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sentences if len(s.strip()) > 10]


def _word_count(sentence: str) -> int:
    """Return number of whitespace-separated words in a sentence."""
    return len(sentence.split())


def compute_burstiness_per_sentence(sentences: List[str]) -> List[Dict]:
    """
    Compute a burstiness score for each sentence based on its local window.

    Args:
        sentences: List of sentence strings.

    Returns:
        List of dicts, one per sentence:
          - sentence_index: int
          - window_cv: float | None  (coefficient of variation of word counts)
          - flagged: bool  (True = CV is suspiciously low, AI-like)
          - window_lengths: List[int]  (word counts in the window)
    """
    lengths = [_word_count(s) for s in sentences]
    results = []

    for i in range(len(sentences)):
        half = WINDOW_SIZE // 2
        start = max(0, i - half)
        end = min(len(sentences), i + half + 1)
        window = lengths[start:end]

        if len(window) < 2:
            results.append({"sentence_index": i, "window_cv": None, "flagged": False, "window_lengths": window})
            continue

        mean = sum(window) / len(window)
        variance = sum((x - mean) ** 2 for x in window) / len(window)
        cv = (variance ** 0.5) / mean if mean > 0 else 0.0

        results.append({
            "sentence_index": i,
            "window_cv": round(cv, 4),
            "flagged": cv < LOW_BURSTINESS_THRESHOLD,
            "window_lengths": window,
        })

    return results
