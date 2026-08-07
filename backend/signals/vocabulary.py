"""
Vocabulary novelty signal extractor.

Measures type-token ratio (TTR) in a sliding window.
TTR = unique_words / total_words in the window.

Human writers introduce new vocabulary as the essay progresses.
AI models draw from a narrower set of constructions per context,
causing TTR to remain lower than in human writing.

A 50-word sliding window makes TTR comparable across texts of different lengths.
"""

import re
from typing import Dict, List, Optional

WINDOW_WORDS = 50
LOW_TTR_THRESHOLD = 0.55  # Below this, vocabulary is unusually narrow


def _tokenize_words(text: str) -> List[str]:
    """Lowercase and extract alphabetic word tokens."""
    return [w.lower() for w in re.findall(r"[a-zA-Z']+", text)]


def compute_ttr_per_sentence(sentences: List[str]) -> List[Dict]:
    """
    Compute moving-window TTR for each sentence.

    Args:
        sentences: List of sentence strings.

    Returns:
        List of dicts:
          - sentence_index: int
          - ttr: float | None
          - flagged: bool
          - window_word_count: int
    """
    # Build flat word list with sentence boundary markers
    word_positions = []  # (word, sentence_index)
    for i, s in enumerate(sentences):
        for w in _tokenize_words(s):
            word_positions.append((w, i))

    results = []

    for i in range(len(sentences)):
        sent_indices = [j for j, (_, si) in enumerate(word_positions) if si == i]
        if not sent_indices:
            results.append({"sentence_index": i, "ttr": None, "flagged": False, "window_word_count": 0})
            continue

        center = (sent_indices[0] + sent_indices[-1]) // 2
        half = WINDOW_WORDS // 2
        start = max(0, center - half)
        end = min(len(word_positions), center + half)
        window_words = [w for w, _ in word_positions[start:end]]

        if not window_words:
            results.append({"sentence_index": i, "ttr": None, "flagged": False, "window_word_count": 0})
            continue

        ttr = len(set(window_words)) / len(window_words)
        results.append({
            "sentence_index": i,
            "ttr": round(ttr, 4),
            "flagged": ttr < LOW_TTR_THRESHOLD,
            "window_word_count": len(window_words),
        })

    return results
