"""
Punctuation rhythm signal extractor.

Measures the Shannon entropy of inter-punctuation character distances within
a paragraph context window.

Human writers use punctuation expressively: em-dashes for asides, ellipses
for trailing thoughts, varied comma placement that creates irregular spacing.
This results in high entropy.

AI models produce structurally parallel sentences with predictable clause
lengths. When punctuation arrives at regular intervals, entropy drops
measurably — a signal of machine-like regularity.
"""

import math
import re
from typing import Dict, List

PUNCTUATION_RE = re.compile(r'[,;:!?\.\.\-\u2014\u2026]')
LOW_ENTROPY_THRESHOLD = 1.0  # Below this = mechanically regular rhythm


def _inter_punct_distances(text: str) -> List[int]:
    """Return character distances between consecutive punctuation marks."""
    positions = [m.start() for m in PUNCTUATION_RE.finditer(text)]
    if len(positions) < 2:
        return []
    return [positions[i + 1] - positions[i] for i in range(len(positions) - 1)]


def _shannon_entropy(values: List[int], bucket_size: int = 5) -> float:
    """Compute Shannon entropy with values binned into fixed-width buckets."""
    if not values:
        return 0.0
    counts: Dict[int, int] = {}
    for v in values:
        b = v // bucket_size
        counts[b] = counts.get(b, 0) + 1
    total = sum(counts.values())
    return -sum((c / total) * math.log2(c / total) for c in counts.values() if c > 0)


def compute_rhythm_per_sentence(sentences: List[str], window: int = 3) -> List[Dict]:
    """
    Compute punctuation rhythm entropy for each sentence using a local context window.

    Args:
        sentences: List of sentence strings.
        window: Number of sentences on each side to include for context.

    Returns:
        List of dicts:
          - sentence_index: int
          - entropy: float
          - flagged: bool  (True = low entropy, regular AI-like rhythm)
          - punct_count: int
    """
    results = []

    for i, _ in enumerate(sentences):
        start = max(0, i - window)
        end = min(len(sentences), i + window + 1)
        context = " ".join(sentences[start:end])

        distances = _inter_punct_distances(context)
        entropy = _shannon_entropy(distances)
        punct_count = len(PUNCTUATION_RE.findall(context))

        results.append({
            "sentence_index": i,
            "entropy": round(entropy, 4),
            "flagged": entropy < LOW_ENTROPY_THRESHOLD and punct_count >= 3,
            "punct_count": punct_count,
        })

    return results
