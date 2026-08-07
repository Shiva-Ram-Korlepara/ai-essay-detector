"""
AI cliché phrase detector.

Detects constructions that LLMs systematically overuse in college admissions
contexts. Identified empirically from a corpus of AI-generated essays.

This is a categorical signal: phrase present/absent. It is most useful as
a strong positive indicator — when a phrase is found, the sentence is very
likely AI-influenced. Absence of these phrases is NOT evidence of human writing.
"""

import re
from typing import Any, Dict, List

# Each entry: (regex_pattern, plain-English explanation for the UI)
AI_PHRASE_PATTERNS: List[tuple] = [
    # Discourse connectives AI overuses
    (r"\bfurthermore\b", "AI overuses 'furthermore' as a discourse connector"),
    (r"\bmoreover\b", "Overly formal connector common in AI paragraph transitions"),
    (r"\bnevertheless\b", "Formal adversative rare in authentic personal writing"),
    (r"\bin conclusion\b", "AI essays frequently use 'in conclusion' as a structural cue"),
    (r"\bit is worth noting\b", "Formulaic hedge phrase characteristic of AI academic prose"),
    (r"\bit is important to note\b", "Another AI-preferred hedge construction"),
    # Admissions clichés AI amplifies
    (r"\bi have always been passionate about\b", "A well-documented AI admissions formula"),
    (r"\bthis experience (has |)taught me\b", "Template phrase AI uses for personal-growth narratives"),
    (r"\bi am deeply committed to\b", "AI-preferred declaration of intent"),
    (r"\bhoned my (skills|abilities|craft)\b", "AI overuses 'honed' to describe skill development"),
    (r"\bnavigating the complexities\b", "Vague sophistication marker produced frequently by AI"),
    (r"\binvaluable (lessons|experiences|insights)\b", "Superlative-noun pairing common in AI reflection passages"),
    (r"\bunique tapestry\b", "A notorious AI phrase in personal essays"),
    (r"\bfostered a deep\b", "AI-preferred phrasing for describing relationship to a subject"),
    (r"\btransformative (experience|journey|opportunity)\b", "AI's default vocabulary for personal growth"),
    (r"\bholistic (approach|understanding|perspective)\b", "Overused buzzword in AI-generated admissions content"),
    (r"\bseamlessly\b", "AI overuses 'seamlessly' to describe fluency or transition"),
    (r"\bdelve\b", "Well-documented AI tendency — 'delve' appears at anomalous rates in LLM output"),
    # Structural AI templates
    (r"\bnot only .{5,50} but also\b", "Parallel 'not only… but also' used mechanically by AI"),
    (r"\bin (today's|the modern|our) (world|society|age)\b", "AI frequently opens with this broad framing"),
    (r"\bdiverse (tapestry|perspectives|backgrounds)\b", "AI phrase for multicultural contexts"),
    (r"\ba testament to\b", "AI-preferred phrase for emphasizing significance"),
    (r"\bsparkled with\b", "Decorative metaphor AI produces in creative passages"),
]


def detect_phrases(sentence: str, sentence_index: int) -> Dict[str, Any]:
    """
    Check a sentence for AI cliché phrases.

    Args:
        sentence: The sentence text.
        sentence_index: Position in essay (for UI cross-referencing).

    Returns:
        Dict with:
          - sentence_index: int
          - matches: List[{phrase, explanation, span}]
          - flagged: bool
    """
    lower = sentence.lower()
    matches = []

    for pattern, explanation in AI_PHRASE_PATTERNS:
        for m in re.finditer(pattern, lower):
            matches.append({
                "phrase": sentence[m.start():m.end()],
                "explanation": explanation,
                "span": [m.start(), m.end()],
            })

    return {
        "sentence_index": sentence_index,
        "matches": matches,
        "flagged": len(matches) > 0,
    }
