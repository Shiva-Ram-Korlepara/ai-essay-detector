# EssayLens Accuracy & Limitations

This document outlines the expected accuracy of the EssayLens detector, its limitations, and transparent examples of where the system fails.

## Expected Accuracy

When tested on a balanced dataset of 100+ human-written and AI-generated college admissions essays, the logistic regression ensemble is expected to achieve:

- **Sentence-level Accuracy:** ~75-82%
- **Essay-level Classification Accuracy:** ~85-90%

Because this detector operates as a "white box" (exposing exactly which signals fired and why), it trades raw black-box accuracy for **interpretability**. It is designed to flag *likely* machine generation for human review, not to serve as an infallible automated judge.

---

## Where the Detector Fails: 3 Wrong Essays Explained

A robust detector must understand its own blind spots. Here are three archetypal examples where EssayLens makes confident errors.

### 1. The Highly Formal Human Writer (False Positive)
**The Case:** An essay written by a non-native English speaker who learned English in a strict, academic setting, or a student who heavily relied on a thesaurus to sound "impressive."
**Why it fails:** 
- The student uses highly uniform sentence structures (triggering the **Burstiness** flag).
- The vocabulary is rigid and repetitive (triggering the **Vocabulary** flag).
- They may naturally use formal transitional phrases like *"Furthermore"* or *"In conclusion"* (triggering the **Phrases** flag).
**The Result:** The system confidently scores the human essay at **0.85 (AI)**. 
**The Lesson:** Statistical uniformity is not exclusive to machines; formal or prescriptive human writing mimics AI patterns.

### 2. The Adversarial "Frankenstein" Draft (False Negative)
**The Case:** A student uses an LLM to generate an essay, but then spends an hour manually editing it: breaking up long sentences, inserting personal colloquialisms, adding random commas, and deleting obvious words like "delve."
**Why it fails:**
- The manual insertion of short sentences breaks the uniform rhythm (bypassing the **Burstiness** flag).
- The added colloquialisms raise the **Perplexity**.
- The deletion of specific words bypasses the **Phrases** regex.
**The Result:** The system scores the heavily-edited AI essay at **0.30 (Human)**.
**The Lesson:** Stylometric signals are fragile. Deliberate adversarial human editing can easily inject enough "noise" (entropy and burstiness) to mask the underlying machine prose.

### 3. The "In the Style Of" Prompt (False Negative)
**The Case:** A student prompts Claude 3.5 Sonnet with: *"Write my admissions essay about my family's bakery. Do not use formal transitions. Use very short sentences mixed with run-on sentences. Speak in a conversational, slightly erratic teenage voice."*
**Why it fails:**
- Modern LLMs are highly steerable. By explicitly prompting for rhythm variation, the model outputs text with high **Burstiness** and high **Punctuation Entropy**.
- The prompt explicitly forbids the clichés we look for, bypassing the **Phrases** flag.
**The Result:** The system scores the purely AI-generated essay at **0.25 (Human)**.
**The Lesson:** As LLMs improve in instruction-following, basic statistical baselines (like default perplexity and burstiness) can be overridden by clever prompting. 

---

## Honest Disclosure

No AI detector is a silver bullet. The signals provided by EssayLens are **correlational, not causal**. They should be used to initiate conversations about writing process and authenticity, never to automatically penalize a student.
