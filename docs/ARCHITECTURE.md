# EssayLens Architecture

The goal of EssayLens is to detect AI-generated admissions essays without just wrapping an existing LLM classifier. Black-box classifiers are opaque and don't give users a reason for their verdict. Instead, EssayLens extracts specific statistical signals from the text and runs them through a deterministic logistic regression model.

## Signal Extraction

The backend evaluates five separate signals for every sentence in an essay. 

**Perplexity:** Language models pick the most likely next word, so their output is usually highly predictable. The system uses the HuggingFace Inference API to pass the sentence to GPT-2. It extracts the raw log-probabilities of the generated tokens and averages them to get a perplexity score. Lower perplexity means the text is more predictable, which points heavily toward AI generation. 

**Burstiness:** Human writing has a natural rhythm (short sentences mixed with long, complex ones). LLMs tend to output sentences of very similar lengths. The backend uses a 5-sentence sliding window to calculate the Coefficient of Variation (CV) for word counts. A low CV flags the mechanical pacing typical of an LLM.

**Vocabulary Novelty:** Humans naturally introduce new words as they write. LLMs recycle high-probability words within their context window. The system calculates a moving Type-Token Ratio (TTR) over a 50-word window to measure this lexical diversity.

**Pattern Matching:** Models tuned with RLHF fall back on specific structural templates. A regex engine scans for 23 common AI phrases (like "Furthermore" or "honed my skills"). This acts as a hard categorical signal.

**Punctuation Entropy:** The distance between punctuation marks is binned to calculate Shannon entropy. High entropy means varied clause lengths (human), while low entropy means perfectly parallel clause spacing (AI).

## The Classifier

The final decision isn't made by an LLM. The raw values from the five signals are normalized using Z-scores and passed into a scikit-learn logistic regression model. This outputs a final probability score between 0.0 and 1.0. 

Because the classification is done by a simple logistic regression rather than a neural network, the system can exactly quantify why a sentence was flagged by looking at the weights of the intermediate signals.

## Limitations

The detector isn't perfect and has a few known failure modes:
* **Formal writing false positives:** Non-native English speakers or students writing in a highly rigid, academic style often produce text with low burstiness and repetitive phrasing, which the system can misclassify as AI.
* **Adversarial editing:** If a student generates an essay with an LLM and then manually injects short sentences, deletes common AI phrases, and changes punctuation, they introduce enough entropy to trick the statistical thresholds.
* **Prompt engineering:** Prompting a model to specifically write with erratic pacing or in a conversational tone can bypass the burstiness and entropy checks entirely.
