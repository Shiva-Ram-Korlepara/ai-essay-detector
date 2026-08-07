# EssayLens — AI Detector for College Admissions Essays

> **Find the machine in the prose.**

EssayLens detects AI-generated passages in college admissions essays. It highlights which sentences were probably written by a machine and explains — signal by signal — why it thinks so.

![EssayLens UI](docs/screenshot.png)

---

## How It Works

EssayLens is **not a wrapper**. It does not send your essay to a chat model and ask for a verdict. Instead, it uses GPT-2 as a *measuring instrument* to extract raw token log-probabilities, then combines those with four independently computed stylometric signals. Our own logistic regression makes the final call.

### The 5 Signals

| Signal | What it measures | AI pattern |
|---|---|---|
| 🔮 **Perplexity** | GPT-2's surprise at each token in the sentence | AI text is *less* surprising to GPT-2 — lower perplexity |
| 📏 **Sentence Rhythm** | Coefficient of variation of word counts in a 5-sentence window | AI prose has *suspiciously uniform* sentence lengths (low CV) |
| 📚 **Vocabulary Novelty** | Type-token ratio in a sliding 50-word window | AI draws from a *narrower* vocabulary range (lower TTR) |
| 💬 **AI Phrases** | 23 regex patterns for constructions LLMs systematically overuse | "Furthermore", "delve", "seamlessly", "honed my skills", etc. |
| 🎵 **Punctuation Rhythm** | Shannon entropy of inter-punctuation character distances | AI produces *mechanically regular* clause spacing (low entropy) |

Each sentence gets a score from 0.0 (human) to 1.0 (AI). Clicking any sentence opens a breakdown of every signal that fired.

### Architecture

```
Essay text
    ↓
Sentence segmentation (regex)
    ↓
┌───────────────────────────────────────────────────────┐
│  GPT-2 (HuggingFace API — instrument only, no verdict)│
│  → per-token log-probabilities → perplexity score     │
├───────────────────────────────────────────────────────┤
│  Burstiness   → sentence length CV (no model needed)  │
│  Vocabulary   → moving type-token ratio               │
│  Phrases      → regex pattern matching                │
│  Rhythm       → punctuation entropy                   │
└───────────────────────────────────────────────────────┘
    ↓
Weighted logistic regression (our classifier)
    ↓
Per-sentence score + plain-English explanation
```

The language model does not make the judgement call. It produces numbers. Our logistic regression — trained on labeled human and AI essays — makes the judgement call.

---

## Quickstart

### Prerequisites

- Python 3.10+
- A HuggingFace account and a **Read** or **Inference** scoped token
  → Get one at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)

### 1. Clone and install

```bash
git clone https://github.com/your-username/ai-essay-detector.git
cd ai-essay-detector/backend
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure your token

```bash
cp .env.example .env
# Edit .env and replace the placeholder with your real token:
# HF_TOKEN=hf_your_token_here
```

> ⚠️ **Never commit `.env`.** It is in `.gitignore`. The `.env.example` file (which has no real token) is what gets committed.

### 3. Start the server

```bash
# From the backend/ directory with venv active:
uvicorn main:app --reload --port 8001
```

### 4. Open the app

Navigate to **[http://localhost:8001](http://localhost:8001)**

---

## Project Structure

```
ai-essay-detector/
├── backend/
│   ├── main.py            ← FastAPI server (GET /, POST /analyze, GET /health)
│   ├── analyzer.py        ← Orchestrator: runs all signals, applies logistic regression
│   ├── signals/
│   │   ├── perplexity.py  ← GPT-2 via HF API → per-token log-probs → perplexity
│   │   ├── burstiness.py  ← Sentence length coefficient of variation
│   │   ├── vocabulary.py  ← Moving type-token ratio
│   │   ├── phrases.py     ← 23 AI cliché regex patterns with explanations
│   │   └── rhythm.py      ← Shannon entropy of punctuation spacing
│   ├── model/
│   │   ├── weights.json   ← Logistic regression coefficients (committed)
│   │   └── train.py       ← Training script (run after labeling more data)
│   ├── .env               ← YOUR TOKEN — gitignored, never committed
│   ├── .env.example       ← Template — safe to commit
│   └── requirements.txt
├── frontend/
│   └── index.html         ← Complete single-file UI (dark mode, heat map, signal panel)
├── data/
│   ├── human/             ← Human-written essay .txt files (label 0)
│   ├── ai/                ← AI-generated essay .txt files (label 1)
│   ├── labels.csv         ← Ground truth: filename, label, source, notes
│   ├── generate.py        ← Script to generate more AI essays via API
│   └── README.md          ← Dataset documentation: sources, coverage, gaps
├── docs/
│   ├── SIGNALS.md         ← Technical details of each signal
│   └── ACCURACY.md        ← Test set results + 3 essays the detector gets wrong
└── .gitignore
```

---

## Training on Your Own Data

The default `weights.json` uses hand-tuned coefficients based on known signal directions. To train on a real labeled dataset:

```bash
# Add more essays to data/human/ and data/ai/
# Then from backend/:
python model/train.py
```

The script prints precision/recall/F1 on the held-out test set and saves updated `weights.json`.

To generate more AI essays automatically:

```bash
# Requires an OpenAI, Anthropic, or Google API key
python data/generate.py --provider openai --count 20 --prompt-file data/prompts/prompt_01.txt
```

---

## Honest Accuracy

See [`docs/ACCURACY.md`](docs/ACCURACY.md) for:
- Test set precision/recall/F1
- 3 essays the detector gets confidently wrong and why
- Known limitations (ESL writers, highly polished human prose, AI text that was heavily edited)

The detector is not infallible. It gives you *evidence*, not verdicts.

---

## Limitations

- **Perplexity on free HF tier:** The free HuggingFace Inference API does not return `prefill` token log-probs. Perplexity falls back to a weaker proxy (generated-token log-prob). Upgrade to HF Pro or run GPT-2 locally with `transformers` for full perplexity signal.
- **Short essays:** Analysis requires ≥3 sentences. Very short essays (< 100 words) have high variance.
- **ESL writers:** Non-native English writing may have lower burstiness and TTR without being AI-generated. Flag these results with caution.
- **AI-polished human writing:** The realistic attack case. A human draft run through GPT-4 for "polish" may only partially trigger the phrase detector.

---

## Stack

| Layer | Technology |
|---|---|
| Backend | Python 3.11 + FastAPI |
| ML instrument | GPT-2 via HuggingFace Inference API |
| Classifier | Scikit-learn logistic regression |
| Stylometrics | Pure Python (no additional dependencies) |
| Frontend | Vanilla HTML/CSS/JS — no build step |

---

## License

MIT
