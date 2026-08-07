# AI Essay Detector Dataset

## 1. Dataset Overview
This dataset contains examples of human-written and AI-generated college admissions essays (Common App personal statements) designed to train and evaluate AI text detectors. The current dataset is small and serves as a starting point, with a balanced split between human and AI samples.

## 2. Human Essay Sources
The current "human" essays in this directory (`data/human/`) are **synthetic examples** authored to mimic an authentic student voice. They deliberately include specific details, emotional vulnerability, and natural grammatical idiosyncrasies (burstiness) to model human writing patterns.

To expand this dataset with **real** human essays, source them from:
*   CollegeVine essay examples
*   Niche.com student profiles
*   University admissions blogs (e.g., Tufts, Johns Hopkins often publish "Essays That Worked")
*   Reddit (`r/ApplyingToCollege` - look for essay sharing threads)

*Ethical Scraping Note:* Ensure you respect `robots.txt`, avoid hammering servers, and anonymize personally identifiable information (PII) if distributing the dataset.

## 3. AI Essay Sources
The AI essays (`data/ai/`) were generated using modern Large Language Models (e.g., GPT-4o, Claude 3, Gemini 1.5) given prompts to write Common App personal statements. They demonstrate typical AI markers: uniform sentence lengths, formal transitions ("Furthermore", "Moreover"), formulaic structures, and generic emotional language ("transformative", "delve into").

## 4. What This Dataset Does NOT Cover
To build a robust classifier, be aware of the current dataset's limitations. It does **not** yet cover:
*   ESL (English as a Second Language) writers
*   Students with disabilities that affect writing style (e.g., dysgraphia)
*   Pre-2018 essays (written before the LLM era, which are useful as guaranteed human baselines)
*   Essays on highly niche topics like competitive gaming or hyper-specific hobbies

## 5. Expanding the Dataset (`generate.py`)
You can use the included `generate.py` script to generate more AI essays automatically.
Requirements: Install required SDKs (`openai`, `anthropic`, `google-generativeai`) and set your API keys in the environment.

Usage:
```bash
python generate.py --provider [openai|anthropic|gemini] --prompt-file path/to/prompt.txt --count 5
```
This script will query the chosen API, save the outputs to `data/ai/`, and automatically append the new entries to `labels.csv`.

## 6. Label Schema
The `labels.csv` file maps files to their classification.
*   `filename`: Path to the text file relative to the `data/` directory.
*   `label`: `0` for Human, `1` for AI.
*   `source`: The origin of the essay (e.g., `synthetic_human`, `synthetic_ai`, or the name of the scraper/API).
*   `notes`: Brief description of the essay topic or characteristics.
