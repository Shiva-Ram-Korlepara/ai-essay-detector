"""
Trains a logistic regression model to detect AI-generated essays.

This script:
1. Reads human essays (label=0) from `../../data/human/` and AI essays (label=1) from `../../data/ai/`.
2. Computes 5 stylometric features per sentence using the signals modules.
3. Aggregates features to per-essay vectors (mean of sentence-level features).
4. Splits the data 80/20 train/test (seed=42).
5. Trains an sklearn LogisticRegression model.
6. Saves model weights and feature statistics to `weights.json`.
7. Prints a classification report on the test set.
8. Prints the 3 essays the model got most confidently wrong.

Run with: `python model/train.py` from the backend directory.
"""

import os
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from dotenv import load_dotenv

# Import signal extractors (assuming they are in the parent directory 'backend')
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))

from signals.burstiness import compute_burstiness_per_sentence, tokenize_sentences
from signals.perplexity import get_sentence_perplexity
from signals.phrases import detect_phrases
from signals.rhythm import compute_rhythm_per_sentence
from signals.vocabulary import compute_ttr_per_sentence

def load_essays(data_dir, label):
    """Loads essays from a directory and assigns a label."""
    essays = []
    labels = []
    filenames = []
    
    path = Path(__file__).resolve().parent.parent.parent / data_dir
    if not path.exists():
        print(f"Warning: Directory {path} not found. Skipping.")
        return essays, labels, filenames
        
    for file_path in path.glob("*.txt"):
        with open(file_path, "r", encoding="utf-8") as f:
            essays.append(f.read())
            labels.append(label)
            filenames.append(file_path.name)
            
    return essays, labels, filenames

def extract_features(essay, hf_token):
    """Computes the mean of sentence-level features for a single essay."""
    sentences = tokenize_sentences(essay)
    if not sentences:
        return None
        
    # Extract signals per sentence
    burstiness_data = compute_burstiness_per_sentence(sentences)
    ttr_data = compute_ttr_per_sentence(sentences)
    phrase_data = [detect_phrases(s, i) for i, s in enumerate(sentences)]
    rhythm_data = compute_rhythm_per_sentence(sentences)
    
    # Compute perplexity (handle missing token or API errors)
    perplexities = []
    if hf_token:
        for s in sentences:
            try:
                p = get_sentence_perplexity(s, hf_token)
                perplexities.append(p)
            except Exception:
                perplexities.append(None)
    else:
        perplexities = [None] * len(sentences)
        
    # Aggregate features (take the mean across sentences)
    valid_perplexities = [p for p in perplexities if p is not None]
    feat_perp = np.mean(valid_perplexities) if valid_perplexities else np.nan
    
    valid_burst = [b["window_cv"] for b in burstiness_data if b["window_cv"] is not None]
    feat_burst = np.mean(valid_burst) if valid_burst else np.nan
    
    valid_ttr = [t["ttr"] for t in ttr_data if t["ttr"] is not None]
    feat_ttr = np.mean(valid_ttr) if valid_ttr else np.nan
    
    feat_phrase = np.mean([len(p["matches"]) for p in phrase_data])
    feat_entropy = np.mean([r["entropy"] for r in rhythm_data])
    
    return [feat_perp, feat_burst, feat_ttr, feat_phrase, feat_entropy]

def main():
    # Load environment variables (for HF_TOKEN)
    load_dotenv()
    hf_token = os.environ.get("HF_TOKEN")
    
    if not hf_token:
        print("Warning: HF_TOKEN not found in environment. Perplexity feature will be ignored.")

    # 1. Read essays
    human_essays, human_labels, human_files = load_essays("data/human", 0)
    ai_essays, ai_labels, ai_files = load_essays("data/ai", 1)
    
    all_essays = human_essays + ai_essays
    all_labels = human_labels + ai_labels
    all_files = human_files + ai_files
    
    if not all_essays:
        print("No data found. Exiting.")
        return

    print(f"Loaded {len(human_essays)} human essays and {len(ai_essays)} AI essays.")

    # 2 & 3. Compute and aggregate features
    print("Extracting features...")
    X = []
    y = []
    valid_files = []
    
    for i, essay in enumerate(all_essays):
        feats = extract_features(essay, hf_token)
        if feats is not None:
            X.append(feats)
            y.append(all_labels[i])
            valid_files.append(all_files[i])
            
    X = np.array(X)
    y = np.array(y)
    
    # Handle NaN values (e.g., if perplexity failed for an essay)
    col_means = np.nanmean(X, axis=0)
    col_means = np.nan_to_num(col_means, nan=0.0) 
    
    inds = np.where(np.isnan(X))
    X[inds] = np.take(col_means, inds[1])

    # 4. Train/test split (80/20, seed=42)
    X_train, X_test, y_train, y_test, files_train, files_test = train_test_split(
        X, y, valid_files, test_size=0.2, random_state=42
    )

    feat_means = np.mean(X_train, axis=0)
    feat_stds = np.std(X_train, axis=0)
    feat_stds[feat_stds == 0] = 1.0

    X_train_transformed = np.zeros_like(X_train)
    X_test_transformed = np.zeros_like(X_test)
    
    X_train_transformed[:, 0] = -((X_train[:, 0] - feat_means[0]) / feat_stds[0])
    X_test_transformed[:, 0] = -((X_test[:, 0] - feat_means[0]) / feat_stds[0])
    
    X_train_transformed[:, 1] = -((X_train[:, 1] - feat_means[1]) / feat_stds[1])
    X_test_transformed[:, 1] = -((X_test[:, 1] - feat_means[1]) / feat_stds[1])
    
    X_train_transformed[:, 2] = -((X_train[:, 2] - feat_means[2]) / feat_stds[2])
    X_test_transformed[:, 2] = -((X_test[:, 2] - feat_means[2]) / feat_stds[2])
    
    X_train_transformed[:, 3] = X_train[:, 3]
    X_test_transformed[:, 3] = X_test[:, 3]
    
    X_train_transformed[:, 4] = -((X_train[:, 4] - feat_means[4]) / feat_stds[4])
    X_test_transformed[:, 4] = -((X_test[:, 4] - feat_means[4]) / feat_stds[4])

    # 5. Train logistic regression
    print("Training Logistic Regression model...")
    clf = LogisticRegression(random_state=42, class_weight='balanced')
    clf.fit(X_train_transformed, y_train)

    # 6. Save weights.json
    weights_path = Path(__file__).parent / "weights.json"
    
    weights_data = {
        "coefficients": {
            "perplexity": float(clf.coef_[0][0]),
            "burstiness": float(clf.coef_[0][1]),
            "ttr": float(clf.coef_[0][2]),
            "phrase_count": float(clf.coef_[0][3]),
            "entropy": float(clf.coef_[0][4])
        },
        "bias": float(clf.intercept_[0]),
        "feature_stats": {
            "perplexity_mean": float(feat_means[0]),
            "perplexity_std": float(feat_stds[0]),
            "burstiness_mean": float(feat_means[1]),
            "burstiness_std": float(feat_stds[1]),
            "ttr_mean": float(feat_means[2]),
            "ttr_std": float(feat_stds[2]),
            "entropy_mean": float(feat_means[4]),
            "entropy_std": float(feat_stds[4])
        },
        "metadata": {
            "description": "Trained weights based on labeled dataset.",
            "model_type": "logistic_regression",
            "version": "1.1.0-trained",
            "signal_directions": {
                "perplexity": "lower perplexity = more AI-like (z-scored and negated before weighting)",
                "burstiness": "lower CV = more AI-like (z-scored and negated)",
                "ttr": "lower TTR = more AI-like (z-scored and negated)",
                "phrase_count": "more AI phrases = more AI-like (raw count)",
                "entropy": "lower entropy = more AI-like (z-scored and negated)"
            }
        }
    }
    
    with open(weights_path, "w", encoding="utf-8") as f:
        json.dump(weights_data, f, indent=2)
    print(f"Saved trained weights to {weights_path}")

    # 7. Print classification report
    print("\n--- Evaluation on Test Set ---")
    y_pred = clf.predict(X_test_transformed)
    print(classification_report(y_test, y_pred, target_names=["Human (0)", "AI (1)"]))

    # 8. Print 3 worst wrong predictions
    probs = clf.predict_proba(X_test_transformed)[:, 1]
    
    errors = []
    for i in range(len(y_test)):
        if y_test[i] != y_pred[i]:
            conf = abs(probs[i] - y_test[i])
            errors.append((conf, files_test[i], y_test[i], probs[i]))
            
    errors.sort(reverse=True, key=lambda x: x[0])
    
    print("\n--- Top 3 Most Confident Errors ---")
    if not errors:
        print("No errors on test set!")
    else:
        for i, (conf, fname, true_label, prob) in enumerate(errors[:3]):
            label_str = "Human" if true_label == 0 else "AI"
            pred_str = "AI" if true_label == 0 else "Human"
            print(f"{i+1}. {fname} (True: {label_str}) predicted as {pred_str} with probability {prob:.4f}")

if __name__ == "__main__":
    main()
