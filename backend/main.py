"""
AI Essay Detector — FastAPI backend.

Exposes:
  GET  /          Serves the frontend index.html
  POST /analyze   Accepts essay text, returns per-sentence AI detection analysis
  GET  /health    Returns server status and whether HF_TOKEN is configured

The detection pipeline:
  1. Splits essay into sentences.
  2. Calls GPT-2 via HuggingFace Inference API to get per-token log-probabilities.
  3. Computes perplexity, burstiness, vocabulary novelty, cliché phrases, and rhythm entropy.
  4. Runs the weighted logistic regression (our classifier — NOT the LLM).
  5. Returns per-sentence scores with plain-English explanations.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from analyzer import analyze_essay

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN", "")

app = FastAPI(
    title="AI Essay Detector",
    description="Detects AI-generated passages in college admissions essays using statistical NLP signals.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_PATH = Path(__file__).parent.parent / "frontend" / "index.html"


class AnalyzeRequest(BaseModel):
    """Request body for the /analyze endpoint."""
    essay: str = Field(..., min_length=50, description="The essay text to analyze (at least 50 characters).")


@app.get("/", response_class=FileResponse)
def serve_frontend():
    """Serve the single-file frontend application."""
    if not FRONTEND_PATH.exists():
        raise HTTPException(status_code=404, detail="Frontend not built.")
    return FileResponse(FRONTEND_PATH, media_type="text/html")


@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    """
    Analyze an essay for AI-generated content.

    Returns per-sentence scores, explanations of which signals fired,
    and an overall AI likelihood score.

    The GPT-2 language model is used only to produce raw per-token log-probabilities.
    The classification decision is made entirely by our logistic regression.
    """
    if not HF_TOKEN:
        raise HTTPException(
            status_code=500,
            detail="HF_TOKEN not configured. Add it to backend/.env."
        )

    result = analyze_essay(req.essay, HF_TOKEN)

    if "error" in result:
        raise HTTPException(status_code=422, detail=result["error"])

    return result


@app.get("/health")
def health():
    """Health check."""
    return {"status": "ok", "hf_token_configured": bool(HF_TOKEN)}
