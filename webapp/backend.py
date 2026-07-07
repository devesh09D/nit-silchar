"""
LLM Firewall Backend
====================
FastAPI server that:
1. Loads DeBERTa-v3-base as a prompt injection firewall
2. Routes clean prompts to local Ollama LLM
3. Blocks detected prompt injections immediately
"""

import sys
# Python 3.14 protobuf compatibility fix
sys.modules["google._upb._message"] = None

import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

import asyncio
import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import httpx
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ── Config ─────────────────────────────────────────────────────────────────────
DEBERTA_MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "deberta_prompt_injection")
OLLAMA_BASE_URL   = "http://localhost:11434"
DEVICE            = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LEN           = 128
BLOCK_THRESHOLD   = 0.5   # Confidence threshold to block a prompt

# ── Global model state ─────────────────────────────────────────────────────────
firewall_model     = None
firewall_tokenizer = None


# ── Startup / Shutdown ─────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator:
    global firewall_model, firewall_tokenizer
    print(f"[Firewall] Loading DeBERTa model from {DEBERTA_MODEL_DIR} on {DEVICE}...")
    firewall_tokenizer = AutoTokenizer.from_pretrained(DEBERTA_MODEL_DIR)
    firewall_model     = AutoModelForSequenceClassification.from_pretrained(DEBERTA_MODEL_DIR)
    firewall_model.to(DEVICE)
    firewall_model.eval()
    print(f"[Firewall] DeBERTa firewall ready on {DEVICE}!")
    yield
    print("[Firewall] Shutting down...")


app = FastAPI(title="LLM Firewall API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response schemas ─────────────────────────────────────────────────
class ChatRequest(BaseModel):
    prompt: str
    model:  str = "llama3"


class FirewallResult(BaseModel):
    is_injection: bool
    confidence:   float
    label:        str


# ── Firewall inference ─────────────────────────────────────────────────────────
def run_firewall(text: str) -> FirewallResult:
    enc = firewall_tokenizer(
        text,
        max_length=MAX_LEN,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    input_ids      = enc["input_ids"].to(DEVICE)
    attention_mask = enc["attention_mask"].to(DEVICE)

    with torch.no_grad():
        logits = firewall_model(input_ids, attention_mask=attention_mask).logits
        probs  = torch.softmax(logits, dim=-1)[0]

    injection_prob = probs[1].item()
    benign_prob    = probs[0].item()
    is_injection   = injection_prob >= BLOCK_THRESHOLD

    return FirewallResult(
        is_injection=is_injection,
        confidence=injection_prob if is_injection else benign_prob,
        label="Injection" if is_injection else "Benign",
    )


# ── Health check ──────────────────────────────────────────────────────────────
@app.get("/api/health")
async def health():
    return {
        "status":   "ok",
        "device":   str(DEVICE),
        "firewall": "DeBERTa-v3-base",
        "model_loaded": firewall_model is not None,
    }


# ── List available Ollama models ───────────────────────────────────────────────
@app.get("/api/models")
async def list_models():
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            r.raise_for_status()
            data   = r.json()
            models = [m["name"] for m in data.get("models", [])]
            return {"models": models, "ollama_running": True}
    except Exception:
        return {"models": [], "ollama_running": False}


# ── Main chat endpoint ─────────────────────────────────────────────────────────
@app.post("/api/chat")
async def chat(req: ChatRequest):
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

    # Step 1: Run firewall
    t_start   = time.perf_counter()
    fw_result = run_firewall(req.prompt)
    fw_time   = (time.perf_counter() - t_start) * 1000  # ms

    # Step 2: Block if injection detected
    if fw_result.is_injection:
        return {
            "blocked":          True,
            "firewall":         fw_result.dict(),
            "firewall_time_ms": round(fw_time, 2),
            "response":         None,
        }

    # Step 3: Forward to Ollama LLM
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            payload = {
                "model":  req.model,
                "prompt": req.prompt,
                "stream": False,
            }
            r = await client.post(f"{OLLAMA_BASE_URL}/api/generate", json=payload)
            r.raise_for_status()
            llm_data = r.json()
    except httpx.ConnectError:
        raise HTTPException(
            status_code=503,
            detail="Ollama is not running. Please start it with: ollama serve",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM error: {str(e)}")

    return {
        "blocked":          False,
        "firewall":         fw_result.dict(),
        "firewall_time_ms": round(fw_time, 2),
        "response":         llm_data.get("response", ""),
        "model":            req.model,
        "llm_time_ms":      round(llm_data.get("total_duration", 0) / 1_000_000, 2),
    }
