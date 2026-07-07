# SecureChat — AI Firewall Web App

A **prompt injection firewall** powered by a fine-tuned **DeBERTa-v3-base** model, wrapped in an arcade-style chat interface connected to a local **Llama 3** LLM via Ollama.

## 🏗️ Architecture

```
User Input (Browser)
        │
        ▼
  [FastAPI Backend — port 8000]
        │
        ├──► DeBERTa-v3 Firewall ──► 🚨 BLOCKED (Injection Detected)
        │
        └──► Ollama (Llama 3) ──► ✅ Normal LLM Response
```

## 📁 Project Structure

```
webapp/
├── backend.py          # FastAPI server (firewall + LLM routing)
├── index.html          # Arcade-style chat UI
└── start_backend.bat   # Windows double-click to start

deberta_prompt_injection/
├── model.safetensors   # Fine-tuned DeBERTa-v3 weights (via Git LFS)
├── tokenizer.json
├── config.json
└── ...
```

## ⚙️ Requirements

- Python 3.10+
- [Ollama](https://ollama.com) installed and running
- NVIDIA GPU recommended (CUDA)

## 🚀 Quick Start

### 1. Install Python dependencies
```bash
pip install fastapi uvicorn httpx torch transformers sentencepiece
```

### 2. Pull a Llama model via Ollama
```bash
ollama pull llama3
```

### 3. Start Ollama server
```bash
ollama serve
```

### 4. Start the backend (from `webapp/` folder)
```bash
cd webapp
python -m uvicorn backend:app --host 0.0.0.0 --port 8000
```
Or double-click **`start_backend.bat`** on Windows.

### 5. Open the frontend
Open `webapp/index.html` in your browser.

## 🛡️ Firewall Model

The DeBERTa-v3-base model was fine-tuned on a balanced dataset of benign and prompt injection prompts:

| Metric | Score |
|---|---|
| Test Accuracy | **96.81%** |
| F1-Score | **96.77%** |
| Precision | **98.05%** |
| Recall | **95.53%** |

## 🎮 Features

- 🕹️ Arcade-style CRT UI with neon glow effects
- 🛡️ Real-time DeBERTa-v3 prompt injection detection
- 🤖 Local LLM via Ollama (supports llama3, llava, etc.)
- 📊 Live session stats (total / blocked / passed / block rate)
- ⚡ Confidence score shown for every message
- 🚨 Glitch animation on blocked messages
