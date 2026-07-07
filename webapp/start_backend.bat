@echo off
title SecureChat Backend — DeBERTa Firewall
echo ============================================
echo   SecureChat Backend Starting...
echo   DeBERTa-v3 Firewall + Ollama LLM
echo ============================================
echo.
echo [1] Make sure Ollama is running: ollama serve
echo [2] Make sure a model is pulled: ollama pull llama3
echo.
cd /d "%~dp0"
python -m uvicorn backend:app --host 0.0.0.0 --port 8000 --reload
pause
