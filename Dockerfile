# Text-only GanitGuru (teacher mode + single questions) for free hosting: Hugging Face Spaces (Docker),
# Render or Railway free tiers. No torch, no GPU: engine 1 (scratch models) is off; engine 2 needs API keys
# set as secrets (GROQ_API_KEY, optional GEMINI_API_KEY / OPENROUTER_API_KEY). Data lives in /tmp (resets).
FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ENABLE_VISION=false \
    GANITGURU_DB=/tmp/ganitguru.db GANITGURU_EXAM_DB=/tmp/exams.db GANITGURU_TRACE_DIR=/tmp/traces PORT=7860
COPY requirements.txt .
RUN grep -v -E '^(torch|torchvision)==' requirements.txt > /tmp/req.txt && pip install --no-cache-dir -r /tmp/req.txt
COPY ganitguru ./ganitguru
COPY configs ./configs
COPY data/exam_demo ./data/exam_demo
COPY data/ncert_eval.jsonl data/test_frozen.jsonl ./data/
RUN useradd -m app && chown -R app /app
USER app
EXPOSE 7860
CMD ["sh", "-c", "uvicorn ganitguru.server.app:app --host 0.0.0.0 --port ${PORT}"]
