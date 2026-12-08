# CPU-only full NADiP inference API. Runtime checkpoint bundle is mounted read-only.
FROM python:3.12-slim AS builder
WORKDIR /w
COPY requirements-serve.txt .
RUN pip wheel --no-cache-dir -r requirements-serve.txt -w /wheels

FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 \
    NADIP_RUNTIME=full \
    NADIP_RUN_DIR=/app/models \
    NADIP_FEEDBACK_BUFFER=/app/buffer/feedback_buffer.jsonl \
    NADIP_TORCH_THREADS=1
WORKDIR /app
COPY --from=builder /wheels /wheels
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*\nRUN pip install --no-cache-dir /wheels/* && rm -rf /wheels
COPY src ./src
RUN useradd -m nadip && mkdir -p /app/models /app/buffer && chown -R nadip /app
USER nadip
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"
CMD ["uvicorn", "--factory", "src.serving.app:create_app", "--host", "0.0.0.0", "--port", "8000"]
