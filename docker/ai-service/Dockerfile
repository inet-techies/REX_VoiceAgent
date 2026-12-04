FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY ai-service/requirements.txt /app/ai-service/requirements.txt

# Install prebuilt CPU wheel for llama-cpp-python==0.2.90, then remaining dependencies
RUN pip install --no-cache-dir --only-binary=llama-cpp-python \
    --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu \
    llama-cpp-python==0.2.90 \
    && pip install --no-cache-dir -r /app/ai-service/requirements.txt

COPY ai-service/main.py /app/ai-service/main.py

EXPOSE 8000

# Single worker so GGUF model weights are loaded once into RAM
CMD ["uvicorn", "ai-service.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

