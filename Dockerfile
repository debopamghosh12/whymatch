FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # Hugging Face model cache; mounted as a named volume in docker-compose.yml
    HF_HOME=/models

WORKDIR /code

# CPU-only torch first, from the PyTorch CPU index. The default PyPI wheel for
# Linux bundles CUDA (several GB). sentence-transformers then sees torch as
# already satisfied and does not pull the CUDA build.
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4,<3"

COPY requirements.txt .
RUN pip install -r requirements.txt

RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /models && chown appuser:appuser /models
COPY app ./app
COPY migrations ./migrations
COPY config ./config
COPY scripts ./scripts
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
