FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # Hugging Face model cache: the embedding model is downloaded into it at build time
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
USER appuser

# Bake the embedding model into the image, so containers never download it.
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
RUN python -c "import sys; from sentence_transformers import SentenceTransformer; SentenceTransformer(sys.argv[1])" "$EMBEDDING_MODEL"
# From here on, Hugging Face libraries only read the local cache.
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

COPY --chown=appuser:appuser app ./app
COPY --chown=appuser:appuser migrations ./migrations
COPY --chown=appuser:appuser prompts ./prompts
COPY --chown=appuser:appuser config ./config
COPY --chown=appuser:appuser scripts ./scripts

# Applies pending migrations when RUN_MIGRATIONS_ON_STARTUP=true, then runs the command.
ENTRYPOINT ["sh", "/code/scripts/docker_entrypoint.sh"]

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
