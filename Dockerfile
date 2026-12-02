FROM python:3.12-slim

WORKDIR /app

ARG EMBEDDING_MODEL=intfloat/multilingual-e5-small
ARG SPARSE_MODEL=Qdrant/bm25
ENV EMBEDDING_MODEL=${EMBEDDING_MODEL}
ENV SPARSE_MODEL=${SPARSE_MODEL}

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN python -c "from fastembed import TextEmbedding; TextEmbedding(model_name='${EMBEDDING_MODEL}', threads=1)" \
    && python -c "from fastembed import SparseTextEmbedding; SparseTextEmbedding(model_name='${SPARSE_MODEL}', threads=1)" \
    && python -c "from livekit.plugins import silero; silero.VAD.load()"

COPY app ./app
COPY scripts ./scripts

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
