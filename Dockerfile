FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY retina ./retina
COPY api ./api
COPY ui ./ui
COPY docs ./docs

# The trained model is not in the repository (too large): mount it in /app/models or set MODEL_URL.
ENV MODEL_PATH=/app/models/model.keras \
    HISTORY_DB=/app/data/history.db
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
