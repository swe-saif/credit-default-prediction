# syntax=docker/dockerfile:1
# Python research model service: the LightGBM pipeline behind a Flask API, served by gunicorn.
# Build from compose.yaml (it supplies the "credit_risk" build context: the preprocessing code the saved model needs).

# Same Python version the model bundle was saved with (see requirements.txt).
FROM python:3.14-slim

LABEL org.opencontainers.image.title="credit-default-ml-service" \
      org.opencontainers.image.description="LightGBM credit default model (15 inputs) behind a Flask /predict API" \
      org.opencontainers.image.source="https://github.com/swe-saif/credit-default-prediction"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# LightGBM needs the OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ml-service/requirements.txt
RUN pip install -r ml-service/requirements.txt gunicorn==27.0.1

# app.py adds /app to the import path so the saved pipeline can import credit_risk.features.
COPY --from=credit_risk . credit_risk/
COPY . ml-service/

RUN useradd --uid 10001 --no-create-home appuser
USER appuser

ENV MODEL_PATH=/app/ml-service/models/model_bundle.joblib \
    GUNICORN_WORKERS=2

EXPOSE 5000
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=4)"

CMD ["sh", "-c", "exec gunicorn --chdir /app/ml-service --bind 0.0.0.0:5000 --workers ${GUNICORN_WORKERS} --timeout 60 --access-logfile - app:app"]
