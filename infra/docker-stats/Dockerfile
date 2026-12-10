FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN pip install --no-cache-dir prometheus-client==0.21.1

COPY infra/docker-stats/exporter.py /app/exporter.py

EXPOSE 9101
CMD ["python", "/app/exporter.py"]
