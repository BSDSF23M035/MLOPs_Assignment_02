FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    RAGAS_DO_NOT_TRACK=true

WORKDIR /app
COPY requirements/common.txt requirements/evaluation.txt /tmp/req/
RUN pip install --no-cache-dir -r /tmp/req/common.txt -r /tmp/req/evaluation.txt

COPY services /app/services
COPY eval /app/eval

CMD ["python", "services/evaluation/evaluate.py", "--limit", "10"]
