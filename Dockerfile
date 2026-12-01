FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY pyproject.toml Makefile ./
COPY config ./config
COPY sql ./sql
COPY src ./src
COPY experiments ./experiments
COPY tools ./tools
COPY tests ./tests
COPY docs ./docs
COPY scripts ./scripts

RUN python3 -m pip install --no-cache-dir --no-deps -e .

ENTRYPOINT ["python3", "-m", "rank_exposure_audit.cli"]
CMD ["audit", "--compare"]
