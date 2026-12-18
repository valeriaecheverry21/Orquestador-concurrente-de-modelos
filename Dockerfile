FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 INTELLIGENCE_ROOT=/srv
WORKDIR /srv

# Primero solo el paquete, para que la capa de dependencias se reutilice entre builds.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

COPY . .
EXPOSE 8000
CMD ["uvicorn", "intelligence.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
