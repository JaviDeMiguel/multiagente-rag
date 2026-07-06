# Imagen ligera y estable (Python 3.12 slim).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencias primero (mejor caché de capas).
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Código y datos (corpus + dataset de evaluación).
COPY app ./app
COPY data ./data

# Usuario sin privilegios.
RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

# Entrada: la CLI. Por defecto ejecuta la evaluación como demo.
#   docker run <img> ask "¿Qué es LangGraph?"
#   docker run <img> eval
ENTRYPOINT ["python", "-m", "app.cli"]
CMD ["eval"]
