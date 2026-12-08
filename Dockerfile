# Image de LightShift-PatchCore : API (port 8000) ou application (port 8501).
# Les données MVTec AD ne sont pas copiées (licence) : monter le dossier en volume.
FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
COPY config.yaml .
COPY lightshift lightshift
COPY api api
COPY app app
COPY etape2/split.csv etape2/split.csv
ENV LIGHTSHIFT_CATEGORY=bottle PYTHONUNBUFFERED=1
EXPOSE 8000 8501
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
