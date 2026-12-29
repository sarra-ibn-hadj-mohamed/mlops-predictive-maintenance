
# Image Python de base
FROM python:3.13-slim

# Informations sur le projet
LABEL description="API de maintenance predictive industrielle"
LABEL version="1.0"

# Configuration Python
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Repertoire de travail
WORKDIR /app

# Copier les fichiers de dependances
COPY requirements.txt .
COPY api/model/requirements-model.txt ./requirements-model.txt

# Installer les dependances
RUN python -m pip install --no-cache-dir \
    -r requirements.txt \
    -r requirements-model.txt

# Copier le code API et le modele champion
COPY api/ ./api/

# Configuration du modele local par defaut
ENV MODEL_URI=/app/api/model/champion_model.joblib

# Port de l'API
EXPOSE 8000

# Demarrage de FastAPI
CMD ["python", "-m", "uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
