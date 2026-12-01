# Prediction API for the diabetes screening model (bonus: containerised API)
# Build after running the notebooks (models/diabetes_pipeline.joblib must exist):
#   docker build -t diabetes-api .
#   docker run -p 8000:8000 diabetes-api      -> http://localhost:8000/docs
FROM python:3.13-slim

WORKDIR /app
# libgomp is required by LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/ src/
COPY api/ api/
COPY models/diabetes_pipeline.joblib models/model_metadata.json models/

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
