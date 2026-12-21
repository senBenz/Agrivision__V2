# Model serving image, built by the release agent from a build folder containing
# app.py, model.joblib and metadata.json. Library versions match the training environment.
FROM python:3.13-slim
WORKDIR /app
RUN pip install --no-cache-dir "scikit-learn==1.10.0" "pandas==2.3.3" "joblib" "fastapi" "uvicorn[standard]"
COPY app.py model.joblib metadata.json /app/
RUN useradd --uid 10001 --no-create-home model && chown -R model /app
USER 10001
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
