# Model serving image, built by the release agent from a build folder containing
# app.py, model.keras and metadata.json. The release agent rewrites TF_VERSION to the
# TensorFlow version the model was trained with.
FROM python:3.13-slim
ARG TF_VERSION=2.22.0
WORKDIR /app
RUN pip install --no-cache-dir "tensorflow==${TF_VERSION}" "pillow" "numpy" "fastapi" "uvicorn[standard]"
COPY app.py model.keras metadata.json /app/
RUN useradd --uid 10001 --no-create-home model && chown -R model /app
USER 10001
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
