"""Keras models to and from bytes, so the registry can keep them in object storage.

Keras saves only to a path ending in .keras: both directions go through a temporary file.
"""

import tempfile
from pathlib import Path

MODEL_FILENAME = "model.keras"


def model_to_bytes(model) -> bytes:
    with tempfile.TemporaryDirectory(prefix="agentops-model-") as tmp:
        path = Path(tmp) / MODEL_FILENAME
        model.save(path)
        return path.read_bytes()


def model_from_bytes(data: bytes):
    import keras

    with tempfile.TemporaryDirectory(prefix="agentops-model-") as tmp:
        path = Path(tmp) / MODEL_FILENAME
        path.write_bytes(data)
        return keras.models.load_model(path)
