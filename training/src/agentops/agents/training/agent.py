"""Training agent: versioned image dataset -> trained Keras model -> MLflow run -> registry version.

Tools: read `datasets`, write `registry` (new versions only), MLflow. Nothing else.
"""

import json
import os
import platform
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path

import mlflow

import numpy as np
from loguru import logger as log
from pydantic import ValidationError
from sklearn.metrics import accuracy_score, f1_score

from agentops.agents.data.images import extract_archive
from agentops.agents.training.pipeline import DEFAULT_CONFIG, PARAM_SPACE, SEED, ModelConfig, build_model
from agentops.shared.contracts import DatasetRef, ModelRef, TaskType
from agentops.shared.storage import DATASETS

EXPERIMENT = "crop-disease"
SYSTEM_PROMPT = f"""You are the Training agent of an MLOps pipeline. The model classifies crop leaf
photos into diseases (PlantVillage, transfer learning on CPU). Choose ONE backbone and its settings.
Allowed values: {json.dumps(PARAM_SPACE)}. Keep image_size 224. Smaller backbones train faster on CPU.
Answer ONLY with JSON: {{"backbone": "<name>", "learning_rate": <float>, "epochs": <int>,
"batch_size": <int>, "dropout": <float>, "fine_tune_layers": <int>, "reason": "<one sentence>"}}"""


def configure_mlflow() -> None:
    """MLflow server from settings/env if any; otherwise a local folder (tests, CI)."""
    from agentops.shared.settings import get_settings

    uri = get_settings().mlflow_tracking_uri or os.environ.get("MLFLOW_TRACKING_URI")
    if uri and uri.startswith("http"):
        mlflow.set_tracking_uri(uri)
        return
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"  # file store is fine for local runs and CI
    mlflow.set_tracking_uri(uri or (get_settings().state_dir / "mlruns").resolve().as_uri())


def git_commit() -> str:
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _config(llm, context: dict, base: ModelConfig) -> tuple[ModelConfig, str]:
    """The LLM may replace the base config with a valid one; otherwise the base config is used."""
    if llm is not None:
        answer = llm.ask_json(SYSTEM_PROMPT, "Context:\n" + json.dumps(context, indent=2))
        if answer is not None:
            try:
                return ModelConfig.model_validate({**base.model_dump(), **answer}), "llm"
            except ValidationError as error:
                log.warning(f"Training agent: LLM config rejected ({error.error_count()} errors), using default")
    return base.model_copy(deep=True), "rules"


def _image_dataset(folder: Path, classes: list[str], config: ModelConfig, shuffle: bool):
    import keras
    import tensorflow as tf

    dataset = keras.utils.image_dataset_from_directory(
        folder, labels="inferred", label_mode="int", class_names=classes, color_mode="rgb",
        image_size=(config.image_size, config.image_size), interpolation="bilinear",
        batch_size=config.batch_size, shuffle=shuffle, seed=SEED, verbose=False)
    return dataset.prefetch(tf.data.AUTOTUNE)


def _epoch_progress(epochs: int):
    """A Keras callback printing one line per epoch, so a long run shows how it is going."""
    import keras

    class EpochProgress(keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None):
            self.started = time.perf_counter()

        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            rate = float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))
            values = " ".join(f"{key} {logs[key]:.4f}" for key in ("loss", "accuracy", "val_loss", "val_accuracy")
                              if key in logs)
            print(f"epoch {epoch + 1}/{epochs} {time.perf_counter() - self.started:.0f}s {values} "
                  f"learning_rate {rate:.0e}", flush=True)

    return EpochProgress()


def run_training_agent(dataset: DatasetRef, storage, registry, llm=None, author: str = "",
                       config: ModelConfig | None = None) -> tuple[ModelRef, dict]:
    """`config` is the configuration used when no LLM answers validly (default: DEFAULT_CONFIG)."""
    import keras
    import tensorflow as tf

    prefix = dataset.key.rsplit("/", 1)[0]
    classes = storage.get_json(DATASETS, f"{prefix}/classes.json")
    production = registry.production()

    with tempfile.TemporaryDirectory(prefix="agentops-train-") as tmp:
        folders = {}
        for split, key in (("train", dataset.reference_key), ("validation", dataset.validation_key),
                           ("test", dataset.key)):
            storage.download_file(DATASETS, key, Path(tmp) / f"{split}.tar")
            extract_archive(Path(tmp) / f"{split}.tar", Path(tmp) / split)
            folders[split] = Path(tmp) / split

        counts = {folder: len(list((folders["train"] / folder).glob("*"))) for folder in classes}
        context = {
            "train_images": sum(counts.values()),
            "classes": len(classes),
            "smallest_class": min(counts.values()),
            "production_config": registry.metadata(production["version"]).get("config") if production else None,
            "production_metrics": registry.metadata(production["version"]).get("metrics") if production else None,
        }
        config, decided_by = _config(llm, context, config or DEFAULT_CONFIG)

        train = _image_dataset(folders["train"], classes, config, shuffle=True)
        validation = _image_dataset(folders["validation"], classes, config, shuffle=False)
        test = _image_dataset(folders["test"], classes, config, shuffle=False)

        total = sum(counts.values())
        class_weight = {i: total / (len(classes) * max(counts[c], 1)) for i, c in enumerate(classes)}
        model = build_model(config, len(classes))
        model.compile(optimizer=keras.optimizers.Adam(config.learning_rate),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        history = model.fit(train, validation_data=validation, epochs=config.epochs, class_weight=class_weight,
                            shuffle=False,  # the tf.data dataset already reshuffles every epoch
                            callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                                                     restore_best_weights=True),
                                       _epoch_progress(config.epochs)],
                            verbose=0)

        y_true = np.concatenate([labels.numpy() for _, labels in test])
        y_pred = model.predict(test, verbose=0).argmax(axis=1)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, average="macro")),
    }

    commit = git_commit()
    configure_mlflow()
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run() as run:
        mlflow.log_params({**config.model_dump(), "seed": SEED, "classes": len(classes)})
        mlflow.log_metrics(metrics)
        for step, values in enumerate(zip(*history.history.values()), start=1):  # curves, one point per epoch
            mlflow.log_metrics(dict(zip(history.history, map(float, values))), step=step)
        mlflow.set_tags({"dataset_version": dataset.version, "git_commit": commit,
                         "author": author, "config_decided_by": decided_by})

    version = registry.register(model, {
        "task_type": TaskType.CLASSIFICATION.value,
        "dataset": dataset.model_dump(),
        "config": config.model_dump(),
        "metrics": metrics,
        "classes": classes,
        "image_size": config.image_size,
        "train_images_per_class": counts,
        "history": {name: [float(v) for v in values] for name, values in history.history.items()},
        "git_commit": commit,
        "author": author,
        "mlflow_run_id": run.info.run_id,
        "tensorflow_version": tf.__version__,
        "python_version": platform.python_version(),
    })
    model_ref = ModelRef(model_uri=f"registry://{registry.model_name}/v{version}",
                         task_type=TaskType.CLASSIFICATION, run_id=run.info.run_id, version=str(version))
    report = {"version": version, "config": config.model_dump(), "config_decided_by": decided_by,
              "metrics": metrics, "epochs_run": len(history.history["loss"]),
              "mlflow_run_id": run.info.run_id, "git_commit": commit}
    return model_ref, report
