"""Training agent: versioned dataset -> trained pipeline -> MLflow run -> registry version.

Tools: read `datasets`, write `registry` (new versions only), MLflow. Nothing else.
"""

import json
import os
import platform
import subprocess

import mlflow
import sklearn
from loguru import logger as log
from pydantic import ValidationError
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from agentops.agents.training.pipeline import (
    DEFAULT_CONFIG, FEATURES, PARAM_SPACE, SEED, ModelConfig, build_pipeline,
)
from agentops.shared.contracts import DatasetRef, ModelRef, TaskType
from agentops.shared.storage import DATASETS

EXPERIMENT = "adult-income"
SYSTEM_PROMPT = f"""You are the Training agent of an MLOps pipeline (binary classification:
income >50K on tabular census data). Choose ONE model and its hyper-parameters.
Allowed models and parameter ranges: {json.dumps(PARAM_SPACE)}.
Answer ONLY with JSON: {{"model": "<name>", "params": {{...}}, "reason": "<one sentence>"}}"""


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


def _config(llm, context: dict) -> tuple[ModelConfig, str]:
    if llm is not None:
        answer = llm.ask_json(SYSTEM_PROMPT, "Context:\n" + json.dumps(context, indent=2))
        if answer is not None:
            try:
                return ModelConfig.model_validate(answer), "llm"
            except ValidationError as error:
                log.warning(f"Training agent: LLM config rejected ({error.error_count()} errors), using default")
    return DEFAULT_CONFIG.model_copy(deep=True), "rules"


def run_training_agent(dataset: DatasetRef, storage, registry, llm=None, author: str = "") -> tuple[ModelRef, dict]:
    train = storage.get_frame(DATASETS, dataset.reference_key)
    test = storage.get_frame(DATASETS, dataset.key)
    target = dataset.target_column

    production = registry.production()
    context = {
        "train_rows": len(train),
        "positive_rate": round(float(train[target].mean()), 3),
        "features": FEATURES,
        "production_model": registry.metadata(production["version"]).get("config") if production else None,
        "production_metrics": registry.metadata(production["version"]).get("metrics") if production else None,
    }
    config, decided_by = _config(llm, context)

    pipeline = build_pipeline(config)
    pipeline.fit(train[FEATURES], train[target])
    y_pred = pipeline.predict(test[FEATURES])
    y_score = pipeline.predict_proba(test[FEATURES])[:, 1]
    metrics = {
        "accuracy": float(accuracy_score(test[target], y_pred)),
        "f1": float(f1_score(test[target], y_pred, average="macro")),
        "roc_auc": float(roc_auc_score(test[target], y_score)),
    }

    commit = git_commit()
    configure_mlflow()
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run() as run:
        mlflow.log_params({"model": config.model, "seed": SEED, **config.params})
        mlflow.log_metrics(metrics)
        mlflow.set_tags({"dataset_version": dataset.version, "git_commit": commit,
                         "author": author, "config_decided_by": decided_by})

    version = registry.register(pipeline, {
        "task_type": TaskType.CLASSIFICATION.value,
        "dataset": dataset.model_dump(),
        "config": config.model_dump(),
        "metrics": metrics,
        "features": FEATURES,
        "git_commit": commit,
        "author": author,
        "mlflow_run_id": run.info.run_id,
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
    })
    model_ref = ModelRef(model_uri=f"registry://{registry.model_name}/v{version}",
                         task_type=TaskType.CLASSIFICATION, run_id=run.info.run_id, version=str(version))
    report = {"version": version, "config": config.model_dump(), "config_decided_by": decided_by,
              "metrics": metrics, "mlflow_run_id": run.info.run_id, "git_commit": commit}
    return model_ref, report
