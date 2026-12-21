"""The model: preprocessing + estimator in one scikit-learn Pipeline (seed fixed)."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42

# Not used as features: sex and race (sensitive, measured by QA instead)
# sampling weight, not a property of the person) and education (same information as education-num).
NUMERIC_FEATURES = ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CATEGORICAL_FEATURES = ["workclass", "marital-status", "occupation", "relationship", "native-country"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# allowed hyper-parameters and their ranges: anything else is rejected
PARAM_SPACE: dict[str, dict[str, tuple[float, float]]] = {
    "logistic_regression": {"alpha": (0.01, 1000.0)},  # alpha = 1/C (sklearn >= 1.10)
    "random_forest": {"n_estimators": (50, 400), "max_depth": (2, 30), "min_samples_leaf": (1, 50)},
    "gradient_boosting": {"learning_rate": (0.01, 0.5), "max_iter": (50, 500), "max_depth": (2, 12)},
}
INTEGER_PARAMS = {"n_estimators", "max_depth", "min_samples_leaf", "max_iter"}


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: Literal["logistic_regression", "random_forest", "gradient_boosting"]
    params: dict[str, float] = {}

    @model_validator(mode="after")
    def _params_in_space(self) -> "ModelConfig":
        space = PARAM_SPACE[self.model]
        for name, value in self.params.items():
            if name not in space:
                raise ValueError(f"{self.model} does not accept parameter '{name}'")
            low, high = space[name]
            if not low <= value <= high:
                raise ValueError(f"{name}={value} outside [{low}, {high}]")
            if name in INTEGER_PARAMS:
                self.params[name] = int(value)
        return self


DEFAULT_CONFIG = ModelConfig(model="gradient_boosting", params={"learning_rate": 0.1, "max_iter": 200})


def _estimator(config: ModelConfig):
    params = dict(config.params)
    if config.model == "logistic_regression":
        return LogisticRegression(max_iter=2000, **params)
    if config.model == "random_forest":
        return RandomForestClassifier(random_state=SEED, n_jobs=-1, **params)
    return HistGradientBoostingClassifier(random_state=SEED, **params)


def build_pipeline(config: ModelConfig) -> Pipeline:
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC_FEATURES),
        ("categorical", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="Unknown"),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ), CATEGORICAL_FEATURES),
    ])
    return Pipeline([("preprocess", preprocess), ("model", _estimator(config))])
