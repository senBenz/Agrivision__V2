"""The model: augmentation + backbone + classifier head in one Keras model (seed fixed).

Input: float32 RGB images in [0, 255], image_size x image_size. Backbones that expect another
scale do it inside the model (Keras applications' built-in preprocessing, Rescaling for
simple_cnn), so training, QA and serving feed exactly the same arrays.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentops.agents.data.images import IMAGE_SIZE

SEED = 42
BACKBONES = ("simple_cnn", "mobilenet_v3_small", "mobilenet_v3_large", "efficientnet_b0")

# what the LLM may choose (also enforced by ModelConfig's field limits)
PARAM_SPACE = {
    "backbone": list(BACKBONES),
    "learning_rate": [1e-5, 1e-2],
    "epochs": [1, 30],
    "batch_size": [8, 64],
    "dropout": [0.0, 0.5],
    "fine_tune_layers": [0, 100],
}


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    backbone: Literal["simple_cnn", "mobilenet_v3_small", "mobilenet_v3_large", "efficientnet_b0"]
    learning_rate: float = Field(1e-3, ge=1e-5, le=1e-2)
    epochs: int = Field(10, ge=1, le=30)
    batch_size: int = Field(32, ge=8, le=64)
    dropout: float = Field(0.2, ge=0.0, le=0.5)
    fine_tune_layers: int = Field(0, ge=0, le=100)  # last backbone layers trained too (0 = frozen)
    weights: Literal["imagenet"] | None = "imagenet"
    image_size: int = Field(IMAGE_SIZE, ge=32, le=384)

    @model_validator(mode="after")
    def _simple_cnn_starts_from_scratch(self) -> "ModelConfig":
        if self.backbone == "simple_cnn":
            self.weights = None
        return self


DEFAULT_CONFIG = ModelConfig(backbone="mobilenet_v3_small")


def _backbone(config: ModelConfig):
    import keras

    shape = (config.image_size, config.image_size, 3)
    if config.backbone == "simple_cnn":
        layers = [keras.Input(shape), keras.layers.Rescaling(1 / 255)]
        for filters in (16, 32, 64):
            layers += [keras.layers.Conv2D(filters, 3, padding="same", activation="relu"),
                       keras.layers.MaxPooling2D()]
        layers.append(keras.layers.GlobalAveragePooling2D())
        return keras.Sequential(layers, name="backbone")
    common = {"input_shape": shape, "include_top": False, "weights": config.weights, "pooling": "avg"}
    if config.backbone == "mobilenet_v3_small":
        model = keras.applications.MobileNetV3Small(**common)
    elif config.backbone == "mobilenet_v3_large":
        model = keras.applications.MobileNetV3Large(**common)
    else:
        model = keras.applications.EfficientNetB0(**common)
    model.name = "backbone"
    return model


def _set_trainable(backbone, config: ModelConfig) -> None:
    """From scratch: everything trains. Pretrained: frozen, except the last `fine_tune_layers`
    layers; BatchNormalization stays frozen (its statistics come from ImageNet)."""
    import keras

    if config.weights is None:
        backbone.trainable = True
        return
    backbone.trainable = config.fine_tune_layers > 0
    if not backbone.trainable:
        return
    for index, layer in enumerate(backbone.layers):
        last = index >= len(backbone.layers) - config.fine_tune_layers
        layer.trainable = last and not isinstance(layer, keras.layers.BatchNormalization)


def build_model(config: ModelConfig, num_classes: int):
    import keras

    keras.utils.set_random_seed(SEED)
    inputs = keras.Input((config.image_size, config.image_size, 3), name="image")
    x = keras.layers.RandomFlip("horizontal_and_vertical", seed=SEED)(inputs)
    x = keras.layers.RandomRotation(0.1, seed=SEED)(x)
    x = keras.layers.RandomBrightness(0.1, value_range=(0, 255), seed=SEED)(x)
    backbone = _backbone(config)
    _set_trainable(backbone, config)
    x = backbone(x)
    x = keras.layers.Dropout(config.dropout, seed=SEED)(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax", name="disease")(x)
    return keras.Model(inputs, outputs, name="crop_disease")
