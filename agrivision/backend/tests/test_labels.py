import re
from pathlib import Path

import pytest

from backend.services.labels import Label, label_for

MODEL_LABELS = """
00_Apple_Apple_scab
01_Apple_Black_rot
02_Apple_Cedar_apple_rust
03_Apple_healthy
04_Blueberry_healthy
05_Cherry_including_sour_Powdery_mildew
06_Cherry_including_sour_healthy
07_Corn_maize_Cercospora_leaf_spot_Gray_leaf_spot
08_Corn_maize_Common_rust
09_Corn_maize_Northern_Leaf_Blight
10_Corn_maize_healthy
11_Grape_Black_rot
12_Grape_Esca_Black_Measles
13_Grape_Leaf_blight_Isariopsis_Leaf_Spot
14_Grape_healthy
15_Orange_Haunglongbing_Citrus_greening
16_Peach_Bacterial_spot
17_Peach_healthy
18_Pepper_bell_Bacterial_spot
19_Pepper_bell_healthy
20_Potato_Early_blight
21_Potato_Late_blight
22_Potato_healthy
23_Raspberry_healthy
24_Soybean_healthy
25_Squash_Powdery_mildew
26_Strawberry_Leaf_scorch
27_Strawberry_healthy
28_Tomato_Bacterial_spot
29_Tomato_Early_blight
30_Tomato_Late_blight
31_Tomato_Leaf_Mold
32_Tomato_Septoria_leaf_spot
33_Tomato_Spider_mites_Two_spotted_spider_mite
34_Tomato_Target_Spot
35_Tomato_Tomato_Yellow_Leaf_Curl_Virus
36_Tomato_Tomato_mosaic_virus
37_Tomato_healthy
""".split()


def test_all_38_model_labels_are_mapped():
    labels = [label_for(name) for name in MODEL_LABELS]
    assert len(set(labels)) == 38
    assert sum(label.disease is None for label in labels) == 12
    assert all((label.disease is None) == name.endswith("_healthy") for name, label in zip(MODEL_LABELS, labels))


def test_label_names():
    assert label_for("30_Tomato_Late_blight") == Label("Tomato", "Late blight")
    assert label_for("35_Tomato_Tomato_Yellow_Leaf_Curl_Virus") == Label("Tomato", "Yellow leaf curl virus")
    assert label_for("10_Corn_maize_healthy") == Label("Corn", None)


def test_unknown_label_is_an_error():
    with pytest.raises(KeyError):
        label_for("99_Banana_Panama")


def test_app_lists_the_crops_the_model_knows_healthy_and_diseased():
    kinds: dict[str, set[bool]] = {}
    for name in MODEL_LABELS:
        kinds.setdefault(label_for(name).crop, set()).add(label_for(name).disease is None)
    both = sorted(crop.lower() for crop, seen in kinds.items() if len(seen) == 2)
    shown = (Path(__file__).parents[2] / "app-agrivision/lib/crops.ts").read_text()
    assert re.findall(r'"([a-z ]+)"', shown) == both
