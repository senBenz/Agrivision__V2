"""Copy photo sets for a demo, from the platform's part of PlantVillage: the model never saw these photos.

    python scripts/demo_photos.py --out ~/Desktop/demo-photos
"""

import argparse
import random
import shutil
from pathlib import Path

PLATFORM = Path.home() / "datasets" / "plantvillage" / "platform"
HEALTHY, LEAF_MOLD, LATE_BLIGHT = "37_Tomato_healthy", "31_Tomato_Leaf_Mold", "30_Tomato_Late_blight"
SETS = {
    "healthy": {HEALTHY: 20},                       # low risk
    "outbreak": {HEALTHY: 15, LEAF_MOLD: 5},        # high risk: 25% of the tomatoes have the same disease
    "severe": {HEALTHY: 19, LATE_BLIGHT: 1},        # high risk: one photo is enough
    "mixed": {HEALTHY: 20, "10_Corn_maize_healthy": 20, "08_Corn_maize_Common_rust": 15, "14_Grape_healthy": 15,
              "12_Grape_Esca_Black_Measles": 10, "03_Apple_healthy": 10, "00_Apple_Apple_scab": 5, LEAF_MOLD: 5},
}


def build(out: Path, source: Path = PLATFORM, seed: int = 42) -> None:
    for name, classes in SETS.items():
        pick = random.Random(f"{seed}-{name}")
        photos = [path for folder, count in classes.items()
                  for path in pick.sample(sorted(p for p in (source / folder).iterdir()
                                                 if p.suffix.lower() in (".jpg", ".jpeg", ".png")), count)]
        pick.shuffle(photos)
        (out / name).mkdir(parents=True)  # never mixes with an older set
        for number, path in enumerate(photos, 1):
            shutil.copyfile(path, out / name / f"leaf-{number:03}{path.suffix.lower()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=PLATFORM)
    args = parser.parse_args()
    build(args.out, args.source)
    print(f"{', '.join(SETS)}: ready in {args.out}")
