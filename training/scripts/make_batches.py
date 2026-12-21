"""Build the raw dataset batches used by the pipeline and the experiments.

Source: Adult Income (UCI, Kohavi & Becker 1996), fetched with fairlearn.datasets.fetch_adult
and saved as data/raw/adult.csv. Missing values are written as "?" like the original UCI files.

    batch_1.csv     60% of the rows: trains the first model (v1)
    batch_2.csv     the other 40%: a "new dataset dropped in MinIO" (v2, compared to v1)
    corrupted.csv   batch_2 + 15% duplicated rows, extra missing values, impossible ages
    biased.csv      batch_2 where women earning >50K were relabelled <=50K (label bias)
    drifted.csv     batch_2 with an older, longer-working population (covariate drift)
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "data" / "raw" / "adult.csv"
OUT = ROOT / "data" / "batches"


def main() -> None:
    rng = np.random.default_rng(42)
    df = pd.read_csv(SOURCE).rename(columns={"class": "income"})
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    cut = int(len(df) * 0.6)
    batch_1, batch_2 = df.iloc[:cut].copy(), df.iloc[cut:].copy()

    corrupted = pd.concat([batch_2, batch_2.sample(frac=0.15, random_state=1)], ignore_index=True)
    for column in ("hours-per-week", "education-num"):
        corrupted.loc[corrupted.sample(frac=0.10, random_state=2).index, column] = np.nan
    corrupted.loc[corrupted.sample(frac=0.02, random_state=3).index, "age"] = -1

    biased = batch_2.copy()
    rich_women = (biased["sex"] == "Female") & (biased["income"] == ">50K")
    biased.loc[rich_women, "income"] = "<=50K"

    drifted = batch_2.copy()
    drifted["age"] = (drifted["age"] + rng.integers(10, 20, len(drifted))).clip(upper=90)
    drifted["hours-per-week"] = (drifted["hours-per-week"] * 1.3).round().clip(upper=99)

    OUT.mkdir(parents=True, exist_ok=True)
    for name, frame in {"batch_1": batch_1, "batch_2": batch_2, "corrupted": corrupted,
                        "biased": biased, "drifted": drifted}.items():
        frame.to_csv(OUT / f"{name}.csv", index=False, na_rep="?")
        print(f"{name}: {len(frame)} rows")


if __name__ == "__main__":
    main()
