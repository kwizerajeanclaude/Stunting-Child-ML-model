"""Build models/value_maps.json: how raw survey numbers map to the model's scale.

The clean dataset (data/stunting_final_clean.csv) stores several numeric
variables after capping + Yeo-Johnson transformation. The raw survey extract
(df_clean.parquet, same 6,715 children in the same order) still holds the
original numbers. Pairing the two gives, for every raw value seen, the exact
value the model was trained on. The app interpolates between these pairs,
so people can type real numbers (birth weight in kg, months, years ...).

Usage:
    python src/build_value_maps.py "path/to/df_clean.parquet"
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "stunting_final_clean.csv"
OUT = ROOT / "models" / "value_maps.json"

COLUMNS = ["hw1", "m19", "b11", "m5", "m4", "v133", "v212", "v218", "v136"]
NOT_A_MEASUREMENT = {"m19": 9990}  # 9996 / 9998 = "not weighed" / "don't know"


def main(parquet_path: str) -> None:
    raw = pd.read_parquet(parquet_path)
    clean = pd.read_csv(CLEAN)
    if len(raw) != len(clean) or not (raw["household_id"].astype(str).values ==
                                      clean["household_id"].astype(str).values).all():
        sys.exit("The two files do not contain the same children in the same order.")

    maps = {}
    for col in COLUMNS:
        r = pd.to_numeric(raw[col].replace("nan", np.nan), errors="coerce")
        m = clean[col]
        pairs = pd.DataFrame({"raw": r, "model": m}).dropna()
        if col in NOT_A_MEASUREMENT:
            pairs = pairs[pairs["raw"] < NOT_A_MEASUREMENT[col]]
        table = pairs.groupby("raw")["model"].agg(["first", "nunique"])
        if (table["nunique"] > 1).any() or not table["first"].is_monotonic_increasing:
            sys.exit(f"{col}: raw values do not map one-to-one and in order")
        missing = m[r.isna()]
        maps[col] = {
            "raw": table.index.tolist(),
            "model": table["first"].tolist(),
            # value the model saw when the survey left this blank
            "missing": float(missing.iloc[0]) if len(missing) else None,
        }
        print(f"{col}: {len(table)} raw values, range {table.index.min():g}-{table.index.max():g}")

    OUT.write_text(json.dumps(maps, indent=1))
    print(f"Saved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
