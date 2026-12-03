"""Turns the app's short, plain-language answers into the 55 model inputs.

Numbers people type (birth weight in kg, months, years, counts) are converted
to the model's scale with models/value_maps.json (see build_value_maps.py).
Every model feature not asked about keeps its typical (training default) value.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MAPS_PATH = ROOT / "models" / "value_maps.json"

# Birth weight and breastfeeding were only recorded for children under 3 years
# (DHS asks them for recent births). For older children the model always saw the
# "missing" value, so we do the same.
BIRTH_DETAILS_MAX_AGE = 35

SECTIONS = {
    "child": ("👶", "About the child"),
    "mother": ("👩", "About the mother"),
    "home": ("🏠", "About the home"),
}

WEALTH = {"Very poor": 1, "Poor": 2, "Middle": 3, "Comfortable": 4, "Well-off": 5}
BREASTFEEDING = ["Still breastfeeding", "Stopped breastfeeding", "Never breastfed"]


class ValueMaps:
    def __init__(self, path: Path = MAPS_PATH):
        self.maps = json.loads(path.read_text())

    def to_model(self, col: str, raw: float) -> float:
        """Interpolate between known (raw, model) pairs; outside the range it clips, like the notebook's capping."""
        m = self.maps[col]
        return float(np.interp(raw, m["raw"], m["model"]))

    def missing(self, col: str) -> float:
        return self.maps[col]["missing"]


# Highest school level -> (DHS v106 code, years before this level, max years at this level).
# Matches the survey data: primary = 6 years, secondary = 6 more, then university/college.
SCHOOL_LEVELS = {
    "Never went to school": (0, 0, 0),
    "Primary": (1, 0, 6),
    "Secondary": (2, 6, 6),
    "University / college": (3, 12, 7),
}


def school_years(level: str, years_at_level: int) -> int:
    """Total years of schooling (DHS v133)."""
    _, before, max_years = SCHOOL_LEVELS[level]
    return before + min(int(years_at_level), max_years) if max_years else 0


def build_record(a: dict, maps: ValueMaps) -> dict[str, float]:
    """a: answers from the app. Returns model features (the rest use defaults)."""
    age = int(a["age_months"])
    rec = {
        "hw1": maps.to_model("hw1", age),
        "b4": 1 if a["sex"] == "Boy" else 2,
        "h9": 1 if a["measles"] == "Yes" else 0,
        "h11": 2 if a["diarrhoea"] == "Yes" else 0,
        "v133": maps.to_model("v133", school_years(a["school_level"], a["years_at_level"])),
        "v106": SCHOOL_LEVELS[a["school_level"]][0],
        "v212": maps.to_model("v212", a["first_birth_age"]),
        "v218": maps.to_model("v218", a["living_children"]),
        "v136": maps.to_model("v136", a["household_size"]),
        "v190": WEALTH[a["wealth"]],
        "v025": 1 if a["residence"] == "Town or city" else 2,
        "v119": 1 if a["electricity"] == "Yes" else 0,
    }

    # birth gap: blank for first-born children in the survey
    rec["b11"] = maps.missing("b11") if a["first_child"] else maps.to_model("b11", a["birth_gap_months"])

    if age <= BIRTH_DETAILS_MAX_AGE:
        kg = a["birth_weight_kg"]
        rec["m19"] = maps.missing("m19") if kg is None else maps.to_model("m19", kg * 1000)
        bf = a["breastfeeding"]
        if bf == BREASTFEEDING[0]:      # still breastfeeding: DHS records months so far
            rec["m4"], rec["m5"] = maps.to_model("m4", 95), maps.to_model("m5", min(age, 35))
        elif bf == BREASTFEEDING[1]:    # code 93 = ever breastfed, not currently
            rec["m4"], rec["m5"] = maps.to_model("m4", 93), maps.to_model("m5", 93)
        else:                           # code 94 = never breastfed
            rec["m4"], rec["m5"] = maps.to_model("m4", 94), maps.to_model("m5", 94)
    else:
        for col in ("m19", "m4", "m5"):
            rec[col] = maps.missing(col)
    return rec
