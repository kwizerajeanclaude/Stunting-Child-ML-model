"""Feature definitions shared by training, the API and the UI.

The model is trained on ``data/stunting_final_clean.csv``, the final dataset
produced by the notebook (RDHS 2025 children's recode, after imputation,
collinearity pruning, IQR capping and Yeo-Johnson transformation).

Some continuous columns in that file are stored on a *transformed* scale.
For three of them the original values could be recovered exactly
(child age, mother's education years, wall material), so the UI shows the
real values. The other transformed columns are offered as ordered levels
(lowest -> highest) of the values seen in the training data.
"""

TARGET = "stunted"

# Identifier / survey-design columns the notebook excludes before modelling.
EXCLUDE = ["household_id", "strata_id", "v005", "cluster_id"]

# Yeo-Johnson lambdas recovered from the data (inverse gives integer raw values).
RECOVERED_LAMBDAS = {"hw1": 0.68910, "v133": 0.50770, "v128": 1.92315}

YES_NO = {0: "No", 1: "Yes", 8: "Don't know"}
VACCINE = {0: "No", 1: "Yes - date on card", 2: "Yes - reported by mother", 3: "Yes - marked on card"}
ASSET = {0: "No", 1: "Yes", 7: "Not a de jure resident"}
PROBLEM = {1: "Big problem", 2: "Not a big problem"}

# code -> (label, group, value labels or None)
FEATURES = {
    # Child
    "hw1":  ("Child's age (months)", "Child", None),
    "b4":   ("Sex of child", "Child", {1: "Male", 2: "Female"}),
    "b0":   ("Child is a twin", "Child", {0: "Single birth", 1: "1st of multiple", 2: "2nd of multiple"}),
    "bidx": ("Birth index in mother's record (1 = most recent)", "Child", None),
    "m18":  ("Size of child at birth", "Child", {1: "Very large", 2: "Larger than average", 3: "Average", 4: "Smaller than average", 5: "Very small", 8: "Don't know"}),
    "m19":  ("Birth weight (level, low -> high)", "Child", None),
    "b11":  ("Preceding birth interval (level, short -> long)", "Child", None),
    "h11":  ("Had diarrhoea recently", "Child", {0: "No", 2: "Yes, last two weeks", 8: "Don't know"}),
    # Feeding
    "m4":   ("Breastfeeding status", "Feeding", {93: "Ever breastfed, not currently", 94: "Never breastfed", 95: "Still breastfeeding"}),
    "m5":   ("Months of breastfeeding (level, low -> high)", "Feeding", None),
    "v410": ("Gave child juice (last 24h)", "Feeding", YES_NO),
    "v411": ("Gave child tinned/powdered milk (last 24h)", "Feeding", YES_NO),
    "v412c": ("Gave child soup / clear broth (last 24h)", "Feeding", YES_NO),
    "v414e": ("Gave child bread, noodles or grains (last 24h)", "Feeding", YES_NO),
    "v414f": ("Gave child potatoes, cassava or tubers (last 24h)", "Feeding", YES_NO),
    "v414g": ("Gave child eggs (last 24h)", "Feeding", YES_NO),
    "v414h": ("Gave child meat (last 24h)", "Feeding", YES_NO),
    "v414k": ("Gave child vitamin-A rich fruit (last 24h)", "Feeding", YES_NO),
    "v414u": ("Gave child food item v414u (last 24h)", "Feeding", YES_NO),
    "v414v": ("Gave child food item v414v (last 24h)", "Feeding", YES_NO),
    # Health care
    "h7":   ("DPT 3 vaccination", "Health care", VACCINE),
    "h8":   ("Polio 3 vaccination", "Health care", VACCINE),
    "h9":   ("Measles vaccination", "Health care", VACCINE),
    "h33":  ("Vitamin A (most recent)", "Health care", {**VACCINE, 8: "Don't know"}),
    "m13":  ("Months pregnant at first antenatal visit", "Health care", {98: "Don't know"}),
    "m15":  ("Place of delivery", "Health care", {11: "Respondent's home", 12: "Other home", 21: "Government hospital", 22: "Government health center", 23: "Government health post", 24: "Other public", 31: "Private hospital/clinic", 32: "Other private", 96: "Other"}),
    "m3h":  ("Delivery assisted by other person", "Health care", {0: "No", 1: "Yes"}),
    "v467b": ("Getting money for treatment", "Health care", PROBLEM),
    "v467c": ("Distance to health facility", "Health care", PROBLEM),
    "v467d": ("Having to take transport", "Health care", PROBLEM),
    # Mother
    "v106": ("Mother's highest education level", "Mother", {0: "No education", 1: "Primary", 2: "Secondary", 3: "Higher"}),
    "v133": ("Mother's education (years)", "Mother", None),
    "v212": ("Mother's age at first birth (level, young -> old)", "Mother", None),
    "v218": ("Number of living children (level, few -> many)", "Mother", None),
    "v501": ("Mother's marital status", "Mother", {0: "Never married", 1: "Married", 2: "Living with partner", 3: "Widowed", 4: "Divorced", 5: "Separated"}),
    "v743b": ("Who decides on large household purchases", "Mother", {1: "Respondent alone", 2: "Respondent and husband", 4: "Husband alone", 5: "Someone else"}),
    "v437": ("Mother's weight (constant in data)", "Mother", None),
    "v438": ("Mother's height (constant in data)", "Mother", None),
    "v445": ("Mother's BMI (constant in data)", "Mother", None),
    # Household & wealth
    "v190": ("Wealth index", "Household", {1: "Poorest", 2: "Poorer", 3: "Middle", 4: "Richer", 5: "Richest"}),
    "v136": ("Household members (level, few -> many)", "Household", None),
    "v137": ("Children under 5 in household", "Household", None),
    "v119": ("Has electricity", "Household", ASSET),
    "v120": ("Has radio", "Household", ASSET),
    "v121": ("Has television", "Household", ASSET),
    "v122": ("Has refrigerator", "Household", ASSET),
    "v123": ("Has bicycle", "Household", ASSET),
    # Housing & environment
    "v113": ("Drinking water source (level)", "Housing", None),
    "v116": ("Toilet facility", "Housing", {11: "Flush to sewer", 12: "Flush to septic tank", 13: "Flush to pit latrine", 21: "Ventilated improved pit latrine", 22: "Pit latrine with slab", 23: "Pit latrine without slab", 31: "No facility / bush", 41: "Composting toilet"}),
    "v127": ("Floor material", "Housing", {11: "Earth / sand", 12: "Dung", 22: "Wood planks", 23: "Palm / bamboo", 24: "Other rudimentary", 33: "Ceramic tiles", 34: "Cement", 35: "Carpet"}),
    "v128": ("Wall material (DHS code)", "Housing", None),
    "v129": ("Roof material (DHS code)", "Housing", None),
    "v161": ("Cooking fuel (level)", "Housing", None),
    # Location
    "v025": ("Type of residence", "Location", {1: "Urban", 2: "Rural"}),
    "v022": ("Sample stratum (level)", "Location", None),
}

GROUP_ORDER = ["Child", "Feeding", "Health care", "Mother", "Household", "Housing", "Location"]

# Shown first in the UI (highest Random Forest importance in the notebook).
KEY_FEATURES = ["hw1", "b4", "m19", "v190", "v133", "b11", "v212", "m5", "v136", "v025", "m18", "v128"]
