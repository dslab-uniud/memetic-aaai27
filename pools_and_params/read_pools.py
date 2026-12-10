import pandas as pd
import pickle
import numpy as np


# Given a pool file, the script generates a CSV file "formulas.csv" with the contained human-interpretable formulas
# and, for each formula, the possible other pool formula that, during training, triggered its extraction


# Input pool file specification
pool_file = 'cmapss_10epochs/seed_10.pickle'


file = open(pool_file, 'rb')
frame = pickle.load(file)
file.close()

frame = frame[0][0]

import ast

def parse_history(value):
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return []

    if isinstance(value, list):
        return value

    return []


frame["detection_history"] = frame["detection_history"].apply(parse_history)

best_pairs = frame["detection_history"].apply(
    lambda history: max(history, key=lambda pair: pair[1])
    if len(history) > 0
    else (pd.NA, pd.NA)
)

frame[["best_dt_number", "max_detection"]] = pd.DataFrame(
    best_pairs.tolist(),
    index=frame.index
)

frame = frame[["dt_number", "human_readable_formula", "best_dt_number"]]
frame["human_readable_formula"] = ("G(¬(" + frame["human_readable_formula"].astype(str) + "))")

frame.to_csv("formulas.csv")

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)
pd.set_option("display.max_colwidth", 200)
pd.set_option("display.max_rows", None)