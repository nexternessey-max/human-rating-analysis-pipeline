"""Run this once on your own computer (or Google Colab) to check the public data.

    pip install datasets pandas
    python check_data.py            (test split, the default)
    python check_data.py train      (train split, optional, large)

It lists what the VideoFeedback dataset contains, then saves the numeric rating columns of the
test split to videofeedback_test_ratings.csv. It does not keep any video or image files.
Paste the printed output to your supervisor or to Claude if anything looks different from the plan.
"""
import sys
import pandas as pd
from datasets import get_dataset_config_names, get_dataset_split_names, load_dataset

NAME = "TIGER-Lab/VideoFeedback"
print("Configurations:", get_dataset_config_names(NAME))
config = "annotated" if "annotated" in get_dataset_config_names(NAME) else get_dataset_config_names(NAME)[0]
print("Using configuration:", config)
print("Splits:", get_dataset_split_names(NAME, config))
wanted = sys.argv[1] if len(sys.argv) > 1 else "test"
split = wanted if wanted in get_dataset_split_names(NAME, config) else get_dataset_split_names(NAME, config)[-1]
print("Split used:", split, "(the train split is large and may take a long time to download)")

rows = []
for record in load_dataset(NAME, config, split=split, streaming=True):
    keep = {}
    for key, value in record.items():
        if isinstance(value, (int, float, str)) and not (isinstance(value, str) and len(value) > 300):
            keep[key] = value
        elif isinstance(value, (list, tuple)) and value and all(isinstance(v, (int, float)) for v in value):
            for i, v in enumerate(value):
                keep[f"{key}_{i + 1}"] = v
    rows.append(keep)
df = pd.DataFrame(rows)
print("\nRows in", split, "split:", len(df))
print("Columns kept:", list(df.columns))
print(df.describe(include="all").transpose().head(30).to_string())
out_name = f"videofeedback_{split}_ratings.csv"
df.to_csv(out_name, index=False)
print(f"\nSaved {out_name}. Check which columns hold: coherence (temporal consistency), visual quality, text alignment, and a prompt or video id.")
