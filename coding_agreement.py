"""Agreement between the first and second coding passes (support tool for RQ1)."""
import sys
import pandas as pd
from sklearn.metrics import cohen_kappa_score


def agreement(df):
    d = df.dropna(subset=["code_pass1", "code_pass2"])
    if d.empty:
        raise ValueError("no second pass codes found")
    same = (d["code_pass1"] == d["code_pass2"])
    labels = sorted(set(d["code_pass1"]) | set(d["code_pass2"]))
    kappa = cohen_kappa_score(d["code_pass1"], d["code_pass2"], labels=labels) if len(labels) > 1 else float("nan")
    table = pd.crosstab(d["code_pass1"], d["code_pass2"])
    return {"n": int(len(d)), "percent_agreement": round(float(same.mean()) * 100, 1), "kappa": round(float(kappa), 3)}, table, d[~same]


if __name__ == "__main__":
    df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "coding_sheet_v1.csv")
    stats, table, diffs = agreement(df)
    print(stats); print(table); print(diffs[["item_id", "metric", "criterion", "code_pass1", "code_pass2"]].to_string(index=False))
