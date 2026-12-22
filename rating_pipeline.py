"""Human Rating Analysis Pipeline (artefact for LD7236).

Runs on a laptop CPU. Reads a table of public human ratings of AI generated
videos, validates it, and answers one question: how much of the human
coherence rating is explained by the human visual quality and prompt match
ratings, and how well do simple models predict it on unseen prompts?

All settings sit in a configuration file so that nothing is fixed in the code.
"""
import json, platform, sys
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import stats
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error


def load_config(path):
    with open(path) as f:
        return json.load(f)


def clean(df, cfg):
    """Remove rows that cannot be used, and count every removal so that nothing is hidden.
    Rules: missing scores or group label, scores outside the allowed range, repeated ids (first kept)."""
    cols = [cfg["target"]] + cfg["features"]
    lo, hi = cfg["score_range"]
    counts = {"original": len(df)}
    out = df.copy()
    keep = out[cols + [cfg["group"]]].notna().all(axis=1)
    counts["dropped_missing"] = int((~keep).sum()); out = out[keep]
    inrange = ((out[cols] >= lo) & (out[cols] <= hi)).all(axis=1)
    counts["dropped_out_of_range"] = int((~inrange).sum()); out = out[inrange]
    id_col = cfg.get("id")
    if id_col and id_col in out.columns:
        dup = out.duplicated(subset=[id_col], keep="first")
        counts["dropped_duplicate_id"] = int(dup.sum()); out = out[~dup]
    else:
        counts["dropped_duplicate_id"] = 0
    counts["cleaned"] = len(out)
    return out.reset_index(drop=True), counts


def validate(df, cfg):
    """Return a list of problems. An empty list means the table passed every check."""
    problems = []
    needed = [cfg["target"]] + cfg["features"] + [cfg["group"]]
    for col in needed:
        if col not in df.columns:
            problems.append(f"missing column: {col}")
    if problems:
        return problems
    lo, hi = cfg["score_range"]
    for col in [cfg["target"]] + cfg["features"]:
        if df[col].isna().any():
            problems.append(f"{col}: {int(df[col].isna().sum())} missing values")
        else:
            bad = int(((df[col] < lo) | (df[col] > hi)).sum())
            if bad:
                problems.append(f"{col}: {bad} values outside {lo} to {hi}")
    if df[cfg["group"]].isna().any():
        problems.append(f"{cfg['group']}: missing group labels")
    if len(df) < cfg["min_rows"]:
        problems.append(f"only {len(df)} rows, minimum is {cfg['min_rows']}")
    return problems


def spearman_ci(x, y, groups=None, n_boot=2000, seed=1):
    """Spearman correlation with a percentile bootstrap interval.
    When groups are given, whole groups are resampled because videos that share a prompt are not independent."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = stats.spearmanr(x, y)[0]
    rng = np.random.default_rng(seed)
    if groups is None:
        idx_sets = (rng.integers(0, len(x), len(x)) for _ in range(n_boot))
    else:
        g = np.asarray(groups)
        labels = np.unique(g)
        members = {k: np.where(g == k)[0] for k in labels}
        def draw():
            chosen = rng.choice(labels, size=len(labels), replace=True)
            return np.concatenate([members[k] for k in chosen])
        idx_sets = (draw() for _ in range(n_boot))
    boots = []
    for idx in idx_sets:
        if np.ptp(x[idx]) == 0 or np.ptp(y[idx]) == 0:
            continue
        boots.append(stats.spearmanr(x[idx], y[idx])[0])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(rho), float(lo), float(hi)


def correlation_table(df, cfg, n_boot=2000, seed=1):
    rows = []
    for feat in cfg["features"]:
        rho, lo, hi = spearman_ci(df[cfg["target"]], df[feat], df[cfg["group"]], n_boot, seed)
        rows.append({"target": cfg["target"], "feature": feat, "spearman": round(rho, 3),
                     "ci_low": round(lo, 3), "ci_high": round(hi, 3), "n": len(df)})
    return pd.DataFrame(rows)


def correlation_matrix(df, cfg):
    """Descriptive Spearman correlations among all rated dimensions (default: target and features)."""
    cols = cfg.get("all_ratings") or ([cfg["target"]] + cfg["features"])
    return df[cols].corr(method="spearman").round(3)


def cross_validate(df, cfg, seed=1):
    """Grouped cross validation: all videos from one prompt stay in the same fold."""
    X = df[cfg["features"]].to_numpy(float)
    y = df[cfg["target"]].to_numpy(float)
    groups = df[cfg["group"]].to_numpy()
    models = {
        "mean baseline": DummyRegressor(strategy="mean"),
        "ridge regression": Ridge(alpha=1.0),
        "gradient boosting": GradientBoostingRegressor(random_state=seed, n_estimators=150, max_depth=2, learning_rate=0.05),
    }
    k = min(cfg["cv_folds"], len(np.unique(groups)))
    rows = []
    for name, model in models.items():
        maes, rmses, rhos = [], [], []
        for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
            model.fit(X[tr], y[tr])
            pred = model.predict(X[te])
            maes.append(mean_absolute_error(y[te], pred))
            rmses.append(mean_squared_error(y[te], pred) ** 0.5)
            rhos.append(stats.spearmanr(y[te], pred)[0] if np.ptp(pred) > 0 else 0.0)
        rows.append({"model": name, "mae": round(float(np.mean(maes)), 3), "mae_sd": round(float(np.std(maes)), 3),
                     "rmse": round(float(np.mean(rmses)), 3), "spearman": round(float(np.mean(rhos)), 3), "folds": k})
    return pd.DataFrame(rows)


def run(table_csv, config_json, out_dir):
    import os
    cfg = load_config(config_json)
    df, cleaning = clean(pd.read_csv(table_csv), cfg)
    print(f"Original rows: {cleaning['original']}, Cleaned rows: {cleaning['cleaned']} "
          f"(missing {cleaning['dropped_missing']}, out of range {cleaning['dropped_out_of_range']}, "
          f"duplicate id {cleaning['dropped_duplicate_id']})")
    problems = validate(df, cfg)
    if problems:
        raise ValueError("validation failed: " + "; ".join(problems))
    os.makedirs(out_dir, exist_ok=True)
    corr = correlation_table(df, cfg, cfg["n_boot"], cfg["seed"])
    cv = cross_validate(df, cfg, cfg["seed"])
    correlation_matrix(df, cfg).to_csv(f"{out_dir}/correlation_matrix.csv")
    corr.to_csv(f"{out_dir}/correlations.csv", index=False)
    cv.to_csv(f"{out_dir}/model_comparison.csv", index=False)
    log = {"cleaning": cleaning, "rows": len(df), "groups": int(df[cfg["group"]].nunique()), "config": cfg,
           "python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
           "sklearn": sklearn.__version__, "pandas": pd.__version__, "platform": platform.platform()}
    with open(f"{out_dir}/run_log.json", "w") as f:
        json.dump(log, f, indent=2)
    return corr, cv


if __name__ == "__main__":
    t, c, o = sys.argv[1:4]
    corr, cv = run(t, c, o)
    print(corr.to_string(index=False)); print(); print(cv.to_string(index=False))
