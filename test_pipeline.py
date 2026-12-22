"""Unit tests. These use a small synthetic fixture built here, so they test the code and not any research result."""
import numpy as np, pandas as pd, tempfile, os, unittest
import rating_pipeline as rp

CFG = {"target": "t", "features": ["a", "b"], "group": "g", "score_range": [1, 4], "min_rows": 50,
       "cv_folds": 5, "n_boot": 300, "seed": 1}

def fixture(n=400, signal=True, seed=3):
    rng = np.random.default_rng(seed)
    g = rng.integers(0, 80, n)
    a = rng.integers(1, 5, n).astype(float); b = rng.integers(1, 5, n).astype(float)
    noise = rng.normal(0, 0.6, n)
    t = np.clip(np.round(0.7 * a + 0.2 * b + noise + 0.3), 1, 4) if signal else rng.integers(1, 5, n).astype(float)
    return pd.DataFrame({"t": t, "a": a, "b": b, "g": g})

class Tests(unittest.TestCase):
    def test_validate_passes_clean_table(self):
        self.assertEqual(rp.validate(fixture(), CFG), [])
    def test_validate_catches_missing_column_range_and_size(self):
        self.assertTrue(any("missing column" in p for p in rp.validate(fixture().drop(columns=["b"]), CFG)))
        bad = fixture(); bad.loc[0, "a"] = 9
        self.assertTrue(any("outside" in p for p in rp.validate(bad, CFG)))
        self.assertTrue(any("only" in p for p in rp.validate(fixture(20), CFG)))
    def test_spearman_matches_scipy_and_interval_contains_estimate(self):
        df = fixture()
        rho, lo, hi = rp.spearman_ci(df.t, df.a, df.g, n_boot=300)
        from scipy import stats
        self.assertAlmostEqual(rho, stats.spearmanr(df.t, df.a)[0], places=10)
        self.assertLessEqual(lo, rho); self.assertGreaterEqual(hi, rho)
    def test_known_rank_correlation_by_hand(self):
        x = [1, 2, 3, 4, 5, 6]; y = [2, 1, 4, 3, 6, 5]     # d squared sum = 6, rho = 1 - 6*6/(6*35)
        rho = rp.spearman_ci(x, y, None, n_boot=50)[0]
        self.assertAlmostEqual(rho, 1 - 36 / 210, places=10)
    def test_cluster_bootstrap_is_reproducible(self):
        df = fixture()
        self.assertEqual(rp.spearman_ci(df.t, df.a, df.g, 200, seed=5), rp.spearman_ci(df.t, df.a, df.g, 200, seed=5))
    def test_models_beat_baseline_when_signal_exists_and_not_otherwise(self):
        s = rp.cross_validate(fixture(signal=True), CFG).set_index("model")
        self.assertLess(s.loc["ridge regression", "mae"], s.loc["mean baseline", "mae"])
        n = rp.cross_validate(fixture(signal=False), CFG).set_index("model")
        self.assertGreater(n.loc["ridge regression", "mae"], n.loc["mean baseline", "mae"] - 0.05)
    def test_groups_never_split_across_folds(self):
        from sklearn.model_selection import GroupKFold
        df = fixture()
        for tr, te in GroupKFold(5).split(df, groups=df.g):
            self.assertEqual(set(df.g.iloc[tr]) & set(df.g.iloc[te]), set())
    def test_cleaning_counts_each_removal(self):
        df = fixture(100); df["id"] = range(100)
        df.loc[0, "a"] = np.nan; df.loc[1, "b"] = 9; df.loc[2, "id"] = 3
        cfg = dict(CFG, id="id")
        out, c = rp.clean(df, cfg)
        self.assertEqual((c["original"], c["dropped_missing"], c["dropped_out_of_range"], c["dropped_duplicate_id"], c["cleaned"]), (100, 1, 1, 1, 97))
        self.assertEqual(len(out), 97)
    def test_cleaning_keeps_clean_table_unchanged(self):
        out, c = rp.clean(fixture(), CFG)
        self.assertEqual(c["cleaned"], c["original"])
    def test_correlation_matrix_is_symmetric_with_unit_diagonal(self):
        m = rp.correlation_matrix(fixture(), CFG)
        self.assertEqual(list(m.columns), ["t", "a", "b"])
        self.assertTrue(np.allclose(np.diag(m.to_numpy()), 1.0)); self.assertTrue(np.allclose(m.to_numpy(), m.to_numpy().T))
    def test_end_to_end_writes_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            fixture().to_csv(f"{d}/t.csv", index=False)
            import json; json.dump(CFG, open(f"{d}/c.json", "w"))
            rp.run(f"{d}/t.csv", f"{d}/c.json", f"{d}/out")
            for name in ("correlations.csv", "model_comparison.csv", "correlation_matrix.csv", "run_log.json"):
                self.assertTrue(os.path.exists(f"{d}/out/{name}"))

if __name__ == "__main__":
    unittest.main(verbosity=2)
