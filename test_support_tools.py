"""Tests for check_data.py, coding_agreement.py and edge cases of rating_pipeline.py.

Drafted with AI assistance (December 2026). Synthetic inputs only; no network is used.
Several tests record how the current code behaves, including unhelpful errors.
"""
import os, subprocess, sys, tempfile, textwrap, unittest
import numpy as np, pandas as pd
import coding_agreement as ca
import rating_pipeline as rp

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = {"target": "t", "features": ["a"], "group": "g", "score_range": [1, 4],
       "min_rows": 5, "cv_folds": 5, "n_boot": 50, "seed": 1}


def sheet(first, second):
    return pd.DataFrame({"code_pass1": first, "code_pass2": second})


class CodingAgreement(unittest.TestCase):
    def test_identical_passes(self):
        stats, _, diffs = ca.agreement(sheet(["direct", "indirect"], ["direct", "indirect"]))
        self.assertEqual((stats["percent_agreement"], stats["kappa"], len(diffs)), (100.0, 1.0, 0))

    def test_hand_calculated_kappa(self):
        # observed 0.75, expected 0.5*0.25 + 0.5*0.75 = 0.5, kappa 0.5
        stats, _, diffs = ca.agreement(sheet(["x", "x", "y", "y"], ["x", "y", "y", "y"]))
        self.assertEqual((stats["n"], stats["percent_agreement"], stats["kappa"], len(diffs)), (4, 75.0, 0.5, 1))

    def test_rows_without_second_code_are_ignored(self):
        self.assertEqual(ca.agreement(sheet(["x", "y", "x"], ["x", "y", None]))[0]["n"], 2)

    def test_no_second_codes_raises(self):
        with self.assertRaises(ValueError):
            ca.agreement(sheet(["x"], [None]))

    def test_single_category_gives_undefined_kappa(self):
        self.assertTrue(np.isnan(ca.agreement(sheet(["x", "x"], ["x", "x"]))[0]["kappa"]))

    def test_missing_column_raises(self):
        with self.assertRaises(KeyError):
            ca.agreement(pd.DataFrame({"code_pass1": ["x"]}))

    def test_misspelt_category_is_not_rejected(self):
        # current behaviour: there is no category check, so a typo counts as a disagreement
        self.assertEqual(ca.agreement(sheet(["direct", "indirect"], ["direct", "indirct"]))[0]["percent_agreement"], 50.0)


class CheckData(unittest.TestCase):
    """Runs the script against a stand-in for the `datasets` package."""

    def run_script(self, records, args=()):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "datasets.py"), "w") as f:
                f.write(textwrap.dedent(f"""
                    def get_dataset_config_names(n): return ["annotated"]
                    def get_dataset_split_names(n, c): return ["train", "test"]
                    def load_dataset(*a, **k): return iter({records!r})
                """))
            r = subprocess.run([sys.executable, os.path.join(HERE, "check_data.py"), *args], cwd=d,
                               env=dict(os.environ, PYTHONPATH=d), capture_output=True, text=True)
            out = {n: pd.read_csv(os.path.join(d, n)) for n in os.listdir(d) if n.endswith(".csv")}
            return r, out

    def test_keeps_scalars_expands_scores_drops_long_text(self):
        r, out = self.run_script([{"id": 1, "scores": [2, 3], "long": "x" * 301, "frames": ["a.jpg"]}])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(list(out["videofeedback_test_ratings.csv"].columns), ["id", "scores_1", "scores_2"])

    def test_unknown_split_falls_back_to_last_split(self):
        r, out = self.run_script([{"id": 1}], ["nonsense"])
        self.assertEqual(list(out), ["videofeedback_test_ratings.csv"])

    def test_empty_dataset_fails_without_writing(self):
        r, out = self.run_script([])
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(out, {})


class PipelineEdgeCases(unittest.TestCase):
    def run_csv(self, text):
        import json
        with tempfile.TemporaryDirectory() as d:
            with open(f"{d}/t.csv", "w") as f:
                f.write(text)
            with open(f"{d}/c.json", "w") as f:
                json.dump(CFG, f)
            rp.run(f"{d}/t.csv", f"{d}/c.json", f"{d}/out")

    def test_empty_file(self):
        with self.assertRaises(pd.errors.EmptyDataError):
            self.run_csv("")

    def test_header_only(self):
        with self.assertRaisesRegex(ValueError, "only 0 rows"):
            self.run_csv("t,a,g\n")

    def test_malformed_file(self):
        with self.assertRaises(pd.errors.ParserError):
            self.run_csv('t,a,g\n1,2,"unclosed\n')

    def test_missing_column(self):
        with self.assertRaises(KeyError):
            self.run_csv("t,g\n1,p\n")

    def test_non_numeric_score(self):
        with self.assertRaises(TypeError):
            self.run_csv("t,a,g\nbad,2,p\n")

    def test_constant_ratings_bootstrap(self):
        # current behaviour: every resample is skipped, so the percentile step fails
        with self.assertRaises(IndexError):
            rp.spearman_ci([2] * 10, [1, 2] * 5, None, n_boot=20)


if __name__ == "__main__":
    unittest.main(verbosity=2)
