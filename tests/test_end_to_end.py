"""전체 흐름 테스트 (가짜 데이터, 1~3분)"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from fake_data import make_fake_titanic

import run_eda
import run_experiments
import run_final
from fe.experiments import experiment_plan
from fe.final import USED_RAW_COLUMNS
from fe.pipeline import MODEL_NAMES


def test_scripts_run_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        data, out, figures = tmp / "train.csv", tmp / "results", tmp / "figures"
        make_fake_titanic(300, seed=2).to_csv(data, index=False)

        eda_tables = run_eda.run(data, out, figures)
        assert eda_tables["data"].shape == (300, 12)
        assert len(list(figures.glob("eda_*.png"))) == 6

        tables = run_experiments.run(data, out, n_repeats=1, log=lambda *_: None)
        assert len(tables["summary"]) == len(experiment_plan()) * len(MODEL_NAMES)
        run_experiments.report(out, figures)
        assert (out / "report_tables.md").exists()
        assert len(list(figures.glob("exp_*.png"))) == 6

        comp = pd.read_csv(out / "comparisons.csv")
        baselines = comp[comp["is_baseline"]]
        assert (baselines["diff_vs_baseline"] == 0).all() and (baselines["p_value"] == 1).all()

        final = run_final.run(data, out, figures, n_repeats=1, log=lambda *_: None)
        assert len(final["ladder"]) == 5 * len(MODEL_NAMES)
        assert len(final["test"]) == 3 * len(MODEL_NAMES) and final["test"]["test_roc_auc"].between(0, 1).all()
        confusion = final["confusion"]
        assert (confusion[["tn", "fp", "fn", "tp"]].sum(axis=1) == 60).all()  # test = 300의 20%
        assert set(final["permutation_importance"]["feature"]) == set(USED_RAW_COLUMNS)
        assert (figures / "final_4_confusion.png").exists()


if __name__ == "__main__":
    test_scripts_run_end_to_end()
    print("통과: test_scripts_run_end_to_end")
