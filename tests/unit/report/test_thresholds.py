import numpy as np
import pandas as pd
import pytest

from cmad.report.thresholds import valtest_table


def test_valtest_no_shift_sd_and_z() -> None:
    runs = pd.DataFrame(
        {
            "bb": ["S", "S"],
            "category": ["a", "a"],
            "seed": [0, 1],
            "n_val": [20, 20],
            "n_test": [30, 30],
            "auroc": [0.70, 0.80],
            "fpr": [10.0, 20.0],
            "expected_fpr": [100 / 21, 100 / 21],
        }
    )
    row = valtest_table(runs).iloc[0]

    sd = np.sqrt((20 + 30 + 1) / (12 * 20 * 30))
    assert row["auroc"] == pytest.approx(0.75)
    assert row["sd_no_shift"] == pytest.approx(sd)
    assert row["z"] == pytest.approx(0.25 / sd)
    assert row["fpr"] == pytest.approx(15.0)
