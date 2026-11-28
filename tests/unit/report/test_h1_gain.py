import pandas as pd
import pytest

from cmad.report.h1_gain import h1_table


def _runs() -> pd.DataFrame:
    # one backbone, k, seed; two categories: one near 100 %, one with room to gain
    one_class = [99.96, 98.0]
    selected = [99.92, 99.0]
    return pd.DataFrame(
        {
            "bb": ["S", "S"],
            "k": [1, 1],
            "category": ["a", "b"],
            "seed": [0, 0],
            "knn_image_auroc": one_class,
            "neg_image_auroc": selected,
            "fixed_image_auroc": [99.97, 99.5],
            "gain_image_auroc": [s - o for s, o in zip(selected, one_class)],
            "knn_aupro_0.3": [90.0, 80.0],
            "neg_aupro_0.3": [91.0, 82.0],
            "gain_aupro_0.3": [1.0, 2.0],
        }
    )


def test_remaining_error_removed_is_pooled_over_categories() -> None:
    table = h1_table(_runs()).set_index("row")

    # (mean gain 0.48) / (100 - mean one-class 98.98) * 100, not the mean of -100 % and 50 %
    assert table.loc["removed", "auroc_mean"] == pytest.approx(0.48 / 1.02 * 100)
    assert pd.isna(table.loc["removed", "aupro_mean"])
    assert pd.isna(table.loc["fixed", "aupro_mean"])
    assert table.loc["gain", "aupro_mean"] == pytest.approx(1.5)
