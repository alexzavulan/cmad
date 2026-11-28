import pandas as pd
import pytest

from cmad.report.h2 import size_points


def _runs() -> pd.DataFrame:
    rows = []
    for source, gains in (("masks", (0.0, 1.0)), ("top", (0.0, 0.4))):
        for category, one_class, gain in zip(("a", "b"), (100.0, 98.0), gains):
            for seed in (0, 1):
                rows.append(
                    {
                        "bb": "S",
                        "k": 5,
                        "category": category,
                        "seed": seed,
                        "source": source,
                        "one_class": one_class,
                        "gain": gain + seed * 0.2,
                    }
                )
    return pd.DataFrame(rows)


def test_shortfall_is_mask_gain_minus_top_gain_and_flags_no_room() -> None:
    sizes = pd.DataFrame(
        {"category": ["a", "b"], "bb": ["S", "S"], "defect_size": [1.0, 5.0]}
    )
    points = size_points(_runs(), sizes).set_index("category")

    assert points.loc["b", "shortfall"] == pytest.approx(0.6)
    assert points.loc["a", "no_room"] and not points.loc["b", "no_room"]
    assert points.loc["b", "defect_size"] == 5.0


def test_a_category_without_a_size_raises() -> None:
    sizes = pd.DataFrame({"category": ["a"], "bb": ["S"], "defect_size": [1.0]})
    with pytest.raises(ValueError, match="no defect size"):
        size_points(_runs(), sizes)
