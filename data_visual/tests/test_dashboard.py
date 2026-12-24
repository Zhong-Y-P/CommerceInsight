from pathlib import Path

import pandas as pd

from dashboard import charts

ROOT = Path(__file__).resolve().parents[1]


def test_retention_leaves_unobserved_cells_empty():
    source = pd.read_csv(ROOT / "outputs/statistics/full/10_retention.csv")
    trace = charts.retention(source).data[0]
    assert trace.y[0] == "2023-02-03"
    assert trace.z[-1][0] == 1
    assert pd.isna(trace.z[-1][1])
    assert trace.hoverongaps is False


def test_anonymous_rankings_preserve_ids_and_distinct_rows():
    ids = ["12345678aaaaa9999", "12345678bbbbb9999"]
    source = pd.DataFrame({"goods_id": ids, "orders": [7, 2], "buyers": [5, 1]})
    trace = charts.ranking(source, "goods_id").data[0]
    assert len(set(trace.y)) == 2
    assert [row[0] for row in trace.customdata] == ids


def test_zero_missing_rates_are_visible_with_real_field_names():
    source = pd.read_csv(ROOT / "outputs/statistics/full/01_missing.csv")
    trace = charts.missing(source).data[0]
    assert "行为 · 用户 ID" in trace.y
    assert all(value == 0 for value in trace.x)
    assert trace.texttemplate == "%{x:.1%}"
