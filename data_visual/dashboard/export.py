"""将优化后的图表导出成适合插入论文的 300 DPI PNG。"""

import argparse
from io import BytesIO
from pathlib import Path

import pandas as pd
from PIL import Image

from dashboard import charts

ROOT = Path(__file__).resolve().parents[1]
STATS = ROOT / "outputs/statistics/full"
CLUSTERS = ROOT / "outputs/statistics/clustering/closeout"


def figures():
    yield "01_missing", charts.missing(pd.read_csv(STATS / "01_missing.csv"))
    yield "06_purchase", charts.purchase_trend(
        pd.read_csv(STATS / "06_purchase.csv", parse_dates=["date"])
    )
    yield "10_retention", charts.retention(pd.read_csv(STATS / "10_retention.csv"))
    yield "12_cooccurrence", charts.cooccurrence(
        pd.read_csv(STATS / "12_cooccurrence.csv")
    )
    for name, column in (("goods", "goods_id"), ("category", "cat_id"), ("brand", "brandsn")):
        frame = pd.read_csv(
            STATS / f"{name}.csv", dtype={column: "string"}, usecols=[column, "is_order"]
            if column == "cat_id" else [column, "is_order", "buyers"],
        ).rename(columns={"is_order": "orders"})
        head = frame.sort_values(["orders", column], ascending=[False, True]).head(15)
        figure = charts.treemap(head) if column == "cat_id" else charts.ranking(head, column)
        yield name, figure
    yield "cluster_radar", charts.radar(pd.read_csv(CLUSTERS / "radar_percentiles.csv"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/figures/dashboard")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, figure in figures():
        pixels = figure.to_image(format="png", width=1040, scale=3)
        output = args.output_dir / f"{name}.png"
        with Image.open(BytesIO(pixels)) as image:
            image.save(output, dpi=(300, 300))
        print(output)


if __name__ == "__main__":
    main()
