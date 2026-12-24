"""从本地交接数据提取原型所需的聚合快照。"""

import json
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent / "data_visual"
STATS = PROJECT / "outputs/statistics/full"
PERIODS = [("全量", "2023-02-03", "2023-03-03"),
           ("前 7 天", "2023-02-03", "2023-02-09"),
           ("末 7 天", "2023-02-25", "2023-03-03")]


def build():
    snapshots = []
    ids = {field: set() for field in ("goods_id", "cat_id", "brandsn")}
    with duckdb.connect() as connection:
        connection.execute("SET threads=2; SET memory_limit='1GB'")
        data = PROJECT / "data/processed/full/behavior_enriched.parquet"
        connection.read_parquet(str(data)).create_view("events")
        for name, start, end in PERIODS:
            args = [start, end]
            base = " FROM events WHERE date BETWEEN CAST(? AS DATE) AND CAST(? AS DATE)"
            kpis = connection.execute(
                "SELECT count(DISTINCT user_id), count(DISTINCT goods_id), "
                "sum(is_order)::BIGINT, count(DISTINCT user_id) FILTER (WHERE is_order > 0)"
                + base, args,
            ).fetchone()
            daily = connection.execute(
                "SELECT date::VARCHAR, count(DISTINCT user_id), sum(is_order)::BIGINT, "
                "count(DISTINCT user_id) FILTER (WHERE is_order > 0)"
                + base + " GROUP BY date ORDER BY date", args,
            ).fetchall()
            ranks = {}
            for field, seen in ids.items():
                rows = connection.execute(
                    f"SELECT {field}, sum(is_order)::BIGINT AS orders, "
                    "count(DISTINCT user_id) FILTER (WHERE is_order > 0), sum(is_clk)::BIGINT"
                    + base + f" AND {field} IS NOT NULL GROUP BY {field}"
                    + f" ORDER BY orders DESC, {field} LIMIT 12", args,
                ).fetchall()
                seen.update(row[0] for row in rows)
                trends = connection.execute(
                    f"SELECT {field}, date::VARCHAR, sum(is_order)::BIGINT"
                    + base + f" AND {field} IN (SELECT unnest(?)) GROUP BY 1, 2 ORDER BY 2",
                    [*args, [row[0] for row in rows]],
                ).fetchall()
                by_id = {}
                for entity, day, count in trends:
                    by_id.setdefault(entity, {})[day] = count
                ranks[field] = [
                    [*row, [by_id.get(row[0], {}).get(day[0], 0) for day in daily]]
                    for row in rows
                ]
            snapshots.append(dict(name=name, start=start, end=end, kpis=kpis,
                                  daily=daily, ranks=ranks))
    goods = pd.read_csv(STATS / "16_quadrant.csv", dtype={"goods_id": str})
    bought = goods.loc[goods.is_order > 0]
    click_limit = float(goods.is_clk.median())
    ratio_limit = float(bought.order_click_ratio.median())
    hot = bought.is_clk >= click_limit
    strong = bought.order_click_ratio >= ratio_limit
    diagnosis = []
    for title, rows in [
        ("高点击 · 高购买点击比", bought.loc[hot & strong]),
        ("高点击 · 低购买点击比", bought.loc[hot & ~strong]),
        ("低点击 · 高购买点击比", bought.loc[~hot & strong]),
        ("低点击 · 低购买点击比", bought.loc[~hot & ~strong]),
        ("零购买", goods.loc[goods.is_order.eq(0)]),
    ]:
        sample = rows.sort_values(["is_clk", "goods_id"], ascending=[False, True]).head(6)
        records = list(sample[["goods_id", "is_clk", "is_order", "order_click_ratio"]]
                       .itertuples(index=False, name=None))
        ids["goods_id"].update(row[0] for row in records)
        diagnosis.append(dict(title=title, count=len(rows), rows=records))
    # 同一批原型实体使用固定编号，排序和日期筛选不改变编号。
    labels = {
        field: {entity: f"{title} {number:04d}" for number, entity in enumerate(sorted(ids[field]), 1)}
        for field, title in zip(ids, ("商品", "品类", "品牌"))
    }
    quality = pd.read_csv(STATS / "01_missing.csv").to_dict("records")
    scale = pd.read_csv(STATS / "02_scale.csv").to_dict("records")
    result = dict(snapshots=snapshots, labels=labels, quality=quality, scale=scale,
                  diagnosis=diagnosis, click_limit=click_limit, ratio_limit=ratio_limit)
    (ROOT / "dist/data.js").write_text(
        "const DATA = " + json.dumps(result, ensure_ascii=False, allow_nan=False) + ";\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    build()
