"""仪表盘和论文图表共用的绘图函数。"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ACTION_NAMES = {
    "clicks": "点击", "likes": "收藏", "carts": "加购", "orders": "购买",
}
COLORS = ["#007dbe", "#ae2d68", "#0f766e", "#744eb3", "#68768b"]
DIMENSIONS = {"goods_id": "商品", "cat_id": "品类", "brandsn": "品牌"}
MISSING_FIELDS = {
    "predict_goods_id": ("候选商品", ["商品 ID"]),
    "traindata_goodsid": ("商品属性", ["商品 ID", "品类 ID", "品牌 ID"]),
    "traindata_user": (
        "行为",
        ["用户 ID", "商品 ID", "点击", "收藏", "加购", "购买", "请求时间戳", "日期"],
    ),
}
RADAR_AXES = {
    "hours_since_active": "近期活跃", "hours_since_order": "近期购买",
    "order_7d": "购买", "click_7d": "点击", "like_7d": "收藏",
    "cart_7d": "加购", "active_days_7d": "活跃天数", "goods_7d": "商品数",
    "categories_7d": "品类数", "cart_click_ratio": "加购点击比",
}


def style(fig, title, height=380):
    fig.update_layout(
        title=title, height=height, template="plotly_white",
        margin=dict(l=24, r=24, t=66, b=42), colorway=COLORS,
        font=dict(family="Microsoft YaHei, Noto Sans CJK SC, sans-serif",
                  size=13, color="#25344e"),
        legend=dict(orientation="h", y=-0.19),
    )
    fig.update_xaxes(gridcolor="#e6edf7")
    fig.update_yaxes(gridcolor="#e6edf7")
    return fig


def short_id(value):
    label = "未知" if pd.isna(value) else str(value)
    return label if len(label) <= 14 else f"{label[:8]}…{label[-4:]}"


def ranking(frame, dimension):
    ids = frame[dimension].astype("string").fillna("未知")
    labels = [f"{i}. {short_id(value)}" for i, value in enumerate(ids, 1)]
    fig = go.Figure(go.Bar(
        x=frame["orders"], y=labels, orientation="h", marker_color=COLORS[0],
        customdata=list(zip(ids, frame["buyers"])),
        hovertemplate="%{customdata[0]}<br>购买 %{x:,.0f} 次"
                      "<br>购买用户 %{customdata[1]:,.0f} 人<extra></extra>",
    ))
    fig.update_xaxes(title="购买次数", rangemode="tozero")
    fig.update_yaxes(autorange="reversed", automargin=True)
    return style(fig, f"{DIMENSIONS[dimension]}购买排行", max(340, 24 * len(ids) + 110))


def treemap(frame):
    visible = frame.loc[frame["orders"] > 0].copy()
    ids = visible["cat_id"].astype("string").fillna("未知")
    labels = visible["display_label"] if "display_label" in visible else ids.map(short_id)
    fig = go.Figure(go.Treemap(
        ids=ids, labels=labels, parents=[""] * len(ids),
        values=visible["orders"], customdata=ids,
        hovertemplate="%{customdata}<br>购买 %{value:,.0f} 次<extra></extra>",
        marker=dict(colors=visible["orders"], colorscale="Teal"),
    ))
    return style(fig, "所选范围内头部品类的购买贡献", 420)


def missing_labels(frame):
    labels = []
    for field in frame["field"]:
        source, _, index = field.partition(":")
        prefix, names = MISSING_FIELDS.get(source, (source, []))
        label = names[int(index)] if index.isdecimal() and int(index) < len(names) else field
        labels.append(f"{prefix} · {label}")
    return labels


def missing(frame):
    fig = go.Figure(go.Bar(
        x=frame["rate"], y=missing_labels(frame), orientation="h", marker_color=COLORS[1],
        texttemplate="%{x:.1%}", textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>缺失率 %{x:.2%}<extra></extra>",
    ))
    fig.update_xaxes(title="缺失率", tickformat=".0%", range=[0, 1.08])
    fig.update_yaxes(autorange="reversed", automargin=True)
    return style(fig, "原始数据字段缺失率", 420)


def retention(frame):
    matrix = frame.pivot(index="cohort", columns="age", values="retention").sort_index()
    fig = go.Figure(go.Heatmap(
        x=matrix.columns.tolist(), y=matrix.index.astype(str).tolist(),
        z=matrix.to_numpy(), zmin=0, zmax=1, colorscale="Teal", hoverongaps=False,
        colorbar=dict(tickformat=".0%"),
        hovertemplate="首次活跃 %{y}<br>第 %{x} 天<br>留存 %{z:.1%}<extra></extra>",
    ))
    fig.update_xaxes(title="首次观测后的天数", dtick=2)
    fig.update_yaxes(title="首次观测活跃日", type="category", autorange="reversed", dtick=3)
    return style(fig, "用户留存", 540)


def cooccurrence(frame):
    labels = list(ACTION_NAMES.values())
    matrix = [[frame.iloc[0][f"c{i}{j}"] for j in range(4)] for i in range(4)]
    fig = go.Figure(go.Heatmap(
        x=labels, y=labels, z=matrix, colorscale="Blues",
        texttemplate="%{z:,.0f}",
        hovertemplate="%{y} × %{x}<br>%{z:,.0f} 条记录<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed")
    return style(fig, "同一请求内行为共现")


def daily_users(frame):
    fig = px.line(frame, x="date", y="active_users", markers=True,
                  labels={"date": "日期", "active_users": "活跃用户数（人）"})
    fig.update_xaxes(tickformat="%m-%d", hoverformat="%Y-%m-%d")
    return style(fig, "每日活跃用户")


def purchase_trend(frame):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.12)
    fig.add_trace(go.Bar(
        x=frame["date"], y=frame["is_order"], name="购买次数", marker_color=COLORS[1],
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=frame["date"], y=frame["buyer_share"], name="购买用户占比",
        mode="lines+markers", line=dict(color="#ae2d68", width=2.5),
        hovertemplate="%{y:.2%}",
    ), row=2, col=1)
    fig.update_xaxes(tickformat="%m-%d", hoverformat="%Y-%m-%d")
    fig.update_xaxes(title="日期", row=2, col=1)
    fig.update_yaxes(title="购买次数", rangemode="tozero", row=1, col=1)
    fig.update_yaxes(title="购买用户占比", tickformat=".1%", rangemode="tozero", row=2, col=1)
    fig.update_layout(showlegend=False)
    return style(fig, "每日购买次数与购买用户占比", 410)


def radar(frame):
    fig = go.Figure()
    axes = list(RADAR_AXES.values())
    for _, row in frame.iterrows():
        values = [row[key] for key in RADAR_AXES]
        fig.add_trace(go.Scatterpolar(
            r=values + values[:1], theta=axes + axes[:1], name=f"群 {int(row['cluster'])}",
            fill="toself", hovertemplate="%{theta}<br>%{r:.1%}<extra></extra>",
        ))
    fig.update_layout(polar=dict(radialaxis=dict(range=[0, 1], tickformat=".0%")))
    return style(fig, "用户群行为特征百分位", 465)
