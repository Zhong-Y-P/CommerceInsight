"""CommerceInsight 的 Streamlit 入口，从 data_visual 启动。"""

from datetime import date
import logging
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard import assistant_page, charts
from dashboard.interface import CSS, alias

ROOT = Path(__file__).resolve().parent
STATS = ROOT / "outputs/statistics/full"
METRICS = ROOT / "outputs/metrics"
CLUSTERS = ROOT / "outputs/statistics/clustering/closeout"
FIRST_DAY, LAST_DAY = date(2023, 2, 3), date(2023, 3, 3)
FIRST_PREDICTION = date(2023, 2, 10)
SNAPSHOT = date(2023, 2, 27)
ACTION_LABELS = charts.ACTION_NAMES
MODEL_NAMES = {
    "dummy": "多数类基线", "lr_default": "逻辑回归", "rf_default": "随机森林",
    "lgb_default": "LightGBM", "lr_weighted": "逻辑回归（加权）",
    "rf_weighted": "随机森林（加权）", "lgb_weighted": "LightGBM（加权）",
}


@st.cache_data
def read_table(path):
    return pd.read_csv(
        path, dtype={key: "string" for key in (*charts.DIMENSIONS, "user_id")}
    )


@st.cache_data(max_entries=48)
def query(name, *args):
    from src import api

    return getattr(api, name)(*args)


@st.cache_data(max_entries=12)
def daily_scores(day):
    from src import api

    candidates = api.history(day)
    if candidates.empty:
        return pd.DataFrame(columns=["user_id", "prediction_date", "score"])
    # 先评分整个日期的候选池，筛选比例在评分后应用。
    return api.score(candidates.drop(columns="label", errors="ignore"))[
        ["user_id", "prediction_date", "score"]
    ]


def show(figure, key=None):
    st.plotly_chart(
        figure, width="stretch", key=key, theme=None,
        config={"displaylogo": False, "displayModeBar": "hover"},
    )


def render(title, figure, height=380, key=None):
    show(charts.style(figure, title, height), key=key)


def period(key):
    days = st.date_input(
        "分析日期", st.session_state.get("analysis_days", (FIRST_DAY, LAST_DAY)),
        FIRST_DAY, LAST_DAY, key=key, format="YYYY-MM-DD",
    )
    if len(days) != 2:
        st.info("请选择开始和结束日期。")
        st.stop()
    st.session_state["analysis_days"] = days
    return days


def prediction_day(key):
    return st.date_input(
        "预测日期", SNAPSHOT, FIRST_PREDICTION, LAST_DAY, key=key, format="YYYY-MM-DD",
    )


def whole_period():
    st.caption("以下离线图覆盖 2023-02-03 至 2023-03-03。")


def overview():
    st.title("运营总览")
    start, end = period("overview_dates")
    totals = query("operations", start, end).iloc[0]
    keys = ("active_users", "active_goods", "orders", "buyer_share")
    labels = ("活跃用户", "活跃商品", "购买次数", "购买用户占比")
    for col, key, label in zip(st.columns(4), keys, labels):
        value = totals[key]
        display = "—" if pd.isna(value) else (
            f"{value:.2%}" if key == "buyer_share" else f"{value:,.0f}"
        )
        col.metric(label, display)
    if not totals["records"]:
        st.info("这个日期范围没有行为记录。")
        return

    daily = query("behavior", start, end, "date")
    purchase = read_table(STATS / "06_purchase.csv").loc[
        lambda df: df["date"].between(start.isoformat(), end.isoformat())
    ].assign(date=lambda df: pd.to_datetime(df["date"]))
    trend, ranking = st.columns([1.7, 1], gap="medium")
    with trend, st.container(border=True, key="overview_trend"):
        metric = st.segmented_control(
            "趋势指标", ["活跃用户", "购买次数", "购买用户占比"], default="购买次数",
            selection_mode="single", required=True, label_visibility="collapsed",
        )
        metric_data = purchase.rename(columns={
            "active_users": "活跃用户", "is_order": "购买次数", "buyer_share": "购买用户占比",
        })
        fig = px.line(metric_data, x="date", y=metric, color_discrete_sequence=["#0686cc"])
        fig.update_traces(line_width=2.5, fill="tozeroy", fillcolor="rgba(138,208,255,.18)")
        fig.update_xaxes(title=None, tickformat="%m-%d")
        fig.update_yaxes(tickformat=".1%" if metric == "购买用户占比" else ",.0f")
        peak = metric_data.loc[metric_data[metric].idxmax()]
        peak_label = f"{peak[metric]:.2%}" if metric == "购买用户占比" else f"{peak[metric]:,.0f}"
        fig.add_scatter(
            x=[peak["date"]], y=[peak[metric]], mode="markers+text",
            marker=dict(size=9, color="#ae2d68"), text=[peak_label],
            textposition="top center", showlegend=False,
        )
        fig.update_yaxes(range=[0, float(peak[metric]) * 1.18 or 1])
        render("每日运营趋势", fig, 305)
        st.caption(f"{peak['date']:%m月%d日}的{metric}最高，达到 {peak_label}。")
    with ranking, st.container(border=True, key="overview_ranking"):
        st.subheader("品类购买排行")
        cats = query("products", start, end, "cat_id", 5)
        for place, row in enumerate(cats.itertuples(index=False), 1):
            entity = None if pd.isna(row.cat_id) else str(row.cat_id)
            caption = f"{place}. {alias('cat_id', entity)} · {row.orders:,.0f} 次购买"
            st.button(
                caption, key=f"open_category_{place}", width="stretch",
                on_click=open_category, args=(entity,),
            )
    actions = totals[list(ACTION_LABELS)].rename(index=ACTION_LABELS).reset_index()
    actions.columns = ["行为", "次数"]
    render("所选范围内行为次数", px.bar(actions, x="行为", y="次数", color="行为"))
    trends = daily.rename(columns=ACTION_LABELS)
    trend_fig = px.line(
        trends, x="date", y=list(ACTION_LABELS.values()), facet_row="variable",
        labels={"date": "日期", "value": "次数", "variable": "行为"},
    )
    trend_fig.update_yaxes(matches=None)
    trend_fig.update_xaxes(tickformat="%m-%d", hoverformat="%Y-%m-%d")
    trend_fig.update_layout(showlegend=False)
    trend_fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    render("四类行为趋势（各分面独立量程）", trend_fig, 580)
    show(charts.purchase_trend(purchase))

    missing = read_table(STATS / "01_missing.csv")
    rates = missing["rate"].dropna()
    count_missing = int(rates.gt(0).sum())
    summary = f"已检查 {len(rates)} 项 · {count_missing} 项检出缺失"
    with st.expander(f"数据质量 · {summary}"):
        st.caption("全量原始字段检查。异常记录与关联结果另计。")
        values = missing.assign(字段=charts.missing_labels(missing)).rename(columns={"rate": "缺失率"})
        st.dataframe(
            values[["字段", "缺失率"]], hide_index=True,
            column_config={"缺失率": st.column_config.NumberColumn(format="percent")},
        )
        if count_missing:
            show(charts.missing(missing.loc[missing["rate"].gt(0)]))
        scale = read_table(STATS / "02_scale.csv")
        for column, title, row in zip(
            st.columns(3), ["原始记录", "清洗后", "关联后"], scale.itertuples(index=False),
        ):
            column.metric(title, f"{row.records:,.0f}")
        differences = scale["records"].diff().dropna().astype(int).tolist()
        st.caption(f"清洗较原始 {differences[0]:+d} 条，关联较清洗 {differences[1]:+d} 条。")


def open_category(entity):
    st.session_state["main_nav"] = "商品与品牌"
    st.session_state["product_dimension"] = "cat_id"
    st.session_state["selected_product"] = (True, entity)


def behavior():
    st.title("用户行为")
    start, end = period("behavior_dates")
    grain = st.radio("活跃度粒度", ["小时", "星期"], horizontal=True)
    field = {"小时": "hour", "星期": "weekday"}[grain]
    data = query("behavior", start, end, field)
    if data.empty:
        st.info("这个日期范围没有行为记录。")
    else:
        render(f"按{grain}统计的活跃用户", px.bar(
            data, x=field, y="active_users", labels={field: grain, "active_users": "人数"},
        ))
        st.caption("每组分别去重。同一用户可出现在多个组中。")

    hourly_tab, funnel_tab, retention_tab = st.tabs(["时段", "漏斗与共现", "留存"])
    with hourly_tab:
        whole_period()
        hours = read_table(STATS / "09_heatmap.csv").pivot(
            index="weekday", columns="hour", values="users",
        )
        hours.index = [f"星期{'一二三四五六日'[int(day) - 1]}" for day in hours.index]
        render("每周时段活跃热力图", px.imshow(
            hours, color_continuous_scale="Teal", labels={"x": "小时", "y": "星期", "color": "人数"},
        ))
        days = read_table(STATS / "active_days.csv")
        render("用户活跃天数分布", px.bar(
            days, x="days", y="users", labels={"days": "活跃天数", "users": "用户数"},
        ))
    with funnel_tab:
        whole_period()
        funnel = read_table(STATS / "funnel.csv")
        render("跨请求点击与购买漏斗", px.funnel(
            funnel, x="pairs", y="stage", labels={"stage": "阶段", "pairs": "用户—商品对"},
        ))
        show(charts.cooccurrence(read_table(STATS / "12_cooccurrence.csv")))
        st.caption("共现统计同一次请求中行为的共同出现次数，请求内先后顺序未知。")
    with retention_tab:
        whole_period()
        show(charts.retention(read_table(STATS / "10_retention.csv")))
        st.caption("留存按首次观测活跃日分组。空白格表示后续日期超出观测范围。")


def select_entity(entity, dimension):
    st.session_state["selected_product"] = (dimension == "cat_id", entity)


def change_dimension():
    st.session_state.pop("selected_product", None)


def entity_detail(start, end, dimension, entity, row, key):
    with st.container(border=True, key=key):
        st.subheader(alias(dimension, entity))
        cols = st.columns(3)
        for col, field, title in zip(
            cols, ["orders", "buyers", "clicks"], ["购买次数", "购买人数", "点击次数"],
        ):
            col.metric(title, f"{row[field]:,.0f}")
        series = query("entity_trend", start, end, dimension, entity)
        days = pd.date_range(start, end, name="date")
        series = series.set_index("date").reindex(days, fill_value=0).reset_index()
        figure = px.line(
            series, x="date", y="orders", markers=len(series) == 1,
            labels={"date": "日期", "orders": "购买次数"}, color_discrete_sequence=["#0686cc"],
        )
        figure.update_traces(line_width=2.5)
        figure.update_xaxes(tickformat="%m-%d")
        render("每日购买趋势", figure, 255, key=f"{key}_trend")
        if entity is not None:
            st.caption("原始匿名 ID")
            st.code(entity, language=None)


def products():
    st.title("商品与品牌")
    start, end = period("products_dates")
    left, right = st.columns([1.55, 1], gap="medium")
    with left, st.container(border=True):
        dimension = st.segmented_control(
            "排行维度", list(charts.DIMENSIONS), format_func=charts.DIMENSIONS.get,
            default="goods_id", required=True, key="product_dimension",
            on_change=change_dimension,
        )
        limit = st.select_slider("展示条数", options=[8, 12, 20], value=8)
        ranked = query("products", start, end, dimension, limit)
        if ranked.empty:
            st.info("这个日期范围没有商品记录。")
            return
        entities = [None if pd.isna(value) else str(value) for value in ranked[dimension]]
        _, selected = st.session_state.get("selected_product", (False, entities[0]))
        if selected not in entities:
            selected = entities[0]
        selection = entities.index(selected)
        maximum = max(float(ranked["orders"].max()), 1)
        st.caption("按购买次数排序 · 点击名称查看趋势")
        for i, (entity, row) in enumerate(zip(entities, ranked.to_dict("records"))):
            with st.container(key=f"rank_row_{i}"):
                name_col, count_col = st.columns([1.3, 1], vertical_alignment="center")
                name_col.button(
                    f"{i + 1}. {alias(dimension, entity)}", key=f"entity_{i}",
                    width="stretch", type="secondary",
                    on_click=select_entity, args=(entity, dimension),
                    icon=":material/check:" if i == selection else None,
                )
                count_col.progress(
                    float(row["orders"]) / maximum,
                    text=f"{row['orders']:,.0f} 次购买 · {row['buyers']:,.0f} 人",
                )
                if i == selection:
                    entity_detail(start, end, dimension, entity, row, "mobile_detail")
    with right:
        entity_detail(start, end, dimension, selected, ranked.iloc[selection], "desktop_detail")

    cats = ranked if dimension == "cat_id" else query("products", start, end, "cat_id", limit)
    if cats["orders"].gt(0).any():
        with st.expander("品类购买贡献"):
            display = cats.assign(display_label=[
                alias("cat_id", None if pd.isna(value) else str(value)) for value in cats["cat_id"]
            ])
            show(charts.treemap(display))

    with st.expander("商品诊断 · 全量日期", expanded=True):
        whole_period()
        full = read_table(STATS / "16_quadrant.csv")
        purchased = full.loc[full["is_order"].gt(0)]
        click_boundary = full["is_clk"].median()
        ratio_boundary = purchased["order_click_ratio"].median()
        group = st.selectbox("商品分组", [
            "高点击·低购买点击比", "高点击·高购买点击比",
            "低点击·低购买点击比", "低点击·高购买点击比", "零购买",
        ])
        st.caption(
            f"至少 20 次点击。点击分界 {click_boundary:,.0f} 次，"
            f"购买点击比分界 {ratio_boundary:.2%}（有购买商品的中位数）。"
        )
        if group == "零购买":
            chosen = full.loc[full["is_order"].eq(0)]
        else:
            clicks = purchased["is_clk"].ge(click_boundary)
            ratios = purchased["order_click_ratio"].ge(ratio_boundary)
            chosen = purchased.loc[
                clicks.eq(group.startswith("高点击")) & ratios.eq("高购买" in group)
            ]
        top = chosen.nlargest(8, "is_clk").copy()
        st.caption(f"该组共 {len(chosen):,} 件商品，展示点击靠前的商品。")
        top["商品"] = top["goods_id"].map(lambda value: alias("goods_id", value))
        st.dataframe(top[["商品", "is_clk", "is_order", "order_click_ratio"]].rename(columns={
            "is_clk": "点击次数", "is_order": "购买次数", "order_click_ratio": "购买点击比",
        }), hide_index=True, column_config={
            "购买点击比": st.column_config.NumberColumn(format="percent")
        })


def segmentation():
    st.title("用户分层与画像")
    lookup, comparison = st.tabs(["按用户查询", "群体比较"])
    with lookup:
        user_lookup()
    with comparison:
        st.caption("分层快照 · 2023-02-27")
        show(charts.radar(read_table(CLUSTERS / "radar_percentiles.csv")))
        st.image(ROOT / "outputs/figures/clustering/closeout/02_heatmap.png",
                 caption="分群行为特征热力图", width="stretch")
        groups = read_table(CLUSTERS / "fusion_summary.csv")
        groups["group"] = groups["cluster"].map(lambda value: f"群 {value}")
        render("各群用户数", px.bar(
            groups, x="group", y="users", color="group", labels={"group": "群体", "users": "人数"},
        ))
        st.dataframe(groups[["group", "strategy"]].rename(
            columns={"group": "群体", "strategy": "可测试的运营策略"}
        ), hide_index=True)



def user_lookup():
    st.subheader("按用户查询")
    day = prediction_day("profile_day")
    user_id = st.text_input("完整匿名用户 ID", key="profile_user").strip()
    if st.button("查找该日示例用户"):
        pool = query("history", day)
        if pool.empty:
            st.info("该日没有候选用户。")
        else:
            st.session_state["example_user"] = (day, str(pool["user_id"].min()))
    example = st.session_state.get("example_user")
    if example and example[0] == day:
        st.code(example[1], language=None)
    if not user_id:
        return
    row = query("history", day, user_id)
    if row.empty:
        st.info("该用户在此预测日期没有可用历史特征。")
        return
    group = int(query("clusters", row)["cluster"].iloc[0])
    score = query("score", row)["score"].iloc[0]
    st.metric("购买意向分数", f"{score:.4f}")
    st.caption(f"行为分群 · 群 {group}。分数来自离线模型，未经概率校准。")
    attributes = row[list(charts.RADAR_AXES)].rename(columns=charts.RADAR_AXES)
    st.dataframe(attributes, hide_index=True, width="stretch")
    if st.checkbox("查看该用户的 SHAP 解释", key=f"shap_{day}_{user_id}"):
        detail = query("profile", user_id, day)
        contributions = pd.Series(detail["shap"], name="贡献")
        strongest = contributions.reindex(
            contributions.abs().nlargest(10).index
        ).sort_values()
        render("影响分数最大的十项特征", px.bar(
            strongest, x="贡献", y=strongest.index, orientation="h",
            labels={"y": "特征", "贡献": "SHAP 贡献（log-odds）"},
        ))
        st.caption("SHAP 横轴采用对数几率尺度。")


def prediction():
    st.title("购买意向预测")
    marketing, evaluation = st.tabs(["营销名单", "模型评估"])
    with marketing:
        marketing_list()
    with evaluation:
        stats = read_table(METRICS / "comparison.csv")
        test = stats.query("split == 'test' and threshold_type == 'optimized'").copy()
        test["模型"] = test["model"].map(MODEL_NAMES).fillna(test["model"])
        render("测试集模型对比", px.bar(
            test, x="模型", y=["average_precision", "f1"], barmode="group",
            labels={"value": "指标值", "variable": "指标"},
        ))
        for name, title, x_label, y_label in [
            ("02_roc.csv", "测试集 ROC 曲线", "假阳性率", "真正率"),
            ("03_pr.csv", "测试集精确率—召回率曲线", "召回率", "精确率"),
        ]:
            curve = read_table(METRICS / name)
            curve["模型"] = curve["model"].map(MODEL_NAMES).fillna(curve["model"])
            render(title, px.line(curve, x="x", y="y", color="模型",
                                  labels={"x": x_label, "y": y_label}))
        lift = read_table(METRICS / "09_lift.csv").copy()
        lift["模型"] = lift["model"].map(MODEL_NAMES).fillna(lift["model"])
        lift_fig = px.line(lift, x="fraction", y="lift", color="模型", markers=True,
                           labels={"fraction": "入选比例", "lift": "Lift"})
        lift_fig.update_xaxes(tickformat=".0%")
        render("测试集营销名单提升倍数", lift_fig)



def marketing_list():
    st.subheader("每日营销名单")
    day_col, ratio_col, action_col = st.columns([1, 1.1, 1], vertical_alignment="bottom")
    with day_col:
        day = prediction_day("list_day")
    ratio = ratio_col.slider("入选比例（%）", 1, 20, 5)
    if action_col.button("生成名单", type="primary", width="stretch"):
        st.session_state["marketing_request"] = (day, ratio)
    st.caption("每个预测日单独排名。同一用户可能在不同日期重复入选。")
    if st.session_state.get("marketing_request") != (day, ratio):
        st.info("选定日期和比例后生成名单。")
        return

    scores = daily_scores(day)
    if scores.empty:
        st.info("该预测日没有候选用户。")
        return
    selected = query("top_k", scores, ratio / 100)[
        ["rank", "user_id", "prediction_date", "score"]
    ]
    st.caption(f"候选 {len(scores):,} 人 · 入选 {len(selected):,} 人")
    st.download_button(
        "下载名单 CSV", data=selected.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"CommerceInsight-top-{ratio}-{day.isoformat()}.csv", mime="text/csv",
    )
    st.dataframe(selected, hide_index=True, width="stretch")


st.set_page_config(page_title="CommerceInsight", page_icon="📊", layout="wide")
st.html(CSS)
pages = {
    "运营总览": overview, "用户行为": behavior, "商品与品牌": products,
    "用户分层与画像": segmentation, "购买预测": prediction,
    "AI 运营助手": lambda: assistant_page.page(query),
}
with st.container(key="main_navigation"):
    st.markdown("**CommerceInsight** · 电商运营工作台")
    page = st.segmented_control(
        "功能导航", list(pages), default="运营总览", key="main_nav",
        required=True, label_visibility="collapsed",
    )
try:
    pages[page]()
except FileNotFoundError as exc:
    logging.exception("缺少展示产物")
    st.error(f"缺少展示所需的文件：{exc.filename or str(exc)}")
except Exception:
    logging.exception("页面加载失败")
    st.error("页面加载失败。请检查终端日志、依赖版本和本地数据文件。")
