"""Streamlit 运营助手页面。"""

from datetime import date
import json

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard import assistant, charts
from dashboard.interface import alias

OVERVIEW = {
    "active_users": "活跃用户数", "active_goods": "活跃商品数",
    "buyers": "购买用户数", "orders": "购买次数", "buyer_share": "购买用户占比",
    "clicks": "点击次数", "likes": "收藏次数", "carts": "加购次数",
}
GROUPS = {"category": "cat_id", "brand": "brandsn", "product": "goods_id"}


def records(frame):
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def query_evidence(query, action, start, end):
    if action == "overview":
        data = query("operations", start, end)
        return data[list(OVERVIEW)].rename(columns=OVERVIEW)
    if action == "trend":
        data = query("behavior", start, end, "date")
        return data[["date", "active_users", "orders"]].rename(
            columns={"date": "日期", "active_users": "活跃用户数", "orders": "购买次数"}
        )
    dimension = GROUPS[action]
    data = query("products", start, end, dimension, 10).copy()
    title = charts.DIMENSIONS[dimension]
    data[title] = [
        alias(dimension, None if pd.isna(value) else str(value)) for value in data[dimension]
    ]
    return data[[title, "orders", "buyers"]].rename(
        columns={"orders": "购买次数", "buyers": "购买用户数"}
    )


def display_evidence(frame, action):
    if action == "trend":
        figure = px.line(frame, x="日期", y="购买次数", markers=True)
        st.plotly_chart(charts.style(figure, "每日购买次数", 300), theme=None)
    if action in GROUPS:
        title = charts.DIMENSIONS[GROUPS[action]]
        figure = px.bar(frame, x="购买次数", y=title, orientation="h",
                        color_discrete_sequence=["#007dbe"])
        figure.update_yaxes(autorange="reversed")
        st.plotly_chart(charts.style(figure, "购买排行", 330), theme=None)
    st.dataframe(
        frame, hide_index=True, width="stretch",
        column_config={"购买用户占比": st.column_config.NumberColumn(format="percent")},
    )


def ask_data(query, start, end):
    with st.form("assistant_question"):
        question = st.text_area(
            "中文问题", placeholder="例如：2 月 25 日到 3 月 3 日，哪个品类购买次数最多？",
            max_chars=300,
        )
        submitted = st.form_submit_button("查询数据", type="primary")
    if submitted:
        st.session_state.pop("assistant_answer", None)
        if not question.strip():
            st.info("请输入问题。")
            return
        with st.spinner("正在识别问题并查询项目数据…"):
            try:
                action, begin, finish = assistant.classify(question, start, end)
            except assistant.AssistantError as exc:
                st.warning(str(exc))
                return
            if action == "unsupported":
                st.info("目前支持运营汇总、每日趋势和商品、品类、品牌购买排行。")
                return
            frame = query_evidence(query, action, begin, finish)
            if frame.empty:
                st.info("这个区间没有可展示的数据。")
                return
            facts = {"日期": [str(begin), str(finish)], "查询结果": records(frame)}
            reply, error = explain(
                "概括证据中最重要的发现。趋势如引用峰值，请明确是哪项指标。",
                facts,
            )
            st.session_state["assistant_answer"] = (begin, finish, action, frame, reply, error)
    result = st.session_state.get("assistant_answer")
    if result:
        begin, finish, action, frame, reply, error = result
        st.caption(f"实际查询区间：{begin} 至 {finish} · 数据源：CommerceInsight")
        show_explanation(reply, error)
        display_evidence(frame, action)


def manual_query(query, start, end):
    with st.expander("手动选择统计"):
        options = {
            "运营汇总": "overview", "购买趋势": "trend", "品类排行": "category",
            "品牌排行": "brand", "商品排行": "product",
        }
        with st.form("assistant_manual"):
            selection = st.selectbox("统计类型", list(options))
            manual = st.form_submit_button("查看本地统计")
        if manual:
            action = options[selection]
            st.caption(f"本地查询区间：{start} 至 {end}")
            frame = query_evidence(query, action, start, end)
            if frame.empty:
                st.info("这个区间没有可展示的数据。")
            else:
                display_evidence(frame, action)


def explain(task, facts):
    try:
        return assistant.summarize(task, facts), None
    except assistant.AssistantError as exc:
        return None, str(exc)


def show_explanation(text, error):
    if text:
        st.markdown(text)
    elif error:
        st.warning(error)


def explain_score(query):
    with st.form("assistant_profile"):
        day = st.date_input("预测日期", date(2023, 2, 27), date(2023, 2, 10),
                            assistant.LAST_DAY, format="YYYY-MM-DD")
        user = st.text_input("完整匿名用户 ID", max_chars=120).strip()
        submitted = st.form_submit_button("解读购买评分", type="primary")
    if submitted:
        st.session_state.pop("assistant_profile_answer", None)
        if not user:
            st.info("请填写匿名用户 ID，可以从用户画像页取得样例。")
            return
        with st.spinner("正在计算本地 SHAP 证据…"):
            if query("history", day, user).empty:
                st.info("该用户在这个日期没有可用历史特征。")
                return
            profile = query("profile", user, day)
            features = sorted(profile["shap"].items(), key=lambda row: -abs(row[1]))[:8]
            frame = pd.DataFrame(features, columns=["特征", "SHAP 贡献（log-odds）"])
            # 匿名用户 ID 仅用于本地查询，不发送给模型服务。
            facts = {
                "预测日期": str(day), "购买意向评分": profile["score"],
                "群体": str(profile["cluster_name"]), "主要特征": records(frame),
            }
            reply, error = explain("解释评分的主要推高与拉低因素，并说明解释口径。", facts)
            st.session_state["assistant_profile_answer"] = (day, facts, frame, reply, error)
    result = st.session_state.get("assistant_profile_answer")
    if result:
        day, facts, frame, reply, error = result
        st.caption(f"预测日期：{day} · LightGBM / SHAP")
        st.metric("购买意向评分（未校准）", f"{facts['购买意向评分']:.4f}")
        show_explanation(reply, error)
        st.dataframe(frame, hide_index=True)


def weekly_report(query, start, end):
    if st.button("生成运营简报", key="generate_ai_report", type="primary"):
        with st.spinner("正在汇总数据并生成运营简报…"):
            metrics = query_evidence(query, "overview", start, end)
            trend = query_evidence(query, "trend", start, end)
            category = query_evidence(query, "category", start, end).head(5)
            if trend.empty:
                st.info("这个区间没有可生成报告的数据。")
                return
            peak = trend.loc[[trend["购买次数"].idxmax()]]
            evidence = {
                "统计范围": [str(start), str(end)], "核心指标": records(metrics),
                "每日购买峰值": records(peak), "前五品类": records(category),
            }
            reply, error = explain("生成运营简报，分为数据观察与待验证的运营建议。", evidence)
            measures = evidence["核心指标"][0]
            lines = [
                "# CommerceInsight 运营简报", f"统计日期：{start} 至 {end}", "", "## 数据摘要",
                *[f"- {label}：{value:,}" for label, value in measures.items()
                  if value is not None and label != "购买用户占比"],
                f"- 购买峰值：{peak.iloc[0]['日期']:%Y-%m-%d}，"
                f"{peak.iloc[0]['购买次数']:,.0f} 次",
            ]
            if measures["购买用户占比"] is not None:
                lines.append(f"- 购买用户占比：{measures['购买用户占比']:.2%}")
            lines.extend(["", "## 头部品类", *[
                f"- {row['品类']}：{row['购买次数']:,.0f} 次购买"
                for row in evidence["前五品类"]
            ]])
            if reply:
                lines.extend(["", "## AI 解读与建议", reply])
            st.session_state["assistant_report"] = (start, end, "\n".join(lines), error)
    result = st.session_state.get("assistant_report")
    if result and result[:2] == (start, end):
        _, _, report, error = result
        if error:
            st.warning(f"{error} 已保留本地统计简报。")
        st.markdown(report)
        st.download_button("下载简报 Markdown", report, f"运营简报-{start}-{end}.md",
                           mime="text/markdown")


def page(query):
    st.title("AI 智能运营助手")
    st.caption("课程模型 Step-3.5-Flash · 数据和评分源自 CommerceInsight")
    days = st.date_input(
        "默认统计区间", (date(2023, 2, 25), assistant.LAST_DAY),
        assistant.FIRST_DAY, assistant.LAST_DAY, format="YYYY-MM-DD", key="assistant_period",
    )
    if len(days) != 2:
        st.info("请选择起止日期。")
        return
    ask_tab, score_tab, report_tab = st.tabs(["智能问数", "评分解读", "运营简报"])
    with ask_tab:
        ask_data(query, *days)
        manual_query(query, *days)
    with score_tab:
        explain_score(query)
    with report_tab:
        weekly_report(query, *days)
