"""网页组件使用的展示样式和标识。"""

from hashlib import blake2s

CSS = """
<style>
[data-testid="stAppViewContainer"] {background:#f5f7fb;color:#202b43}
.block-container {max-width:1440px;padding-top:4.1rem;padding-bottom:2rem}
.block-container h1 {font-size:2rem;line-height:1.22;padding:.4rem 0 .15rem}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:16px}
[data-testid="stVerticalBlockBorderWrapper"]:has(>div) {border-color:#e2eaf5}
[data-testid="stMetric"] {background:#fff;border:1px solid #e2eaf5;
border-left:4px solid #92cdff;border-radius:14px;padding:.65rem .9rem}
.stButton button,.stDownloadButton button,
[data-testid="stSegmentedControl"] button {border-radius:999px;min-height:38px;
transition:background .15s,transform .15s}
.stButton button:active,.stDownloadButton button:active {transform:translateY(1px)}
.stButton button:focus-visible,.stDownloadButton button:focus-visible {
outline:3px solid #48a9ef;outline-offset:2px}
.stButton button[kind="primary"] {background:#ae2d68;border-color:#ae2d68;color:white}
.stButton button[kind="primary"]:hover {background:#922356;border-color:#922356}
.st-key-main_navigation {padding:.55rem .75rem;background:#fff;
border:1px solid #e2eaf5;border-radius:16px;margin-bottom:.55rem}
.st-key-overview_trend,.st-key-overview_ranking {background:#fff;border-radius:16px}
.st-key-mobile_detail {display:none}
@media(max-width:680px) {
  .block-container {padding-top:3.9rem;padding-left:.7rem;padding-right:.7rem}
  .st-key-mobile_detail [data-testid="stHorizontalBlock"] {flex-wrap:nowrap}
  .st-key-mobile_detail [data-testid="stColumn"] {min-width:0!important;flex:1 1 0!important}
  .st-key-mobile_detail [data-testid="stMetric"] {padding:.35rem .4rem}
  .st-key-mobile_detail [data-testid="stMetricValue"] {font-size:1.22rem}
  .st-key-desktop_detail {display:none}
  .st-key-mobile_detail {display:block;background:#fff;padding:10px;border-radius:12px}
  [class*="st-key-rank_row_"] [data-testid="stHorizontalBlock"]:first-child {
    gap:.36rem;align-items:center}
  [data-testid="stSegmentedControl"] [role="group"] {flex-wrap:wrap}
}
</style>
"""


def alias(dimension, entity):
    from dashboard.charts import DIMENSIONS

    if entity is None:
        return f"未知{DIMENSIONS[dimension]}"
    # 编号由完整 ID 生成，筛选、排序以及页面切换都不会改变展示编号。
    token = blake2s(str(entity).encode("utf-8"), digest_size=5).hexdigest().upper()
    return f"{DIMENSIONS[dimension]} {token}"
