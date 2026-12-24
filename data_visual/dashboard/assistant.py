"""课程文本模型客户端及受限问数路由。"""

from datetime import date
import json
import os
from pathlib import Path
import re

import requests

MODEL = "step3p5-flash"
ENDPOINT = "https://apiai.sztu.edu.cn/v1/chat/completions"
KEY_FILE = Path(__file__).resolve().parents[3] / "题目" / "API key.txt"
FIRST_DAY, LAST_DAY = date(2023, 2, 3), date(2023, 3, 3)
ACTIONS = {"overview", "trend", "category", "brand", "product", "unsupported"}


class AssistantError(Exception):
    """可以安全展示给用户的助手错误。"""


def read_key():
    value = os.getenv("COMMERCEINSIGHT_API_KEY", "").strip()
    if not value:
        key_file = Path(os.getenv("COMMERCEINSIGHT_KEY_FILE") or KEY_FILE)
        try:
            value = key_file.read_text(encoding="utf-8-sig").strip()
        except (OSError, UnicodeError):
            raise AssistantError("请配置课程 API Key 或本地密钥文件。") from None
    value = re.split(r"[:：=]", value, maxsplit=1)[-1].strip().strip("\"'")
    if not re.fullmatch(r"[!-~]+", value):
        raise AssistantError("API Key 格式无效，请检查本地配置。")
    return value


def complete(system, prompt, *, structured=False):
    """只消费模型的最终正文，并将服务端错误转换为简短提示。"""
    payload = {
        "model": MODEL,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": prompt}],
        "temperature": 0.1,
        "max_tokens": 1200 if structured else 1000,
        "stream": False,
    }
    if structured:
        payload["response_format"] = {"type": "json_object"}
    try:
        response = requests.post(
            ENDPOINT, json=payload, headers={"Authorization": f"Bearer {read_key()}"},
            timeout=(8, 60), allow_redirects=False,
        )
    except requests.exceptions.SSLError:
        raise AssistantError("课程模型接口的 TLS 证书未通过验证。") from None
    except requests.RequestException:
        raise AssistantError("暂时无法连接课程模型接口，请检查网络后重试。") from None
    if response.status_code != 200:
        reason = {
            401: "认证失败，请检查 API Key。", 403: "当前账号无权调用此模型。",
            429: "调用过于频繁或额度不足，请稍后重试。",
        }.get(response.status_code, "课程模型暂时无法完成请求。")
        raise AssistantError(f"{reason}（HTTP {response.status_code}）")
    try:
        choice = response.json()["choices"][0]
        content = choice["message"]["content"]
        if choice.get("finish_reason") == "length" or not content.strip():
            raise ValueError
        return content.strip()
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        raise AssistantError("课程模型未返回完整正文，请缩短问题后重试。") from None


def parse_intent(reply, default_start, default_end):
    try:
        result = json.loads(reply)
        action = result["action"]
        if action not in ACTIONS:
            raise ValueError
        start, end = result["start"], result["end"]
        if start is None and end is None:
            start, end = default_start, default_end
        else:
            start, end = date.fromisoformat(start), date.fromisoformat(end)
    except (ValueError, TypeError, KeyError):
        raise AssistantError("无法识别查询，请明确指标和日期后重试。") from None
    if not FIRST_DAY <= start <= end <= LAST_DAY:
        raise AssistantError("所选日期必须在 2023-02-03 至 2023-03-03 之间。")
    return action, start, end


def classify(question, start, end):
    system = (
        "你是电商报表查询路由器，输出 JSON，只含 action、start、end。"
        "action 只能为 overview（区间运营总览、活跃与购买等汇总），"
        "trend（每日趋势、峰值），category（品类购买排行），"
        "brand（品牌购买排行），product（商品购买排行），"
        "unsupported（其他请求，包括销售额、城市、预测或商品推荐）。"
        "只在问题明确给出日期时填写 YYYY-MM-DD，省略年份时按 2023 年。"
        "单日填相同起止日期；未指定日期两项填 null。"
        "缺少明确日期的相对日期、跨区间对比或多项独立查询用 unsupported。"
        "不要回答、调用函数或生成 SQL。"
    )
    return parse_intent(complete(system, question, structured=True), start, end)


def summarize(task, facts):
    system = (
        "你是电商运营分析助手。只根据提供的 JSON 事实写简洁中文 Markdown。"
        "金额、地域和因果关系没有依据，禁止编造数字或结论。"
        "购买点击比不是转化率，模型分数不是校准概率，"
        "SHAP 的正负只代表对预测对数几率的贡献。运营建议应写成待验证假设。"
    )
    prompt = f"{task}\n\n事实：\n{json.dumps(facts, ensure_ascii=False, allow_nan=False)}"
    return complete(system, prompt)


if __name__ == "__main__":
    # 联通性检查只打印成功状态或简短错误。
    try:
        classify("2 月 25 日到 3 月 3 日，哪个品类购买次数最多？", FIRST_DAY, LAST_DAY)
    except AssistantError as exc:
        raise SystemExit(str(exc)) from None
    print(f"{MODEL} connection and JSON routing: OK")
