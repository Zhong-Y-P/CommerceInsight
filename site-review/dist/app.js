"use strict";

const number = new Intl.NumberFormat("zh-CN");
const metrics = ["活跃用户", "活跃商品", "购买次数", "购买用户占比"];
const dimensions = {goods_id: "商品", cat_id: "品类", brandsn: "品牌"};
const dataFields = {
  predict_goods_id: ["候选商品", ["商品 ID"]],
  traindata_goodsid: ["商品属性", ["商品 ID", "品类 ID", "品牌 ID"]],
  traindata_user: ["用户行为", ["用户 ID", "商品 ID", "点击", "收藏", "加购", "购买", "请求时间戳", "日期"]],
};
const state = {period: 0, metric: 2, dimension: "goods_id", selected: null, diagnosis: 0};
const $ = (id) => document.getElementById(id);
const format = (value, metric) =>
  metric === 3 ? (value * 100).toFixed(2) + "%" : number.format(value);
const dayLabel = (day) => day.slice(5).replace("-", "月") + "日";
const label = (field, id) => DATA.labels[field][id];

function buttons(items, active, action) {
  return items.map(([key, title]) =>
    `<button type="button" data-${action}="${key}" aria-pressed="${active === key}">${title}</button>`
  ).join("");
}

function plot(canvas, values, dates, metric, small = false) {
  const draw = () => {
    const width = canvas.clientWidth;
    if (!width) return;
    const height = small ? 158 : 235;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = width * ratio;
    canvas.height = height * ratio;
    canvas.style.height = height + "px";
    const ctx = canvas.getContext("2d");
    ctx.scale(ratio, ratio);
    const left = width < 400 ? 53 : 68;
    const top = 29;
    const bottom = height - 33;
    const span = width - left - 17;
    const maximum = Math.max(...values);
    const ceiling = maximum ? maximum * 1.12 : 1;
    const x = (i) => left + i * span / Math.max(1, values.length - 1);
    const y = (value) => bottom - value / ceiling * (bottom - top);
    ctx.font = "12px Microsoft YaHei, sans-serif";
    ctx.textAlign = "right";
    for (let i = 0; i <= 3; i++) {
      const value = maximum * i / 3;
      ctx.strokeStyle = "#e8edf6";
      ctx.beginPath(); ctx.moveTo(left, y(value)); ctx.lineTo(width - 16, y(value)); ctx.stroke();
      ctx.fillStyle = "#566681";
      ctx.fillText(format(metric === 3 ? value : Math.round(value), metric), left - 8, y(value) + 4);
    }
    const paintLine = () => values.forEach((value, i) =>
      i ? ctx.lineTo(x(i), y(value)) : ctx.moveTo(x(i), y(value))
    );
    ctx.beginPath(); paintLine();
    ctx.lineTo(x(values.length - 1), bottom); ctx.lineTo(left, bottom); ctx.closePath();
    const fill = ctx.createLinearGradient(0, top, 0, bottom);
    fill.addColorStop(0, "#9edcff9c"); fill.addColorStop(1, "#eaf7ff42");
    ctx.fillStyle = fill; ctx.fill();
    ctx.beginPath(); paintLine();
    ctx.strokeStyle = "#0084ce"; ctx.lineWidth = 2.5; ctx.lineJoin = "round"; ctx.stroke();
    const peak = values.indexOf(maximum);
    ctx.beginPath(); ctx.arc(x(peak), y(maximum), 4.5, 0, Math.PI * 2);
    ctx.fillStyle = "#bb3979"; ctx.fill();
    ctx.textAlign = "center";
    const peakX = Math.max(left, Math.min(width - 38, x(peak)));
    ctx.fillText(format(maximum, metric), peakX, y(maximum) - 10);
    ctx.fillStyle = "#566681";
    const ticks = new Set([0, Math.floor((dates.length - 1) / 2), dates.length - 1]);
    for (const i of ticks) ctx.fillText(dates[i].slice(5), x(i), height - 10);
  };
  draw();
  canvas.setAttribute("aria-label", `${dayLabel(dates[0])}至${dayLabel(dates.at(-1))}，
      峰值为${format(Math.max(...values), metric)}`);
  return draw;
}

function quality() {
  const zero = DATA.quality.filter(({rate}) => rate === 0).length;
  const missing = DATA.quality.filter(({rate}) => Number.isFinite(rate) && rate > 0).length;
  const summary = missing ? `${missing} 个字段检出缺失`
    : zero ? `已检查 ${zero} 个字段，未检出缺失` : "无已检查字段";
  const groups = Object.entries(dataFields).map(([source, [title, fields]]) =>
    `<div><h3>${title}</h3><ul>${fields.map((field, index) => {
      const record = DATA.quality.find(({field}) => field === `${source}:${index}`);
      return `<li><span>${field}</span><span>${Number.isFinite(record?.rate)
        ? format(record.rate, 3) : "未检查"}</span></li>`;
    }).join("")}</ul></div>`
  ).join("");
  const steps = DATA.scale.map(({records}, i) =>
    `<div><small>${["原始记录", "清洗后", "关联后"][i]}</small><b>${number.format(records)}</b>
    ${i ? `<small>较上步 ${number.format(records - DATA.scale[i - 1].records)} 条</small>` : ""}</div>`
  ).join("");
  return `<details class="card"><summary>数据质量 <span class="tag">${summary}</span></summary>
    <p class="hint">全量原始字段检查。清洗规则及异常记录另见项目数据报告。</p>
    <div class="quality">${groups}</div><div class="steps">${steps}</div></details>`;
}

function overview(snapshot) {
  const totals = [...snapshot.kpis.slice(0, 3), snapshot.kpis[3] / snapshot.kpis[0]];
  const daily = snapshot.daily.map((row) =>
    state.metric === 3 ? row[3] / row[1] : row[state.metric === 0 ? 1 : 2]);
  const peak = daily.indexOf(Math.max(...daily));
  const categories = snapshot.ranks.cat_id.slice(0, 5);
  $("content").innerHTML = `<div class="kpis">${totals.map((value, i) =>
    `<section class="card kpi"><span>${metrics[i]}</span><b>${format(value, i)}</b></section>`
  ).join("")}</div><div class="grid">
    <section class="card"><div class="card-heading"><h2>每日运营趋势</h2><div class="segmented">
    ${buttons([0, 2, 3].map((i) => [i, metrics[i]]), state.metric, "metric")}
    </div></div><canvas class="plot" id="trend" role="img"></canvas>
    <p class="insight">${dayLabel(snapshot.daily[peak][0])}的${metrics[state.metric]}最高，
    达到 <b>${format(daily[peak], state.metric)}</b>。</p></section>
    <section class="card"><div class="card-heading"><h2>品类购买排行</h2><span class="tag">Top 5</span></div>
    <ol class="rank-list">${categories.map(([id, orders], i) =>
      `<li><button data-category="${id}"><span>${i + 1}</span><span>${label("cat_id", id)}</span>
      <span class="bar" style="width:${orders / categories[0][1] * 100}%"></span>
      <b>${number.format(orders)}</b></button></li>`
    ).join("")}</ol><p class="hint">按购买次数排序，选择品类查看详情。</p></section>
    </div>${quality()}`;
  return plot($("trend"), daily, snapshot.daily.map((row) => row[0]), state.metric);
}

function diagnosis() {
  const current = DATA.diagnosis[state.diagnosis];
  return `<section class="card diagnostic"><div class="card-heading"><h2>商品诊断</h2>
    <span class="tag">全量日期</span></div>
    <p class="hint">样本至少 20 次点击。点击中位数 ${number.format(DATA.click_limit)} 次，
    有购买商品的购买点击比中位数 ${format(DATA.ratio_limit, 3)}。</p>
    <div class="segmented">${buttons(DATA.diagnosis.map(({title}, i) => [i, title]),
                                      state.diagnosis, "diagnosis")}</div>
    <p class="hint">共 ${number.format(current.count)} 件商品，展示点击量靠前的商品。</p>
    <ul class="diagnostic-list">${current.rows.map(([id, clicks, orders, ratio]) =>
      `<li title="${id}"><strong>${label("goods_id", id)}</strong>
      <span>${number.format(clicks)} 次点击</span><span>${number.format(orders)} 次购买</span>
      <span>${format(ratio, 3)}</span></li>`
    ).join("")}</ul></section>`;
}

function products(snapshot) {
  const rows = snapshot.ranks[state.dimension];
  const current = rows.find(([id]) => id === state.selected) || rows[0];
  const [id, orders, buyers, clicks, trend] = current;
  const title = label(state.dimension, id);
  const maximum = rows[0][1];
  $("content").innerHTML = `<div class="grid"><section class="card">
    <div class="card-heading"><h2>购买排行</h2><div class="segmented">
    ${buttons(Object.entries(dimensions), state.dimension, "dimension")}
    </div></div><div class="rank-table"><div class="rank-row table-head">
    <span>排名</span><span>名称</span><span>购买分布</span><span>购买次数</span><span>购买人数</span></div>
    ${rows.map(([item, count, people], i) => `<button class="rank-row" data-item="${item}"
      aria-pressed="${item === id}" title="${item}"><span>${i + 1}</span>
      <strong>${label(state.dimension, item)}</strong>
      <span class="bar" style="width:${count / maximum * 100}%"></span>
      <b>${number.format(count)}</b><span>${number.format(people)}</span></button>`).join("")}
    </div></section><section class="card"><div class="card-heading"><h2>${title}</h2>
    <span class="tag">当前选中</span></div><div class="detail-meta">
    ${[["购买次数", orders], ["购买人数", buyers], ["点击次数", clicks]]
      .map(([name, value]) => `<div><small>${name}</small><b>${number.format(value)}</b></div>`).join("")}
    </div><h3>每日购买次数</h3><canvas class="plot" id="trend" role="img"></canvas>
    <div class="copy-group"><code id="raw-id">${id}</code><button data-copy="true">复制 ID</button></div>
    <p class="hint">原始匿名 ${dimensions[state.dimension]} ID</p></section></div>${diagnosis()}`;
  return plot($("trend"), trend, snapshot.daily.map((row) => row[0]), 2, true);
}

let redraw = () => {};
function render() {
  const snapshot = DATA.snapshots[state.period];
  const isProducts = location.hash === "#products";
  $("title").textContent = isProducts ? "商品与品牌" : "运营总览";
  $("caption").textContent = `${snapshot.start.replaceAll("-", ".")} – ${snapshot.end.replaceAll("-", ".")}`;
  for (const [page, active] of [["overview", !isProducts], ["products", isProducts]]) {
    if (active) $("nav-" + page).setAttribute("aria-current", "page");
    else $("nav-" + page).removeAttribute("aria-current");
  }
  $("periods").innerHTML = buttons(DATA.snapshots.map(({name}, i) => [i, name]),
                                  state.period, "period");
  redraw = isProducts ? products(snapshot) : overview(snapshot);
}

document.addEventListener("click", async (event) => {
  const button = event.target.closest("button");
  if (!button) return;
  const {period, metric, category, dimension, item, copy, diagnosis: group} = button.dataset;
  if (copy) {
    const original = $("raw-id");
    try {
      await navigator.clipboard.writeText(original.textContent);
      button.textContent = "已复制";
    } catch {
      const range = document.createRange();
      range.selectNodeContents(original);
      window.getSelection().removeAllRanges();
      window.getSelection().addRange(range);
      button.textContent = "已选中 ID";
    }
    return;
  }
  if (period !== undefined) { state.period = Number(period); state.selected = null; }
  if (metric !== undefined) state.metric = Number(metric);
  if (dimension !== undefined) { state.dimension = dimension; state.selected = null; }
  if (item !== undefined) state.selected = item;
  if (group !== undefined) state.diagnosis = Number(group);
  if (category !== undefined) {
    state.dimension = "cat_id";
    state.selected = category;
    location.hash = "products";
  }
  render();
  const attribute = Object.keys(button.dataset)[0];
  const selector = `button[data-${attribute}="${CSS.escape(button.dataset[attribute])}"]`;
  document.querySelector(selector)?.focus({preventScroll: true});
});
window.addEventListener("hashchange", render);
window.addEventListener("resize", () => redraw());
render();
