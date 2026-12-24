# CommerceInsight

基于用户行为分析与机器学习的电商智能运营决策可视化平台。利用匿名电商行为，为运营人员提供行为分析、购买意向排序与用户分层。项目包含离线分析流程和本地 Streamlit 演示。

## 启动网页

在包含 `app.py` 的 `data_visual` 目录执行。建议使用 Python 3.12。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

- 在运营总览选择分析日期并点击品类排行。商品与品牌页沿用该日期，可切换维度并点选不同条目查看每日购买趋势。
- 在用户分层页选 2023-02-27，点「查找该日示例用户」，把显示的匿名 ID 填入查询框，再勾选 SHAP 解释。
- 在购买预测页选同一天和 5%，生成并下载营销名单。模型曲线可在「模型评估」标签页查看。
- 如页面提示数据缺失，检查 `data/processed/full`、`data/features`、`models/stage5` 和 `outputs` 是否有原交接产物。

### AI 运营助手

网页里的「AI 运营助手」提供智能问数、评分解读和运营简报。模型使用课程提供的
Step-3.5-Flash，按课程文档向 `https://apiai.sztu.edu.cn/v1/chat/completions`
发送 Bearer 认证请求。问数先识别统计类型和日期，由项目本地查询接口计算，
再将精简后的证据交给模型解读。评分解读只在本地根据用户 ID 查 SHAP。

配置按以下顺序读取：

1. 环境变量 `COMMERCEINSIGHT_API_KEY`。
2. 环境变量 `COMMERCEINSIGHT_KEY_FILE` 指向的本地密钥文件。
3. 当前课程工作区的 `题目/API key.txt`。

密钥文件不随项目分发。接手者应使用自己的课程密钥，并在与 Streamlit 启动命令
相同的终端配置。以下命令检查认证以及结构化问数路由：

```powershell
.\.venv\Scripts\python.exe -m dashboard.assistant
```

试问「2 月 25 日到 3 月 3 日，哪个品类购买次数最多？」。服务暂时不可达时，
可展开「手动选择统计」，或下载含实际统计结果的本地简报。

如需论文插图，在安装 Chrome 后运行 `.\.venv\Scripts\python.exe -m dashboard.export`。默认导出到 `outputs/figures/dashboard`，PNG 包含 300 DPI 元数据。


## 当前状态与技术架构

```mermaid
flowchart LR
 A[只读CSV与数据字典] --> B[DuckDB检查与清洗]
 B --> C[Parquet]
 C --> D[业务统计与静态图]
 C --> E[历史窗口特征]
 E --> F[分类模型与SHAP]
 E --> G[KMeans与PCA]
 D --> H[src.api只读接口]
 F --> H
 G --> H
 H --> I[Streamlit 交互网页]
```

```mermaid
flowchart TD
 A[用户行为 LEFT JOIN 唯一商品属性] --> B[behavior_enriched.parquet]
 B --> C[每日聚合与过去7天特征]
 C --> D[训练 02-10至02-24]
 C --> E[验证 02-25至02-27]
 C --> F[测试 02-28至03-03]
 D --> G[训练预处理与模型]
 E --> H[早停和阈值选择]
 G --> H
 H --> F
 D --> J[02-24单用户快照聚类]
 J --> K[02-27分群与评分融合]
```

CSV → DuckDB检查/清洗关联 → Parquet → 业务统计与7天历史特征 → LightGBM评分/SHAP解释及K-Means分层 → src.api只读接口 → Streamlit。

使用Python、DuckDB、Pandas、PyArrow、Matplotlib/Plotly、Scikit-learn、LightGBM、SHAP。CPU运行，不要求GPU。

五阶段离线主流程已跑通。完整质量审计存在缺项，配置尚未统一接入。网页覆盖五个核心模块，商品推荐和 AI 助手属于拓展。

## 核心成果

- 7791816条合法行为、51602名用户，覆盖2023-02-03至03-03。
- 36个历史特征、807494个用户日期样本，严格时间划分。
- 默认LightGBM验证AP 0.099610，测试AP 0.090145；Top5%测试Lift 4.1217。
- 消融与有限搜索未获得性能提升，保持基线；SHAP解释log-odds而非概率百分点。
- K=2行为分层，PC1/PC2解释47.45%/18.56%方差；新版雷达使用全体用户百分位。
- 历史记录：19项测试通过，收尾新增4项通过；本次文档整理未重跑历史测试，仅运行只读API演示成功。

## 快速开始（已有数据模型）

从项目根目录执行。新组员使用Python 3.12建立环境，勿复制旧.venv。

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python examples/api_usage_demo.py
```

数据模型需按交接清单另行取得，不会自动下载。演示读取单日业务统计、10行特征及单用户SHAP，不重训或写实验输出。前端优先调用src/api.py，不调用训练脚本。

## 目录

```text
configs/             配置记录
src/                 数据、统计、模型、绘图与只读API
scripts/             检查及维护脚本；实验通过python -m src.对应模块启动
examples/            只读调用示例
data/                原始、标准化与特征数据
models/              阶段4模型及stage5独立产物
outputs/             statistics、metrics、predictions、figures、html
reports/             完整实验报告
docs/                字典、接口与交接文档
tests/               单元及产物集成测试
```

## 推荐阅读与文档导航

1. [实验摘要](docs/experiment_summary.md)：五阶段方法、结果和限制。
2. [代码协作地图](docs/code_structure.md)：主要模块及修改边界。
3. [接口说明](docs/api_reference.md)与[调用示例](examples/api_usage_demo.py)：前端接入。
4. [运行手册](docs/runbook.md)：首次接手、复现与只读命令。
5. [下一阶段分工](docs/next_stage_plan.md)：图表优化、页面、验收。

