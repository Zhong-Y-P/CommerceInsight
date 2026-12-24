# 代码结构与协作

从src/api.py进入查询，不在页面内调用run训练函数。保留序列化类的模块路径，否则joblib加载可能失败。

|文件|阶段、类型与输入输出|主要定义|依赖|修改边界|
|---|---|---|---|---|
|`src/additional_charts.py`|阶段2｜留存/共现/四象限图｜统计/关联表→图与CSV|extra|src.analysis_pipeline|成员A维护；绘图由B协作；推理接口重点阅读|
|`src/analysis_pipeline.py`|阶段2｜统计及基础绘图｜关联表→CSV/PNG/HTML|plot, run|pathlib, src.data_loader, src.metrics|成员A维护；绘图由B协作；推理接口重点阅读|
|`src/api.py`|网页重点｜统一只读查询｜日期/特征→DataFrame|connection, operations, behavior, products, history, score, clusters, profile, top_k|pathlib, src.metrics, src.models.predict, src.clustering.pipeline, src.user_profile|成员A维护；绘图由B协作；推理接口重点阅读|
|`src/clustering/closeout.py`|阶段5｜画像修正和融合｜既有模型/快照→收尾报告|radar_values, run|pathlib, sklearn.cluster, sklearn.metrics, threadpoolctl, src.analysis_pipeline, src.clustering.pipeline, src.api|成员A维护；绘图由B协作；推理接口重点阅读|
|`src/clustering/pipeline.py`|阶段5/网页重点｜聚类拟合及segment推理｜快照→群体/PCA|ClusterTransform, segment, run|pathlib, sklearn.base, sklearn.preprocessing, sklearn.pipeline, sklearn.cluster, sklearn.decomposition, sklearn.metrics, threadpoolctl, src.analysis_pipeline|成员A维护；绘图由B协作；推理接口重点阅读|
|`src/data_inspection.py`|阶段1｜数据检查｜CSV→结构JSON与异常清单|inspect|pathlib, collections|成员A维护；绘图由B协作；推理接口重点阅读|
|`src/data_loader.py`|公共｜DuckDB连接｜Parquet→events视图|connect|pathlib|成员A维护；绘图由B协作；推理接口重点阅读|
|`src/dataset_builder.py`|阶段3｜时间划分及导出｜关联表→train/validation/test|run|pathlib, src.data_loader, src.feature_engineering|成员A维护；绘图由B协作；推理接口重点阅读|
|`src/feature_engineering.py`|阶段3｜历史窗口逻辑｜每日聚合→特征表|expression, aggregate_daily, build, clustering_features||成员A维护；绘图由B协作；推理接口重点阅读|
|`src/metrics.py`|阶段2｜统一指标｜events→指标DataFrame|core||成员A维护；绘图由B协作；推理接口重点阅读|
|`src/models/ablation.py`|阶段5｜消融及有限搜索｜训练/验证→独立模型|run|pathlib, sklearn.pipeline, lightgbm, threadpoolctl, src.models.feature_selection, src.models.evaluate|成员A维护；绘图由B协作；推理接口重点阅读|
|`src/models/evaluate.py`|阶段4｜阈值及Top指标｜标签/评分→统计|threshold_curve, choose_threshold, metrics, top_users|sklearn.metrics|成员A维护；绘图由B协作；推理接口重点阅读|
|`src/models/explainability.py`|网页重点｜TreeExplainer｜模型/特征→SHAP|explain, run|pathlib, src.analysis_pipeline|成员A维护；绘图由B协作；推理接口重点阅读|
|`src/models/feature_selection.py`|阶段5｜训练集筛选｜特征→删除依据|SelectedTransform, screen|sklearn.base|成员A维护；绘图由B协作；推理接口重点阅读|
|`src/models/predict.py`|网页重点｜加载评分｜joblib+特征→评分表|predict||成员A维护；绘图由B协作；推理接口重点阅读|
|`src/models/preprocessing.py`|阶段4｜序列化预处理｜36特征→72列|HistoryTransform, pipeline|sklearn.base, sklearn.pipeline, sklearn.impute, sklearn.preprocessing|成员A维护；绘图由B协作；推理接口重点阅读|
|`src/models/reporting.py`|阶段4｜评价绘图报告｜已保存评分→报告/图|comparison_plot, run|pathlib, sklearn.metrics, src.analysis_pipeline|成员A维护；绘图由B协作；推理接口重点阅读|
|`src/models/train.py`|阶段4｜分类训练｜特征→模型/评分/指标|run|pathlib, sklearn.dummy, sklearn.linear_model, sklearn.ensemble, lightgbm, threadpoolctl, src.models.preprocessing, src.models.evaluate|成员A维护；绘图由B协作；推理接口重点阅读|
|`src/preprocessing.py`|阶段1｜清洗关联｜原始CSV→sample/full Parquet|run|pathlib, src.data_inspection|成员A维护；绘图由B协作；推理接口重点阅读|
|`src/statistical_analysis.py`|阶段3｜检验及绘图｜特征→BH检验与图|run|pathlib, scipy.stats, src.analysis_pipeline|成员A维护；绘图由B协作；推理接口重点阅读|
|`src/user_profile.py`|网页重点｜画像组装｜用户日期→画像字典|user_profile|src.clustering.pipeline, src.models.explainability|成员A维护；绘图由B协作；推理接口重点阅读|

## 目录类别

- configs/config.yaml：配置记录，尚未统一接入；不要以修改YAML替代检查脚本参数。
- scripts/：检查及历史辅助脚本；run_*启动包装已移除，实验通过python -m src.对应模块启动；write_status.py会改写README，不在交接流程运行；repair_statistical_report.py和list_stage5_artifacts.py仅维护历史产物。
- data/训练集、data/测试集a：原始只读数据；后者未参与当前分类评价。
- data/processed：标准化数据，full用于正式查询，sample用于开发。
- data/features：时间划分特征；sample不是正式模型输入。
- models/：阶段4模型，stage5/为独立副本/消融/聚类，closeout为额外对比模型。
- outputs/statistics、metrics、predictions：实际统计、指标与评分；优先预计算复用。
- outputs/figures、html：图与独立交互图，不是网页应用。
- tests/：metrics、feature_engineering、model_pipeline、stage5、closeout五组测试；多数集成测试需要完整产物。
- reports/：完整实验报告；docs/：交接、字典、API文档；examples/：只读调用。
- .venv、__pycache__、.pytest_cache、outputs/tmp*：环境/缓存/临时文件，无须交接，不在本次删除。

绘图只有部分函数返回Figure，更多run/extra直接保存；尚无完整通用筛选绘图层。后续由B拆分绘图，A审核统计口径。schema和模型特征次序不能擅自改变。
