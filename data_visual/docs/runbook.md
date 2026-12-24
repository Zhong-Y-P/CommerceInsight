# Windows运行手册

所有命令从包含 `app.py` 的 `data_visual` 目录执行。已有完整产物优先场景D，不必复现B/C。新环境建议Python 3.12；旧.venv依赖部分系统包，不能复制到另一台电脑。requirements只锁定部分版本，模型跨版本兼容须验证。

## A 首次接手

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
Test-Path data/processed/full/behavior_enriched.parquet
Test-Path data/features/train.parquet
Test-Path data/features/validation.parquet
Test-Path data/features/test.parquet
Test-Path models/stage5/selected.joblib
Test-Path models/stage5/clustering.joblib
.\.venv\Scripts\python -m pytest tests/test_closeout.py -q
.\.venv\Scripts\python examples/api_usage_demo.py
```

安装依赖会写环境并联网；pytest会写缓存但不训练正式模型。完整集成验收可运行` .\.venv\Scripts\python -m pytest -q`，需要实验产物。演示只读数据/推理，Python可能自动写字节码缓存。网页通过 `.\.venv\Scripts\python.exe -m streamlit run app.py` 启动，演示顺序见 README。

## B 复现数据与业务分析（会覆盖同名产物，不是本次接手必需）

```powershell
.\.venv\Scripts\python -m src.data_inspection
.\.venv\Scripts\python -m src.preprocessing --mode sample --users 1000
.\.venv\Scripts\python -m src.preprocessing --mode full
.\.venv\Scripts\python -m src.analysis_pipeline --mode full
.\.venv\Scripts\python -m src.additional_charts
```

检查全量扫描CSV，预处理全量读写大型Parquet；分析阶段也生成图。additional_charts没有CLI参数，默认全量且依赖前序统计。运行前备份输出；DuckDB部分COPY路径已存在时可能报错，不能因此删除原始数据。sample/full输出分开。随机种子42写在函数默认值中，没有CLI --seed。config.yaml不能保证覆盖硬编码设置。

## C 复现实验（高成本，写模型、报告、图及预测）

```powershell
.\.venv\Scripts\python -m src.dataset_builder --sample
.\.venv\Scripts\python -m src.dataset_builder
.\.venv\Scripts\python -m src.statistical_analysis
.\.venv\Scripts\python -m src.models.train --smoke
.\.venv\Scripts\python -m src.models.train
.\.venv\Scripts\python -m src.models.reporting
.\.venv\Scripts\python -m src.models.ablation
.\.venv\Scripts\python -m src.models.explainability
.\.venv\Scripts\python -m src.clustering.pipeline
.\.venv\Scripts\python -m src.clustering.closeout
```

特征工程默认全量，--sample为1000用户。训练默认全量，--smoke只验证5000行流程；src.models.reporting不训练但重写报告和图。聚类src.clustering.pipeline会拟合且覆盖stage5聚类模型与旧图；收尾脚本复用已保存对比模型，缺失时拟合额外聚类，不重训分类器。SHAP写结果与图。全量特征去重需要磁盘临时空间；阶段4历史fit总耗时约114秒，不含读写，不能承诺其他机器相同耗时。不要运行write_status.py，它会覆盖当前README。

## D 只用现有成果（推荐）

```powershell
.\.venv\Scripts\python examples/api_usage_demo.py
.\.venv\Scripts\python -c "from src import api; print(api.operations('2023-02-27','2023-02-27'))"
.\.venv\Scripts\python -c "from src import api; d=api.history('2023-02-27'); print(api.score(d.head(10)))"
.\.venv\Scripts\python -c "from src import api; d=api.history('2023-02-27'); print(api.profile(d.iloc[0].user_id,'2023-02-27'))"
.\.venv\Scripts\python -c "from src import api; from src.models.explainability import explain; d=api.history('2023-02-27'); e,_,_=explain(d.head(1)); print(e.values)"
```

全部只读查询/模型加载；十人演示不是完整营销名单。正式Top-K必须先对该日全体候选评分，再调用top_k。页面展示历史图可直接读取outputs，避免运行生成脚本。缺少数据返回空/抛文件异常，按api_reference处理。
