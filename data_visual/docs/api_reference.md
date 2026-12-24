# 网页接入接口（离线数据，只读）

所有调用从项目根目录运行。日期字符串格式YYYY-MM-DD。行为查询start/end为包含两端的自然日期，沿用源数据naive时间。不会拟合模型或重新处理数据。返回DataFrame可用`to_dict(orient='records')`；用于严格JSON时先将NaN转换为null、日期转ISO字符串。指标不可跨日直接累加唯一用户数。

|接口（src.api）|参数|返回值|
|---|---|---|
|operations(start,end)|日期范围|单行DataFrame：records、active_users、active_goods、clicks、likes、carts、orders、buyers、buyer_share、cart_click_ratio、order_click_ratio、actions_per_user|
|behavior(start,end,grain='date')|grain为date/hour/weekday|按粒度分组DataFrame：分组键、active_users、clicks、likes、carts、orders；组内独立去重|
|products(start,end,group='goods_id',limit=20)|group为goods_id/cat_id/brandsn；limit 1至10000|按购买次数排序：分组ID、clicks、orders、buyers；未知属性保留null|
|history(prediction_date,user_id=None)|已有预测日期、可选用户ID|DataFrame：user_id、prediction_date、label及36历史特征；无匹配为空，不自动构建新日期特征|
|clusters(data)|历史特征DataFrame|user_id、prediction_date、cluster；调用保存的聚类预处理器|
|score(data)|完整36特征，ID/日期可保留|user_id、prediction_date、可选label、score、prediction；固定阈值，评分未经校准|
|profile(user_id,prediction_date)|用户日期唯一键|字典：historical_features、cluster、cluster_name、score、threshold、shap_scale、base_value、shap、recommendation；缺失或重复键抛ValueError|
|top_k(scored,fraction=.05)|含user_id/prediction_date/score的表|每日ceil(N×fraction)行，增加rank；按分数降序、用户ID升序；重复键、无穷分数、非法比例报错|

SHAP独立接口：`src.models.explainability.explain(data, model_path='models/stage5/selected.joblib')`返回`(shap.Explanation, transformed_array, artifact)`；贡献与基准值为log-odds尺度，不是概率百分点。列顺序由保存模型控制。用户画像包含的label仅用于核对，不输入评分、解释或分群。

```python
from src import api
metrics = api.operations('2023-02-20', '2023-02-24')
daily = api.behavior('2023-02-20', '2023-02-24')
brands = api.products('2023-02-20', '2023-02-24', group='brandsn')
users = api.history('2023-02-27')
labels = api.clusters(users)
scores = api.score(users)
marketing_list = api.top_k(scores, fraction=0.05)
portrait = api.profile(users.iloc[0].user_id, '2023-02-27')
```

只在已有离线日期范围内查询；测试期数据可读取，但不能因此用于重新调优。融合名单中的用户日期样本不能跨日视为唯一用户。前端可以缓存模型与数据查询，当前接口没有共享可变训练状态。没有推荐、网页或AI助手逻辑。

## 交接核实补充（2026-11-30）

导入统一为`from src import api`；函数均在src/api.py。start/end/prediction_date为str或可被pandas解析的日期，user_id为str，grain/group为str，limit为int，fraction为float，data/scored为pandas.DataFrame。最小完整示例见examples/api_usage_demo.py；它逐项调用查询、分群、评分、Top-K及含SHAP的画像。

|网页功能|接口|支持日期/筛选与空值行为|
|---|---|---|
|总览|operations|行为2023-02-03至03-03；范围外计数0，SUM/比率可能NaN，页面不得直接格式化为有效0比例|
|行为趋势|behavior|同上，date/hour/weekday；空范围返回空表，不自动补24小时；不含动态漏斗和留存接口|
|商品/品类/品牌页|products|同上；仅购买次数降序，不支持任意排序及品牌条件过滤；空范围空表，属性缺失为null|
|历史特征|history|2023-02-10至03-03；每日期仅历史活跃候选，用户缺失可能为空；必须同时存在三个特征Parquet，因为查询路径固定|
|分群与评分|clusters/score|传入匹配schema的非空DataFrame；缺列会报KeyError，空表未专门兼容，应先判断empty；分群需要其10特征，评分需要36特征|
|画像与解释|profile/explain|profile不匹配或多行抛ValueError；explain直接复用预处理，返回Explanation、二维数组、模型字典；空输入应先拦截|
|营销名单|top_k|按传入候选池逐日期取ceil；不会自动补回未传入用户；NaN/Inf评分、重复键、非法比例抛ValueError；空表返回空表加rank|

start>end抛ValueError；无效日期由pandas抛解析异常；缺文件由DuckDB/joblib抛异常，没有统一HTTP错误封装。不同日期的唯一人数不能求和。用户ID为匿名字符串，禁止数值化。

当前模型接口每次加载文件，尚无模型缓存/异步任务/HTTP服务；网页应增加缓存，不宣称现接口已支持并发性能目标。保留src/models/preprocessing.py等类的模块位置，joblib依赖它们。API导入间接依赖SHAP和绘图库，因此最小环境仍需安装requirements。Windows中文字体使用Microsoft YaHei等，其他平台须补字体。
