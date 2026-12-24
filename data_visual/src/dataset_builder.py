import argparse,json
from pathlib import Path
from src.data_loader import connect
from src.feature_engineering import aggregate_daily,build,FEATURES

def run(sample=False):
 c=connect();out=Path('data/features/sample' if sample else 'data/features');out.mkdir(parents=True,exist_ok=True)
 if sample:
  c.execute("create table small as select * from events where user_id in (select distinct user_id from events order by md5(user_id || '42') limit 1000)");c.execute('create or replace view events as select * from small')
 bounds=c.execute('select min(date),max(date),count(*) filter(where date<>cast(event_time as date)) from events').fetchone();assert bounds[2]==0
 aggregate_daily(c);print('Daily aggregation complete',flush=True)
 build(c,'2023-02-10','2023-03-03');print('Windows complete',flush=True)
 assert str(bounds[0])<='2023-02-03' and str(bounds[1])>='2023-03-03'
 assert c.execute('select count(*)-count(distinct (user_id,prediction_date)) from features').fetchone()[0]==0
 assert c.execute('select count(*) from features where history_min<prediction_date-interval 7 day or history_max>=prediction_date').fetchone()[0]==0
 summary={}
 for split,condition in [('train',"prediction_date<date '2023-02-25'"),('validation',"prediction_date between date '2023-02-25' and date '2023-02-27'"),('test',"prediction_date>=date '2023-02-28'")]:
  c.execute(f"copy (select * exclude(history_min,history_max) from features where {condition}) to '{out.as_posix()}/{split}.parquet' (format parquet)")
  summary[split]=c.execute(f'select count(*) samples,sum(label) positive,count(*)-sum(label) negative,avg(label) positive_rate,min(prediction_date) first_date,max(prediction_date) last_date from features where {condition}').fetchdf().to_dict('records')[0]
 quality=c.execute('select '+','.join(f'count(*) filter(where {f} is null) as {f}' for f in FEATURES)+' from features').fetchdf().to_dict('records')[0]
 invalid=c.execute('select count(*) from features where '+' or '.join(f'({f} is not null and not isfinite({f}))' for f in FEATURES)).fetchone()[0];assert invalid==0
 metadata={'features':FEATURES,'feature_count':len(FEATURES),'excluded_model_columns':['user_id','prediction_date','label'],'splits':summary,'null_counts':quality,'invalid_numeric_rows':invalid,'time_policy':'naive source local time; midnight boundaries','window':'[D-7 days,D); label [D,D+1 day)','seed':42,'checks':{'unique_keys':True,'history_separation':True},'coverage_assumption':'Final observed calendar day is treated as covered; dataset cannot prove end-of-day collection completeness.'}
 (out/'feature_metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2,default=str),encoding='utf-8');print(json.dumps(summary,default=str),flush=True)
 if not sample:
  Path('docs/feature_dictionary.md').write_text('# 特征字典\n\n'+'\n'.join(f'- `{k}`：{v}' for k,v in FEATURES.items())+'\n\n所有统计只使用历史7天，未发生行为的recency为空。ID、预测日期、标签不是模型输入。缺失填补和标准化尚未拟合，必须仅使用训练集。',encoding='utf-8')
  Path('reports/feature_engineering_report.md').write_text('# 特征工程\n\n```json\n'+json.dumps(metadata,ensure_ascii=False,indent=2,default=str)+'\n```\n\n同一用户跨窗口重复出现，窗口相关。零标签仅表示本数据集标签日未观测到购买。未知/冲突属性不计入品类与品牌兴趣；保留商品交互。最后观测日按完整自然日处理，源数据没有采集完整性证明。原始测试集a未使用。聚类接口为clustering_features，独立输出无标签历史快照。',encoding='utf-8')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--sample',action='store_true');run(p.parse_args().sample)
