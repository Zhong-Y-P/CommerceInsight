"""Read-only adapters for future UI. Dates are inclusive; no fitting."""
from pathlib import Path
import duckdb,pandas as pd,numpy as np
from src.metrics import core
from src.models.predict import predict
from src.clustering.pipeline import segment
from src.user_profile import user_profile

def connection(start,end):
 start=pd.Timestamp(start).date();end=pd.Timestamp(end).date()
 if start>end:raise ValueError('start must precede end')
 c=duckdb.connect();c.execute("set memory_limit='1GB';set threads=2")
 c.execute(f"create view events as select * from read_parquet('data/processed/full/behavior_enriched.parquet') where date between date '{start}' and date '{end}'")
 return c

def operations(start,end):
 with connection(start,end) as c:return core(c)
def behavior(start,end,grain='date'):
 if grain not in ['date','hour','weekday']:raise ValueError('Unsupported grain')
 with connection(start,end) as c:return c.execute(f'select {grain},count(distinct user_id) active_users,sum(is_clk) clicks,sum(is_like) likes,sum(is_addcart) carts,sum(is_order) orders from events group by {grain} order by {grain}').fetchdf()
def products(start,end,group='goods_id',limit=20):
 if group not in ['goods_id','cat_id','brandsn']:raise ValueError('Unsupported dimension')
 if not 1<=limit<=10000:raise ValueError('limit out of range')
 with connection(start,end) as c:return c.execute(f'select {group},sum(is_clk) clicks,sum(is_order) orders,count(distinct case when is_order>0 then user_id end) buyers from events group by {group} order by orders desc,{group} limit {int(limit)}').fetchdf()
def history(prediction_date,user_id=None):
 with duckdb.connect() as c:
  return c.execute("select * from read_parquet(['data/features/train.parquet','data/features/validation.parquet','data/features/test.parquet']) where prediction_date=? and (? is null or user_id=?)",[pd.Timestamp(prediction_date).date(),user_id,user_id]).fetchdf()

def entity_trend(start, end, group, entity):
    """按日期去重计算选中实体的购买行为。"""
    if group not in {"goods_id", "cat_id", "brandsn"}:
        raise ValueError("Unsupported dimension")
    with connection(start, end) as conn:
        return conn.execute(
            f"""SELECT date, sum(is_order) AS orders
                FROM events WHERE {group} IS NOT DISTINCT FROM ?
                GROUP BY date ORDER BY date""",
            [entity],
        ).fetchdf()

def score(data):return predict('models/stage5/selected.joblib',data)
def clusters(data):
 labels,_,_=segment(data);r=data[['user_id','prediction_date']].copy();r['cluster']=labels;return r
def profile(user_id,prediction_date):return user_profile(user_id,prediction_date,history(prediction_date,user_id))
def top_k(scored,fraction=.05):
 if not 0<fraction<=1:raise ValueError('fraction must be in (0,1]')
 if scored.duplicated(['user_id','prediction_date']).any():raise ValueError('Duplicate user date')
 if not np.isfinite(scored.score).all():raise ValueError('Invalid scores')
 rows=[]
 for _,g in scored.groupby('prediction_date'):
  chosen=g.sort_values(['score','user_id'],ascending=[False,True],kind='stable').head(int(np.ceil(len(g)*fraction))).copy();chosen['rank']=np.arange(1,len(chosen)+1);rows.append(chosen)
 return pd.concat(rows,ignore_index=True) if rows else scored.assign(rank=pd.Series(dtype=int))
