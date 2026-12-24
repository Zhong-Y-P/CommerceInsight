import duckdb,pandas as pd
from src.feature_engineering import aggregate_daily,build,FEATURES

def fixture():
 c=duckdb.connect();c.execute('create table events(user_id varchar,date date,event_time timestamp,goods_id varchar,cat_id varchar,brandsn varchar,attribute_conflict boolean,is_clk int,is_like int,is_addcart int,is_order int,hour int)')
 c.execute("""insert into events values ('a','2023-02-03','2023-02-03 10:00:00','g','c','b',false,2,0,1,0,10),('a','2023-02-09','2023-02-09 23:00:00','g','c','b',false,1,0,0,0,23),('a','2023-02-10','2023-02-10 00:00:00','future','f','f',false,100,0,0,1,0),('future_only','2023-02-10','2023-02-10 01:00:00','g','c','b',false,1,0,0,1,1),('z','2023-02-09','2023-02-09 12:00:00','g','bad','bad',true,0,0,0,0,12)""")
 aggregate_daily(c);build(c,'2023-02-10','2023-02-10');return c

def test_history_candidates_and_label():
 d=fixture().execute('select * from features order by user_id').fetchdf();assert list(d.user_id)==['a','z'];a=d.iloc[0];assert a.click_7d==3;assert a.click_1d==1;assert a.label==1;assert a.goods_7d==1;assert a.hours_since_active==1;assert a.active_days_7d==2;assert a.repeat_interaction_share==.5

def test_missing_and_conflicts():
 d=fixture().execute("select * from features where user_id='z'").fetchdf().iloc[0];assert pd.isna(d.cart_click_ratio);assert pd.isna(d.hours_since_order);assert d.categories_7d==0;assert d.brands_7d==0;assert pd.isna(d.category_concentration);assert d.label==0

def test_reproducible():
 c=fixture();a=c.execute('select * from features order by user_id').fetchdf();build(c,'2023-02-10','2023-02-10');pd.testing.assert_frame_equal(a,c.execute('select * from features order by user_id').fetchdf())

def test_future_perturbation():
 c=fixture();a=c.execute('select '+','.join(FEATURES)+' from features order by user_id').fetchdf();c.execute("update events set is_clk=99999,is_order=0 where date='2023-02-10'");aggregate_daily(c);build(c,'2023-02-10','2023-02-10');pd.testing.assert_frame_equal(a,c.execute('select '+','.join(FEATURES)+' from features order by user_id').fetchdf())

def test_split_boundaries():
 from pathlib import Path
 if not Path('data/features/train.parquet').exists():return
 ds=[pd.read_parquet('data/features/'+n+'.parquet',columns=['user_id','prediction_date','label']) for n in ['train','validation','test']]
 assert ds[0].prediction_date.max()<ds[1].prediction_date.min();assert ds[1].prediction_date.max()<ds[2].prediction_date.min()
 for d in ds:assert not d.duplicated(['user_id','prediction_date']).any();assert set(d.label.unique())<={0,1}

def test_empty_history():
 c=fixture();build(c,'2023-01-01','2023-01-01');assert c.execute('select count(*) from features').fetchone()[0]==0

def test_lower_boundary():
 c=fixture();c.execute("insert into events values ('old','2023-02-02','2023-02-02 23:59:59','g','c','b',false,1,0,0,1,23)");aggregate_daily(c);build(c,'2023-02-10','2023-02-10');assert c.execute("select count(*) from features where user_id='old'").fetchone()[0]==0
