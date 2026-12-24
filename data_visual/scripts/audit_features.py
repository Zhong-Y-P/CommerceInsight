"""Independent real-data reconciliation for one prediction day."""
import duckdb,json
from pathlib import Path
c=duckdb.connect();c.execute("set memory_limit='1GB';set threads=2;set temp_directory='outputs/tmp_audit'")
c.execute("create view e as select * from read_parquet('data/processed/full/behavior_enriched.parquet')")
c.execute("create view f as select * from read_parquet('data/features/train.parquet') where prediction_date=date '2023-02-10'")
c.execute("create table expected as select user_id,sum(is_clk) click_7d,count(distinct goods_id) goods_7d from e where event_time>=timestamp '2023-02-03' and event_time<timestamp '2023-02-10' group by user_id")
checks={}
checks['candidate_symmetric_difference']=c.execute('(select user_id from expected except select user_id from f) union all (select user_id from f except select user_id from expected)').fetchall()
checks['feature_mismatches']=c.execute('select count(*) from expected join f using(user_id) where expected.click_7d<>f.click_7d or expected.goods_7d<>f.goods_7d').fetchone()[0]
checks['label_mismatches']=c.execute("select count(*) from f where label<>cast(user_id in (select user_id from e where event_time>=timestamp '2023-02-10' and event_time<timestamp '2023-02-11' and is_order>0) as int)").fetchone()[0]
assert not any(checks.values()),checks
Path('outputs/statistics/feature_analysis/leakage_audit.json').write_text(json.dumps(checks,indent=2),encoding='utf-8');print(checks)
