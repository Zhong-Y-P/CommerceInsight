from pathlib import Path
import duckdb,json,argparse
from src.data_inspection import FIELDS
B=FIELDS[2:6]
def run(mode='sample',users=1000,seed=42):
    out=Path('data/processed')/mode;out.mkdir(parents=True,exist_ok=True)
    c=duckdb.connect();c.execute("SET memory_limit='1GB'; SET threads=2; SET temp_directory='outputs/tmp'")
    def read(fragment,names):
        p=next(Path('data').rglob(fragment+'/merged.csv')).as_posix()
        cols='{'+','.join("'%s':'VARCHAR'"%n for n in names)+'}'
        return f"read_csv('{p}',header=false,columns={cols},null_padding=true,strict_mode=true)"
    c.execute('create view raw as select * from '+read('traindata_user',FIELDS))
    c.execute('create view goods_raw as select * from '+read('traindata_goodsid',['goods_id','cat_id','brandsn']))
    c.execute('create table goods as select goods_id,case when count(distinct (cat_id,brandsn))=1 then min(cat_id) end cat_id,case when count(distinct (cat_id,brandsn))=1 then min(brandsn) end brandsn,count(distinct (cat_id,brandsn))>1 attribute_conflict from goods_raw where goods_id is not null group by goods_id')
    c.execute(f"copy goods to '{out.as_posix()}/goods_attributes.parquet' (format parquet)")
    where=' and '.join(f"try_cast({b} as double)>=0 and try_cast({b} as double)=floor(try_cast({b} as double))" for b in B)
    valid=f"user_id is not null and goods_id is not null and {where} and try_strptime(expose_start_time,'%Y-%m-%d %H:%M:%S') is not null and try_strptime(dt,'%Y%m%d') is not null"
    c.execute(f'create view valid as select * from raw where {valid}')
    c.execute(f"copy (select *, 'invalid_id_count_or_time' reason from raw where not coalesce(({valid}),false)) to '{out.as_posix()}/rejected.parquet' (format parquet)")
    c.execute(f"create table selected_users as select distinct user_id from valid order by md5(user_id || '{seed}'),user_id limit {int(users)}")
    source='valid' if mode=='full' else 'valid semi join selected_users using(user_id)'
    casts=','.join(f'try_cast({b} as BIGINT) {b}' for b in B)
    c.execute(f"create table behavior as select user_id,goods_id,{casts},strptime(expose_start_time,'%Y-%m-%d %H:%M:%S') event_time,cast(strptime(dt,'%Y%m%d') as date) date,extract(hour from event_time)::int as hour,extract(isodow from event_time)::int weekday,weekday>=6 is_weekend,cast(event_time as date)<>date date_mismatch from {source}")
    c.execute('create view enriched as select * from behavior left join goods using(goods_id)')
    for table,name in [('behavior','user_behavior'),('enriched','behavior_enriched')]:c.execute(f"copy {table} to '{out.as_posix()}/{name}.parquet' (format parquet)")
    def stats(t):return c.execute(f"select count(*) records,count(distinct user_id) users,count(distinct goods_id) goods,{','.join('sum(try_cast('+b+' as bigint)) '+b for b in B)} from {t}").fetchdf().to_dict('records')[0]
    report={'mode':mode,'seed':seed,'raw':stats('raw'),'clean':stats('behavior'),'joined':stats('enriched'),'matched':c.execute('select count(*) from behavior semi join goods using(goods_id)').fetchone()[0],'date_mismatch':c.execute('select count(*) from behavior where date_mismatch').fetchone()[0]}
    assert report['clean']==report['joined']
    Path(f'outputs/statistics/preprocessing_{mode}.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(report,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['sample','full'],default='sample');p.add_argument('--users',type=int,default=1000);a=p.parse_args();run(a.mode,a.users)

