import argparse,json
from pathlib import Path
from src.data_loader import connect
from src.metrics import core,BEHAVIORS
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plotly.express as px
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
def plot(df,x,y,title):
    fig,ax=plt.subplots(figsize=(11,6));ax.bar(df[x].astype(str),df[y],color='#5B8FF9');ax.set(title=title,xlabel=x,ylabel=y);ax.tick_params(axis='x',rotation=60);fig.tight_layout();return fig

def run(mode):
    c=connect(mode);s=Path('outputs/statistics')/mode;f=Path('outputs/figures')/mode;h=Path('outputs/html')/mode
    for p in [s,f,h]:p.mkdir(parents=True,exist_ok=True)
    core(c).to_csv(s/'core.csv',index=False)
    sums=','.join(f'sum({b}) {b}' for b in BEHAVIORS)
    queries={
    'daily':f'select date,count(distinct user_id) active_users,{sums},count(distinct case when is_order>0 then user_id end)*1.0/count(distinct user_id) buyer_share from events group by date order by date',
    'hourly':'select hour,count(distinct user_id) active_users from events group by hour order by hour',
    'active_days':'select days,count(*) users from (select user_id,count(distinct date) as days from events group by user_id) group by days order by days',
    'goods':f'select goods_id,{sums},count(distinct case when is_order>0 then user_id end) buyers from events group by goods_id',
    'category':f'select coalesce(cat_id,\'UNKNOWN\') cat_id,{sums} from events group by cat_id',
    'brand':f'select coalesce(brandsn,\'UNKNOWN\') brandsn,{sums},count(distinct case when is_order>0 then user_id end) buyers from events group by brandsn',
    'heatmap':'select weekday,hour,count(distinct user_id) users from events group by weekday,hour',
    'funnel':'''with clicks as (select user_id,goods_id,min(event_time) t from events where is_clk>0 group by user_id,goods_id), orders as (select distinct a.user_id,a.goods_id from clicks a join events b on a.user_id=b.user_id and a.goods_id=b.goods_id and b.event_time>a.t where b.is_order>0) select '点击用户商品对' stage,count(*) pairs from clicks union all select '严格后续购买用户商品对',count(*) from orders'''
    }
    tables={k:c.execute(q).fetchdf() for k,q in queries.items()}
    for k,d in tables.items():d.to_csv(s/(k+'.csv'),index=False)
    specs=[('03_daily','daily','date','active_users'),('05_hourly','hourly','hour','active_users'),('11_days','active_days','days','users'),('08_funnel','funnel','stage','pairs'),('13_goods','goods','goods_id','is_order'),('14_category','category','cat_id','is_order'),('15_brand','brand','brandsn','is_order')]
    for name,key,x,y in specs:
        d=tables[key]
        if key in ['goods','category','brand']:d=d.nlargest(20,y)
        fig=plot(d,x,y,f'{name} | {mode}');fig.savefig(f/(name+'.png'),dpi=300);plt.close(fig)
        px.bar(d,x=x,y=y,title=f'{name} | {mode}').write_html(h/(name+'.html'),include_plotlyjs=True)
    print(core(c).to_string(index=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',default='full');run(p.parse_args().mode)

