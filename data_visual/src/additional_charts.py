from src.analysis_pipeline import *
import pandas as pd
import numpy as np

def extra(mode='full'):
 c=connect(mode);s=Path('outputs/statistics')/mode;f=Path('outputs/figures')/mode
 def save(name,d,fig):
  d.to_csv(s/(name+'.csv'),index=False);fig.tight_layout();fig.savefig(f/(name+'.png'),dpi=300);plt.close(fig)
 q=json.loads(Path('outputs/statistics/data_quality.json').read_text(encoding='utf-8'))
 rows=[]
 for file,v in q.items():
  if 'empty_or_whitespace' in v:
   for i,n in enumerate(v['empty_or_whitespace']):rows.append({'field':Path(file).parent.name+':'+str(i),'rate':n/v['records']})
 d=pd.DataFrame(rows);save('01_missing',d,plot(d,'field','rate','原始字段空值比例（含空白） | full'))
 r=json.loads(Path('outputs/statistics/preprocessing_full.json').read_text());d=pd.DataFrame({'stage':['raw','clean','joined'],'records':[r[k]['records'] for k in ['raw','clean','joined']]});save('02_scale',d,plot(d,'stage','records','处理规模 | full'))
 d=pd.read_csv(s/'core.csv');d=pd.DataFrame({'behavior':['clicks','likes','carts','orders'],'count':d[['clicks','likes','carts','orders']].iloc[0].values});fig=plot(d,'behavior','count','行为次数（对数轴） | full');fig.axes[0].set_yscale('log');save('04_actions',d,fig)
 d=pd.read_csv(s/'daily.csv');fig,ax=plt.subplots(figsize=(12,6));ax.bar(d.date,d.is_order,color='#5AD8A6');ax.set_ylabel('购买次数');ax.tick_params(axis='x',rotation=90);other=ax.twinx();other.plot(d.date,d.buyer_share);other.set_ylabel('购买用户占比');ax.set_title('每日购买 | full');save('06_purchase',d,fig)
 fig,axes=plt.subplots(4,1,figsize=(12,12),sharex=True)
 for a,b,color in zip(axes,BEHAVIORS,['#5B8FF9','#9270CA','#F6BD16','#5AD8A6']):a.plot(d.date,d[b],color=color);a.set_ylabel(b)
 axes[-1].tick_params(axis='x',rotation=90);save('07_trends',d,fig)
 d=pd.read_csv(s/'heatmap.csv');fig,ax=plt.subplots(figsize=(12,6));im=ax.imshow(d.pivot(index='weekday',columns='hour',values='users'),aspect='auto');fig.colorbar(im,label='去重用户数');ax.set(xlabel='小时',ylabel='星期（行0为周一）',title='活跃用户 | full');save('09_heatmap',d,fig)
 d=c.execute('''with a as (select distinct user_id,date from events),firsts as(select user_id,min(date) cohort from a group by user_id),sizes as(select cohort,count(*) size from firsts group by cohort),actual as(select cohort,date_diff('day',cohort,date) age,count(*) n from a join firsts using(user_id) group by cohort,age) select s.cohort,r.range age,case when s.cohort+r.range::int <= (select max(date) from a) then coalesce(n,0)*1.0/size end retention from sizes s cross join range(31) r left join actual t on s.cohort=t.cohort and r.range=t.age order by s.cohort,age''').fetchdf();fig,ax=plt.subplots(figsize=(12,9));im=ax.imshow(d.pivot(index='cohort',columns='age',values='retention'),aspect='auto',vmin=0,vmax=1);fig.colorbar(im,label='留存比例');ax.set(xlabel='首次观测后天数',ylabel='首次观测日期序号',title='观测用户留存（白色为未观测） | full');save('10_retention',d,fig)
 d=c.execute("select "+','.join(f'count(*) filter(where {a}>0 and {b}>0) as c{i}{j}' for i,a in enumerate(BEHAVIORS) for j,b in enumerate(BEHAVIORS))+" from events").fetchdf();fig,ax=plt.subplots(figsize=(8,6));im=ax.imshow(d.values.reshape(4,4));ax.set_xticks(range(4),BEHAVIORS);ax.set_yticks(range(4),BEHAVIORS);fig.colorbar(im,label='共现记录数');ax.set_title('同请求行为共现（不是有向路径） | full');save('12_cooccurrence',d,fig)
 d=pd.read_csv(s/'goods.csv');d=d[d.is_clk>=20].copy();d['order_click_ratio']=d.is_order/d.is_clk;fig,ax=plt.subplots(figsize=(10,7));ax.scatter(d.is_clk,d.order_click_ratio,s=np.sqrt(d.is_order+1),alpha=.25);ax.axvline(d.is_clk.median());ax.axhline(d.order_click_ratio.median());ax.set(xscale='log',xlabel='点击次数（至少20）',ylabel='购买次数/点击次数',title='商品运营四象限（中位数阈值） | full');save('16_quadrant',d,fig)
if __name__=='__main__':extra()
