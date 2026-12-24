import json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import mannwhitneyu,chi2_contingency,spearmanr
from src.analysis_pipeline import plt

def run():
 out=Path('outputs/statistics/feature_analysis');figdir=Path('outputs/figures/feature_analysis');out.mkdir(parents=True,exist_ok=True);figdir.mkdir(parents=True,exist_ok=True)
 meta=json.loads(Path('data/features/feature_metadata.json').read_text(encoding='utf-8'));features=list(meta['features']);train=pd.read_parquet('data/features/train.parquet');one=train[train.prediction_date==train.prediction_date.min()].copy()
 def save(name,df,fig):
  df.to_csv(out/(name+'.csv'),index=True);fig.tight_layout();fig.savefig(figdir/(name+'.png'),dpi=300);plt.close(fig)
 split=pd.DataFrame(meta['splits']).T[['negative','positive']].astype(int);fig,ax=plt.subplots(figsize=(10,6));split.plot.bar(stacked=True,ax=ax,color=['#5B8FF9','#5AD8A6']);ax.set(title='时间划分正负样本数',ylabel='用户日期样本数');save('01_splits',split,fig)
 dates=[]
 for name in ['train','validation','test']:
  d=pd.read_parquet(f'data/features/{name}.parquet',columns=['prediction_date','label']);a=d.groupby('prediction_date').label.agg(['size','sum','mean']);a['split']=name;dates.append(a)
 dates=pd.concat(dates);fig,ax=plt.subplots(figsize=(12,6));ax.plot(dates.index,dates['mean'],color='#5AD8A6');ax.set(title='标签比例（仅用于时间划分审计）',ylabel='购买样本比例');fig.autofmt_xdate();save('02_label_dates',dates,fig)
 corr=train[features].corr(method='spearman');fig,ax=plt.subplots(figsize=(16,14));im=ax.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm');ax.set_xticks(range(len(features)),features,rotation=90,fontsize=7);ax.set_yticks(range(len(features)),features,fontsize=7);fig.colorbar(im,ax=ax,label='Spearman相关系数');ax.set_title('训练集特征相关性（描述统计）');save('03_correlation',corr,fig)
 rows=[]
 for f in features:
  a=one.loc[one.label==1,f].dropna();b=one.loc[one.label==0,f].dropna()
  if len(a) and len(b):
   test=mannwhitneyu(a,b,alternative='two-sided');rho,p=spearmanr(one[f],one.label,nan_policy='omit');rows.append({'feature':f,'test':'Mann-Whitney U','statistic':test.statistic,'p':test.pvalue,'effect_rank_biserial':2*test.statistic/(len(a)*len(b))-1,'positive_n':len(a),'negative_n':len(b),'spearman_label':rho,'positive_median':a.median(),'negative_median':b.median()})
 for f in ['cart_7d','order_7d']:
  tab=pd.crosstab(one[f]>0,one.label).reindex(index=[False,True],columns=[0,1],fill_value=0);stat,p,_,expected=chi2_contingency(tab,correction=False);rows.append({'feature':f+'>0','test':'chi-square','statistic':stat,'p':p,'effect_cramers_v':np.sqrt(stat/tab.values.sum()),'minimum_expected':expected.min()});tab.to_csv(out/(f+'_contingency.csv'))
 results=pd.DataFrame(rows);p=results.p.to_numpy();order=np.argsort(p);adjusted=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1];q=np.empty(len(p));q[order]=np.minimum(adjusted,1);results['p_bh']=q;results.to_csv(out/'significance.csv',index=False)
 fig,axes=plt.subplots(2,2,figsize=(12,9));desc=[]
 for ax,f in zip(axes.flat,['click_7d','like_7d','cart_7d','order_7d']):
  ax.boxplot([np.log1p(one.loc[one.label==v,f]) for v in [0,1]],tick_labels=['未观测购买','购买'],showfliers=False);ax.set(title=f,ylabel='log(1+次数)');desc.append(one.groupby('label')[f].describe().assign(feature=f))
 save('04_behavior_distributions',pd.concat(desc),fig)
 for name,group,title in [('05_cart',one.cart_7d.gt(0).map({False:'无历史加购',True:'有历史加购'}),'历史加购与未来购买'),('06_order',pd.cut(one.order_7d,[-1,0,1,3,np.inf],labels=['0','1','2–3','4+']),'历史购买次数与未来购买')]:
  df=one.groupby(group,observed=False).label.agg(['size','sum','mean']);fig,ax=plt.subplots(figsize=(10,6));ax.bar(df.index.astype(str),df['mean'],color='#5AD8A6');ax.set(title=title+'（训练首日）',ylabel='未来购买用户比例');save(name,df,fig)
 report='# 统计分析报告\n\n推断检验统一使用训练集首个预测日 '+str(one.prediction_date.min())+f'，共{len(one)}名用户。每用户一条记录，避免重叠窗口伪重复。用户间仍可能有共同环境相关性。\n\n'+results.to_markdown(index=False)+'\n\n全部检验统一BH校正。秩二列相关为正表示正标签组特征偏大；Cramer V衡量二分类关联。行为比不是转化概率。未调整用户混杂因素，不可解释为因果关系。相关性热图使用全训练集仅作描述；测试集只用于样本规模和标签率审计。\n\n图表与统计对应同名文件，路径outputs/figures/feature_analysis与outputs/statistics/feature_analysis。缺失值未填补，逐特征使用完整观测。\n'
 Path('reports/statistical_analysis_report.md').write_text(report,encoding='utf-8');print(results[['feature','p','p_bh']].head().to_string(index=False),flush=True)
if __name__=='__main__':run()

