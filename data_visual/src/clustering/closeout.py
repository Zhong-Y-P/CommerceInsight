import json,hashlib,joblib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits
from src.analysis_pipeline import plt
from src.clustering.pipeline import FEATURES
from src.api import top_k

def radar_values(data,labels):
 x=data[FEATURES].copy();x['hours_since_order']=x.hours_since_order.fillna(168);x=x.fillna(0)
 ranks=(x.rank(method='average')-.5)/len(x)
 for f in ['hours_since_active','hours_since_order']:ranks[f]=1-ranks[f]
 return ranks.assign(cluster=np.asarray(labels)).groupby('cluster').mean()

def run():
 out=Path('outputs/statistics/clustering/closeout');figs=Path('outputs/figures/clustering/closeout');models=Path('models/stage5/closeout')
 for p in [out,figs,models]:p.mkdir(parents=True,exist_ok=True)
 protected=list(Path('models').glob('*.joblib'))+list(Path('models/stage5').glob('*.joblib'))
 before={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
 a=joblib.load('models/stage5/clustering.joblib');tr=pd.read_parquet('data/features/train.parquet');d=tr[tr.prediction_date.astype(str)==a['fit_date']].copy();z=a['preprocess'].transform(d);labels={2:a['model'].predict(z)};profiles=[];stability=[]
 with threadpool_limits(limits=2):
  for k in [2,3,4,5]:
   if k!=2:
    path=models/f'k{k}.joblib'
    m=joblib.load(path) if path.exists() else KMeans(n_clusters=k,n_init=10,random_state=42).fit(z)
    if not path.exists():joblib.dump(m,path)
    labels[k]=m.predict(z)
   for seed in [43,44]:
    path=models/f'k{k}_seed{seed}.joblib'
    m=joblib.load(path) if path.exists() else KMeans(n_clusters=k,n_init=10,random_state=seed).fit(z)
    if not path.exists():joblib.dump(m,path)
    stability.append({'k':k,'seed':seed,'ari_vs_seed42':adjusted_rand_score(labels[k],m.predict(z))})
   g=d.assign(cluster=labels[k]).groupby('cluster');p=g[FEATURES].mean();p['users']=g.size();p['share']=p.users/len(d);p['no_order_history_share']=g.hours_since_order.apply(lambda s:s.isna().mean());p['k']=k;profiles.append(p.reset_index())
 allprofiles=pd.concat(profiles);allprofiles.to_csv(out/'k_profiles.csv',index=False);pd.DataFrame(stability).to_csv(out/'seed_stability.csv',index=False)
 quality=pd.read_csv('outputs/statistics/clustering/k_selection.csv');quality.to_csv(out/'k_quality.csv',index=False)
 radar=radar_values(d,labels[2]);radar.to_csv(out/'radar_percentiles.csv');std=pd.DataFrame(z,columns=FEATURES+['no_order_history']).assign(cluster=labels[2]).groupby('cluster').mean();std.to_csv(out/'standardized_centers.csv');allprofiles[allprofiles.k==2].to_csv(out/'original_centers.csv',index=False)
 def save(name,fig):fig.tight_layout();fig.savefig(figs/(name+'.png'),dpi=300,bbox_inches='tight');plt.close(fig)
 angles=np.linspace(0,2*np.pi,len(FEATURES),endpoint=False);fig,ax=plt.subplots(figsize=(12,9),subplot_kw={'projection':'polar'})
 for i,row in radar.iterrows():ax.plot(np.r_[angles,angles[0]],np.r_[row.values,row.iloc[0]],label=f'群{i}')
 names=[f+'（反向）' if f.startswith('hours_since') else f for f in FEATURES];ax.set_xticks(angles,names,fontsize=8);ax.set_ylim(0,1);ax.set_title('拟合用户统一百分位后求群体均值');ax.legend();save('01_radar',fig)
 fig,ax=plt.subplots(figsize=(13,6));im=ax.imshow(std,aspect='auto',cmap='coolwarm',vmin=-abs(std.values).max(),vmax=abs(std.values).max());ax.set_xticks(range(len(std.columns)),std.columns,rotation=50,ha='right');ax.set_yticks(range(len(std)),std.index);ax.set_title('原聚类空间标准化均值：间隔越大表示越久未活跃/购买');fig.colorbar(im,label='z-score');save('02_heatmap',fig)
 # Reuse existing final validation-day snapshot and saved predictions exactly.
 v=pd.read_parquet('outputs/statistics/clustering/later_snapshot.parquet');assert not v.duplicated(['user_id','prediction_date']).any()
 for frac in [.05,.1]:
  selected=top_k(v,frac);keys=set(zip(selected.user_id,selected.prediction_date));v[f'top_{int(frac*100)}']= [(u,t) in keys for u,t in zip(v.user_id,v.prediction_date)];selected.to_parquet(out/f'top_{int(frac*100)}_list.parquet',index=False)
 g=v.groupby('cluster');summary=g.agg(users=('user_id','size'),score_mean=('score','mean'),score_median=('score','median'),score_p10=('score',lambda s:s.quantile(.1)),score_p90=('score',lambda s:s.quantile(.9)),actual_purchase_rate=('label','mean'),top5_within_cluster=('top_5','mean'),top10_within_cluster=('top_10','mean'))
 summary['share']=summary.users/len(v)
 for n in [5,10]:summary[f'top{n}_list_composition']=g[f'top_{n}'].sum()/v[f'top_{n}'].sum()
 summary['strategy']=[a['strategies'][int(i)] for i in summary.index];summary.to_csv(out/'fusion_summary.csv');g[FEATURES].mean().to_csv(out/'fusion_behavior.csv');v.to_parquet(out/'fusion_snapshot.parquet',index=False)
 fig,ax=plt.subplots(figsize=(9,6));ax.bar(summary.index.astype(str),summary.actual_purchase_rate,color='#5AD8A6');ax.set(xlabel='用户群体',ylabel='实际购买比例',title='验证期快照 '+str(v.prediction_date.iloc[0]));save('03_purchase',fig)
 fig,ax=plt.subplots(figsize=(9,6));ax.boxplot([v.loc[v.cluster==i,'score'] for i in summary.index],tick_labels=summary.index,showfliers=False);ax.set(xlabel='群体',ylabel='意向评分',title='箱线图隐藏离群点；完整评分保存在Parquet');save('04_scores',fig)
 v['tier']=np.where(v.top_5,'Top5%',np.where(v.top_10,'5–10%','其余90%'));cross=pd.crosstab(v.cluster,v.tier);cross.to_csv(out/'cross_counts.csv');fig,ax=plt.subplots(figsize=(10,6));cross.div(cross.sum(axis=1),axis=0).plot.bar(stacked=True,ax=ax);ax.set_ylabel('群内用户比例');save('05_cross',fig)
 old=Path('reports/user_segmentation_report.md');backup=Path('reports/user_segmentation_report_stage5_original.md')
 if not backup.exists():backup.write_bytes(old.read_bytes())
 report='# 用户分层收尾报告\n\n复用既有K指标和K=2模型、预处理器及验证末日融合快照。K=3至5原先未保存模型和标签，因此按原配置复现并另存。额外种子43/44仅检验初始化稳定性，不重训分类器。\n\n## K质量\n\n'+quality.to_markdown(index=False)+'\n\n## K=2至5群体画像\n\n'+allprofiles.to_markdown(index=False)+'\n\n购买间隔均值仅基于有历史购买的用户；另列无购买历史比例。聚类实际输入将该缺失间隔置168小时并加指示。\n\n## 初始化稳定性\n\n'+pd.DataFrame(stability).to_markdown(index=False)+'\n\nARI对标签置换不敏感；两个额外种子不等于跨时间或抽样稳定性证明。保留K=2：轮廓最高且规模均衡、群体活跃差异明确；K=3至5的DB更低、SSE下降，适合更细探索，但没有统一占优的质量证据，不替换生产模型。\n\n## 雷达修正\n\n旧图仅在群体中心间Min-Max缩放，二群导致0/1。新图先在全部拟合用户中计算平均秩百分位，再求群体均值；时间间隔采用1-百分位，越高代表越近期。购买间隔缺失按168小时处理；这是窗口内未观测购买而非精确真实间隔。热力图为已拟合log1p+StandardScaler空间的群体均值，未反向间隔，不能直接当原始小时。原始数值表独立保存。\n\n## 验证快照融合\n\n'+summary.to_markdown()+'\n\n'+g[FEATURES].mean().to_markdown()+'\n\nTop5/10按该预测日全体候选排序，取ceil(N×比例)，同分按user_id升序。within_cluster为群内进入全体Top名单的占比；list_composition为Top名单中该群所占比例，不混用。交叉图分为互斥Top5%、5至10%、其余90%。未来标签只用于评价。验证期已用于分类器选择，此融合不是独立泛化评价，不证明营销增量收益。建议须控制触达频次并以对照实验验证。\n\n接口与命令见docs/api_reference.md。所有收尾图表及统计写入clustering/closeout，旧结果保留。'
 old.write_text(report,encoding='utf-8');assert before=={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in protected};(out/'model_integrity.json').write_text(json.dumps(before,indent=2),encoding='utf-8');print(summary.to_string(),flush=True)
if __name__=='__main__':run()
