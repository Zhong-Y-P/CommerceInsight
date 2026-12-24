import json,joblib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.base import BaseEstimator,TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score,davies_bouldin_score
from threadpoolctl import threadpool_limits
from src.analysis_pipeline import plt
FEATURES=['hours_since_active','hours_since_order','order_7d','click_7d','like_7d','cart_7d','active_days_7d','goods_7d','categories_7d','cart_click_ratio']
class ClusterTransform(BaseEstimator,TransformerMixin):
 def fit(self,X,y=None):self.columns_=FEATURES;return self
 def transform(self,X):
  x=X[self.columns_].copy();missing=x.hours_since_order.isna().astype(float).to_numpy();x['hours_since_order']=x.hours_since_order.fillna(168);x=x.fillna(0)
  return np.column_stack([np.log1p(x.to_numpy(float)),missing])
def segment(data,path='models/stage5/clustering.joblib'):
 a=joblib.load(path);z=a['preprocess'].transform(data);labels=a['model'].predict(z);return labels,a['pca'].transform(z),a

def run():
 out=Path('outputs/statistics/clustering');figdir=Path('outputs/figures/clustering');out.mkdir(parents=True,exist_ok=True);figdir.mkdir(parents=True,exist_ok=True)
 tr=pd.read_parquet('data/features/train.parquet');date=tr.prediction_date.max();d=tr[tr.prediction_date==date].copy();assert not d.user_id.duplicated().any()
 prep=Pipeline([('history',ClusterTransform()),('scale',StandardScaler())]);z=prep.fit_transform(d);rows=[];models={}
 with threadpool_limits(limits=2):
  for k in range(2,9):
   m=KMeans(n_clusters=k,n_init=10,random_state=42).fit(z);models[k]=m;counts=np.bincount(m.labels_);rows.append({'k':k,'sse':m.inertia_,'silhouette':silhouette_score(z,m.labels_,sample_size=min(2000,len(d)),random_state=42),'davies_bouldin':davies_bouldin_score(z,m.labels_),'minimum_cluster_share':counts.min()/len(d)});print(k,rows[-1]['silhouette'],flush=True)
  eligible=[r for r in rows if r['minimum_cluster_share']>=.01];chosen=max(eligible or rows,key=lambda r:r['silhouette']);m=models[chosen['k']];pca=PCA().fit(z);xy=pca.transform(z)
 d['cluster']=m.labels_;centers=d.groupby('cluster')[FEATURES].mean();sizes=d.groupby('cluster').size();names={int(i):f'群{i}：点击均值{r.click_7d:.0f}、购买均值{r.order_7d:.2f}' for i,r in centers.iterrows()};strategies={int(i):('可测试复购提醒，需对照实验验证' if r.order_7d>centers.order_7d.median() else '可测试浏览或加购提醒，先控制触达频率') for i,r in centers.iterrows()}
 artifact={'preprocess':prep,'model':m,'pca':pca,'features':FEATURES,'names':names,'strategies':strategies,'fit_date':str(date)};joblib.dump(artifact,'models/stage5/clustering.joblib');d[['user_id','prediction_date','cluster']].to_parquet(out/'fit_labels.parquet',index=False);centers.to_csv(out/'centers_original_means.csv');pd.DataFrame(m.cluster_centers_).to_csv(out/'centers_standardized.csv');pd.DataFrame(rows).to_csv(out/'k_selection.csv',index=False);pd.DataFrame({'component':np.arange(1,len(pca.explained_variance_ratio_)+1),'variance':pca.explained_variance_ratio_}).to_csv(out/'pca_variance.csv',index=False)
 def save(name,fig):fig.tight_layout();fig.savefig(figdir/(name+'.png'),dpi=300,bbox_inches='tight');plt.close(fig)
 for key,name in [('sse','01_elbow'),('silhouette','02_silhouette')]:
  fig,ax=plt.subplots(figsize=(9,6));ax.plot([r['k'] for r in rows],[r[key] for r in rows],marker='o');ax.set(xlabel='K',ylabel=key,title='训练期单日用户快照');save(name,fig)
 fig,ax=plt.subplots(figsize=(9,6));ax.plot(np.arange(1,len(pca.explained_variance_ratio_)+1),pca.explained_variance_ratio_.cumsum(),marker='o');ax.set(xlabel='主成分数',ylabel='累计解释方差');save('03_pca_variance',fig)
 rng=np.random.default_rng(42);idx=rng.choice(len(d),min(5000,len(d)),replace=False);pd.DataFrame({'user_id':d.iloc[idx].user_id.to_numpy(),'pc1':xy[idx,0],'pc2':xy[idx,1],'cluster':m.labels_[idx]}).to_csv(out/'pca_plot.csv',index=False);fig,ax=plt.subplots(figsize=(10,7));ax.scatter(xy[idx,0],xy[idx,1],c=m.labels_[idx],s=6,alpha=.35,cmap='tab10');ax.set(xlabel=f'PC1 {pca.explained_variance_ratio_[0]:.1%}',ylabel=f'PC2 {pca.explained_variance_ratio_[1]:.1%}',title='高维聚类的PCA投影');save('04_pca_scatter',fig)
 scaled=(centers-centers.min())/(centers.max()-centers.min()).replace(0,1);scaled.to_csv(out/'radar_scaled.csv');angles=np.linspace(0,2*np.pi,len(FEATURES),endpoint=False);fig,ax=plt.subplots(figsize=(11,9),subplot_kw={'projection':'polar'})
 for i,row in scaled.iterrows():ax.plot(np.r_[angles,angles[0]],np.r_[row.values,row.iloc[0]],label=str(i))
 ax.set_xticks(angles,FEATURES,fontsize=8);ax.legend();save('05_radar',fig)
 fig,ax=plt.subplots(figsize=(9,6));ax.bar(sizes.index.astype(str),sizes/len(d));ax.set(xlabel='群体',ylabel='用户占比');save('06_sizes',fig);sizes.to_csv(out/'sizes.csv')
 fig,ax=plt.subplots(figsize=(12,6));im=ax.imshow(scaled,aspect='auto',cmap='Blues');ax.set_xticks(range(len(FEATURES)),FEATURES,rotation=60,ha='right');ax.set_yticks(range(len(centers)),centers.index);fig.colorbar(im,label='群体均值跨群min-max');save('07_heatmap',fig)
 v=pd.read_parquet('data/features/validation.parquet');v=v[v.prediction_date==v.prediction_date.max()].copy();labels,_,_=segment(v);v['cluster']=labels;a=joblib.load('models/stage5/selected.joblib');v['score']=a['pipeline'].predict_proba(v[a['features']])[:,1];v['high']=v.score>=a['threshold'];v['level']=np.where(v.high,'高意向','低于分类阈值');v.to_parquet(out/'later_snapshot.parquet',index=False);summary=v.groupby('cluster').agg(users=('user_id','size'),score_mean=('score','mean'),actual_purchase_rate=('label','mean'),high_share=('high','mean'));summary['name']=[names[i] for i in summary.index];summary['strategy']=[strategies[i] for i in summary.index];summary.to_csv(out/'fusion_summary.csv');v.groupby('cluster')[FEATURES].mean().to_csv(out/'later_behavior_means.csv')
 fig,ax=plt.subplots(figsize=(10,6));ax.boxplot([v.loc[v.cluster==i,'score'] for i in summary.index],tick_labels=summary.index,showfliers=False);ax.set(xlabel='群体',ylabel='购买意向评分');save('08_score_distribution',fig)
 fig,ax=plt.subplots(figsize=(9,6));ax.bar(summary.index.astype(str),summary.actual_purchase_rate);ax.set(xlabel='群体',ylabel='未来24小时观测购买比例');save('09_actual_purchase',fig)
 cross=pd.crosstab(v.cluster,v.level);cross.to_csv(out/'intent_cross.csv');fig,ax=plt.subplots(figsize=(10,6));cross.plot.bar(stacked=True,ax=ax);save('10_intent_cross',fig)
 Path('reports/user_segmentation_report.md').write_text('# 用户行为分层\n\n拟合日期'+str(date)+'；后续应用日期'+str(v.prediction_date.max())+'。每用户一行，不使用label或评分拟合。缺失购买间隔设为168小时且增加缺失指示；全部选定非负特征log1p再标准化。其他缺失比例置0。训练快照独立拟合预处理。\n\n'+pd.DataFrame(rows).to_markdown(index=False)+'\n\n选择K='+str(chosen['k'])+'：最小群占比至少1%的候选中轮廓系数最大；SSE、DB及规模一并报告，不强制四类。轮廓固定种子42抽样2000行。\n\n'+centers.join(sizes.rename('users')).to_markdown()+'\n\nPC1/PC2解释方差：'+str(pca.explained_variance_ratio_[:2].tolist())+'。聚类在11维空间完成，二维重叠如实呈现。群名称直接描述点击与购买均值，不代表经济价值。\n\n'+summary.to_markdown()+'\n\n后续标签仅用于评价，建议未经随机对照实验验证；预测模型使用过验证期标签，融合统计不是独立验证。没有金额，不称传统RFM。不做可选概率校准：验证集已用于多次选模，缺少独立时间校准段，输出仍称意向评分。',encoding='utf-8')
if __name__ == "__main__":
    from src.clustering.pipeline import run as run_pipeline

    run_pipeline()
