import json
from pathlib import Path
import pandas as pd,numpy as np
from sklearn.metrics import roc_curve,precision_recall_curve,confusion_matrix
from src.analysis_pipeline import plt

def comparison_plot(df,title):
 fig,ax=plt.subplots(figsize=(12,6));df.plot.bar(ax=ax);ax.set_title(title);ax.tick_params(axis='x',rotation=30);fig.tight_layout();return fig

def run():
 out=Path('outputs/metrics');dest=Path('outputs/figures/models');dest.mkdir(parents=True,exist_ok=True)
 d=pd.read_csv(out/'comparison.csv');selection=json.loads(Path('models/selection.json').read_text());best=selection['model'];configs=json.loads((out/'training_config.json').read_text());test=d[(d.split=='test')&(d.threshold_type=='optimized')].set_index('model')
 def save(name,fig,data):
  data.to_csv(out/(name+'.csv'),index=True);fig.tight_layout();fig.savefig(dest/(name+'.png'),dpi=300);plt.close(fig)
 save('01_comparison',comparison_plot(test[['average_precision','f1','precision','recall']],'测试集：固定验证阈值'),test)
 for kind in ['roc','pr']:
  fig,ax=plt.subplots(figsize=(10,7));curves=[]
  for name in test.index:
   p=pd.read_parquet(f'outputs/predictions/{name}_test.parquet')
   if kind=='roc':x,y,t=roc_curve(p.label,p.score);xlabel,ylabel='False positive rate','True positive rate'
   else:y,x,t=precision_recall_curve(p.label,p.score);xlabel,ylabel='Recall','Precision'
   ax.plot(x,y,label=name);curves.append(pd.DataFrame({'model':name,'x':x,'y':y}))
  if kind=='pr':ax.axhline(p.label.mean(),ls='--',color='gray',label=f'positive baseline={p.label.mean():.4f}')
  else:ax.plot([0,1],[0,1],ls='--',color='gray')
  ax.set(xlabel=xlabel,ylabel=ylabel,title='测试集 '+kind.upper());ax.legend();save('02_roc' if kind=='roc' else '03_pr',fig,pd.concat(curves))
 p=pd.read_parquet(f'outputs/predictions/{best}_test.parquet');cm=confusion_matrix(p.label,p.score>=selection['threshold'],labels=[0,1]);norm=cm/cm.sum(axis=1,keepdims=True);fig,ax=plt.subplots(figsize=(7,6));ax.imshow(norm,vmin=0,vmax=1,cmap='Blues')
 for i in range(2):
  for j in range(2):ax.text(j,i,f'{cm[i,j]:,}\n{norm[i,j]:.2%}',ha='center',va='center')
 ax.set(xticks=[0,1],yticks=[0,1],xlabel='预测标签',ylabel='真实标签',title=best+' 测试集混淆矩阵（按真实行归一化）');save('04_confusion',fig,pd.DataFrame(cm))
 weighted=d[(d.split=='validation')&(d.threshold_type=='optimized')].set_index('model');save('05_weighting',comparison_plot(weighted[['average_precision','f1','recall']],'验证集：默认与类别权重'),weighted)
 fig,ax=plt.subplots(figsize=(10,6));curve=pd.read_csv(out/(best+'_thresholds.csv'));curve.plot(x='threshold',y=['precision','recall','f1'],ax=ax);ax.axvline(selection['threshold'],color='gray',ls='--');ax.set_title(best+' 验证集阈值选择');save('06_thresholds',fig,curve)
 fig,axes=plt.subplots(1,2,figsize=(15,8));imps=[]
 for ax,name in zip(axes,['rf_default','lgb_default']):
  imp=pd.read_csv(out/(name+'_importance.csv'));imp['model']=name;imps.append(imp);top=imp.nlargest(15,'importance').sort_values('importance');ax.barh(top.feature,top.importance,color='#5B8FF9');ax.set_title(name+' '+str(imp.type.iloc[0]))
 save('07_importance',fig,pd.concat(imps))
 fig,ax=plt.subplots(figsize=(10,6));bins=np.linspace(0,1,51);hist=[]
 for label,color in [(0,'#5B8FF9'),(1,'#5AD8A6')]:
  counts,edges=np.histogram(p.loc[p.label==label,'score'],bins);ax.stairs(counts/max(counts.sum(),1),edges,label=str(label),color=color);hist.extend({'label':label,'left':edges[i],'right':edges[i+1],'proportion':n/max(counts.sum(),1)} for i,n in enumerate(counts))
 ax.set(title=best+' 测试集评分分布（各类内部归一化）',xlabel='购买意向评分',ylabel='样本比例');ax.legend();save('08_scores',fig,pd.DataFrame(hist))
 fig,ax=plt.subplots(figsize=(10,6));tops=[]
 for name in test.index:
  top=pd.read_csv(out/f'{name}_test_top_summary.csv');top['model']=name;tops.append(top);ax.plot(top.fraction,top.lift,marker='o',label=name)
 ax.axhline(1,ls='--',color='gray');ax.set(xlabel='每日入选比例',ylabel='Lift',title='按预测日期选取Top用户后汇总');ax.legend();save('09_lift',fig,pd.concat(tops))
 text='# 购买意向预测模型训练报告\n\n任务：历史7个自然日预测未来1日是否观测购买。保持既有时间划分，测试集a未使用。36个原始特征，加36个固定缺失指示列，共72维变换输入。所有填补和标准化仅在训练集拟合。\n\n## 数据检查\n\n'+(out/'input_audit.json').read_text()+'\n\n## 方法与配置\n\nDummy为多数类；LR为线性logit模型，计数log1p降低长尾影响（预先指定，不基于测试比较），中位数填补并标准化；RF以受限深度的树集合降低方差，中位数填补，无标准化；LightGBM以梯度提升树学习非线性，保留NaN，以验证AP早停。全部使用CPU，线程限制2。权重实验仅使用balanced或训练负正样本比，不使用SMOTE。\n\n```json\n'+json.dumps(configs,ensure_ascii=False,indent=2)+'\n```\n\n## 所有评价结果\n\n'+d.to_markdown(index=False)+'\n\n## 模型选择\n\n预先定义以验证集AP最高选择模型：'+best+'；阈值由验证F1最大化选择（并列取较低阈值）。选择文件先于读取测试集保存。AP为Average Precision，未将梯形PR面积称为AP。加权模型评分未经校准，不代表真实购买概率。\n\n## Top用户筛选\n\n'+pd.concat(tops).to_markdown(index=False)+'\n\n每日独立选择ceil(N×比例)个用户，按分数降序、用户ID排序打破并列；汇总TP、名单人数、正样本人数计算微平均Precision@K、Recall@K、Lift。Dummy同分排序不具有业务排序能力。名单可由保存的逐行预测重建。\n\n## 重要性与局限\n\nRF为平均不纯度下降（MDI/Gini），LightGBM为总gain，不可直接比较数值尺度或解释为因果。长尾连续特征可能受重要性偏差影响。仅进行两种权重的小范围对比，未做大型搜索或校准。用户跨日重复及窗口重叠造成相关性，未提供独立样本假设的置信区间。类别不平衡约3%，Accuracy不足以衡量营销价值。末日完整覆盖仍依赖上阶段假设；缺少营销成本和收益，F1阈值不是利润最优阈值。下一步可只用训练/验证开展校准、时间滚动验证及成本敏感阈值研究。\n\n所有图片及底层CSV同名前缀，位于outputs/figures/models与outputs/metrics。未训练聚类或开发网页。\n'
 Path('reports/model_training_report.md').write_text(text,encoding='utf-8')
if __name__=='__main__':run()
