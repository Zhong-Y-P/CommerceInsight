import json,joblib
from pathlib import Path
import numpy as np,pandas as pd,shap
from src.analysis_pipeline import plt

def explain(data,model_path='models/stage5/selected.joblib'):
 a=joblib.load(model_path);p=a['pipeline'];x=p[:-1].transform(data[a['features']]);names=list(p[:-1].get_feature_names_out());e=shap.TreeExplainer(p.named_steps['model'],model_output='raw')(x);e.feature_names=names
 raw=p.named_steps['model'].predict(x,raw_score=True);assert np.allclose(e.base_values+e.values.sum(axis=1),raw,atol=1e-5)
 return e,x,a

def run():
 dest=Path('outputs/figures/shap');out=Path('outputs/statistics/shap');dest.mkdir(parents=True,exist_ok=True);out.mkdir(parents=True,exist_ok=True)
 d=pd.read_parquet('data/features/validation.parquet').sample(2000,random_state=42).reset_index(drop=True);e,x,a=explain(d);names=e.feature_names
 d.to_parquet(out/'samples.parquet',index=False);np.savez_compressed(out/'explanations.npz',values=e.values,base_values=e.base_values,features=x,names=np.array(names));rank=pd.DataFrame({'feature':names,'mean_abs_shap':np.abs(e.values).mean(axis=0),'gain':a['pipeline'].named_steps['model'].booster_.feature_importance(importance_type='gain')}).sort_values('mean_abs_shap',ascending=False)
 sig=pd.read_csv('outputs/statistics/feature_analysis/significance.csv');rank=rank.merge(sig[['feature','p_bh','effect_rank_biserial']],how='left',on='feature');rank.to_csv(out/'importance_comparison.csv',index=False)
 def save(name):plt.gcf().tight_layout();plt.gcf().savefig(dest/(name+'.png'),dpi=300,bbox_inches='tight');plt.close('all')
 shap.plots.bar(e,max_display=16,show=False);save('01_global')
 shap.plots.beeswarm(e,max_display=16,show=False);save('02_beeswarm')
 for i,f in enumerate(['hours_since_active','cart_7d','order_7d'],3):
  if f in names:shap.plots.scatter(e[:,f],show=False);save(f'{i:02d}_{f}')
 scores=a['pipeline'].predict_proba(d[a['features']])[:,1];cases={}
 for label,index in [('high',int(np.argmax(scores))),('low',int(np.argmin(scores)))]:
  shap.plots.waterfall(e[index],max_display=12,show=False);save('waterfall_'+label);cases[label]={'row':index,'user_id':d.iloc[index].user_id,'date':str(d.iloc[index].prediction_date),'score':float(scores[index])}
 (out/'cases.json').write_text(json.dumps(cases,indent=2),encoding='utf-8')
 Path('reports/model_explainability_report.md').write_text('# SHAP模型解释\n\n验证集固定种子42简单随机抽样2000行，保持自然分布，不按标签挑选。高低案例规则为抽样内评分最大和最小，平局取首个。TreeExplainer采用tree_path_dependent，解释raw/log-odds尺度；贡献加总与模型raw_score校验通过，不是概率百分点。复用已保存预处理与特征顺序。\n\n'+rank.head(25).to_markdown(index=False)+'\n\nGain、SHAP和单日统计效应含义不同，不能等同；相关特征间可能分摊贡献。图中的正SHAP推高log-odds，负值降低log-odds，不是因果影响。依赖图不证明干预效果。全部特征值、样本标识、贡献及基准值保存在outputs/statistics/shap。\n\n案例：\n```json\n'+json.dumps(cases,indent=2)+'\n```',encoding='utf-8');print(rank.head(8).to_string(index=False),flush=True)
if __name__=='__main__':run()
