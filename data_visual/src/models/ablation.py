import json,time,joblib
from pathlib import Path
import pandas as pd
from sklearn.pipeline import Pipeline
from lightgbm import LGBMClassifier,early_stopping
from threadpoolctl import threadpool_limits
from src.models.feature_selection import screen,SelectedTransform
from src.models.evaluate import metrics,choose_threshold,top_users

def run():
 out=Path('outputs/metrics/ablation');out.mkdir(parents=True,exist_ok=True);root=Path('models/stage5');root.mkdir(parents=True,exist_ok=True)
 tr=pd.read_parquet('data/features/train.parquet');v=pd.read_parquet('data/features/validation.parquet');f=list(json.loads(Path('data/features/feature_metadata.json').read_text(encoding='utf-8'))['features']);kept,ind,table=screen(tr,f);table.to_csv(out/'screening.csv',index=False)
 corr=tr[f].corr(method='spearman');corr.to_csv(out/'correlation.csv');pairs=[{'a':a,'b':b,'rho':corr.loc[a,b]} for i,a in enumerate(f) for b in f[i+1:] if abs(corr.loc[a,b])>=.9];pd.DataFrame(pairs).to_csv(out/'high_correlation.csv',index=False)
 pd.DataFrame({'feature':[x+'__missing' for x in f],'missing_rate':[tr[x].isna().mean() for x in f],'retained_in_B':[x in ind for x in f]}).to_csv(out/'indicator_audit.csv',index=False)
 basic=['click_7d','like_7d','cart_7d','order_7d','records_7d','active_days_7d'];temporal=[x for x in f if x.endswith(('1d','3d')) or x.startswith('hours_since') or x in ['night_share','morning_share','afternoon_share']];interest=['goods_7d','categories_7d','brands_7d','bought_goods_7d','carted_goods_7d','category_concentration','repeat_interaction_share'];purchase=[x for x in f if 'order' in x or x=='bought_goods_7d' or x in ['actions_daily_mean','recent_1d_share','recent_3d_share']]
 sets={'B':kept,'C':basic,'D':list(dict.fromkeys(basic+temporal)),'E':list(dict.fromkeys(basic+interest)),'F':[x for x in f if x not in purchase]};rows=[];artifacts={};configs={}
 baseline=joblib.load('models/lgb_default.joblib');params=baseline['pipeline'].named_steps['model'].get_params()
 def evaluate(name,a,seconds):
  start=time.perf_counter();score=a['pipeline'].predict_proba(v[a['features']])[:,1];infer=time.perf_counter()-start;t=choose_threshold(v.label,score);a['threshold']=t
  pred=v[['user_id','prediction_date','label']].copy();pred['score']=score;pred.to_parquet(out/(name+'_validation.parquet'),index=False);daily,top=top_users(pred);top.to_csv(out/(name+'_top.csv'),index=False)
  rows.append({'experiment':name,'features':len(a['features']),'model_columns':len(a['pipeline'][:-1].get_feature_names_out()),'train_rows':len(tr),'validation_rows':len(v),'train_seconds':seconds,'inference_seconds':infer,'threshold':t,**metrics(v.label,score,t),'lift_5':top.iloc[0].lift,'lift_10':top.iloc[1].lift});artifacts[name]=a;joblib.dump(a,root/(name+'.joblib'),compress=3)
 def fit(name,features,changes=None):
  indicators=[x for x in features if x in ind] if name=='B' else features
  p=Pipeline([('history',SelectedTransform(features,indicators)),('model',LGBMClassifier(**(params| (changes or {}))))]);start=time.perf_counter()
  with threadpool_limits(limits=2):
   x=p.named_steps['history'].fit_transform(tr);z=p.named_steps['history'].transform(v);p.named_steps['model'].fit(x,tr.label,eval_set=[(z,v.label)],callbacks=[early_stopping(40,first_metric_only=True,verbose=False)])
  configs[name]={'params':p.named_steps['model'].get_params(),'features':features,'indicators':indicators,'best_iteration':p.named_steps['model'].best_iteration_};evaluate(name,{'pipeline':p,'features':features,'name':name},time.perf_counter()-start);print(name,rows[-1]['average_precision'],flush=True)
 evaluate('A',baseline,0)
 for name,features in sets.items():fit(name,features)
 chosen=max(rows,key=lambda x:x['average_precision'])['experiment'];search_features=artifacts[chosen]['features']
 for i,changes in enumerate([{'num_leaves':15,'max_depth':4,'min_child_samples':100,'reg_alpha':.1,'reg_lambda':3,'colsample_bytree':.9},{'num_leaves':31,'max_depth':6,'min_child_samples':100,'learning_rate':.03,'reg_alpha':.3,'reg_lambda':5,'colsample_bytree':.9},{'num_leaves':47,'max_depth':7,'min_child_samples':100,'reg_alpha':.1,'reg_lambda':3,'colsample_bytree':.85}],1):fit('search_'+str(i),search_features,changes)
 best=max(rows,key=lambda x:x['average_precision']);selected=best['experiment'] if best['average_precision']-rows[0]['average_precision']>=.001 else 'A'
 joblib.dump(artifacts[selected],root/'selected.joblib',compress=3);(root/'selection.json').write_text(json.dumps({'selected':selected,'best_validation':best,'minimum_ap_gain_to_replace':.001,'test_used':False},indent=2),encoding='utf-8');pd.DataFrame(rows).to_csv(out/'comparison.csv',index=False);(out/'configs.json').write_text(json.dumps(configs,indent=2,default=str),encoding='utf-8')
 Path('reports/feature_optimization_report.md').write_text('# 特征优化\n\n所有筛选只使用训练集。高相关不自动删除；B仅删除恒定、完全重复值和重复缺失模式，保留有不同业务含义的相关特征。A复用第四阶段模型，训练时间0表示未重训。C基础7天行为；D加时间与近期行为；E加商品兴趣；F删除购买次数、购买商品数、购买间隔、购买相关比例及含购买的行为总量和近期占比。\n\n'+table.to_markdown(index=False)+'\n\n'+pd.DataFrame(rows).to_markdown(index=False)+'\n\n最终选择：'+selected+'。预先设定至少绝对AP增加0.001才替换A；这一实用阈值不是统计显著性。有限搜索只有3组。重复使用验证集有选择乐观偏差，未读取测试集，也未声称全新独立验证。未新增不能可靠构建的特征。详细配置与缺失指示列审计见outputs/metrics/ablation。',encoding='utf-8')
if __name__=='__main__':run()
