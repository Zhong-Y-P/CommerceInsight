import argparse,json,time,platform
from pathlib import Path
import numpy as np,pandas as pd,joblib
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier,early_stopping
from threadpoolctl import threadpool_limits
from src.models.preprocessing import pipeline
from src.models.evaluate import choose_threshold,threshold_curve,metrics,top_users

def run(smoke=False):
 root=Path('models/smoke' if smoke else 'models');root.mkdir(parents=True,exist_ok=True)
 out=Path('outputs/metrics/smoke' if smoke else 'outputs/metrics');out.mkdir(parents=True,exist_ok=True)
 meta=json.loads(Path('data/features/feature_metadata.json').read_text(encoding='utf-8'));features=list(meta['features']);data={s:pd.read_parquet(f'data/features/{s}.parquet') for s in ['train','validation']}
 if smoke:data={s:d.sample(min(5000,len(d)),random_state=42) for s,d in data.items()}
 audit=[]
 for s,d in data.items():
  assert not d.duplicated(['user_id','prediction_date']).any();assert set(d.label)=={0,1};assert not np.isinf(d[features].to_numpy(float)).any()
  audit.append({'split':s,'rows':len(d),'positive':int(d.label.sum()),'first_date':str(d.prediction_date.min()),'last_date':str(d.prediction_date.max())})
 assert data['train'].prediction_date.max()<data['validation'].prediction_date.min()
 (out/'input_audit.json').write_text(json.dumps({'splits':audit,'features':features,'dtypes':data['train'][features].dtypes.astype(str).to_dict(),'missing':data['train'][features].isna().sum().to_dict()},indent=2),encoding='utf-8')
 train,val=data['train'],data['validation'];ratio=(len(train)-train.label.sum())/train.label.sum();rows=[];configs={};artifacts={}
 models=[('dummy','dummy',DummyClassifier(strategy='most_frequent'))]
 for weighted in [False,True]:
  suffix='weighted' if weighted else 'default';cw='balanced' if weighted else None
  models.extend([(f'lr_{suffix}','lr',LogisticRegression(C=1,max_iter=500,class_weight=cw,random_state=42)),(f'rf_{suffix}','rf',RandomForestClassifier(n_estimators=12 if smoke else 80,max_depth=12,min_samples_leaf=30,max_features='sqrt',class_weight=cw,n_jobs=2,random_state=42)),(f'lgb_{suffix}','lgb',LGBMClassifier(n_estimators=30 if smoke else 600,max_depth=6,num_leaves=31,learning_rate=.05,min_child_samples=50,reg_lambda=1,n_jobs=2,random_state=42,verbosity=-1,metric="average_precision",scale_pos_weight=float(ratio) if weighted else 1,deterministic=True,force_col_wise=True))])
 for name,kind,model in models:
  print('Training '+name,flush=True);p=pipeline(model,features,kind);start=time.perf_counter()
  with threadpool_limits(limits=2):
   if kind=='lgb':
    transform=p.named_steps['history'];x=transform.fit_transform(train[features]);v=transform.transform(val[features]);model.fit(x,train.label,eval_set=[(v,val.label)],eval_metric='average_precision',callbacks=[early_stopping(40,first_metric_only=True,verbose=False)])
   else:p.fit(train[features],train.label)
  seconds=time.perf_counter()-start;start=time.perf_counter();score=p.predict_proba(val[features])[:,1];infer=time.perf_counter()-start;t=choose_threshold(val.label,score)
  artifact={'pipeline':p,'features':features,'threshold':t,'name':name};joblib.dump(artifact,root/(name+'.joblib'),compress=3);artifacts[name]=artifact
  configs[name]={'parameters':model.get_params(),'training_seconds':seconds,'validation_inference_seconds':infer,'threshold':t,'best_iteration':getattr(model,'best_iteration_',None),'transformed_features':list(p.named_steps['history'].get_feature_names_out()),'train_rows':len(train),'seed':42}
  threshold_curve(val.label,score).to_csv(out/(name+'_thresholds.csv'),index=False)
  pred=val[['user_id','prediction_date','label']].copy();pred['score']=score
  pred.to_parquet(out/(name+'_validation.parquet') if smoke else Path('outputs/predictions')/(name+'_validation.parquet'),index=False)
  for tag,th in [('default',.5),('optimized',t)]:rows.append({'model':name,'split':'validation','threshold_type':tag,'threshold':th,**metrics(val.label,score,th)})
  if hasattr(model,'feature_importances_'):
   imp=model.booster_.feature_importance(importance_type='gain') if kind=='lgb' else model.feature_importances_
   pd.DataFrame({'feature':p.named_steps['history'].get_feature_names_out(),'importance':imp,'type':'gain' if kind=='lgb' else 'mean_decrease_impurity'}).to_csv(out/(name+'_importance.csv'),index=False)
  (out/'training_config.json').write_text(json.dumps(configs,indent=2,default=str),encoding='utf-8')
 # Lock selection before opening test data. AP is the predeclared primary criterion.
 selection=max([r for r in rows if r['threshold_type']=='optimized'],key=lambda r:r['average_precision'])
 (root/'selection.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
 if not smoke:
  test=pd.read_parquet('data/features/test.parquet');assert val.prediction_date.max()<test.prediction_date.min()
  for name,a in artifacts.items():
   start=time.perf_counter();score=a['pipeline'].predict_proba(test[features])[:,1];configs[name]['test_inference_seconds']=time.perf_counter()-start
   pred=test[['user_id','prediction_date','label']].copy();pred['score']=score;pred.to_parquet(f'outputs/predictions/{name}_test.parquet',index=False)
   for tag,th in [('default',.5),('optimized',a['threshold'])]:rows.append({'model':name,'split':'test','threshold_type':tag,'threshold':th,**metrics(test.label,score,th)})
  for name in artifacts:
   for split in ['validation','test']:
    daily,summary=top_users(pd.read_parquet(f'outputs/predictions/{name}_{split}.parquet'));daily.to_csv(out/f'{name}_{split}_top_daily.csv',index=False);summary.to_csv(out/f'{name}_{split}_top_summary.csv',index=False)
 (out/'training_config.json').write_text(json.dumps(configs,indent=2,default=str),encoding='utf-8');pd.DataFrame(rows).to_csv(out/'comparison.csv',index=False);print('Selected by validation AP: '+selection['model'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');run(p.parse_args().smoke)

