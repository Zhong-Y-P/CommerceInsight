import numpy as np,pandas as pd,pytest,joblib
from sklearn.linear_model import LogisticRegression
from src.models.preprocessing import pipeline,HistoryTransform
from src.models.evaluate import metrics,choose_threshold,top_users
from src.models.predict import predict

def test_metadata_excluded():
 with pytest.raises(AssertionError):HistoryTransform(['label']).fit(pd.DataFrame({'label':[1]}))

def test_pipeline_missing_serialization(tmp_path):
 d=pd.DataFrame({'click_7d':[0,1,2,3,4,5],'hours_since_order':[np.nan,5,4,np.nan,2,1]});y=[0,0,0,1,1,1]
 p=pipeline(LogisticRegression(),list(d),'lr').fit(d,y);before=p.named_steps['impute'].statistics_.copy();scores=p.predict_proba(d)[:,1];assert np.isfinite(scores).all()
 path=tmp_path/'model.joblib';joblib.dump({'pipeline':p,'features':list(d),'threshold':.5},path);assert np.allclose(predict(path,d).score,scores)
 changed=d.copy();changed['click_7d']=99999;p.predict_proba(changed);assert np.array_equal(before,p.named_steps['impute'].statistics_)

def test_threshold_metrics():
 y=np.array([0,0,1,1]);s=np.array([.1,.2,.3,.4]);t=choose_threshold(y,s);assert t==.3
 m=metrics(y,s,t);assert m['f1']==1;assert m['average_precision']==1;assert m['roc_auc']==1

def test_top_daily():
 d=pd.DataFrame({'prediction_date':['a']*10+['b']*10,'user_id':[str(i) for i in range(20)],'score':list(range(10))*2,'label':[0]*9+[1]+[0]*9+[1]});daily,total=top_users(d);top=total[total.fraction==.1].iloc[0];assert top.selected==2;assert top.precision==1;assert top.recall==1;assert top.lift==10;assert len(daily)==6

def test_actual_features_and_split():
 import json
 from pathlib import Path
 f=list(json.loads(Path('data/features/feature_metadata.json').read_text(encoding='utf-8'))['features']);assert len(f)==36;assert not set(f)&{'user_id','prediction_date','label'}
 train=pd.read_parquet('data/features/train.parquet',columns=['prediction_date']);val=pd.read_parquet('data/features/validation.parquet',columns=['prediction_date']);assert train.prediction_date.max()<val.prediction_date.min()
