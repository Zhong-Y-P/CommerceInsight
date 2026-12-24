import numpy as np,pandas as pd,joblib
from src.models.feature_selection import screen
from src.clustering.pipeline import FEATURES,segment
from src.models.explainability import explain
from src.user_profile import user_profile

def test_screen_train_only():
 d=pd.DataFrame({'a':[1,2,np.nan],'b':[1,2,np.nan],'c':[0,0,0]});kept,ind,table=screen(d,list(d));assert kept==['a'];assert ind==['a']
def test_ablation_consistent():
 d=pd.read_csv('outputs/metrics/ablation/comparison.csv');assert d.train_rows.nunique()==1;assert d.validation_rows.nunique()==1;assert set(d.experiment)>={'A','B','C','D','E','F'}
def test_explain_order_additivity():
 d=pd.read_parquet('data/features/validation.parquet').head(3);e,x,a=explain(d);score=a['pipeline'].predict_proba(d[a['features']])[:,1];assert np.allclose(1/(1+np.exp(-(e.base_values+e.values.sum(axis=1)))),score);e2,_,_=explain(d[d.columns[::-1]]);assert np.allclose(e.values,e2.values)
def test_cluster_excludes_future_and_pca():
 assert not set(FEATURES)&{'label','score','user_id','prediction_date'}
 d=pd.read_parquet('data/features/validation.parquet').head(20);labels,xy,a=segment(d);d['label']=1-d.label;d['score']=999;other,xy2,_=segment(d);assert np.array_equal(labels,other);assert np.allclose(xy,xy2);z=a['preprocess'].transform(d);assert np.allclose(a['pca'].inverse_transform(xy),z)
def test_user_profile():
 d=pd.read_parquet('data/features/validation.parquet').head(2);r=user_profile(d.iloc[0].user_id,d.iloc[0].prediction_date,d);assert r['user_id']==d.iloc[0].user_id;assert 0<=r['score']<=1;assert r['recommendation'];assert len(r['shap'])==72
