import pandas as pd
from src.clustering.pipeline import segment
from src.models.explainability import explain

def user_profile(user_id,prediction_date,data):
 rows=data[(data.user_id==user_id)&(pd.to_datetime(data.prediction_date)==pd.Timestamp(prediction_date))]
 if len(rows)!=1:raise ValueError('Expected exactly one user-date row')
 labels,_,cluster=segment(rows);e,x,a=explain(rows);score=float(a['pipeline'].predict_proba(rows[a['features']])[0,1]);i=int(labels[0])
 return {'user_id':user_id,'prediction_date':str(prediction_date),'historical_features':rows[a['features']].iloc[0].to_dict(),'cluster':i,'cluster_name':cluster['names'][i],'score':score,'threshold':a['threshold'],'shap_scale':'log-odds','base_value':float(e.base_values[0]),'shap':dict(zip(e.feature_names,e.values[0].tolist())),'recommendation':cluster['strategies'][i]}
