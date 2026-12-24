import numpy as np,pandas as pd
from sklearn.metrics import accuracy_score,balanced_accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,average_precision_score,precision_recall_curve

def threshold_curve(y,s):
 p,r,t=precision_recall_curve(y,s);f=2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-15)
 return pd.DataFrame({'threshold':t,'precision':p[:-1],'recall':r[:-1],'f1':f})
def choose_threshold(y,s):
 d=threshold_curve(y,s);return float(d.loc[d.f1.idxmax(),'threshold'])
def metrics(y,s,t):
 pred=np.asarray(s)>=t
 return {'accuracy':accuracy_score(y,pred),'balanced_accuracy':balanced_accuracy_score(y,pred),'precision':precision_score(y,pred,zero_division=0),'recall':recall_score(y,pred,zero_division=0),'f1':f1_score(y,pred,zero_division=0),'roc_auc':roc_auc_score(y,s),'average_precision':average_precision_score(y,s)}
def top_users(df):
 rows=[]
 for date,g in df.groupby('prediction_date'):
  g=g.sort_values(['score','user_id'],ascending=[False,True],kind='stable')
  for frac in [.05,.1,.2]:
   k=int(np.ceil(len(g)*frac));hits=int(g.head(k).label.sum());positives=int(g.label.sum());precision=hits/k
   rows.append({'prediction_date':date,'fraction':frac,'selected':k,'hits':hits,'candidates':len(g),'positives':positives,'precision':precision,'recall':hits/positives if positives else 0,'lift':precision/g.label.mean() if positives else np.nan})
 daily=pd.DataFrame(rows);a=daily.groupby('fraction')[['selected','hits','candidates','positives']].sum();a['precision']=a.hits/a.selected;a['recall']=a.hits/a.positives;a['lift']=a.precision/(a.positives/a.candidates)
 return daily,a.reset_index()
