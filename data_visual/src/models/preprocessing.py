import numpy as np
from sklearn.base import BaseEstimator,TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
class HistoryTransform(BaseEstimator,TransformerMixin):
 def __init__(self,features,log_counts=False):self.features=features;self.log_counts=log_counts
 def fit(self,X,y=None):
  assert not set(self.features)&{'user_id','prediction_date','label','goods_id'}
  self.feature_names_out_=list(self.features)+[f+'__missing' for f in self.features];return self
 def transform(self,X):
  a=X[self.features].to_numpy(dtype=float);missing=np.isnan(a).astype(float)
  if np.isinf(a).any():raise ValueError('Infinite input')
  if self.log_counts:
   for j,f in enumerate(self.features):
    if f.endswith(('1d','3d','7d')) or f=='actions_daily_mean':a[:,j]=np.log1p(a[:,j])
  return np.column_stack([a,missing])
 def get_feature_names_out(self,input_features=None):return np.array(self.feature_names_out_)
def pipeline(model,features,kind):
 steps=[('history',HistoryTransform(features,kind=='lr'))]
 if kind!='lgb':steps.append(('impute',SimpleImputer(strategy='median',keep_empty_features=True)))
 if kind=='lr':steps.append(('scale',StandardScaler()))
 return Pipeline(steps+[('model',model)])
