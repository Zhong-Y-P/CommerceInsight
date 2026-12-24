import numpy as np,pandas as pd
from sklearn.base import BaseEstimator,TransformerMixin
class SelectedTransform(BaseEstimator,TransformerMixin):
 def __init__(self,features,indicators=None):self.features=features;self.indicators=indicators
 def fit(self,X,y=None):
  assert not set(self.features)&{'label','user_id','prediction_date'}
  self.names_=list(self.features)+[f+'__missing' for f in (self.indicators or [])];return self
 def transform(self,X):return np.column_stack([X[self.features].to_numpy(float)]+[X[f].isna().to_numpy(float) for f in (self.indicators or [])])
 def get_feature_names_out(self,input_features=None):return np.array(self.names_)
def screen(train,features):
 rows=[];kept=[]
 for f in features:
  reason='keep';duplicate=''
  if train[f].nunique(dropna=False)<=1:reason='constant'
  else:
   for other in kept:
    if train[f].equals(train[other]):reason='exact_duplicate';duplicate=other;break
  if reason=='keep':kept.append(f)
  rows.append({'feature':f,'missing_rate':train[f].isna().mean(),'dominant_share':train[f].value_counts(dropna=False,normalize=True).iloc[0],'decision':reason,'duplicate_of':duplicate})
 indicators=[f for f in kept if 0<train[f].isna().mean()<1]
 # Duplicate missingness has no extra information either.
 unique=[]
 for f in indicators:
  if not any(train[f].isna().equals(train[g].isna()) for g in unique):unique.append(f)
 return kept,unique,pd.DataFrame(rows)
