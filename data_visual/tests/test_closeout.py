import numpy as np,pandas as pd,pytest
from src.api import top_k,history,score,clusters,operations,behavior,products
from src.clustering.closeout import radar_values
from src.clustering.pipeline import FEATURES

def test_radar_population_not_centers():
 d=pd.DataFrame({f:[0,1,2,3] for f in FEATURES});r=radar_values(d,[0,0,1,1]);assert np.isclose(r.loc[0,'click_7d'],.25);assert np.isclose(r.loc[0,'hours_since_active'],.75);assert (r.values>0).all() and (r.values<1).all()
def test_top_date_ties_and_no_label():
 d=pd.DataFrame({'user_id':['b','a','c','d'],'prediction_date':['x','x','y','y'],'score':[.5,.5,.1,.2]});r=top_k(d,.5);assert set(r.user_id)=={'a','d'};assert (r['rank']==1).all()
 with pytest.raises(ValueError):top_k(d,0)
def test_api_real_history_readonly_inference():
 d=history('2023-02-27').head(5);assert len(d)==5;s=score(d);c=clusters(d);assert len(s)==len(c)==5;assert s.score.between(0,1).all();assert len(history('1999-01-01'))==0

def test_query_adapters():
 d=operations('2023-02-03','2023-02-03');b=behavior('2023-02-03','2023-02-03');assert d.iloc[0].active_users==b.iloc[0].active_users;assert len(products('2023-02-03','2023-02-03','brandsn',3))==3
 with pytest.raises(ValueError):products('2023-02-03','2023-02-03','invalid')
