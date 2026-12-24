"""轻量只读演示：不训练、不写分析产物；从项目根目录执行。"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src import api

def main():
 print(api.operations('2023-02-27','2023-02-27').to_string(index=False))
 print(api.behavior('2023-02-27','2023-02-27').to_string(index=False))
 print(api.products('2023-02-27','2023-02-27','brandsn',3).to_string(index=False))
 users=api.history('2023-02-27').head(10)
 if users.empty:raise RuntimeError('缺少演示日期数据')
 scores=api.score(users);print(api.clusters(users).to_string(index=False));print(scores.to_string(index=False))
 print('仅演示10人候选池的Top-K，不是全日营销名单：');print(api.top_k(scores,.1).to_string(index=False))
 portrait=api.profile(users.iloc[0].user_id,'2023-02-27')
 print({k:portrait[k] for k in ['cluster_name','score','shap_scale','recommendation']})
 print('单用户SHAP特征数：',len(portrait['shap']))
if __name__=='__main__':main()
