from pathlib import Path
import pandas as pd,numpy as np
from src.models.predict import predict
p=pd.read_parquet('data/features/test.parquet').head(100)
a=predict('models/lgb_default.joblib',p);b=pd.read_parquet('outputs/predictions/lgb_default_test.parquet').head(100)
assert np.allclose(a.score,b.score)
Path('outputs/metrics/reload_check.txt').write_text('PASS: saved model predictions match stored test scores for first 100 rows.\n',encoding='utf-8')
