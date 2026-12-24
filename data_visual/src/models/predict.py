import joblib

def predict(model_path,data):
 artifact=joblib.load(model_path);scores=artifact['pipeline'].predict_proba(data[artifact['features']])[:,1]
 result=data[[c for c in ['user_id','prediction_date','label'] if c in data]].copy();result['score']=scores;result['prediction']=(scores>=artifact['threshold']).astype(int);return result
