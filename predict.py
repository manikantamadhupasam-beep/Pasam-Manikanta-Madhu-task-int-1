"""Score anonymized features, not card numbers or cardholder details."""
import argparse
import joblib
import pandas as pd
from pipeline import FEATURES

def predict(model_path,input_path,output_path):
    bundle=joblib.load(model_path) # trusted locally generated file only
    df=pd.read_csv(input_path)
    if not set(FEATURES).issubset(df.columns) or df.empty: raise ValueError('CSV requires at least one row and all 30 feature columns.')
    scores=bundle['pipeline'].predict_proba(df[FEATURES])[:,1]
    result=pd.DataFrame({'row':range(len(df)),'fraud_score':scores,'review_required':scores>=bundle['threshold'],'demo_model':bundle['demo']})
    result.to_csv(output_path,index=False); return result
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--model',default='outputs/real/fraud_model.joblib'); p.add_argument('--input',required=True); p.add_argument('--output',default='predictions.csv'); a=p.parse_args()
    try: print(predict(a.model,a.input,a.output).head().to_string(index=False))
    except (ValueError,OSError,KeyError) as e: p.exit(2,f'Error: {e}\n')
