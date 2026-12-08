"""Compare models with training-only resampling; tune on validation only."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score,roc_auc_score,precision_recall_curve,roc_curve,classification_report,accuracy_score,precision_score,recall_score,f1_score,ConfusionMatrixDisplay,auc)
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from pipeline import FEATURES,FraudFeatures,clean_data,tune_threshold,cost_metrics

def models():
    def build(model,sampler='passthrough'):
        return Pipeline([('features',FraudFeatures()),('scale',StandardScaler()),('resample',sampler),('classifier',model)])
    return {'Dummy baseline':build(DummyClassifier(strategy='prior')),
            'Weighted logistic regression':build(LogisticRegression(class_weight='balanced',max_iter=1000,random_state=42)),
            'SMOTE logistic regression':build(LogisticRegression(max_iter=1000,random_state=42),SMOTE(sampling_strategy=.25,random_state=42)),
            'Undersampled random forest':build(RandomForestClassifier(n_estimators=80,max_depth=12,min_samples_leaf=3,random_state=42,n_jobs=2),RandomUnderSampler(sampling_strategy=.25,random_state=42))}

def evaluate(y,scores,t,fn_cost,fp_cost):
    pred=(scores>=t).astype(int); p,r,_=precision_recall_curve(y,scores)
    return dict(threshold=float(t),accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0),f1=f1_score(y,pred,zero_division=0),average_precision=average_precision_score(y,scores),pr_auc_trapezoidal=auc(r,p),roc_auc=roc_auc_score(y,scores),**cost_metrics(y,pred,fn_cost,fp_cost))

def train(path,out,fn_cost=25,fp_cost=1):
    if not np.isfinite([fn_cost,fp_cost]).all() or min(fn_cost,fp_cost)<=0: raise ValueError('Costs must be finite and positive.')
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    df,log=clean_data(pd.read_csv(path)); X=df[FEATURES]; y=df.Class
    if y.mean()>=.19: raise ValueError('This pipeline expects a rare positive fraud class (<19%).')
    xtr,xt,yt,ytemp=train_test_split(X,y,test_size=.4,stratify=y,random_state=42)
    xv,xe,yv,ye=train_test_split(xt,ytemp,test_size=.5,stratify=ytemp,random_state=42)
    cv=StratifiedKFold(5,shuffle=True,random_state=42); results=[]; candidates=models()
    for name,m in candidates.items():
        s=cross_validate(m,xtr,yt,cv=cv,scoring={'ap':'average_precision','roc':'roc_auc'},error_score='raise',n_jobs=1)
        results.append(dict(model=name,cv_average_precision=s['test_ap'].mean(),cv_ap_std=s['test_ap'].std(),cv_roc_auc=s['test_roc'].mean())); print(results[-1],flush=True)
    comp=pd.DataFrame(results).sort_values('cv_average_precision',ascending=False); comp.to_csv(out/'model_comparison.csv',index=False)
    name=comp.iloc[0].model; model=candidates[name]; model.fit(xtr,yt)
    threshold,table=tune_threshold(yv,model.predict_proba(xv)[:,1],fn_cost,fp_cost); table.to_csv(out/'validation_thresholds.csv',index=False)
    scores=model.predict_proba(xe)[:,1]; pred=(scores>=threshold).astype(int)
    metrics={'source':str(path),'demo':Path(path).name=='demo_creditcard.csv','cleaning':log,'fraud_count':int(y.sum()),'fraud_rate':float(y.mean()),'train':len(yt),'validation':len(yv),'test':len(ye),'test_fraud':int(ye.sum()),'selected_model':name,'fn_cost':fn_cost,'fp_cost':fp_cost,'default':evaluate(ye,scores,.5,fn_cost,fp_cost),'tuned':evaluate(ye,scores,threshold,fn_cost,fp_cost),'always_legitimate':cost_metrics(ye,np.zeros(len(ye)),fn_cost,fp_cost)}
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)); (out/'cleaning_log.json').write_text(json.dumps(log,indent=2))
    pd.DataFrame(classification_report(ye,pred,labels=[0,1],target_names=['Legitimate','Fraud'],output_dict=True,zero_division=0)).T.to_csv(out/'classification_report.csv')
    joblib.dump({'pipeline':model,'threshold':threshold,'demo':metrics['demo']},out/'fraud_model.joblib')
    prefix='Synthetic demo — ' if metrics['demo'] else ''
    def save(fig,title,file):
        fig.suptitle(prefix+title); fig.tight_layout(); fig.savefig(out/file,dpi=150,bbox_inches='tight'); plt.close(fig)
    fig,ax=plt.subplots(); ax.bar(['Legitimate','Fraud'],yt.value_counts().reindex([0,1])); ax.set_yscale('log'); ax.set_ylabel('Training count (log scale)'); save(fig,'Class distribution','01_class_distribution.png')
    fig,ax=plt.subplots(figsize=(9,4)); comp.set_index('model')[['cv_average_precision','cv_roc_auc']].plot.barh(ax=ax); ax.set_xlim(0,1); save(fig,'Five-fold CV comparison','02_model_comparison.png')
    fig,ax=plt.subplots(); fpr,tpr,_=roc_curve(ye,scores); ax.plot(fpr,tpr,label=f"ROC AUC = {metrics['tuned']['roc_auc']:.3f}"); ax.plot([0,1],[0,1],'--'); ax.set(xlabel='False positive rate',ylabel='True positive rate'); ax.legend(); save(fig,'Test ROC curve','03_roc_curve.png')
    fig,ax=plt.subplots(); p,r,_=precision_recall_curve(ye,scores); ax.plot(r,p,label=f"AP = {metrics['tuned']['average_precision']:.3f}"); ax.axhline(ye.mean(),ls='--',label='Fraud prevalence'); ax.set(xlabel='Recall',ylabel='Precision'); ax.legend(); save(fig,'Test precision-recall curve','04_pr_curve.png')
    fig,ax=plt.subplots(); ax.plot(table.threshold,table.cost); ax.axvline(threshold,ls='--',label=f'Selected: {threshold:.3f}'); ax.set(xlabel='Decision threshold',ylabel='Illustrative cost units'); ax.legend(); save(fig,'Validation threshold tuning','05_threshold_cost.png')
    fig,ax=plt.subplots(); ConfusionMatrixDisplay.from_predictions(ye,pred,display_labels=['Legitimate','Fraud'],labels=[0,1],ax=ax,colorbar=False); save(fig,'Test confusion matrix','06_confusion_matrix.png')
    fig,ax=plt.subplots(); ax.bar(['Always legitimate','Default 0.5','Tuned'],[metrics['always_legitimate']['cost'],metrics['default']['cost'],metrics['tuned']['cost']]); ax.set_ylabel('Illustrative cost units'); save(fig,'Test cost comparison','07_cost_comparison.png')
    (out/'insights.txt').write_text(f"Source: {path}\nSelected by training CV average precision: {name}\nTest AP: {metrics['tuned']['average_precision']:.4f}; ROC AUC: {metrics['tuned']['roc_auc']:.4f}.\nValidation threshold: {threshold:.6f}.\nTest costs (default/tuned): {metrics['default']['cost']}/{metrics['tuned']['cost']} illustrative units.\nScores are not calibrated probabilities. Random stratified splits cannot establish future-time performance.\n")
    print(json.dumps(metrics,indent=2)); return metrics

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--demo',action='store_true'); p.add_argument('--data',default='data/creditcard.csv'); p.add_argument('--fn-cost',type=float,default=25); p.add_argument('--fp-cost',type=float,default=1); a=p.parse_args()
    train('data/demo_creditcard.csv' if a.demo else a.data,'outputs/demo' if a.demo else 'outputs/real',a.fn_cost,a.fp_cost)
