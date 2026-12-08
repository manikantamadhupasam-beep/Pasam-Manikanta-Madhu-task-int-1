import unittest,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from pipeline import FEATURES,clean_data,FraudFeatures,cost_metrics,tune_threshold
from train import models
from predict import predict

class TestProject(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.raw=pd.read_csv('data/demo_creditcard.csv')
    def test_clean(self):
        df,log=clean_data(self.raw); self.assertEqual(len(df),10000); self.assertEqual(log['duplicates'],5); self.assertEqual(log['invalid'],1)
    def test_missing_column(self):
        with self.assertRaises(ValueError): clean_data(self.raw.drop(columns='Amount'))
    def test_invalid_labels(self):
        with self.assertRaises(ValueError): clean_data(self.raw.assign(Class=2))
    def test_features(self):
        x=FraudFeatures().fit_transform(self.raw.iloc[:2]); self.assertEqual(x.shape,(2,31)); np.testing.assert_allclose(x.LogAmount,np.log1p(self.raw.Amount.iloc[:2]))
    def test_invalid_feature(self):
        with self.assertRaises(ValueError): FraudFeatures().fit_transform(self.raw.iloc[:1].assign(Amount=-1))
    def test_cost(self): self.assertEqual(cost_metrics([0,0,1,1],[0,1,0,1])['cost'],26)
    def test_threshold(self):
        y=np.array([0,0,1,1]); s=np.array([.1,.4,.6,.8]); t,table=tune_threshold(y,s); self.assertEqual(t,.6); self.assertEqual(table.cost.min(),0)
    def test_threshold_ties(self):
        y=np.array([0,1,0,1]); s=np.array([.8,.8,.3,.3]); t,table=tune_threshold(y,s); self.assertEqual(cost_metrics(y,s>=t)['cost'],table.cost.min())
    def test_invalid_cost(self):
        with self.assertRaises(ValueError): tune_threshold([0,1],[.2,.7],-1,1)
    def test_samplers(self):
        m=models(); self.assertEqual(type(m['SMOTE logistic regression'].named_steps['resample']).__name__,'SMOTE'); self.assertEqual(type(m['Undersampled random forest'].named_steps['resample']).__name__,'RandomUnderSampler')
    def test_saved_prediction(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); self.raw.iloc[:5][FEATURES].to_csv(p/'input.csv',index=False)
            r=predict('outputs/demo/fraud_model.joblib',p/'input.csv',p/'result.csv'); self.assertEqual(len(r),5); self.assertTrue(r.demo_model.all()); self.assertTrue(r.fraud_score.between(0,1).all())
    def test_invalid_prediction(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); pd.DataFrame({'Amount':[10]}).to_csv(p/'input.csv',index=False)
            with self.assertRaises(ValueError): predict('outputs/demo/fraud_model.joblib',p/'input.csv',p/'result.csv')
if __name__=='__main__': unittest.main()
