"""Generate fictional transactions for software testing only."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

def main():
    rng=np.random.default_rng(42)
    x,y=make_classification(n_samples=10000,n_features=28,n_informative=8,n_redundant=6,weights=[.98,.02],flip_y=0,class_sep=1.3,random_state=42)
    df=pd.DataFrame(x,columns=[f'V{i}' for i in range(1,29)])
    df['Time']=rng.uniform(0,172800,len(df)); df['Amount']=rng.lognormal(3.6+.25*y,1.1); df['Class']=y
    df=pd.concat([df,df.iloc[:5]],ignore_index=True); df.loc[len(df)]=df.iloc[0]; df.loc[len(df)-1,'Amount']=-1
    Path('data').mkdir(exist_ok=True); df.to_csv('data/demo_creditcard.csv',index=False)
if __name__=='__main__': main()
