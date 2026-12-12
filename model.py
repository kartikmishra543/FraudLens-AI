"""Reproducible synthetic fraud experiment; no real payment data."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss, average_precision_score

ROOT=Path(__file__).resolve().parent
FEATURES=['log_amount','recent_payments','new_device','location_mismatch','failed_attempts','night']
LABELS=['Transaction amount (log)','Payments in last hour','New device','Location mismatch','Failed attempts','Late-night payment']

def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-500,500)))

def logit(p):
    p=np.clip(p,1e-9,1-1e-9); return np.log(p/(1-p))

def generate(n=18000,seed=42):
    r=np.random.default_rng(seed)
    amount=np.clip(r.lognormal(7.7,1.35,n),50,200000).round(2)
    recent=np.minimum(r.poisson(2,n),20); new=r.binomial(1,.19,n); location=r.binomial(1,.10,n)
    failed=np.minimum(r.poisson(.5,n),10); night=r.binomial(1,.24,n)
    z=-5.3+.46*np.log(amount/1000)+.32*recent+1.05*new+1.45*location+.65*failed+.53*night+.8*new*location
    y=r.binomial(1,sigmoid(z))
    return pd.DataFrame(dict(amount=amount,log_amount=np.log1p(amount),recent_payments=recent,new_device=new,location_mismatch=location,failed_attempts=failed,night=night,fraud=y))

def bins(y,p):
    rows=[]
    for i in range(10):
        lo=i/10; hi=(i+1)/10; sel=(p>=lo)&((p<hi) if i<9 else (p<=hi)); n=int(sel.sum())
        if not n: continue
        freq=float(y[sel].mean()); z=1.96; den=1+z*z/n; center=(freq+z*z/(2*n))/den; margin=z*np.sqrt(freq*(1-freq)/n+z*z/(4*n*n))/den
        rows.append(dict(mean=float(p[sel].mean()),actual=freq,n=n,low=max(0,float(center-margin)),high=min(1,float(center+margin))))
    return rows

def metrics(y,p):
    return dict(auc=float(roc_auc_score(y,p)),ap=float(average_precision_score(y,p)),brier=float(brier_score_loss(y,p)),logloss=float(log_loss(y,p)),bins=bins(y,p))

def choose(p,amount,review_fee=100,miss_rate=.10,block_fee=50,block_fraction=.02):
    costs={'Approve':p*amount,'Manual review':review_fee+miss_rate*p*amount,'Block':(1-p)*(block_fee+block_fraction*amount)}
    return min(costs,key=costs.get),costs

def score(bundle,amount,recent,new,location,failed,night):
    x=np.array([np.log1p(amount),recent,new,location,failed,night]); x=(x-np.array(bundle['mean']))/np.array(bundle['scale'])
    contributions=x*np.array(bundle['weights']); z=float(bundle['intercept']+contributions.sum()); raw=float(sigmoid(z)); cal=float(sigmoid(bundle['cal_intercept']+bundle['cal_slope']*z))
    return raw,cal,contributions.tolist()

def train():
    df=generate(); df.to_csv(ROOT/'synthetic_transactions.csv',index=False)
    train,rest=train_test_split(df,test_size=.4,random_state=42,stratify=df.fraud)
    calibration,test=train_test_split(rest,test_size=.5,random_state=42,stratify=rest.fraud)
    scaler=StandardScaler().fit(train[FEATURES]); X=lambda d:scaler.transform(d[FEATURES]); y=test.fraud.to_numpy()
    # Weighted training deliberately demonstrates why a raw classification score may not be a real probability.
    lr=LogisticRegression(class_weight='balanced',max_iter=500).fit(X(train),train.fraud)
    calibrator=LogisticRegression(C=1e6,max_iter=500).fit(lr.decision_function(X(calibration)).reshape(-1,1),calibration.fraud)
    z=lr.decision_function(X(test)); raw=lr.predict_proba(X(test))[:,1]; cal=calibrator.predict_proba(z.reshape(-1,1))[:,1]
    nn=MLPClassifier(hidden_layer_sizes=(16,8),max_iter=250,early_stopping=False,random_state=42).fit(X(train),train.fraud)
    neural=nn.predict_proba(X(test))[:,1]
    decisions=[choose(p,a)[0] for p,a in zip(cal,test.amount)]
    bundle=dict(mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),weights=lr.coef_[0].tolist(),intercept=float(lr.intercept_[0]),cal_slope=float(calibrator.coef_[0,0]),cal_intercept=float(calibrator.intercept_[0]),counts=dict(total=len(df),train=len(train),calibration=len(calibration),test=len(test),fraud=int(df.fraud.sum()),test_fraud=int(y.sum())),metrics={'Raw logistic':metrics(y,raw),'Calibrated logistic':metrics(y,cal),'Neural network':metrics(y,neural)},decision_counts={a:decisions.count(a) for a in ['Approve','Manual review','Block']})
    (ROOT/'model_data.json').write_text(json.dumps(bundle,indent=2)); print(json.dumps({k:{m:round(v[m],4) for m in ('auc','ap','brier','logloss')} for k,v in bundle['metrics'].items()},indent=2)); return bundle

if __name__=='__main__': train()
