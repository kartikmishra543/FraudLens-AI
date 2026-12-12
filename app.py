import json
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from model import score, choose, LABELS

st.set_page_config(page_title='FraudLens AI',page_icon='🛡️',layout='wide')
b=json.loads((Path(__file__).parent/'model_data.json').read_text())
st.title('FraudLens AI | Payment risk laboratory')
st.caption('Stanford PAI project prototype • Synthetic data • Educational use only')
with st.sidebar:
    st.header('Transaction simulator')
    amount=st.number_input('Amount (₹)',50,200000,25000,step=100)
    recent=st.slider('Payments in last hour',0,20,3)
    failed=st.slider('Failed attempts',0,10,1)
    new=st.checkbox('New device',True); location=st.checkbox('Location mismatch',False); night=st.checkbox('Late-night payment',False)
    st.header('Illustrative decision costs')
    fee=st.number_input('Review fee (₹)',0,5000,100); miss=st.slider('Fraud missed after review (%)',0,100,10)/100
    block=st.number_input('Fixed false-block cost (₹)',0,5000,50); fraction=st.slider('Variable false-block cost (%)',0,100,2)/100
raw,p,contrib=score(b,amount,recent,new,location,failed,night)
action,cost=choose(p,amount,fee,miss,block,fraction)
a,c,d,e=st.columns(4); a.metric('Raw fraud score',f'{raw:.1%}'); c.metric('Calibrated fraud chance',f'{p:.1%}'); d.metric('Expected loss if approved',f'₹{p*amount:,.2f}'); e.metric('Lowest-cost action',action)
st.info('Actions minimize expected cost under your assumptions, not real banking policies.')
t1,t2,t3=st.tabs(['Risk explanation','Calibration & evaluation','Probability concepts'])
with t1:
    left,right=st.columns(2)
    left.subheader('Expected decision cost'); left.bar_chart(pd.Series(cost,name='₹'))
    right.subheader('Feature contributions to raw log-odds'); right.bar_chart(pd.Series(contrib,index=LABELS,name='Log-odds'))
    st.caption('Contributions are relative to mean standardized features; they are not causal effects or individual probabilities.')
with t2:
    st.write(f"{b['counts']['total']:,} synthetic transactions; {b['counts']['train']:,} training, {b['counts']['calibration']:,} calibration, {b['counts']['test']:,} held-out test.")
    fig=go.Figure(); fig.add_scatter(x=[0,1],y=[0,1],mode='lines',name='Perfect calibration',line=dict(dash='dash'))
    for name in ['Raw logistic','Calibrated logistic','Neural network']:
        rows=b['metrics'][name]['bins']; fig.add_scatter(x=[r['mean'] for r in rows],y=[r['actual'] for r in rows],mode='lines+markers',name=name,error_y=dict(type='data',symmetric=False,array=[r['high']-r['actual'] for r in rows],arrayminus=[r['actual']-r['low'] for r in rows]),text=[f"n={r['n']}" for r in rows])
    fig.update_layout(xaxis_title='Mean predicted chance',yaxis_title='Observed fraud frequency',xaxis_range=[0,1],yaxis_range=[0,1]); st.plotly_chart(fig,use_container_width=True)
    st.dataframe(pd.DataFrame({k:{m:v[m] for m in ['auc','ap','brier','logloss']} for k,v in b['metrics'].items()}).T)
    st.caption('Lower Brier/log loss is better; higher ROC-AUC/AP is better. Error bars: 95% Wilson intervals for observed frequencies.')
with t3:
    st.markdown('''- Conditional probability: estimate P(fraud | transaction features).
- Bernoulli random variable: fraud is 0 or 1.
- Logistic regression: sigmoid of weighted features; training minimizes regularized weighted negative log likelihood.
- Calibration: fit a second sigmoid using a separate calibration set.
- Expected value: approval loss = probability × amount.
- Risk decision: choose the action with the smallest expected cost.
- Neural networks: compare a small multilayer perceptron against logistic regression.''')
    st.latex(r'P(F\mid E)=\frac{P(E\mid F)P(F)}{P(E)}')
    prior=st.slider('Bayes example: prior fraud (%)',1,50,5)/100; sensitivity=st.slider('P(alert | fraud) (%)',1,100,80)/100; false=st.slider('P(alert | genuine) (%)',1,100,10)/100
    st.metric('Posterior fraud probability given alert',f'{prior*sensitivity/(prior*sensitivity+(1-prior)*false):.1%}')
    st.caption('Separate educational Bayes calculator; its values are not inputs to the trained model.')
