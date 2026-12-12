import json
from pathlib import Path
import numpy as np
from model import generate, score, choose, bins
b=json.loads((Path(__file__).parent/'model_data.json').read_text())

def test_reproducibility():
    assert generate(100,42).equals(generate(100,42))

def test_probability_and_risk():
    routine=score(b,500,1,False,False,0,False)
    risky=score(b,85000,8,True,True,3,True)
    assert 0<routine[1]<risky[1]<1
    assert len(risky[2])==6

def test_expected_cost():
    for p in [0,.03,.5,1]:
        action,costs=choose(p,25000)
        assert costs[action]==min(costs.values())
    assert choose(0,25000)[0]=='Approve'
    assert choose(1,25000)[0]=='Block'

def test_bins():
    rows=bins(np.array([0,1,1]),np.array([.05,.95,1.]))
    assert sum(r['n'] for r in rows)==3
    assert all(0<=r['low']<=r['high']<=1 for r in rows)

def test_model_evaluation():
    assert b['counts']['train']+b['counts']['calibration']+b['counts']['test']==b['counts']['total']
    assert b['metrics']['Calibrated logistic']['brier'] < b['metrics']['Raw logistic']['brier']
    assert sum(b['decision_counts'].values())==b['counts']['test']
