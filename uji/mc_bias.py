import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pipeline"))
import numpy as np, pandas as pd, inti, sys
from joblib import Parallel, delayed
def rep(s, ekor):
    rng=np.random.default_rng(s); n=6000
    bulan=rng.integers(1,13,n); td=23.5+np.cos(2*np.pi*bulan/12)+rng.normal(0,1,n)
    z=np.exp(rng.normal(0,0.9,n)) if ekor=="lognormal" else (rng.pareto(5,n)+1)
    i=np.exp(1+np.log(1.07)*(td-23.5)+0.1*np.cos(2*np.pi*bulan/12))*z
    e=pd.DataFrame({'td':td,'bulan':bulan,'i':i})
    g=inti.analisis_gpd(e,24)
    return [inti.laju_qr(e,.9),inti.laju_qr(e,.95),inti.laju_qr(e,.99),100*(np.exp(g['b1'])-1),g['U5_d1']]
for ekor in ("lognormal","pareto"):
    r=np.array(Parallel(n_jobs=2)(delayed(rep)(s,ekor) for s in range(40)))
    print(ekor,'mean',np.round(r.mean(0),3),'sd',np.round(r.std(0),3))
