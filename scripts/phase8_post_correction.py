"""Phase X: repeat robustness / learning / jitter / controls in the Allen-corrected regime (median E_L, tau, V_th). usage: [--quick]

Produces: data for Fig. 14 and Table 9 (corrected regime)
Inputs:   data/allen_human_ephys_features.csv
Outputs:  post_correction_sweep.csv, post_correction_architecture_controls.csv, post_correction_jitter.csv, post_correction_gradual.csv, post_correction_coincidence_window.csv, post_correction_heterogeneity.csv
Run:      python scripts/phase8_post_correction.py [--quick]
"""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # repository root
sys.path.insert(0, str(ROOT / 'src'))
os.chdir(ROOT)                               # relative paths (data/, results/) resolve from the repository root
from common import *
import sys
quick='--quick' in sys.argv
a=pd.read_csv('data/allen_human_ephys_features.csv'); E,t,V=a.vrest.median(),a.tau.median(),a.threshold_v_long_square.median()
th=m.derived_v_shunt_th(15.0,E)
base=m.allen_params(E,t,V,g_exc=15.0,g_c=12.0,g_shunt_max=60.0,v_shunt_th=th,T=200.0)
logline(f'Phase8 base: E_L={E:.2f}, tau={t:.2f}, V_th={V:.2f}, derived v_shunt_th={th:.2f}; truth table={m.truth_table(base)}')
# (a) conductance sweep
nS,nC=(11,9) if quick else (26,16); gsv=np.linspace(0,150,nS); gcv=np.linspace(3,30,nC); rows=[]
for gc in gcv:
    for gs in gsv: rows.append(dict(g_c=gc,g_shunt_max=gs,function=m.classify(base.with_(g_c=gc,g_shunt_max=gs))[0]))
S=pd.DataFrame(rows); S.to_csv(f'{R}/post_correction_sweep.csv',index=False); logline(f'Post-correction sweep (g_exc=15, g_shunt_max 0-150, g_c 3-30): XOR fraction {(S.function=="XOR").mean():.2%} of {len(S)}')
# (b) architecture controls (corrected regime)
rng=np.random.default_rng(5); N=60 if quick else 400; rows=[]
smp=[dict(g_exc=rng.uniform(5,40),g_shunt_max=rng.uniform(10,150),g_c=rng.uniform(5,40),v_shunt_th=rng.uniform(-20,70),v_shunt_slope=rng.uniform(1,10)) for _ in range(N)]
for arch,site in [('structural','soma'),('lumped','soma'),('product','soma'),('noshunt','soma'),('structural','dendrite')]:
    c=sum(m.classify(base.with_(**s_),arch=arch,shunt_site=site)[0]=='XOR' for s_ in smp); lo,hi=m.clopper_pearson(c,N)
    rows.append(dict(arch=arch,shunt_site=site,n=N,xor=c,rate=c/N,cp_lo=lo,cp_hi=hi))
pd.DataFrame(rows).to_csv(f'{R}/post_correction_architecture_controls.csv',index=False); print(pd.DataFrame(rows).round(3).to_string())
# (c) BTSP-style + jitter in corrected regime (targets re-solved by bisection on the corrected model; wide search ranges)
kw=dict(g_c=12.0,base=base,ge_range=(1.0,60.0),gs_range=(1.0,300.0),g_shunt_probe=60.0)
ge_t,gs_t=m.get_btsp_targets(**kw); logline(f'Post-correction BTSP targets: g_exc={ge_t:.3f}, g_shunt_max={gs_t:.2f}, classifies as {m.classify(base.with_(g_exc=ge_t,g_shunt_max=gs_t))[0]}')
n=40 if quick else 300; rows=[]
for sg in [0,0.5,1,1.5,2,3]:
    r=np.random.default_rng(int(sg*10)+77); ok=0
    for _ in range(n):
        e0,s0=r.uniform(9,21),r.uniform(0,40); e1,s1,k=m.one_shot_btsp(e0,s0,ge_t,gs_t,sg,seed=int(r.integers(1e9)))
        ok+=m.classify(base.with_(g_exc=e1,g_shunt_max=s1))[0]=='XOR'
    lo,hi=m.clopper_pearson(ok,n); rows.append(dict(sigma=sg,n=n,rate=ok/n,cp_lo=lo,cp_hi=hi))
pd.DataFrame(rows).to_csv(f'{R}/post_correction_jitter.csv',index=False); print(pd.DataFrame(rows).round(3).to_string())
# (d) gradual rule in corrected regime. NOTE: bounds, step sizes, init and readout reference are hand re-scaled here -> this is a MODIFIED rule, reported as such
ns=3 if quick else 10; rows=[]
for s in range(ns):
    ge,gs,L,_,_=m.train_gradual(seed=s,g_c=12.0,base=base,init=((9,21),(5,25)),bounds=((5,30),(0,200)),steps=(0.5,6.0),v_ref=V,n_epochs=150)
    rows.append(dict(seed=s,g_exc=ge,g_shunt_max=gs,final_loss=L[-1],function=m.classify(base.with_(g_exc=ge,g_shunt_max=gs))[0],at_bound=int(ge in (5,30) or gs in (0,200))))
G=pd.DataFrame(rows); G.to_csv(f'{R}/post_correction_gradual.csv',index=False); print(G.round(3).to_string())
# (e) millisecond coincidence window in corrected regime
rows=[]
for d in [0,1,2,4,6,8,10,15,20,30]:
    r=m.simulate(1,1,base,onset2=d); rows.append(dict(delay_ms=d,spikes_for_11=r['n_spikes']))
pd.DataFrame(rows).to_csv(f'{R}/post_correction_coincidence_window.csv',index=False); print(pd.DataFrame(rows).T.to_string())
# (f) heterogeneity (relative SD of g_exc,g_c,g_shunt_max, V_th, th) at corrected regime
rows=[]; r=np.random.default_rng(9); nm=40 if quick else 300
for cv in [0.01,0.02,0.05,0.10]:
    ok=sum(m.classify(base.with_(g_exc=15*r.normal(1,cv),g_c=12*r.normal(1,cv),g_shunt_max=60*r.normal(1,cv),V_th=V+r.normal(0,cv*10),v_shunt_th=th+r.normal(0,cv*10)),ge2_scale=r.normal(1,cv))[0]=='XOR' for _ in range(nm))
    lo,hi=m.clopper_pearson(ok,nm); rows.append(dict(cv=cv,n=nm,rate=ok/nm,cp_lo=lo,cp_hi=hi))
pd.DataFrame(rows).to_csv(f'{R}/post_correction_heterogeneity.csv',index=False); print(pd.DataFrame(rows).round(3).to_string())
logline('Phase8 done')
