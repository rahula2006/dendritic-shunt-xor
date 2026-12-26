"""Phase VI: learning rules. usage: python phase4_learning_rules.py [A|B|C|D] [--quick]

Produces: data for Table 6 and Sections 3.5 and 3.6 (gradual rule, target ablation, one-shot targets)
Inputs:   see the script
Outputs:  learning_gradual_default_seeds.csv, learning_gradual_sensitivity.csv, learning_gradual_sensitivity_summary.csv, learning_gradual_target_ablation.csv, learning_btsp_sigma0.csv, learning_btsp_target_ablation.csv, learning_btsp_margin_targets.csv
Run:      python scripts/phase4_learning_rules.py A|B|C|D [--quick] [--n=20]
"""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # repository root
sys.path.insert(0, str(ROOT / 'src'))
os.chdir(ROOT)                               # relative paths (data/, results/) resolve from the repository root
from common import *
part=sys.argv[1] if len(sys.argv)>1 else 'A'; quick='--quick' in sys.argv
NARG=[int(a.split('=')[1]) for a in sys.argv if a.startswith('--n=')]
def run_gradual(seeds,eval_every=False,**kw):
    rows=[]
    for s in seeds:
        ge,gs,L,geh,gsh=m.train_gradual(seed=s,**kw)
        nm,out=m.classify(m.Params(g_exc=ge,g_shunt_max=gs,g_c=kw.get('g_c',3.7)))
        # first epoch from which the (g_exc,g_shunt) trajectory classifies as XOR and stays so (checked every 5 epochs)
        conv=np.nan
        if eval_every:
            ok=[m.classify(m.Params(g_exc=geh[e],g_shunt_max=gsh[e]))[0]=='XOR' for e in range(0,len(geh),5)]
            for i in range(len(ok)):
                if all(ok[i:]): conv=i*5; break
        rows.append(dict(seed=s,g_exc=ge,g_shunt_max=gs,final_loss=L[-1],loss_min=L.min(),loss_last_rise=float(L[-1]-L.min()),function=nm,xor=int(nm=='XOR'),
                         g_exc_at_bound=int(ge in (kw.get('bounds',((0.9,1.6),(0,50)))[0])),g_sh_at_bound=int(gs in (kw.get('bounds',((0.9,1.6),(0,50)))[1])),converge_epoch=conv))
    return pd.DataFrame(rows)
if part=='A':   # default rule, independent seeds (original used seeds 0-9)
    n=20 if quick else 100
    d=run_gradual(range(1000,1000+n),eval_every=True); d['condition']='default'; d.to_csv(f'{R}/learning_gradual_default_seeds.csv',index=False)
    k=int(d.xor.sum()); lo,hi=m.clopper_pearson(k,n); logline(f'Gradual default, {n} NEW seeds: {k}/{n} XOR (CP95 {lo:.3f}-{hi:.3f}); final g_exc at upper bound 1.6 in {int((d.g_exc==1.6).sum())}, g_shunt at 50 in {int((d.g_shunt_max==50).sum())}; median conv epoch {d.converge_epoch.median()}')
    print(d[['g_exc','g_shunt_max','final_loss']].describe().round(3))
if part=='B':   # learning-rate and bound/initialisation sensitivity
    n=NARG[0] if NARG else (8 if quick else 20); rows=[]
    for eta in [0.05,0.1,0.3,0.6,1.2,2.4]:
        d=run_gradual(range(2000,2000+n),eta=eta); d['condition']=f'eta={eta}'; rows.append(d)
    for name,kw in [('wide_bounds g_exc[0.3,3] g_sh[0,100]',dict(bounds=((0.3,3.0),(0.0,100.0)))),
                    ('wide_init g_exc[0.5,2.5] g_sh[0,40]',dict(init=((0.5,2.5),(0.0,40.0)))),
                    ('wide_both',dict(bounds=((0.3,3.0),(0.0,100.0)),init=((0.5,2.5),(0.0,40.0)))),
                    ('150ep->50ep',dict(n_epochs=50)),('150ep->300ep',dict(n_epochs=300))]:
        d=run_gradual(range(3000,3000+n),**kw); d['condition']=name; rows.append(d)
    D=pd.concat(rows); D.to_csv(f'{R}/learning_gradual_sensitivity.csv',index=False)
    S=D.groupby('condition',sort=False).agg(n=('xor','size'),xor=('xor','sum'),g_exc_med=('g_exc','median'),g_sh_med=('g_shunt_max','median'),at_bound_exc=('g_exc_at_bound','sum'),at_bound_sh=('g_sh_at_bound','sum')).reset_index()
    S['rate']=S.xor/S.n; S.to_csv(f'{R}/learning_gradual_sensitivity_summary.csv',index=False); print(S.to_string())
if part=='C':   # supervised-ness test: same rule, wrong targets (OR) and no-supervision (target = 0 everywhere)
    n=NARG[0] if NARG else (8 if quick else 20); rows=[]
    for name,tg in [('XOR targets',{(0,0):0,(1,0):1,(0,1):1,(1,1):0}),('OR targets',{(0,0):0,(1,0):1,(0,1):1,(1,1):1}),('AND targets',{(0,0):0,(1,0):0,(0,1):0,(1,1):1}),('all-zero targets',{(0,0):0,(1,0):0,(0,1):0,(1,1):0})]:
        d=run_gradual(range(4000,4000+n),targets=tg); d['condition']=name; rows.append(d)
    D=pd.concat(rows); D.to_csv(f'{R}/learning_gradual_target_ablation.csv',index=False)
    print(D.groupby('condition',sort=False).function.value_counts().unstack(fill_value=0))
if part=='D':   # BTSP-style
    n=300 if quick else 1000
    ge_t,gs_t=m.get_btsp_targets(); logline(f'BTSP targets (bisection on spiking model): g_exc={ge_t:.4f}, g_shunt_max={gs_t:.3f}')
    rng=np.random.default_rng(11); rows=[]
    for t in range(n):
        e0,s0=rng.uniform(0.9,1.6),rng.uniform(0,10); e1,s1,k=m.one_shot_btsp(e0,s0,ge_t,gs_t,0.0,seed=t)
        rows.append(dict(trial=t,ge0=e0,gs0=s0,k=k,ge1=e1,gs1=s1,function=m.classify(m.Params(g_exc=e1,g_shunt_max=s1))[0]))
    d=pd.DataFrame(rows); d.to_csv(f'{R}/learning_btsp_sigma0.csv',index=False); k=int((d.function=='XOR').sum()); lo,hi=m.clopper_pearson(k,n)
    logline(f'BTSP sigma=0, random init box g_exc[0.9,1.6] g_sh[0,10]: {k}/{n} XOR (CP95 {lo:.4f}-{hi:.4f}); post-update conductances identical to target in {int((abs(d.ge1-ge_t)<1e-9).sum())}/{n} (=> independent of init, by construction k=1)')
    # target dependence: use targets solved for OR / wrong region
    rows=[]
    for name,(ge2,gs2) in {'XOR target (as submitted)':(ge_t,gs_t),'target g_shunt=5 (below XOR region)':(ge_t,5.0),'target g_exc=0.9 (below firing threshold)':(0.9,gs_t)}.items():
        f=m.classify(m.Params(g_exc=ge2,g_shunt_max=gs2))[0]; rows.append(dict(target=name,ge=ge2,gs=gs2,function_after_perfect_one_shot=f))
    pd.DataFrame(rows).to_csv(f'{R}/learning_btsp_target_ablation.csv',index=False); print(pd.DataFrame(rows).to_string())
    # margin dependence of target
    rows=[]
    for gm in [1.05,1.1,1.2,1.4,1.6,2.0,2.5]:
        g_e,g_s=m.get_btsp_targets(gs_margin=gm); rows.append(dict(gs_margin=gm,g_exc_t=g_e,g_sh_t=g_s,function=m.classify(m.Params(g_exc=g_e,g_shunt_max=g_s))[0]))
    pd.DataFrame(rows).to_csv(f'{R}/learning_btsp_margin_targets.csv',index=False); print(pd.DataFrame(rows).to_string())
