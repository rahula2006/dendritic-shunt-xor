"""Phase VIII: capture-volume comparison on common initial-condition boxes. usage: phase6_capture_volume.py [1|2] [--n=50]

Produces: data for Table 4 and Fig. 9 (capture volume)
Inputs:   capture_volume_part1.csv
Outputs:  capture_volume_part1.csv, capture_volume_results.csv, capture_volume_tests.csv; figures in results/figures/: fig_capture_volume
Run:      python scripts/phase6_capture_volume.py 1|2|3 [--n=50] [--box=A_original|B_moderate|C_wide]
"""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # repository root
sys.path.insert(0, str(ROOT / 'src'))
os.chdir(ROOT)                               # relative paths (data/, results/) resolve from the repository root
from common import *
from scipy.stats import fisher_exact
part=sys.argv[1] if len(sys.argv)>1 else '1'
NARG=[int(a.split('=')[1]) for a in sys.argv if a.startswith('--n=')]; n=NARG[0] if NARG else 50
BOX={'A_original':((1.0,1.5),(2.0,8.0)),'B_moderate':((0.5,2.5),(0.0,40.0)),'C_wide':((0.3,3.0),(0.0,80.0))}
ge_t,gs_t=m.get_btsp_targets()
if part=='1':
    rows=[]
    rng=np.random.default_rng(3)
    for bn,(ge_r,gs_r) in BOX.items():   # prior: fraction of the box that is ALREADY XOR before any learning
        k=sum(m.classify(m.Params(g_exc=rng.uniform(*ge_r),g_shunt_max=rng.uniform(*gs_r)))[0]=='XOR' for _ in range(1500))
        lo,hi=m.clopper_pearson(k,1500); rows.append(dict(box=bn,rule='no learning (prior XOR volume)',n=1500,success=k,rate=k/1500,cp_lo=lo,cp_hi=hi))
        for sg in [0.0,1.0]:
            ok=0
            for t in range(n*4):
                e0,s0=rng.uniform(*ge_r),rng.uniform(*gs_r); e1,s1,_=m.one_shot_btsp(e0,s0,ge_t,gs_t,sg,seed=int(rng.integers(1e9)))
                ok+=m.classify(m.Params(g_exc=e1,g_shunt_max=s1))[0]=='XOR'
            lo,hi=m.clopper_pearson(ok,n*4); rows.append(dict(box=bn,rule=f'BTSP-style one-shot sigma={sg}',n=n*4,success=ok,rate=ok/(n*4),cp_lo=lo,cp_hi=hi))
    pd.DataFrame(rows).to_csv(f'{R}/capture_volume_part1.csv',index=False); print(pd.DataFrame(rows).round(3).to_string())
BSEL=[a.split('=')[1] for a in sys.argv if a.startswith('--box=')]
if part=='2':
    rows=[]
    for bn,(ge_r,gs_r) in BOX.items():
        if BSEL and bn!=BSEL[0]: continue
        for bname,bounds in [('orig bounds',((0.9,1.6),(0.0,50.0))),('wide bounds',((0.3,3.0),(0.0,100.0)))]:
            ok=0
            for s in range(n):
                ge,gs,_,_,_=m.train_gradual(seed=7000+s,init=(ge_r,gs_r),bounds=bounds)
                ok+=m.classify(m.Params(g_exc=ge,g_shunt_max=gs))[0]=='XOR'
            lo,hi=m.clopper_pearson(ok,n); rows.append(dict(box=bn,rule=f'gradual error-driven ({bname})',n=n,success=ok,rate=ok/n,cp_lo=lo,cp_hi=hi)); print(rows[-1],flush=True)
    pd.DataFrame(rows).to_csv(f'{R}/capture_volume_part2_{BSEL[0] if BSEL else "all"}.csv',index=False)
if part=='3':
    import glob; rows=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{R}/capture_volume_part2_*_*.csv'))]); rows=rows.to_dict('records')
    p1=pd.read_csv(f'{R}/capture_volume_part1.csv'); C=pd.concat([p1,pd.DataFrame(rows)])
    C.to_csv(f'{R}/capture_volume_results.csv',index=False)
    # pairwise exact tests where not degenerate (both all-success -> test undefined, reported as such)
    out=[]
    for bn in BOX:
        sub=C[C.box==bn]; g=sub[sub.rule.str.startswith('gradual')]; b=sub[sub.rule.str.contains('sigma=0.0')].iloc[0]
        for _,r in g.iterrows():
            tab=[[int(r.success),int(r.n-r.success)],[int(b.success),int(b.n-b.success)]]
            deg=(r.success==r.n and b.success==b.n)
            out.append(dict(box=bn,rule_a=r.rule,rule_b=b.rule,rate_a=r.rate,rate_b=b.rate,fisher_p=np.nan if deg else fisher_exact(tab)[1],note='degenerate: both 100%, no test defined' if deg else 'Fisher exact'))
    pd.DataFrame(out).to_csv(f'{R}/capture_volume_tests.csv',index=False); print(pd.DataFrame(out).round(4).to_string())
    fig,ax=plt.subplots(figsize=(8,3.5)); piv=C.pivot_table(index='box',columns='rule',values='rate'); (piv*100).plot.bar(ax=ax); ax.set_ylabel('% reaching XOR'); ax.legend(fontsize=6); savefig('fig_capture_volume')
logline(f'Phase6 part {part} done (n={n})')
