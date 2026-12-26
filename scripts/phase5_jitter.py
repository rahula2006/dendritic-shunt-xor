"""Phase VII: timing jitter. part A: BTSP plateau-timing jitter (1000 trials/level, CIs, margin dependence).
part B: millisecond input-asynchrony / jitter tests applied to BOTH learned configurations (equal conditions).

Produces: data for Fig. 5 (coincidence window, onset jitter) and Fig. 8 (one-shot rule under timing jitter)
Inputs:   see the script
Outputs:  jitter_results.csv, jitter_margin_dependence.csv, coincidence_window.csv, input_onset_jitter_equal_conditions.csv; figures in results/figures/: fig_jitter_btsp, fig_millisecond_coincidence_jitter
Run:      python scripts/phase5_jitter.py A|B [--quick]
"""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # repository root
sys.path.insert(0, str(ROOT / 'src'))
os.chdir(ROOT)                               # relative paths (data/, results/) resolve from the repository root
from common import *
part=sys.argv[1] if len(sys.argv)>1 else 'A'; quick='--quick' in sys.argv
if part=='A':
    n=150 if quick else 1000; sig=np.linspace(0,3,13); rows=[]
    ge_t,gs_t=m.get_btsp_targets()
    for sg in sig:
        rng=np.random.default_rng(100+int(sg*100)); ok=0
        for t in range(n):
            e0,s0=rng.uniform(0.9,1.6),rng.uniform(0,10); e1,s1,k=m.one_shot_btsp(e0,s0,ge_t,gs_t,sg,seed=int(rng.integers(1e9)))
            ok+=m.classify(m.Params(g_exc=e1,g_shunt_max=s1))[0]=='XOR'
        lo,hi=m.clopper_pearson(ok,n); wl,wh=m.wilson(ok,n); p=ok/n
        rows.append(dict(sigma=sg,n=n,success=ok,rate=p,cp_lo=lo,cp_hi=hi,wilson_lo=wl,wilson_hi=wh,wald_halfwidth=1.96*np.sqrt(p*(1-p)/n)))
    J=pd.DataFrame(rows); J.to_csv(f'{R}/jitter_results.csv',index=False); print(J.round(4).to_string())
    # margin dependence (is the sigma curve a property of BTSP or of the hand-set 1.6 margin?)
    rows=[]
    for gm in [1.1,1.6,2.5]:
        ge_m,gs_m=m.get_btsp_targets(gs_margin=gm)
        for sg in [0,0.5,1,1.5,2,3]:
            rng=np.random.default_rng(900+int(sg*10)); ok=0; nn=n//3 if not quick else 60
            for t in range(nn):
                e0,s0=rng.uniform(0.9,1.6),rng.uniform(0,10); e1,s1,k=m.one_shot_btsp(e0,s0,ge_m,gs_m,sg,seed=int(rng.integers(1e9)))
                ok+=m.classify(m.Params(g_exc=e1,g_shunt_max=s1))[0]=='XOR'
            rows.append(dict(gs_margin=gm,sigma=sg,n=nn,rate=ok/nn))
    M=pd.DataFrame(rows); M.to_csv(f'{R}/jitter_margin_dependence.csv',index=False); print(M.pivot(index='sigma',columns='gs_margin',values='rate'))
    fig,ax=plt.subplots(1,2,figsize=(9,3.5))
    ax[0].errorbar(J.sigma,J.rate*100,yerr=[(J.rate-J.cp_lo)*100,(J.cp_hi-J.rate)*100],marker='o',capsize=2); ax[0].set_xlabel('timing jitter sigma (kernel time units)'); ax[0].set_ylabel('one-shot XOR success (%)'); ax[0].set_title(f'n={n}/level, Clopper-Pearson 95% CI',fontsize=8)
    for gm,g in M.groupby('gs_margin'): ax[1].plot(g.sigma,g.rate*100,marker='o',label=f'target margin x{gm}')
    ax[1].legend(fontsize=7); ax[1].set_xlabel('sigma'); ax[1].set_ylabel('success (%)'); savefig('fig_jitter_btsp')
if part=='B':
    cfgs={'default (g_exc=1.3, gs=40, gc=3.7)':m.Params(),'gradual-rule final (1.6, 50)':m.Params(g_exc=1.6,g_shunt_max=50.0),'BTSP target (1.2873, 35.2)':m.Params(g_exc=1.2873,g_shunt_max=35.2)}
    rows=[]
    for nm,p in cfgs.items():
        for d in [0,0.5,1,2,3,4,6,8,10,15,20,-1,-2,-4,-8]:
            # delay of one input relative to the other: input 2 starts d ms later (d>0) or input 1 starts |d| later (d<0); only (1,1) pattern is affected
            r11=m.simulate(1,1,p,onset1=max(0,-d),onset2=max(0,d)); rows.append(dict(config=nm,delay_ms=d,spikes_for_11=r11['n_spikes'],xor_ok=int(r11['n_spikes']==0)))
    A=pd.DataFrame(rows); A.to_csv(f'{R}/coincidence_window.csv',index=False)
    print(A.pivot(index='delay_ms',columns='config',values='spikes_for_11'))
    # gaussian onset jitter (sd in ms) on both inputs, all patterns, 200 trials each: SAME test for both learned configs
    n=60 if quick else 300; rows=[]
    for nm,p in cfgs.items():
        for sd in [0,0.25,0.5,1,2,3,5]:
            rng=np.random.default_rng(5+int(sd*100)); ok=0
            for _ in range(n):
                o1,o2=(abs(rng.normal(0,sd)),abs(rng.normal(0,sd))) if sd>0 else (0.0,0.0)
                good=True
                for x1,x2 in m.PATTERNS:
                    c=m.simulate(x1,x2,p,onset1=o1,onset2=o2)['n_spikes']>0
                    good&=(c==(x1!=x2))
                ok+=good
            lo,hi=m.clopper_pearson(ok,n); rows.append(dict(config=nm,onset_sd_ms=sd,n=n,rate=ok/n,cp_lo=lo,cp_hi=hi))
    B=pd.DataFrame(rows); B.to_csv(f'{R}/input_onset_jitter_equal_conditions.csv',index=False); print(B.pivot(index='onset_sd_ms',columns='config',values='rate'))
    fig,ax=plt.subplots(1,2,figsize=(9,3.5))
    for nm,g in A.groupby('config',sort=False): ax[0].plot(g.sort_values('delay_ms').delay_ms,g.sort_values('delay_ms').spikes_for_11,marker='o',label=nm,ms=3)
    ax[0].set_xlabel('onset delay between inputs (ms)'); ax[0].set_ylabel('spikes in (1,1) case (should be 0)'); ax[0].legend(fontsize=6)
    for nm,g in B.groupby('config',sort=False): ax[1].plot(g.onset_sd_ms,g.rate*100,marker='o',label=nm)
    ax[1].set_xlabel('input onset jitter SD (ms)'); ax[1].set_ylabel('full XOR table correct (%)'); savefig('fig_millisecond_coincidence_jitter')
logline(f'Phase5{part} done')
