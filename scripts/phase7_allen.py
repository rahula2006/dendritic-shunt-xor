"""Phase IX: Allen audit, naive substitution, analytic threshold check, per-neuron corrected-model test. usage: phase7_allen.py [A|B|C]

Produces: data for Fig. 10 and Fig. 11, Table 8 (Allen audit, substitution, per-neuron test)
Inputs:   data/allen_human_ephys_features.csv
Outputs:  allen_audit.csv, allen_parameter_summary.csv, allen_median_diagnosis.csv, gate_window_g_exc_range_real_EL.csv, corrected_model_results.csv; figures in results/figures/: fig_allen_distributions, fig_per_neuron_corrected_model
Run:      python scripts/phase7_allen.py A|B|C
"""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # repository root
sys.path.insert(0, str(ROOT / 'src'))
os.chdir(ROOT)                               # relative paths (data/, results/) resolve from the repository root
from common import *
part=sys.argv[1] if len(sys.argv)>1 else 'A'
A=pd.read_csv('data/allen_human_ephys_features.csv'); K={'vrest':'E_L','tau':'tau','threshold_v_long_square':'V_th'}
a=A[list(K)].rename(columns=K)
if part=='A':
    # data audit
    aud=dict(n_rows=len(A),n_unique_specimen_id=A.specimen_id.nunique(),n_unique_id=A.id.nunique(),missing_E_L=int(a.E_L.isna().sum()),missing_tau=int(a.tau.isna().sum()),missing_Vth=int(a.V_th.isna().sum()),
             n_vrest_above_threshold=int((a.E_L>a.V_th).sum()),n_nonpositive_tau=int((a.tau<=0).sum()))
    print(aud); pd.DataFrame([aud]).to_csv(f'{R}/allen_audit.csv',index=False)
    P=a.describe(percentiles=[.05,.25,.5,.75,.95]).T; P['skew']=a.skew()
    # outliers (Tukey) and percentile of manuscript model values
    mv={'E_L':-65.0,'tau':10.0,'V_th':-50.0}
    P['model_value']=pd.Series(mv); P['model_percentile']=[ (a[c]<mv[c]).mean()*100 for c in a.columns]
    P['n_outliers_1.5IQR']=[int(((a[c]<a[c].quantile(.25)-1.5*(a[c].quantile(.75)-a[c].quantile(.25)))|(a[c]>a[c].quantile(.75)+1.5*(a[c].quantile(.75)-a[c].quantile(.25)))).sum()) for c in a.columns]
    P.to_csv(f'{R}/allen_parameter_summary.csv'); print(P.round(3).T.to_string()); print(a.corr().round(3))
    logline(f"Allen audit: {aud['n_rows']} rows, {aud['missing_E_L']+aud['missing_tau']+aud['missing_Vth']} missing values in the three columns used, {aud['n_rows']-aud['n_unique_specimen_id']} duplicate specimen IDs, {aud['n_vrest_above_threshold']} cells with E_L > V_th, {aud['n_nonpositive_tau']} non-positive time constants. Units assumed mV (vrest, threshold) and ms (tau) -- Allen SDK convention; not stated inside the CSV.")
    fig,ax=plt.subplots(1,3,figsize=(10,3))
    for i,c in enumerate(a.columns): ax[i].hist(a[c],bins=30,color='C0',alpha=.7); ax[i].axvline(mv[c],color='r',label='submitted model value'); ax[i].axvline(a[c].median(),color='k',ls='--',label='Allen median'); ax[i].set_xlabel({'E_L':'resting potential (mV)','tau':'tau (ms)','V_th':'spike threshold (mV)'}[c])
    ax[0].legend(fontsize=6); savefig('fig_allen_distributions')
if part=='B':
    med=a.median(); E,t,V=med.E_L,med.tau,med.V_th; logline(f'Allen medians: E_L={E:.2f}, tau={t:.2f}, V_th={V:.2f}')
    pn=m.allen_params(E,t,V); print('NAIVE substitution (g=1.3, gs=40, gc=3.7, th=-10):',m.truth_table(pn))
    # 2x2 diagnosis: drive (g_exc) x gate threshold, under real medians (T=200)
    rows=[]
    for ge,gc,gs,th,lab in [(1.3,3.7,40,-10.0,'naive (original constants)'),(1.3,3.7,40,m.derived_v_shunt_th(1.3,E),'original drive, re-derived threshold'),
                           (15,12,60,-10.0,'strong drive, original threshold'),(15,12,60,m.derived_v_shunt_th(15,E),'strong drive, re-derived threshold (corrected model)'),(15,12,60,28.5,'strong drive, th=28.5 (as submitted)')]:
        p=pn.with_(g_exc=ge,g_c=gc,g_shunt_max=gs,v_shunt_th=th,T=200.0); out,c=m.truth_table(p); lo,hi=m.gate_window(ge,E)
        r1=m.simulate(1,0,p,spiking=False)['peak']; r2=m.simulate(1,1,p,spiking=False)['peak']
        rows.append(dict(case=lab,g_exc=ge,g_c=gc,g_shunt_max=gs,v_shunt_th=th,gate_window_lo=lo,gate_window_hi=hi,th_in_window=int(lo<th<hi),spike_counts=str(c),function=m.classify(p)[0],passive_peak_single=r1,passive_peak_double=r2,V_th=V))
    D=pd.DataFrame(rows); D.to_csv(f'{R}/allen_median_diagnosis.csv',index=False); print(D.drop(columns=['V_th']).round(2).to_string())
    # verify Eqs 5-7 numerically: steady state from simulation vs formula
    rr=m.simulate(1,0,pn.with_(g_exc=15,T=500.0),record=True,spiking=False); vd,v1,v2=m.steady_vsum(15,E)
    logline(f'Eq5-7 check: formula Vd_ss={vd:.4f}, v1={v1:.3f}, v2={v2:.3f}, th={m.derived_v_shunt_th(15,E):.3f}; simulated Vd1(t=500)={rr["Vd1"][-1]:.4f}')
    # general window in g_exc for a FIXED threshold (real E_L): why th=28.5 is not tuned to g_exc=15
    rows=[]
    for th in [-10.0,28.5]:
        gs_=np.linspace(0.2,40,400); ok=[(lambda w:w[0]<th<w[1])(m.gate_window(g,E)) for g in gs_]
        rows.append(dict(v_shunt_th=th,g_exc_min_ok=gs_[np.array(ok)].min() if any(ok) else np.nan,g_exc_max_ok=gs_[np.array(ok)].max() if any(ok) else np.nan))
    pd.DataFrame(rows).to_csv(f'{R}/gate_window_g_exc_range_real_EL.csv',index=False); print(pd.DataFrame(rows))
    # ceiling on single-branch somatic depolarisation (shunt off, g_exc,g_c -> inf):  V_s -> E_L/2
    a['ceiling']=a.E_L/2; blocked=(a.V_th>a.ceiling); logline(f'Neurons whose V_th exceeds the single-input ceiling E_L/2 of this architecture: {int(blocked.sum())}/413 ({blocked.mean():.1%})')
if part=='C':   # per-neuron tests
    rows=[]; import time; t0=time.time()
    for idx,r in a.iterrows():
        E,t,V=r.E_L,r.tau,r.V_th
        pn=m.allen_params(E,t,V,g_exc=15.0,g_c=12.0,g_shunt_max=60.0,T=200.0)
        for tag,th in [('derived_th',m.derived_v_shunt_th(15.0,E)),('fixed_th_28.5',28.5)]:
            p=pn.with_(v_shunt_th=th); nm,out=m.classify(p)
            rows.append(dict(neuron=idx,specimen_id=A.specimen_id[idx],E_L=E,tau=t,V_th=V,rule=tag,function=nm,xor=int(nm=='XOR'),single_ss_ceiling=E/2))
    N=pd.DataFrame(rows); N.to_csv(f'{R}/corrected_model_results.csv',index=False)
    for tag,g in N.groupby('rule'):
        k=int(g.xor.sum()); lo,hi=m.clopper_pearson(k,len(g)); logline(f'Per-neuron corrected model [{tag}]: {k}/{len(g)} neurons XOR ({k/len(g):.1%}, CP95 {lo:.3f}-{hi:.3f}); function counts: {g.function.value_counts().to_dict()}')
    g=N[N.rule=='derived_th']; fig,ax=plt.subplots(1,2,figsize=(9,3.5)); ax[0].scatter(g.V_th,g.E_L,c=g.xor,cmap='coolwarm',s=8); ax[0].set_xlabel('V_th (mV)'); ax[0].set_ylabel('E_L (mV)'); ax[0].set_title('red = XOR reproduced (g_exc=15,g_c=12,g_shunt=60)',fontsize=7)
    xs=np.linspace(-45,-24,50); ax[1].plot(xs,[1]*50,alpha=0); ax[0].plot(xs,[2*x for x in xs],'k--',lw=.8,label='V_th = E_L/2 ceiling'); ax[0].legend(fontsize=6)
    ax[1].hist([g[g.xor==1].V_th,g[g.xor==0].V_th],bins=20,stacked=True,label=['XOR','not XOR']); ax[1].legend(fontsize=7); ax[1].set_xlabel('V_th (mV)'); savefig('fig_per_neuron_corrected_model')
logline(f'Phase7{part} done')
