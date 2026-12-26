"""Phase V: reproduce the 26x16 grid (15.87%), fine grid, contiguity, local stability, margins, asymmetry & heterogeneity.

Produces: data for Fig. 4 (phase diagrams), the tolerance, asymmetry and heterogeneity results of Section 3.3 and Fig. S3
Inputs:   see the script
Outputs:  parameter_sweep_results.csv, parameter_sweep_fine_results.csv, one_at_a_time_sensitivity.csv, one_at_a_time_tolerance.csv, branch_asymmetry.csv, parameter_heterogeneity_mc.csv; figures in results/figures/: fig_parameter_heterogeneity
Run:      python scripts/phase3_parameter_robustness.py [--quick]
"""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # repository root
sys.path.insert(0, str(ROOT / 'src'))
os.chdir(ROOT)                               # relative paths (data/, results/) resolve from the repository root
from common import *
from scipy import ndimage
quick='--quick' in sys.argv
LAB={'XOR':0,'AND':1,'OR':2,'other':3}
def grid(gs_vals,gc_vals,base=m.Params(),**kw):
    G=np.zeros((len(gc_vals),len(gs_vals)),int); mar=np.full(G.shape,np.nan)
    for i,gc in enumerate(gc_vals):
        for j,gs in enumerate(gs_vals):
            p=base.with_(g_shunt_max=gs,g_c=gc); nm,_=m.classify(p,**kw); G[i,j]=LAB[nm]
            if nm=='XOR':
                mm=m.margins(p,**kw); mar[i,j]=min(v for v in mm.values() if v==v and v<0) if any(v==v and v<0 for v in mm.values()) else np.nan
    return G,mar
# (a) exact reproduction of original grid
gs0=np.linspace(0,50,26); gc0=np.linspace(1,6,16)
G0,_=grid(gs0,gc0); frac0=(G0==0).mean()
flat=(G0==0).ravel().astype(float); rb=np.random.default_rng(42)
bf=np.array([rb.choice(flat,size=len(flat),replace=True).mean() for _ in range(2000)])
logline(f'Original grid reproduced: XOR fraction {frac0:.4%} ({int((G0==0).sum())}/{G0.size}); bootstrap CI {np.percentile(bf,2.5):.2%}-{np.percentile(bf,97.5):.2%}')
pd.DataFrame([(gc,gs,['XOR','AND','OR','other'][G0[i,j]]) for i,gc in enumerate(gc0) for j,gs in enumerate(gs0)],columns=['g_c','g_shunt_max','function']).to_csv(f'{R}/parameter_sweep_results.csv',index=False)
# (b) fine grid
nS,nC=(51,31) if quick else (101,61)
gsF=np.linspace(0,50,nS); gcF=np.linspace(1,6,nC); GF,MF=grid(gsF,gcF)
fracF=(GF==0).mean(); lab,ncomp=ndimage.label(GF==0); sizes=np.bincount(lab.ravel())[1:]
interior=ndimage.binary_erosion(GF==0,structure=np.ones((3,3))).sum()/max((GF==0).sum(),1)
logline(f'Fine grid {nC}x{nS}: XOR fraction {fracF:.4%}; connected XOR components={ncomp}, sizes={sorted(sizes.tolist(),reverse=True)[:5]}; fraction of XOR cells that are interior (all 8 neighbours XOR)={interior:.3f}')
# default point and distance to region boundary
i0=np.argmin(abs(gcF-3.7)); j0=np.argmin(abs(gsF-40)); logline(f'Default (g_shunt_max=40,g_c=3.7) nearest fine-grid cell class: {["XOR","AND","OR","other"][GF[i0,j0]]}')
pd.DataFrame([(gc,gs,['XOR','AND','OR','other'][GF[i,j]],MF[i,j]) for i,gc in enumerate(gcF) for j,gs in enumerate(gsF)],columns=['g_c','g_shunt_max','function','min_silent_margin_mV']).to_csv(f'{R}/parameter_sweep_fine_results.csv',index=False)
# direct labels instead of colour bar (reviewer R2-8)
cmap=matplotlib.colors.ListedColormap(['#4c72b0','#c44e52','#dd8fb0','#cccccc'])
for G,gsv,gcv,name in [(G0,gs0,gc0,'fig_phase_diagram_original_grid'),(GF,gsF,gcF,'fig_phase_diagram_fine_grid')]:
    fig,ax=plt.subplots(figsize=(6,4.3)); ax.imshow(G,origin='lower',aspect='auto',cmap=cmap,vmin=0,vmax=3,extent=[gsv[0],gsv[-1],gcv[0],gcv[-1]])
    for k,nm in enumerate(['XOR','AND','OR','other']):
        ys,xs=np.where(G==k)
        if len(xs): ax.text(gsv[0]+(gsv[-1]-gsv[0])*xs.mean()/(G.shape[1]-1),gcv[0]+(gcv[-1]-gcv[0])*ys.mean()/(G.shape[0]-1),nm,ha='center',va='center',fontsize=10,weight='bold')
    ax.plot(40,3.7,'k*',ms=11); ax.set_xlabel('g_shunt_max (x leak)'); ax.set_ylabel('g_c (x leak)'); ax.set_title('default parameter set (star)',fontsize=8)
    savefig(name)
# (c) one-at-a-time sensitivity around default
names=['g_exc','g_shunt_max','g_c','v_shunt_th','v_shunt_slope','E_L','V_th','tau_d','tau_s']
rows=[]
base=m.Params()
for nmx in names:
    b=getattr(base,nmx)
    for pc in [-20,-10,-5,-2,-1,-0.5,0.5,1,2,5,10,20]:
        v=b*(1+pc/100) if nmx not in('v_shunt_th',) else b+abs(b)*pc/100
        if nmx in('E_L',): pp=base.with_(E_L=v,E_shunt=v)
        else: pp=base.with_(**{nmx:v})
        c,_=m.classify(pp); rows.append(dict(param=nmx,pct_change=pc,value=v,function=c))
S=pd.DataFrame(rows); S.to_csv(f'{R}/one_at_a_time_sensitivity.csv',index=False)
# tolerated contiguous range around default
def tol_range(n):
    d=S[S.param==n].set_index('pct_change').function; neg=[p for p in sorted([x for x in d.index if x<0],reverse=True)]; pos=sorted([x for x in d.index if x>0])
    lo=0
    for p in neg:
        if d[p]=='XOR': lo=p
        else: break
    hi=0
    for p in pos:
        if d[p]=='XOR': hi=p
        else: break
    return lo,hi
tr=pd.DataFrame([(n,)+tol_range(n) for n in names],columns=['param','tolerated_lo_pct','tolerated_hi_pct']); tr.to_csv(f'{R}/one_at_a_time_tolerance.csv',index=False); print(tr.to_string())
# (d) branch asymmetry & heterogeneity Monte Carlo (g_exc1 != g_exc2)
rows=[]
for a in [0.5,0.7,0.8,0.9,0.95,1.0,1.05,1.1,1.2,1.3,1.5,2.0]:
    out,c=m.truth_table(base,ge2_scale=a); nm=[k for k,v in m.TRUTH.items() if tuple(out)==v]
    rows.append(dict(branch2_gexc_scale=a,outputs=str(out),function=nm[0] if nm else 'other'))
pd.DataFrame(rows).to_csv(f'{R}/branch_asymmetry.csv',index=False); print(pd.DataFrame(rows).to_string())
nmc=100 if quick else 400; rng=np.random.default_rng(7); rows=[]
for cv in [0.01,0.02,0.05,0.10]:
    ok=0
    for _ in range(nmc):
        pp=base.with_(g_exc=base.g_exc*rng.normal(1,cv),g_shunt_max=base.g_shunt_max*rng.normal(1,cv),g_c=base.g_c*rng.normal(1,cv),
                      V_th=base.V_th+rng.normal(0,cv*10), v_shunt_th=base.v_shunt_th+rng.normal(0,cv*10))
        ok+= m.classify(pp,ge2_scale=rng.normal(1,cv))[0]=='XOR'
    lo,hi=m.clopper_pearson(ok,nmc); rows.append(dict(cv=cv,n=nmc,success=ok,rate=ok/nmc,ci_lo=lo,ci_hi=hi))
MC=pd.DataFrame(rows); MC.to_csv(f'{R}/parameter_heterogeneity_mc.csv',index=False); print(MC.to_string())
fig,ax=plt.subplots(figsize=(4.5,3.3)); ax.errorbar(MC.cv*100,MC.rate*100,yerr=[(MC.rate-MC.ci_lo)*100,(MC.ci_hi-MC.rate)*100],marker='o',capsize=3)
ax.set_xlabel('relative SD of parameters (%)'); ax.set_ylabel('% runs still XOR'); savefig('fig_parameter_heterogeneity')
logline('Phase3 done.')
