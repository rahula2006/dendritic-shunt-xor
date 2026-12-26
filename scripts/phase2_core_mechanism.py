"""Phase III/IV: core XOR verification, causal sequence, shunt ablation and architecture controls.

Produces: data for Fig. 2 (default-model traces), Fig. 3 and Table 5 (architecture controls)
Inputs:   see the script
Outputs:  core_xor_truth_table.csv, ablation_default_params.csv, architecture_control_results.csv; figures in results/figures/: fig_core_xor_causal_sequence, fig_architecture_controls
Run:      python scripts/phase2_core_mechanism.py [--quick]
"""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # repository root
sys.path.insert(0, str(ROOT / 'src'))
os.chdir(ROOT)                               # relative paths (data/, results/) resolve from the repository root
from common import *
quick = '--quick' in sys.argv
# ---- core truth table + intermediate variables --------------------------------------------------
p=m.Params()
rows=[]
fig,axes=plt.subplots(4,4,figsize=(13,8),sharex=True)
for j,(x1,x2) in enumerate(m.PATTERNS):
    r=m.simulate(x1,x2,p,record=True); rp=m.simulate(x1,x2,p,spiking=False)
    vsum=(r['Vd1']-p.E_L)+(r['Vd2']-p.E_L)
    rows.append(dict(x1=x1,x2=x2,n_spikes=r['n_spikes'],first_spike_ms=(r['spike_times'][0] if r['spike_times'] else np.nan),
        out=int(r['n_spikes']>0),expected=int(x1!=x2),max_Vd1=r['Vd1'].max(),max_Vd2=r['Vd2'].max(),max_vsum=vsum.max(),
        max_gshunt=r['g_shunt'].max(),max_Vs_unreset_mV=r['max_vs_raw'],Vs_margin_to_Vth_mV=r['max_vs_raw']-p.V_th,
        passive_peak_Vs=rp['peak']))
    axes[0,j].plot(r['t'],r['Vd1'],label='Vd1'); axes[0,j].plot(r['t'],r['Vd2'],'--',label='Vd2'); axes[0,j].set_title(f'x1={x1}, x2={x2}  ({r["n_spikes"]} spikes)')
    axes[1,j].plot(r['t'],vsum,'k'); axes[1,j].axhline(p.v_shunt_th-p.E_L,color='r',ls=':',label='gate midpoint')
    axes[2,j].plot(r['t'],r['g_shunt'],'m'); axes[3,j].plot(r['t'],r['Vs'],'C1'); axes[3,j].axhline(p.V_th,color='k',ls='--',lw=.8)
    axes[3,j].set_xlabel('time (ms)')
axes[0,0].set_ylabel('branch V (mV)'); axes[1,0].set_ylabel('v_sum (mV above rest)'); axes[2,0].set_ylabel('g_shunt (x leak)'); axes[3,0].set_ylabel('soma V (mV)')
axes[0,0].legend(fontsize=7); axes[1,0].legend(fontsize=7)
savefig('fig_core_xor_causal_sequence')
core=pd.DataFrame(rows); core.to_csv(f'{R}/core_xor_truth_table.csv',index=False); print(core.round(3).to_string())
# determinism check
assert all(m.truth_table(p)[1]==m.truth_table(p)[1] for _ in range(3)); logline('Core: model is deterministic (no stochastic element); repeated runs identical.')

# ---- ablation: shunt removed / explicit product / shunt site -------------------------------------
abl=[]
for arch,site in [('structural','soma'),('noshunt','soma'),('product','soma'),('structural','dendrite'),('lumped','soma'),('lumped','dendrite')]:
    name,out=m.classify(p,arch=arch,shunt_site=site)
    abl.append(dict(arch=arch,shunt_site=site,default_params_function=name,outputs=str(out)))
pd.DataFrame(abl).to_csv(f'{R}/ablation_default_params.csv',index=False); print(pd.DataFrame(abl).to_string())

# ---- fair architecture search: best-case over (g_shunt_max, g_c, v_shunt_th, g_exc) ----------------
rng=np.random.default_rng(1)
N=800 if quick else 4000
def sample():
    return dict(g_exc=rng.uniform(0.5,4.0),g_shunt_max=rng.uniform(0,80),g_c=rng.uniform(0.5,8.0),
                v_shunt_th=rng.uniform(-45,45),v_shunt_slope=rng.uniform(1,10))
samples=[sample() for _ in range(N)]
res=[]
for arch,site in [('structural','soma'),('structural','dendrite'),('lumped','soma'),('lumped','dendrite'),('product','soma'),('noshunt','soma')]:
    cnt={'XOR':0,'AND':0,'OR':0,'other':0}; best=None
    for s_ in samples:
        pp=m.Params(**s_); nm,out=m.classify(pp,arch=arch,shunt_site=site); cnt[nm]+=1
        if nm=='XOR' and best is None: best=s_
    res.append(dict(arch=arch,shunt_site=site,n_samples=N,frac_XOR=cnt['XOR']/N,frac_AND=cnt['AND']/N,frac_OR=cnt['OR']/N,frac_other=cnt['other']/N,example_xor_params=str(best)))
    print(res[-1],flush=True)
pd.DataFrame(res).to_csv(f'{R}/architecture_control_results.csv',index=False)
fig,ax=plt.subplots(figsize=(7,3.5)); d=pd.DataFrame(res); lab=[f'{a}\n({s})' for a,s in zip(d.arch,d.shunt_site)]
ax.bar(lab,d.frac_XOR*100); ax.set_ylabel('% random parameter draws giving XOR'); ax.tick_params(axis='x',labelsize=7)
savefig('fig_architecture_controls')
logline(f'Phase2 done (N={N} random draws per architecture; ranges g_exc 0.5-4, g_shunt_max 0-80, g_c 0.5-8, v_shunt_th -45..45 mV, slope 1-10).')
