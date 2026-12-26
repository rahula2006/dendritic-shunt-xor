"""Completes the 'not run' cells with the repository model (src/dendritic_xor_model.py).
usage: python complete_not_run.py <repository root>"""
import sys, json, csv
import numpy as np
sys.path.insert(0, sys.argv[1] + '/src'); sys.dont_write_bytecode = True
import dendritic_xor_model as m

# 1. input strength, default parameters, 50 ms, dt 0.1
t1=[]
for k in [0.5,0.6,0.7,0.8,0.9,1,2,3,4,5,6,8,10]:
    p=m.Params(g_exc=1.3*k); r={'multiple':k}
    for lab,x in [('one',(1,0)),('both',(1,1))]:
        r[f'spikes_{lab}']=m.simulate(*x,p)['n_spikes']
        r[f'passive_peak_{lab}_mV']=round(m.simulate(*x,p,spiking=False)['peak'],3)
    t1.append(r)

# 2. corrected regime: same draws as scripts/phase8_post_correction.py
E,t,V=-70.21,24.08,-39.25
import pandas as pd
a=pd.read_csv(sys.argv[1]+'/data/allen_human_ephys_features.csv')
E,t,V=a.vrest.median(),a.tau.median(),a.threshold_v_long_square.median()
base=m.allen_params(E,t,V,g_exc=15.0,g_c=12.0,g_shunt_max=60.0,v_shunt_th=m.derived_v_shunt_th(15.0,E),T=200.0)
rng=np.random.default_rng(5)
smp=[dict(g_exc=rng.uniform(5,40),g_shunt_max=rng.uniform(10,150),g_c=rng.uniform(5,40),v_shunt_th=rng.uniform(-20,70),v_shunt_slope=rng.uniform(1,10)) for _ in range(400)]
t2=[]
for lab,arch,site in [('Two-branch, somatic shunt','structural','soma'),('Two-branch, dendritic shunt','structural','dendrite'),
    ('Lumped, somatic shunt','lumped','soma'),('Lumped, dendritic shunt','lumped','dendrite'),('Explicit product','product','soma'),('No shunt','noshunt','soma')]:
    c=sum(m.classify(base.with_(**s),arch=arch,shunt_site=site)[0]=='XOR' for s in smp); lo,hi=m.clopper_pearson(c,400)
    t2.append(dict(architecture=lab,XOR_count=c,n_draws=400,XOR_percent=round(100*c/400,2),ci95_low=round(100*float(lo),2),ci95_high=round(100*float(hi),2)))

# 3. default regime, lumped models on the draws of scripts/phase2_core_mechanism.py (rng seed 1)
rng=np.random.default_rng(1)
d=[dict(g_exc=rng.uniform(0.5,4.0),g_shunt_max=rng.uniform(0,80),g_c=rng.uniform(0.5,8.0),v_shunt_th=rng.uniform(-45,45),v_shunt_slope=rng.uniform(1,10)) for _ in range(4000)]
t3={site:sum(m.classify(m.Params(**s),arch='lumped',shunt_site=site)[0]=='XOR' for s in d) for site in ['soma','dendrite']}

out=dict(input_strength=t1,corrected_architectures_seed5=t2,default_lumped_seed1_of_4000=t3)
json.dump(out,open('complete_not_run_results.json','w'),indent=1)
for name,rows in [('input_strength.csv',t1),('corrected_architectures.csv',t2)]:
    w=csv.DictWriter(open(name,'w',newline=''),rows[0].keys()); w.writeheader(); w.writerows(rows)
print(pd.DataFrame(t1).to_string(index=False)); print(); print(pd.DataFrame(t2).to_string(index=False)); print('\ndefault lumped XOR /4000:',t3)
