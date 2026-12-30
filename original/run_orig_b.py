# ORIGINAL degeneracy trial function (cell 16, verbatim def) executed per replication (to stay under the 300 s tool limit)
import sys, json, numpy as np
import matplotlib; matplotlib.use('Agg')
ns={'np':np}
exec(open('original/cell_04.py').read().split("print(f\"{'x1'")[0],ns)
exec(open('original/cell_08.py').read().split("g_shunt_range")[0],ns)           # TRUTH_TABLES, classify
exec(open('original/cell_10.py').read().split("g_exc_learned,")[0],ns)           # model/learning definitions
exec(open('original/cell_12.py').read().split("GE_TARGET, GS_TARGET")[0],ns)      # BTSP definitions
ns['GE_TARGET'],ns['GS_TARGET']=ns['get_btsp_targets']()
exec(open('original/cell_16.py').read().split("n_random = 15")[0],ns)            # run_degeneracy_trial def
out={}
for rep in map(int,sys.argv[1:]):
    out[rep]=ns['run_degeneracy_trial'](n_random=15,n_epochs_hebbian=150,seed_offset=rep*1000)
    print(rep,out[rep],flush=True)
json.dump(out,open(f'orig_degeneracy_{"_".join(sys.argv[1:])}.json','w'))
