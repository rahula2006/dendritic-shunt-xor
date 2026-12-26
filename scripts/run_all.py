"""Run all analysis phases. python run_all.py [quick|full] [phase ...]. Writes results/execution_log.md, results/results_manifest.json and results_archive.zip

Produces: nothing directly: runs phases 2 to 10 in numeric order and writes results/execution_log.md
Inputs:   see the script
Outputs:  see the script
Run:      python scripts/run_all.py quick|full [phase2 ... phase10]
"""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # repository root
sys.path.insert(0, str(ROOT / 'src'))
os.chdir(ROOT)                               # relative paths (data/, results/) resolve from the repository root
import subprocess, sys, time, datetime, os, json
STEPS = {
 'phase2': {'quick': [['phase2_core_mechanism.py','--quick']], 'full': [['phase2_core_mechanism.py']]},
 'phase3': {'quick': [['phase3_parameter_robustness.py','--quick']], 'full': [['phase3_parameter_robustness.py']]},
 'phase4': {'quick': [['phase4_learning_rules.py',p,'--quick'] for p in 'ABCD'],
            'full':  [['phase4_learning_rules.py','A'],['phase4_learning_rules.py','B','--n=20'],['phase4_learning_rules.py','C','--n=20'],['phase4_learning_rules.py','D']]},
 'phase5': {'quick': [['phase5_jitter.py','A','--quick'],['phase5_jitter.py','B','--quick']], 'full': [['phase5_jitter.py','A'],['phase5_jitter.py','B']]},
 'phase6': {'quick': [['phase6_capture_volume.py','1','--n=10']]+[['phase6_capture_volume.py','2','--n=8',f'--box={b}'] for b in ('A_original','B_moderate','C_wide')]+[['phase6_capture_volume.py','3']],
            'full':  [['phase6_capture_volume.py','1','--n=50']]+[['phase6_capture_volume.py','2','--n=50',f'--box={b}'] for b in ('A_original','B_moderate','C_wide')]+[['phase6_capture_volume.py','3']]},
 'phase7': {'quick': [['phase7_allen.py',p] for p in 'ABC'], 'full': [['phase7_allen.py',p] for p in 'ABC']},
 'phase9': {'quick': [['phase9_remaining.py', x, '--quick'] for x in 'ABC'], 'full': [['phase9_remaining.py', x] for x in 'ABC']},
 'phase10': {'quick': [['phase10_experiments.py', e, '--quick'] for e in ['E1','E2','E3','E4','E5','E6','E7','X1','X2','X3','X4','X5']], 'full': [['phase10_experiments.py', e] for e in ['E1','E2','E3','E4','E5','E6','E7','X1','X2','X3','X4','X5']]},
 'phase11': {'quick': [['phase11_final_figures.py']], 'full': [['phase11_final_figures.py']]},
 'phase8': {'quick': [['phase8_post_correction.py','--quick']], 'full': [['phase8_post_correction.py']]},
}
STEPS = {k: STEPS[k] for k in sorted(STEPS, key=lambda k: int(k[5:]))}   # always run in numeric order
def run(phase, mode='quick'):
    os.makedirs('results/figures', exist_ok=True); log=[]
    for cmd in STEPS[phase][mode]:
        t=time.time(); r=subprocess.run([sys.executable, str(ROOT / 'scripts' / cmd[0])]+cmd[1:], capture_output=True, text=True); dt=time.time()-t
        print(r.stdout[-3500:]); 
        if r.returncode: print('ERROR in',cmd,'\n',r.stderr[-2500:])
        log.append(dict(cmd=' '.join(cmd),seconds=round(dt,1),ok=r.returncode==0,stderr_tail=r.stderr[-800:] if r.returncode else ''))
        with open('results/execution_log.md','a') as f:
            f.write(f"- {datetime.datetime.now():%Y-%m-%d %H:%M} [{mode}] `{' '.join(cmd)}` {dt:.0f}s {'OK' if r.returncode==0 else 'FAILED: '+r.stderr[-300:].replace(chr(10),' ')}\n")
    return log
def header(mode):
    import dendritic_xor_model as m
    with open('results/execution_log.md','a') as f:
        f.write(f"\n## Run {datetime.datetime.now():%Y-%m-%d %H:%M} mode={mode}\nEnvironment: {json.dumps(m.env_info())}\nCPU count: {os.cpu_count()}\n")
def finish():
    import glob
    files=sorted(glob.glob('results/**/*.*',recursive=True)); json.dump(files,open('results/results_manifest.json','w'),indent=1)
    import shutil; shutil.make_archive('results_archive','zip','results'); print('Created results_archive.zip with',len(files),'files')
if __name__=='__main__':
    mode=sys.argv[1] if len(sys.argv)>1 else 'quick'; ph=sys.argv[2:] or list(STEPS)
    if mode not in ('quick','full'): sys.exit("first argument must be 'quick' or 'full'")
    unknown=[p for p in ph if p not in STEPS]
    if unknown: sys.exit(f'unknown phase(s) {unknown}; choose from {list(STEPS)}')
    header(mode)
    for p in ph: print('=====',p); run(p,mode)
    finish()
