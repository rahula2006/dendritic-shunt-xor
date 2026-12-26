# Run ORIGINAL notebook cells verbatim (cells 2..14 except nothing modified), capture stdout. Part A: cells 2-14
import time, io, contextlib, pickle, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.show=lambda *a,**k: None
ns={}
log=[]
for i in [2,4,6,8,10,12,14]:
    src=open(f'original/cell_{i:02d}.py').read()
    t=time.time(); buf=io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(src,f'cell_{i}','exec'),ns)
    log.append((i,time.time()-t,buf.getvalue()))
    print(f'--- cell {i} ({time.time()-t:.1f}s)\n{buf.getvalue()}',flush=True)
