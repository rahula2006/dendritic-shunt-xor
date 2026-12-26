"""Additional controls added in revision (independent re-implementation of Eqs. 3-6).
Run: python revision_controls.py   (NumPy, SciPy). Seeds are fixed."""
import numpy as np, json
from scipy.stats import fisher_exact, beta
DT=0.1
DEF=dict(EL=-65.,tau=10.,Vth=-50.,Vr=-65.,ref=2.,ge=1.3,gc=3.7,gs=40.,th=-10.,sl=4.,T=50.)
COR=dict(DEF,EL=-70.21,tau=24.08,Vth=-39.25,ge=15.,gc=12.,gs=60.,th=28.52,T=200.)
X1=np.array([0,1,0,1.]); X2=np.array([0,0,1,1.])
sig=lambda z:1/(1+np.exp(-np.clip(z,-60,60)))

def simulate(p,arch="two",shunt="soma",ge2=None,ga=None,x1=X1,x2=X2):
    """arch: two | lumped | product | cable_sum | cable_prox | point. Returns spikes, passive peak (N,npat)."""
    q={k:np.atleast_1d(np.asarray(v,float))[:,None] for k,v in p.items() if k!="T"}
    N=max(len(v) for v in q.values()); EL=q["EL"]; tau=q["tau"]
    g1=q["ge"]; g2=q["ge"] if ge2 is None else np.atleast_1d(ge2)[:,None]
    ga_=None if ga is None else np.atleast_1d(ga)[:,None]
    shape=(N,len(x1))
    def gate(dep): return q["gs"]*sig((dep-(q["th"]-EL))/q["sl"])
    def f(a,b,v,vp):
        if arch=="point":
            gsh=gate(v-EL); gshp=gate(vp-EL)
            dv=(-(v-EL)+(g1*x1+g2*x2)*(0-v)-gsh*(v-EL))/tau
            dvp=(-(vp-EL)+(g1*x1+g2*x2)*(0-vp)-gshp*(vp-EL))/tau
            return 0*a,0*b,dv,dvp
        if arch=="lumped": gsh=gate(2*(a-EL))
        elif arch=="product": gsh=q["gs"]*(x1*x2)
        elif arch=="cable_prox": gsh=gate(a-EL)
        else: gsh=gate((a-EL)+(b-EL))
        gd=gsh if shunt=="dend" else 0; gso=gsh if shunt=="soma" else 0
        if arch=="lumped":
            da=(-(a-EL)+(g1*x1+g2*x2)*(0-a)-gd*(a-EL))/tau; db=0*b
            drive=lambda V:2*q["gc"]*(a-V)   # 2 g_c, as in src/dendritic_xor_model.py
        elif arch.startswith("cable"):          # a = proximal (input 1), b = distal (input 2)
            da=(-(a-EL)+g1*x1*(0-a)+ga_*(b-a)-gd*(a-EL))/tau
            db=(-(b-EL)+g2*x2*(0-b)+ga_*(a-b)-gd*(b-EL))/tau
            drive=lambda V:q["gc"]*(a-V)
        else:
            da=(-(a-EL)+g1*x1*(0-a)-gd*(a-EL))/tau
            db=(-(b-EL)+g2*x2*(0-b)-gd*(b-EL))/tau
            drive=lambda V:q["gc"]*((a-V)+(b-V))
        return (da,db,(-(v-EL)+drive(v)-gso*(v-EL))/tau,
                      (-(vp-EL)+drive(vp)-gso*(vp-EL))/tau)
    s=[np.broadcast_to(EL,shape).copy() for _ in range(4)]
    cnt=np.zeros(shape,int); hold=np.zeros(shape,int); peak=s[3].copy()
    nref=int(round(2./DT))
    for _ in range(int(round(p["T"]/DT))):
        k1=f(*s); k2=f(*[y+DT/2*k for y,k in zip(s,k1)])
        k3=f(*[y+DT/2*k for y,k in zip(s,k2)]); k4=f(*[y+DT*k for y,k in zip(s,k3)])
        n=[y+DT/6*(a+2*b+2*c+d) for y,a,b,c,d in zip(s,k1,k2,k3,k4)]
        held=hold>0; n[2]=np.where(held,q["Vr"],n[2]); hold-=held
        sp=(n[2]>=q["Vth"])&~held; cnt+=sp
        n[2]=np.where(sp,q["Vr"],n[2]); hold[sp]=nref-1
        s=n; peak=np.maximum(peak,s[3])
    return cnt,peak

def is_xor(c): o=c>0; return (~o[:,0])&o[:,1]&o[:,2]&(~o[:,3])
def cp(k,n):
    return (0 if k==0 else beta.ppf(.025,k,n-k+1)*100, 100 if k==n else beta.ppf(.975,k+1,n-k)*100)
def rep(k,n): lo,hi=cp(k,n); return dict(xor=int(k),n=int(n),pct=round(100*k/n,1),ci=[round(lo,1),round(hi,1)])
def draws(rng,n,base,R):
    p=dict(base); 
    for k,(a,b) in R.items(): p[k]=rng.uniform(a,b,n)
    return p
RD=dict(ge=(.5,4),gs=(0,80),gc=(.5,8),th=(-45,45),sl=(1,10))
RC=dict(ge=(5,40),gs=(10,150),gc=(5,40),th=(-20,70),sl=(1,10))

def repo_draws(seed,n,base,R):
    """Draw order of scripts/phase2 (seed 1) and phase8 (seed 5): one parameter set at a time."""
    rng=np.random.default_rng(seed); M=np.array([[rng.uniform(a,b) for a,b in R.values()] for _ in range(n)])
    return dict(base,**{k:M[:,i] for i,k in enumerate(R)})

def sobol(base,R,n=1024,seed=11):
    rng=np.random.default_rng(seed); k=len(R); names=list(R)
    lo=np.array([R[m][0] for m in names]); hi=np.array([R[m][1] for m in names])
    A=lo+(hi-lo)*rng.random((n,k)); B=lo+(hi-lo)*rng.random((n,k))
    mats=[A,B]+[np.where(np.arange(k)==i,B,A) for i in range(k)]
    M=np.vstack(mats); p=dict(base)
    for i,m in enumerate(names): p[m]=M[:,i]
    ys=[]
    for s in range(0,len(M),2048):
        sub={a:(v[s:s+2048] if np.ndim(v) else v) for a,v in p.items()}
        ys.append(is_xor(simulate(sub)[0]))
    y=np.concatenate(ys).astype(float).reshape(k+2,n)
    yA,yB=y[0],y[1]; out={}
    boot=rng.integers(0,n,(200,n))
    for i,m in enumerate(names):
        st=lambda j:0.5*np.mean((yA[j]-y[2+i][j])**2)/np.var(np.r_[yA[j],yB[j]])
        b=[st(j) for j in boot]
        out[m]=[round(float(st(slice(None))),2)]+[round(float(v),2) for v in np.percentile(b,[2.5,97.5])]
    return out

if __name__=="__main__":
    R={}
    c,pk=simulate(DEF); R["check_default"]=[c[0].tolist(),[round(float(v),3) for v in pk[0]]]
    c,pk=simulate(COR); R["check_corrected"]=[c[0].tolist(),[round(float(v),3) for v in pk[0]]]
    print(R,flush=True)
    rng=np.random.default_rng(2026); p=draws(rng,4000,DEF,RD); ga=rng.uniform(.5,8,4000)
    p1=repo_draws(1,4000,DEF,RD)          # draws of Table 5, default regime
    for name,kw in [("check_two",{}),("check_lumped",dict(arch="lumped"))]:
        R[name]=rep(is_xor(simulate(p1,**kw)[0]).sum(),4000); print(name,R[name],flush=True)
    for name,kw in [("cable_sum",dict(arch="cable_sum",ga=ga)),("cable_prox",dict(arch="cable_prox",ga=ga))]:
        R[name]=rep(is_xor(simulate(p,**kw)[0]).sum(),4000); print(name,R[name],flush=True)
    # point neuron: gate reads soma voltage; threshold drawn over the whole soma range
    pp=draws(rng,4000,DEF,dict(RD,th=(-65,0)))
    R["point"]=rep(is_xor(simulate(pp,arch="point")[0]).sum(),4000); print(R["point"],flush=True)
    pc=repo_draws(5,400,COR,RC)       # draws of Table 5, corrected regime
    for name,kw in [("cor_two",{}),("cor_lumped",dict(arch="lumped")),("cor_lumped_dend",dict(arch="lumped",shunt="dend"))]:
        R[name]=rep(is_xor(simulate(pc,**kw)[0]).sum(),400); print(name,R[name],flush=True)
    # asymmetric inputs: (strong on branch 1 alone) and (weak on both)
    mult=[0.5,0.6,0.7,0.8,0.9,1,2,3,4,5,6,8,10]
    c,pk=simulate(dict(DEF,ge=1.3*np.array(mult)),x1=np.array([1.,1.]),x2=np.array([0.,1.]))
    R["input_strength"]={str(m):dict(spikes=c[i].tolist(),passive_peak_mV=[round(float(v),3) for v in pk[i]]) for i,m in enumerate(mult)}
    base=dict(ge=(.9,1.7),gs=(28,52),gc=(2.6,4.8),th=(-20,0),sl=(2,6),EL=(-68,-62),Vth=(-53,-47),tau=(7,13))
    R["sobol_default_check"]=sobol(DEF,base); print(R["sobol_default_check"],flush=True)
    cr=dict(ge=(10.4,19.6),gs=(42,78),gc=(8.4,15.6),th=(18.52,38.52),sl=(2,6),EL=(-73.21,-67.21),Vth=(-42.25,-36.25),tau=(16.86,31.3))
    R["sobol_corrected"]=sobol(COR,cr); 
    # exploratory Fisher tests from the counts reported in Section 3.8
    R["fisher"]={f"{box}_wide_vs_s{s}":float(f"{fisher_exact([[g,50-g],[o,200-o]])[1]:.2g}")
      for box,g,o0,o1 in [("A",45,200,74),("B",19,200,137),("C",11,200,139)] for s,o in [(0,o0),(1,o1)]}
    print(json.dumps(R,indent=1)); json.dump(R,open("revision_controls_results.json","w"),indent=1)
