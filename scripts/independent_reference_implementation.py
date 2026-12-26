"""Independent re-implementation of Eqs. 3-7 of the manuscript (two passive branches, sigmoid shunt gate on the soma,
leaky integrate-and-fire soma, fixed-step RK4). It is NOT the repository code; it was written from the manuscript equations
to check the reported numbers and to draw Fig. 7 and Fig. 13. Run:  python independent_reference_implementation.py"""
import numpy as np
def sim(x1,x2,gexc=1.3,gc=3.7,gsh=40.0,vth_s=-10.0,slope=4.0,EL=-65.0,Esyn=0.0,Esh=None,tau=10.0,Vth=-50.0,Vreset=-65.0,tref=2.0,T=50.0,dt=0.1,spiking=True,record=False):
    Esh=EL if Esh is None else Esh
    def gs(vsum): return gsh/(1+np.exp(-(vsum-(vth_s-EL))/slope))
    def f(y):
        d1,d2,s=y
        a=(-(d1-EL)+gexc*x1*(Esyn-d1))/tau
        b=(-(d2-EL)+gexc*x2*(Esyn-d2))/tau
        g=gs((d1-EL)+(d2-EL))
        c=(-(s-EL)+gc*((d1-s)+(d2-s))-g*(s-Esh))/tau
        return np.array([a,b,c]),g
    y=np.array([EL,EL,EL],float); n=int(round(T/dt)); ref=0.0; spikes=[]; peak=-1e9; tr=[]; gl=[]
    for i in range(n):
        if spiking and ref>0:
            y[2]=Vreset; ref-=dt
        else:
            k1,_=f(y);k2,_=f(y+dt/2*k1);k3,_=f(y+dt/2*k2);k4,_=f(y+dt*k3)
            y=y+dt/6*(k1+2*k2+2*k3+k4)
            if spiking and y[2]>=Vth:
                spikes.append((i+1)*dt); y[2]=Vreset; ref=tref-dt
        peak=max(peak,y[2])
        if record: tr.append(y.copy()); gl.append(f(y)[1])
    out=dict(n=len(spikes),first=spikes[0] if spikes else None,peak=peak)
    if record: out['tr']=np.array(tr); out['g']=np.array(gl)
    return out
def table(**kw): return [sim(a,b,**kw)['n'] for a,b in [(0,0),(1,0),(0,1),(1,1)]]

def _check():
    assert table()==[0,6,6,0]
    assert abs(sim(1,0,spiking=False)['peak']+49.574)<5e-4 and abs(sim(1,1,spiking=False)['peak']+51.039)<5e-4
    assert abs(sim(1,0)['first']-15.2)<1e-9
    cor=dict(gexc=15,gc=12,gsh=60,vth_s=28.524,EL=-70.213,tau=24.076,Vth=-39.25,T=200)
    assert table(**cor)==[0,35,35,0]
    assert abs(sim(1,0,spiking=False,**cor)['peak']+38.64)<5e-3 and abs(sim(1,1,spiking=False,**cor)['peak']+43.42)<5e-3
    assert table(gsh=0)==[0,8,8,17]
    print("all checks passed")
if __name__=='__main__': _check()
