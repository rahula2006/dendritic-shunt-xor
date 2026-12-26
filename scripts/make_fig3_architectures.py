import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import beta
def ci(k,n): return ((0 if k==0 else beta.ppf(.025,k,n-k+1))*100, beta.ppf(.975,k+1,n-k)*100)
lab=["Two-branch, somatic shunt","Two-branch, dendritic shunt","Lumped, somatic shunt","Lumped, dendritic shunt","Explicit product","No shunt"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42,"ps.fonttype":42})
fig,ax=plt.subplots(1,2,figsize=(6.5,2.6),sharey=True)
for a,d,n,l in zip(ax,[[244,0,314,0,2434,0],[60,0,36,0,226,0]],[4000,400],"ab"):
    for i,k in enumerate(d):
        v=100*k/n; lo,hi=ci(k,n); a.barh(i,v,color="#0072B2",height=.6)
        a.errorbar(v,i,xerr=[[v-lo],[hi-v]],color="k",capsize=2,lw=1); a.text(hi+1,i,f"{v:.1f}%",va="center")
    a.set_xlim(0,80); a.set_xlabel("Parameter draws giving XOR (%)"); a.spines[["top","right"]].set_visible(False)
    a.text(0,1.03,l,transform=a.transAxes,fontweight="bold",fontsize=10)
ax[0].set_yticks(range(6),lab); ax[0].invert_yaxis(); plt.tight_layout()
plt.savefig("figures/Fig3_600.png",dpi=600); plt.savefig("figures/Fig3.eps")
plt.savefig("figures/Fig3.tif",dpi=600,pil_kwargs={"compression":"tiff_lzw"})
