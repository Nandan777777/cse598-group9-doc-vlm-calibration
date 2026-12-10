"""Reproduces the report's Figure 1 and the numbers in Tables 1-2 from results_v2/raw_v2.csv.
Run after analyze_v2.py. Takes ~3 min on a laptop CPU (document-level bootstrap, 2,000 resamples)."""
import numpy as np, pandas as pd, json, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
src=open('analyze_v2.py').read()
exec(src.split('dev, test = d[d.split')[0])
dev,test=d[d.split=="dev"],d[d.split=="test"]
O=ORDER; L=["Original","35%","25%","15%","10%"]
allm=d.groupby("condition",observed=True)[["correct_anls","correct_em","conf_token","conf_verbal"]].mean().reindex(O)
print(allm.round(3))
R={}
rngb=np.random.default_rng(1)
def boot(g,fn,B=2000):
    grp={k:x for k,x in g.groupby("doc_id")}; ks=list(grp)
    v=np.array([fn(pd.concat([grp[k] for k in rngb.choice(ks,len(ks))])) for _ in range(B)],float)
    return np.nanpercentile(v,2.5),np.nanpercentile(v,97.5)
gate={}
for sig in ["conf_token","conf_verbal"]:
    dc=dev[dev.condition=="clean"].dropna(subset=[sig]); f=fit_map(dc[sig].values,dc[CORRECT].values)
    t=threshold_for_precision(f(dc[sig].values),dc[CORRECT].values)
    rows=[]
    for c in O:
        g=test[test.condition==c].dropna(subset=[sig])
        def st(s):
            p=f(s[sig].values); a=p>=t; y=s[CORRECT].values
            return a.mean(), (y[a].mean() if a.any() else np.nan), (a&(y==0)).mean()
        acc_,prec,wa=st(g)
        plo,phi=boot(g,lambda s:st(s)[1]); wlo,whi=boot(g,lambda s:st(s)[2])
        rows.append(dict(cond=c,n=len(g),accepted=acc_,n_acc=int(round(acc_*len(g))),prec=prec,prec_lo=plo,prec_hi=phi,wrongacc=wa,wa_lo=wlo,wa_hi=whi))
    gate[sig]=(t,pd.DataFrame(rows)); print(sig,"threshold",round(t,3)); print(pd.DataFrame(rows).round(3).to_string(index=False))
g2=test[test.condition.isin(["clean","res_0.10"])]
def chg(x,col):
    a=x[x.condition=="res_0.10"]; b=x[x.condition=="clean"]
    return (a[col].mean()-a[CORRECT].mean())-(b[col].mean()-b[CORRECT].mean())
for col in ["conf_verbal","conf_token"]:
    print(col,"overconf change (test)",round(chg(g2,col),3),np.round(boot(g2,lambda x:chg(x,col)),3))
print(pd.read_csv('results_v2/summary_v2.csv')[['signal','condition','accuracy','ece_raw','ece_cleanfit','ece_cleanfit_lo','ece_cleanfit_hi','ece_mixedfit','ece_oracle','auroc']].round(3).to_string(index=False))
print(pd.read_csv('results_v2/gate_v2.csv').round(3).to_string(index=False))
print("docs",d.doc_id.nunique(),"dev",len(dev_docs),"rows kept",len(d),"broken",n_broken)

# ---- figure ----
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#888","axes.labelcolor":"#333","xtick.color":"#333","ytick.color":"#333"})
B_,O_,G_="#257de0","#f47230","#00b894"; x=np.arange(5)
fig,ax=plt.subplots(1,2,figsize=(6.9,2.45))
a=ax[0]; a.yaxis.grid(True,color="#e6e6e6",lw=.6); a.set_axisbelow(True)
a.fill_between(x,allm.correct_anls*100,allm.conf_verbal*100,color=O_,alpha=.12,lw=0)
for col,c,n in [("conf_verbal",O_,"Verbalized"),("conf_token",G_,"Token prob."),("correct_anls",B_,"Accuracy")]:
    a.plot(x,allm[col]*100,"-o",color=c,lw=1.6,ms=4,mec="white",mew=.8)
    a.text(4.12,allm[col].iloc[-1]*100,n,color=c,va="center",fontsize=8,fontweight="bold")
a.set_xticks(x,L); a.set_xlim(-.3,5.4); a.set_ylim(0,104); a.set_ylabel("Mean (%)"); a.set_xlabel("Resolution (fraction of original)")
a.set_title("(a) Accuracy vs. confidence (all 200 questions)",fontsize=8.5,loc="left")
a=ax[1]; a.yaxis.grid(True,color="#e6e6e6",lw=.6); a.set_axisbelow(True); w=.38
for k,(sig,c,n) in enumerate([("conf_verbal",O_,"Verbalized gate"),("conf_token",G_,"Token-prob. gate")]):
    df=gate[sig][1]; v=df.wrongacc*100; lo=df.wa_lo*100; hi=df.wa_hi*100
    a.bar(x+(k-.5)*w,v,w*.95,color=c,label=n,yerr=[v-lo,hi-v],error_kw=dict(lw=.7,capsize=1.5,ecolor="#555"))
a.set_xticks(x,L); a.set_ylabel("Wrong & auto-accepted (% of all)"); a.set_xlabel("Resolution (fraction of original)")
a.set_title("(b) Errors passed by the gate (test documents)",fontsize=8.5,loc="left"); a.legend(frameon=False,fontsize=7.5,loc="upper left")
fig.tight_layout(pad=.4); fig.savefig("results_v2/fig_report.pdf"); fig.savefig("results_v2/fig_report.png",dpi=200)
