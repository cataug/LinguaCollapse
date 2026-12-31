#!/usr/bin/env python3
"""LinguaCollapse: 20 publication figures; read-only tables, no inference."""
import csv, json, os, tempfile
from pathlib import Path
from collections import Counter
from itertools import combinations
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path.cwd()
V1 = ROOT/"outputs/confirm_acl_v1"
V2 = ROOT/"outputs/confirm_acl_repaired"
OUT = ROOT/"FIGURES"
MODELS = ["gemma","mistral","qwen"]
ARMS = ["multi_en","multi_native","para_en"]
CONDS = ["mono_en"]+ARMS
SC = ["alias","panel","leave_generator_out"]
METHODS = ["majority","at_least_two","union","medoid","oracle_best_single"]
QA_ARMS = ["en","de","ru","zh_cn","native_de","native_ru","native_zh_cn","para1","para2","para3"]
L = dict(zip(MODELS,["Gemma","Mistral","Qwen"])) | dict(zip(CONDS,["EN repeats","Multi / EN","Multi / native","EN paraphrases"])) | dict(zip(SC,["Alias","LLM panel","Leave-generator-out"])) | dict(zip(METHODS,["Majority","≥2 votes","Union","Medoid","Oracle"])) | dict(zip(QA_ARMS,["EN","DE→EN","RU→EN","ZH→EN","DE→DE","RU→RU","ZH→ZH","Para 1","Para 2","Para 3"]))
CREAM = "#FAF8F2"; PAPER = "#FFFDF7"; INK = "#20251F"; MUTED="#69736E"; WARM="#BF7758"
C = dict(zip(MODELS,plt.cm.viridis([.12,.44,.72])))
A = dict(zip(CONDS,plt.cm.viridis([.10,.38,.65,.88])))
MC = dict(zip(METHODS,plt.cm.viridis([.09,.28,.48,.68,.86])))
COLOR_SC = dict(zip(SC,plt.cm.viridis([.14,.48,.79])))
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":13,"axes.titlesize":15,"axes.labelsize":13,"xtick.labelsize":11,"ytick.labelsize":11,"legend.fontsize":10,"figure.titlesize":18,"figure.facecolor":CREAM,"axes.facecolor":PAPER,"savefig.facecolor":CREAM,"axes.edgecolor":INK,"axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,"text.color":INK,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":"#DCDDD4","grid.alpha":.65,"grid.linewidth":.6,"axes.axisbelow":True,"pdf.fonttype":42,"ps.fonttype":42,"legend.frameon":True,"legend.facecolor":"white","legend.edgecolor":"#D8D7CE","legend.framealpha":1.0,"figure.constrained_layout.use":True})

def load(root,name):
    p=root/"STATS"/(name+".csv")
    if not p.is_file(): raise FileNotFoundError(p)
    with p.open(encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f))
def sel(rows,**kw):
    return [r for r in rows if all(r.get(k)==str(v) for k,v in kw.items())]
def one(rows,**kw):
    a=sel(rows,**kw)
    if len(a)!=1: raise ValueError(f"Expected one row, got {len(a)}: {kw}")
    return a[0]
def num(r,k):
    v=r.get(k,"")
    return float(v) if v not in ("",None) else np.nan
def avg(rows,k): return float(np.nanmean([num(r,k) for r in rows])) if rows else np.nan
def fig(title,shape=(1,1),size=(10,5.5)):
    f,axs=plt.subplots(*shape,figsize=size,squeeze=False,layout="constrained")
    f.suptitle(title,fontweight="bold")
    for i,ax in enumerate(axs.flat):
        if len(axs.flat)>1: ax.set_title("",loc="left")
    return f,axs
def panel(ax,i,title): ax.set_title(f"{chr(97+i)})  {title}",loc="left",fontweight="bold")
def zero(ax,vertical=False):
    (ax.axvline if vertical else ax.axhline)(0,c=INK,lw=1,zorder=1)
def heat(f,ax,z,xt,yt,label,fmt=".1f",div=False,vmin=None,vmax=None,annot=True):
    z=np.asarray(z,float)
    if div:
        lim=max(float(np.nanmax(np.abs(z))),.001) if vmax is None else vmax
        im=ax.imshow(z,cmap="BrBG",norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim),aspect="auto")
    else:
        im=ax.imshow(z,cmap="viridis",vmin=vmin,vmax=vmax,aspect="auto")
    ax.set_xticks(range(len(xt)),xt,rotation=35,ha="right")
    ax.set_yticks(range(len(yt)),yt)
    ax.grid(False)
    if annot:
        for (i,j),v in np.ndenumerate(z):
            if np.isfinite(v):
                rgb=im.cmap(im.norm(v))[:3]; lum=.2126*rgb[0]+.7152*rgb[1]+.0722*rgb[2]
                ax.text(j,i,format(v,fmt),ha="center",va="center",fontsize=10,color="black" if lum>.55 else "white")
    f.colorbar(im,ax=ax,shrink=.82,label=label,pad=.03)
    return im
def forest(ax,r,y,color,scale=100,marker="o",label=None):
    m,lo,hi=[scale*num(r,k) for k in ("estimate","ci95_low","ci95_high")]
    ax.errorbar(m,y,xerr=[[max(0,m-lo)],[max(0,hi-m)]],fmt=marker,color=color,elinewidth=2,capsize=4,markersize=7,label=label,zorder=3)
def dots(ax,x,y,**kw): return ax.scatter(x,y,edgecolors="white",linewidths=.8,zorder=4,**kw)
def ns(rows,m,k=4,a="multi_en",s="alias",sub="all"):
    return one(rows,dataset="mkqa",model=m,K=k,arm=a,scoring=s,subset=sub)
def st(rows,m,metric,a="multi_en",s="alias",sub="all"):
    return one(rows,dataset="mkqa",model=m,arm=a,scoring=s,subset=sub,metric=metric)
def ar(m,a,me,k=4,al="semantic_0.90",s="alias"):
    return one(AG,dataset="mkqa",model=m,arm=a,method=me,K=k,alignment=al,scoring=s)
def qa_rate(rows,m,a): return 100*avg([{"v":float(r["parse"]=="invalid")} for r in sel(rows,model=m,arm=a)],"v")
def hpair(rows,m,k=4,a="multi_en",s="alias"): return sel(rows,dataset="mkqa",model=m,K=k,arm=a,scoring=s)
def model_legend(ax): ax.legend(handles=[Line2D([0],[0],marker="o",lw=0,color=C[m],label=L[m]) for m in MODELS],loc="best")
def save(f,idx,name):
    stem=f"LC{idx:02d}_{name}"
    f.savefig(TMP/(stem+".pdf"),bbox_inches="tight")
    f.savefig(TMP/(stem+".png"),dpi=300,bbox_inches="tight")
    plt.close(f); names.append(stem); print(f"[{idx:02d}/20] {stem}",flush=True)

for p in (V1,V2):
    if not (p/"COMPLETED.json").exists(): raise RuntimeError(f"Incomplete run: {p}")
    manifest=json.loads((p/"COMPLETED.json").read_text())
    if manifest.get("mock") and os.environ.get("LC_FIG_TEST")!="1": raise RuntimeError("Mock data prohibited")
N0=load(V1,"NULL_SUMMARY"); N=load(V2,"NULL_SUMMARY")
S0=load(V1,"STATISTICS"); S=load(V2,"STATISTICS")
D=load(V2,"NULL_DETAIL"); AG=load(V2,"AGGREGATION_SUMMARY")
AD=load(V2,"AGGREGATION_DETAIL")
Q0=load(V1,"GENERATION_AUDIT"); Q=load(V2,"GENERATION_AUDIT")
J0=load(V1,"AGREEMENT"); J=load(V2,"AGREEMENT")
JV=load(V2,"JUDGE_VOTES"); P=load(V2,"PARAPHRASE_STATISTICS")
T=load(V2,"TOKEN_MATCH_SUMMARY")
SCREEN=load(V2,"QUESTION_SCREEN")
R=json.loads((V2/"REPAIR_MANIFEST.json").read_text())["qa"]
OUT.mkdir(exist_ok=True)
names=[]
TMP=Path(tempfile.mkdtemp(prefix=".lingua20_",dir=OUT))

# 01 — frozen primary & repair sensitivity: forest + residual equivalence band.
f,ax=fig("Extra consensus loss: frozen experiment and recovery sensitivity",(1,2),(14,5.1))
for j,met in enumerate(["observed_excess","multi_residual"]):
    a=ax[0,j]
    if j: a.axvspan(-2,2,color=C["qwen"],alpha=.12,label="±2 pp reference band")
    for i,m in enumerate(MODELS):
        forest(a,st(S0,m,met),i+.13,C[m],marker="s")
        forest(a,st(S,m,met),i-.13,C[m],marker="o")
    zero(a,True); a.set_yticks(range(3),[L[m] for m in MODELS]); a.invert_yaxis()
    a.set_xlabel("Extra loss (pp)" if not j else "Residual (pp)")
    panel(a,j,["Observed effect","Residual after decomposition"][j])
    a.legend(handles=[Line2D([0],[0],marker="s",color=INK,lw=0,label="Frozen V1"),Line2D([0],[0],marker="o",color=INK,lw=0,label="Recovered")],loc="best")
save(f,1,"primary_forest")

# 02 — trajectories from accessible to retained gold facts; distinct from practical clustering.
f,ax=fig("Accessible correct answers versus majority-retained answers",(1,3),(15,5.5))
retention_max=max(100*num(ns(N,m),k) for m in MODELS for k in ["mono_union","mono_majority","multi_union","multi_majority"])
for i,m in enumerate(MODELS):
    a=ax[0,i]; r=ns(N,m)
    for arm,col,x in [("mono",A["mono_en"],np.array([0,1])),("multi",A["multi_en"],np.array([0,1]))]:
        vals=[100*num(r,arm+"_union"),100*num(r,arm+"_majority")]
        a.plot(x,vals,"o-",lw=3,ms=9,color=col,label="EN repeats" if arm=="mono" else "Multi / EN")
        for xx,yy in zip(x,vals): a.annotate(f"{yy:.1f}",(xx,yy),xytext=(8,0),textcoords="offset points",va="center",fontsize=11)
    a.set_xticks([0,1],["Union","Majority"]); a.set_xlim(-.2,1.28); a.set_ylim(0,min(108,retention_max+12))
    a.set_ylabel("Gold fact recall (%)"); panel(a,i,L[m]); a.legend(loc="lower left")
save(f,2,"gold_retention_slopes")

# 03 — exact accounting waterfall.
f,ax=fig("Probability decomposition of excess consensus loss",(1,3),(15,5.6))
for i,m in enumerate(MODELS):
    a=ax[0,i]; r=ns(N,m); vals=np.array([num(r,k) for k in ["marginal_effect","finite_correction","multi_residual"]])*100
    bas=np.r_[0,np.cumsum(vals)[:-1]]
    for j,(b,v) in enumerate(zip(bas,vals)):
        a.bar(j,v,bottom=b,color=C[m] if v>=0 else WARM,width=.65,edgecolor="white")
        a.plot([j+.325,j+.675],[b+v,b+v],color=MUTED,ls="--",lw=1)
        a.annotate(f"{v:+.2f}",(j,b+v),xytext=(0,8 if j==0 else -18-8*(j-1)),textcoords="offset points",ha="center",fontsize=10)
    total=100*num(r,"observed_excess"); a.bar(3,total,color=INK,width=.65)
    a.text(3,total+1,f"{total:.2f}",ha="center",fontsize=11,fontweight="bold")
    a.set_xticks(range(4),["Marginal","Finite N","Residual","Observed"],rotation=35,ha="right")
    a.set_ylim(-1,max(vals[0],total)+5); a.set_ylabel("Contribution (pp)"); panel(a,i,L[m]); zero(a)
save(f,3,"decomposition_waterfall")

# 04 — response budget & multilingual arm interactions.
f,ax=fig("Budget-dependent excess loss across query conditions",(1,3),(15,5.2))
for i,m in enumerate(MODELS):
    a=ax[0,i]
    for arm in ARMS:
        y=[100*num(ns(N,m,k,arm),"observed_excess") for k in [2,3,4]]
        a.plot([2,3,4],y,marker="o",lw=2.5,color=A[arm],label=L[arm])
    a.set_xticks([2,3,4]); a.set_xlabel("Generations (K)"); a.set_ylabel("Excess loss (pp)"); panel(a,i,L[m]); zero(a)
    if i==2:a.legend()
save(f,4,"budget_loss_trajectories")

# 05 — residual sensitivity across independent-marginal null variants.
f,ax=fig("Residual diagnostics: original pairing, re-pairing and cross-fitting",(1,2),(14,5.4))
metrics=["multi_residual","random_pair_residual","crossfit_residual"]; labs=["Index-paired","Random pairing","Cross-fit"]
z=[[100*num(ns(N,m),k) for k in metrics] for m in MODELS]
heat(f,ax[0,0],z,labs,[L[m] for m in MODELS],"Mean residual (pp)",fmt="+.3f",div=True)
panel(ax[0,0],0,"Empirical residuals")
a=ax[0,1]; a.axvspan(-2,2,color=C["qwen"],alpha=.12)
for i,m in enumerate(MODELS):
    for j,k in enumerate(["multi_residual","crossfit_residual"]):
        forest(a,st(S,m,k),i+(.13 if j==0 else -.13),C[m],marker=["o","D"][j])
zero(a,True); a.set_yticks(range(3),[L[m] for m in MODELS]);a.invert_yaxis();a.set_xlabel("Residual (pp), 95% CI")
a.legend(handles=[Line2D([0],[0],marker="o",lw=0,color=INK,label="Paired"),Line2D([0],[0],marker="D",lw=0,color=INK,label="Cross-fit")]);panel(a,1,"Question-bootstrap intervals")
save(f,5,"residual_diagnostics")

# 06 — per-question null calibration (same draws for main null).
f,ax=fig("Question-level calibration of the in-sample marginal null",(1,3),(15,5.2))
for i,m in enumerate(MODELS):
    a=ax[0,i]; rr=hpair(D,m); x=np.array([100*num(r,"expected_excess") for r in rr]); y=np.array([100*num(r,"observed_excess") for r in rr])
    lim=[min(x.min(),y.min(),0)-3,max(x.max(),y.max(),0)+3]
    h=a.hexbin(x,y,gridsize=19,cmap="viridis",mincnt=1,linewidths=0,extent=lim+lim)
    a.plot(lim,lim,ls="--",color=WARM,lw=1.5);a.set_xlim(lim);a.set_ylim(lim);a.set_aspect("equal",adjustable="box")
    a.set_xlabel("Expected (pp)");a.set_ylabel("Observed (pp)");panel(a,i,L[m])
    f.colorbar(h,ax=a,shrink=.68,label="Questions")
save(f,6,"question_null_calibration")

# 07 — distributions and directional prevalence.
f,ax=fig("Heterogeneity of question-level consensus loss",(1,2),(14,5.3))
a=ax[0,0]; b=ax[0,1]
for i,m in enumerate(MODELS):
    v=np.array([100*num(r,"observed_excess") for r in hpair(D,m)])
    if np.ptp(v)>0:
        parts=a.violinplot(v,positions=[i],widths=.75,showextrema=False,showmedians=True)
        for body in parts["bodies"]:body.set_facecolor(C[m]);body.set_alpha(.65)
        parts["cmedians"].set_color(INK)
    else: a.scatter(i,v[0],color=C[m])
    dots(a,i,v.mean(),color=INK,s=55)
    p=np.array([(v< -1e-8).mean(),(abs(v)<=1e-8).mean(),(v>1e-8).mean()])*100
    for j,col in enumerate([WARM,"#D9D9CE",C["qwen"]]): b.barh(i,p[j],left=p[:j].sum(),color=col,edgecolor=CREAM)
a.set_xticks(range(3),[L[m] for m in MODELS]);a.set_ylabel("Question excess loss (pp)");zero(a);panel(a,0,"Distribution; dot = mean")
b.set_yticks(range(3),[L[m] for m in MODELS]);b.invert_yaxis();b.set_xlabel("Questions (%)");b.set_xlim(0,100)
b.legend(handles=[Patch(color=WARM,label="Negative"),Patch(color="#D9D9CE",label="Zero"),Patch(color=C["qwen"],label="Positive")],loc="lower right");panel(b,1,"Direction of the effect")
save(f,7,"question_heterogeneity")

# 08 — scoring sensitivity and leave-generator-out assessment.
f,ax=fig("Excess loss under alternative reference-matching protocols",(1,2),(14,6))
for i,metric in enumerate(["observed_excess","multi_residual"]):
    a=ax[0,i]
    if i:a.axvspan(-2,2,color=C["qwen"],alpha=.10)
    for j,m in enumerate(MODELS):
        for l,s in enumerate(SC):
            forest(a,st(S,m,metric,s=s),j+(l-1)*.18,COLOR_SC[s],marker=["o","s","D"][l])
    a.set_yticks(range(3),[L[m] for m in MODELS]);a.invert_yaxis();zero(a,True);a.set_xlabel("Effect (pp), 95% CI");panel(a,i,["Observed excess","Residual"][i])
    if i==0:a.legend(handles=[Line2D([0],[0],color=COLOR_SC[s],marker=mk,lw=0,label=L[s]) for s,mk in zip(SC,["o","s","D"])])
save(f,8,"scoring_robustness")

# 09 — paired paraphrase control and residual.
f,ax=fig("Language variation versus validated English paraphrases",(1,2),(14,5.8))
for i,metric in enumerate(["delta_loss_vs_para","delta_residual_vs_para"]):
    a=ax[0,i]
    if i:a.axvspan(-2,2,color=C["qwen"],alpha=.12)
    for j,m in enumerate(MODELS):
        for l,s in enumerate(SC):
            r=one(P,dataset="mkqa",model=m,metric=metric,scoring=s)
            forest(a,r,j+(l-1)*.18,COLOR_SC[s],marker=["o","s","D"][l])
    a.set_yticks(range(3),[L[m] for m in MODELS]);a.invert_yaxis();zero(a,True);a.set_xlabel("Multi − paraphrase (pp), 95% CI")
    panel(a,i,["Consensus loss contrast","Residual contrast"][i])
    if i==0:a.legend(handles=[Line2D([0],[0],color=COLOR_SC[s],marker=mk,lw=0,label=L[s]) for s,mk in zip(SC,["o","s","D"])])
save(f,9,"paraphrase_paired_forest")

# 10 — original invalid recovery fate, not a new sample.
f,ax=fig("Format recovery: outcomes and remaining invalid rates",(1,2),(14,5.5))
a,b=ax.flat
for i,m in enumerate(MODELS):
    r=R[m]; n=r["original_invalid"]; counts=[r[k] for k in ["cpu_recovered","gpu_recovered","remaining_invalid"]]
    cs=[plt.cm.viridis(.65),plt.cm.viridis(.30),WARM]
    for j,v in enumerate(counts):
        a.barh(i,100*v/max(n,1),left=100*sum(counts[:j])/max(n,1),color=cs[j],edgecolor=CREAM)
        if 100*v/max(n,1)>10:a.text(100*(sum(counts[:j])+v/2)/max(n,1),i,str(v),ha="center",va="center",color="white",fontsize=11,fontweight="bold")
    u=100*r["original_invalid_rate"];v=100*r["final_invalid_rate"]
    b.plot([u,v],[i,i],color=C[m],lw=3);dots(b,[u,v],[i,i],color=[WARM,C[m]],s=65)
    b.annotate(f"{u:.2f}%",(u,i),xytext=(5,7),textcoords="offset points",fontsize=10)
    b.annotate(f"{v:.2f}%",(v,i),xytext=(5,-13),textcoords="offset points",fontsize=10)
for a1 in [a,b]:a1.set_yticks(range(3),[L[m] for m in MODELS]);a1.invert_yaxis()
a.set_xlim(0,100);a.set_xlabel("Originally invalid responses (%)")
a.legend(handles=[Patch(color=c,label=l) for c,l in zip(cs,["CPU parse","GPU retry","Still invalid"])],loc="upper center",bbox_to_anchor=(.5,-.15),ncol=3)
b.set_xlabel("All QA responses invalid (%)");b.set_xlim(0,max(1,100*max(r["original_invalid_rate"] for r in R.values())+5))
panel(a,0,"Recovery provenance");panel(b,1,"Invalid-rate decline")
save(f,10,"recovery_provenance")

# 11 — model × arm formatting and repair.
f,ax=fig("Format errors by question and response language",(2,1),(13,7.2))
cap=max(1, max(qa_rate(Q0,m,a) for m in MODELS for a in QA_ARMS))
for i,rows in enumerate([Q0,Q]):
    z=[[qa_rate(rows,m,a) for a in QA_ARMS] for m in MODELS]
    heat(f,ax[i,0],z,[L[a] for a in QA_ARMS],[L[m] for m in MODELS],"Invalid (%)",vmin=0,vmax=cap)
    panel(ax[i,0],i,["Frozen V1","Recovered sensitivity run"][i])
save(f,11,"format_arm_heatmaps")

# 12 — precision–recall shift on semantic clustering; oracle separated.
f,ax=fig("Precision–recall shift from repeated English to multilingual queries",(1,3),(16,5.8))
for i,m in enumerate(MODELS):
    a=ax[0,i]
    for me in METHODS:
        r1=ar(m,"mono_en",me);r2=ar(m,"multi_en",me)
        x=[100*num(r,"recall") for r in [r1,r2]];y=[100*num(r,"precision") for r in [r1,r2]]
        a.annotate("",xy=(x[1],y[1]),xytext=(x[0],y[0]),arrowprops={"arrowstyle":"->","color":MC[me],"lw":1.6,"ls":"--" if me=="oracle_best_single" else "-"})
        dots(a,x[0],y[0],color=MC[me],marker="s",s=45);dots(a,x[1],y[1],color=MC[me],marker="o",s=65)
    a.set_xlabel("Recall (%)");a.set_ylabel("Precision (%)");panel(a,i,L[m])
    if i==2:a.legend(handles=[Patch(color=MC[m],label=("Oracle (gold)" if m=="oracle_best_single" else L[m])) for m in METHODS]+[Line2D([0],[0],marker="s",lw=0,color=INK,label="EN"),Line2D([0],[0],marker="o",lw=0,color=INK,label="Multi / EN")],loc="best",fontsize=9)
save(f,12,"precision_recall_arrows")

# 13 — budget curves by aggregation; non-oracle methods.
f,ax=fig("Call-budget response: F1 of four practical aggregators",(2,2),(13,9))
for i,me in enumerate(METHODS[:4]):
    a=ax.flat[i]
    for arm in CONDS:
        y=[100*np.mean([num(ar(m,arm,me,k),"f1") for m in MODELS]) for k in [2,3,4]]
        a.plot([2,3,4],y,"o-",color=A[arm],label=L[arm],lw=2.4)
    a.set_xticks([2,3,4]);a.set_xlabel("Generations (K)");a.set_ylabel("Macro F1 (%)");panel(a,i,L[me])
    if i==0:a.legend()
save(f,13,"aggregator_budget_curves")

# 14 — exact vs semantic clustering delta.
f,ax=fig("Semantic alignment: changes to practical aggregation F1",(1,3),(17,5.6))
zz=np.array([[[100*(num(ar(m,a,me),"f1")-num(ar(m,a,me,al="string"),"f1")) for me in METHODS[:4]] for a in CONDS] for m in MODELS])
lim=max(float(np.nanmax(abs(zz))),.01)
for i,m in enumerate(MODELS):
    heat(f,ax[0,i],zz[i],[L[me] for me in METHODS[:4]],[L[a] for a in CONDS],"Δ F1 (pp)",fmt="+.1f",div=True,vmax=lim)
    panel(ax[0,i],i,L[m])
save(f,14,"semantic_alignment_delta")

# 15 — question-level paired practical improvement.
f,ax=fig("Question-level paired benefit of medoid over majority",(1,3),(15,5.5))
for i,m in enumerate(MODELS):
    a=ax[0,i]
    for j,arm in enumerate(ARMS):
        def look(me):return {r["qid"]:num(r,"f1") for r in sel(AD,dataset="mkqa",model=m,K=4,arm=arm,method=me,alignment="semantic_0.90",scoring="alias")}
        u,v=look("medoid"),look("majority");q=sorted(u.keys()&v.keys());z=np.array([100*(u[t]-v[t]) for t in q])
        if np.ptp(z)>0:
            bp=a.boxplot(z,positions=[j],widths=.5,patch_artist=True,showfliers=False)
            bp["boxes"][0].set_facecolor(A[arm]);bp["boxes"][0].set_alpha(.7);bp["medians"][0].set_color(INK)
        else: a.scatter(j,z[0],color=A[arm])
        dots(a,j,z.mean(),color=INK,s=50)
    zero(a);a.set_xticks(range(3),[L[x] for x in ARMS],rotation=25,ha="right");a.set_ylabel("Medoid − majority F1 (pp)");panel(a,i,L[m])
save(f,15,"medoid_paired_gain")

# 16 — token-matched trade-offs; markers reflect matching coverage.
f,ax=fig("Cost-matched sensitivity: recall and F1 (size = matching coverage)",(1,3),(15,5.4))
for i,m in enumerate(MODELS):
    a=ax[0,i]
    for arm,mk in zip(ARMS,["o","s","D"]):
        for me in ["majority","union","medoid"]:
            r=one(T,dataset="mkqa",model=m,K=4,arm=arm,method=me)
            dots(a,100*num(r,"delta_recall"),100*num(r,"delta_f1"),color=MC[me],marker=mk,s=50+150*num(r,"coverage"),alpha=.9)
    zero(a);zero(a,True);a.set_xlabel("Δ Recall (pp)");a.set_ylabel("Δ F1 (pp)");panel(a,i,L[m])
    if i==2:a.legend(handles=[Patch(color=MC[me],label=L[me]) for me in ["majority","union","medoid"]]+[Line2D([0],[0],marker=mk,color=INK,lw=0,label=L[x]) for x,mk in zip(ARMS,["o","s","D"])],fontsize=9,loc="best")
save(f,16,"token_matched_bubbles")

# 17 — per-arm tokens vs F1, fixed K = 4; transparent non-oracle comparison.
f,ax=fig("Practical performance versus realized token cost",(1,3),(16,5.6))
for i,m in enumerate(MODELS):
    a=ax[0,i]
    for arm,mk in zip(CONDS,["s","o","D","^"]):
        for me in METHODS[:4]:
            r=ar(m,arm,me);dots(a,num(r,"tokens"),100*num(r,"f1"),color=MC[me],marker=mk,s=72)
    a.set_xlabel("Mean total tokens / 4 calls");a.set_ylabel("Macro F1 (%)");panel(a,i,L[m])
    if i==2:a.legend(handles=[Patch(color=MC[me],label=L[me]) for me in METHODS[:4]]+[Line2D([0],[0],marker=mk,lw=0,color=INK,label=L[arm]) for arm,mk in zip(CONDS,["s","o","D","^"])],fontsize=9,loc="best")
save(f,17,"cost_performance_map")

# 18 — agreement on full ternary set vs fully resolved subset.
f,ax=fig("Inter-judge reliability depends on the treatment of uncertainty",(1,2),(14,5.9))
task="answer_reference_mapping"
pairs=list(combinations(MODELS,2))
a=ax[0,0]
for i,(m,n) in enumerate(pairs):
    for j,(rows,mode,col) in enumerate([(J0,"ternary",WARM),(J,"ternary",plt.cm.viridis(.36)),(J,"resolved_binary",plt.cm.viridis(.72))]):
        r=[r for r in sel(rows,task=task,dataset="all",metric="cohen_kappa",label_mode=mode) if {r["rater_a"],r["rater_b"]}=={m,n}]
        if not r:continue
        r=r[0];q={"estimate":r["value"],"ci95_low":r["ci_low"],"ci95_high":r["ci_high"]}
        forest(a,q,i+(j-1)*.19,col,scale=1,marker=["s","o","D"][j])
a.set_yticks(range(3),[L[m]+" / "+L[n] for m,n in pairs]);a.invert_yaxis();zero(a,True);a.set_xlabel("Cohen's κ (95% CI)")
a.legend(handles=[Line2D([0],[0],marker=mk,lw=0,color=col,label=lab) for mk,col,lab in [("s",WARM,"V1 ternary"),("o",plt.cm.viridis(.36),"Recovered ternary"),("D",plt.cm.viridis(.72),"Recovered resolved")]],loc="best")
n_full=one(J,task=task,dataset="all",metric="fleiss_kappa",label_mode="ternary")["n"]
resolved_rows=sel(J,task=task,dataset="all",metric="fleiss_kappa",label_mode="resolved_binary")
n_res=resolved_rows[0]["n"] if resolved_rows else "0"
panel(a,0,f"Pairwise agreement: n={int(n_full):,}; resolved n={int(n_res):,}")
b=ax[0,1]
for i,metric in enumerate(["fleiss_kappa","krippendorff_alpha_nominal"]):
    for j,(rows,mode,col) in enumerate([(J0,"ternary",WARM),(J,"ternary",plt.cm.viridis(.36)),(J,"resolved_binary",plt.cm.viridis(.72))]):
        r=sel(rows,task=task,dataset="all",metric=metric,label_mode=mode)
        if not r:continue
        b.bar(i+(j-1)*.22,num(r[0],"value"),.22,color=col,label=mode if i==0 else None)
b.set_xticks([0,1],["Fleiss κ","Krippendorff α"]);b.set_ylabel("Agreement");zero(b);panel(b,1,"Panel-level coefficients")
save(f,18,"judge_reliability")

# 19 — actual confusion matrices on all candidate labels, not conditional on resolved.
f,ax=fig("Judge disagreements over candidate–reference equivalence",(1,3),(15,5.3))
def cat(v):
    v=int(v);return 0 if v<0 else (1 if v==0 else 2)
for i,(m,n) in enumerate(pairs):
    z=np.zeros((3,3))
    for r in JV:z[cat(r[m]),cat(r[n])]+=1
    z=100*z/z.sum()
    heat(f,ax[0,i],z,["Unsure","No match","Match"],["Unsure","No match","Match"],"Candidates (%)",vmin=0,vmax=100,fmt=".1f")
    ax[0,i].set_xlabel(L[n]);ax[0,i].set_ylabel(L[m]);panel(ax[0,i],i,L[m]+" vs "+L[n])
save(f,19,"judge_confusion_ternary")

# 20 — query screening and sensitivity of effect to validated subset.
f,ax=fig("Question-equivalence filtering and robustness of the main effect",(1,2),(15,6))
a,b=ax.flat
arms=["de","ru","zh_cn","para1","para2","para3"]
for i,arm in enumerate(arms):
    rr=sel(SCREEN,arm=arm); den=len(rr); counts=Counter(int(r["panel_label"]) for r in rr)
    widths=[100*counts[k]/den if den else 0 for k in [1,0,-1]]
    for j,col in enumerate([plt.cm.viridis(.68),WARM,"#DADBD2"]): a.barh(i,widths[j],left=sum(widths[:j]),color=col,edgecolor=CREAM)
a.set_yticks(range(len(arms)),[L[k] for k in arms]);a.invert_yaxis();a.set_xlabel("Screened variants (%)")
a.legend(handles=[Patch(color=c,label=t) for c,t in zip([plt.cm.viridis(.68),WARM,"#DADBD2"],["Equivalent","Not equivalent","Unresolved"])],loc="lower right")
panel(a,0,"Panel question screening")
for i,m in enumerate(MODELS):
    for j,sub in enumerate(["all","validated"]):
        rr=st(S,m,"observed_excess",sub=sub)
        forest(b,rr,i+(j-.5)*.24,C[m],marker=["s","o"][j])
b.set_yticks(range(3),[L[m] for m in MODELS]);b.invert_yaxis();zero(b,True);b.set_xlabel("Extra loss (pp), 95% CI")
b.legend(handles=[Line2D([0],[0],marker="s",color=INK,lw=0,label="All"),Line2D([0],[0],marker="o",color=INK,lw=0,label="Validated")]);panel(b,1,"Alias-scored effect, K=4")
save(f,20,"question_equivalence_control")

assert len(names)==20 and len(set(names))==20
for stem in names:
    for suffix in [".pdf",".png"]:
        p=TMP/(stem+suffix);assert p.stat().st_size>1000,p
for p in TMP.iterdir():p.replace(OUT/p.name)
TMP.rmdir()
(OUT/"LINGUACOLLAPSE_FIGURES_MANIFEST.json").write_text(json.dumps({"figures":names,"figure_count":20,"files_per_figure":["PDF","PNG"],"source_frozen":str(V1),"source_repaired":str(V2),"note":"Recovered run is a sensitivity analysis; V1 is the frozen experiment. Figures are descriptive unless confidence intervals or tests are stated."},indent=2),encoding="utf-8")
print(f"\n[PASS] 20 PDF + 20 PNG saved under {OUT}",flush=True)
