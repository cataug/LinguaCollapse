from pathlib import Path
import csv,math,collections
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":150,"pdf.fonttype":42})
def read(path):
    with open(path,encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def val(r,k):
    try:return float(r[k])
    except (ValueError,TypeError,KeyError):return float("nan")
def save(fig,out,name):
    fig.tight_layout();fig.savefig(out/(name+".pdf"),bbox_inches="tight");fig.savefig(out/(name+".png"),dpi=220,bbox_inches="tight");plt.close(fig)
def make_plots(analysis):
    out=Path(analysis)/"FIGURES";out.mkdir(exist_ok=True)
    quality=read(Path(analysis)/"E01_language_quality.csv")
    pair=read(Path(analysis)/"E02_pairwise_summary.csv")
    support=read(Path(analysis)/"E03_fact_support_hist.csv")
    ens=read(Path(analysis)/"E07_budgeted_ensemble.csv")
    controls=read(Path(analysis)/"E04_output_language_control.csv")
    models=sorted({r["model"] for r in quality});datasets=sorted({r["dataset"] for r in quality})
    palette=plt.get_cmap("tab10")
    for ds in datasets:
        q=[r for r in quality if r["dataset"]==ds and r["prompt"]=="0" and r["sampling"]=="greedy"]
        langs=sorted({r["lang"] for r in q},key=lambda l:(l!="en",l))
        fig,ax=plt.subplots(figsize=(max(7,len(langs)*.8),3.7))
        for i,m in enumerate(models):
            for j,mode in enumerate(["english","native"]):
                ys=[next((val(r,"f1") for r in q if r["lang"]==l and r["model"]==m and r["mode"]==mode),np.nan) for l in langs]
                ax.plot(langs,ys,marker="o" if j==0 else "s",linestyle="-" if j==0 else "--",color=palette(i),label=m+" / "+mode)
        ax.set_ylim(0,1.04);ax.set_ylabel("Macro F1");ax.set_title(ds+" | factual quality by question language");ax.legend(frameon=False,ncol=2,fontsize=8)
        save(fig,out,f"01_{ds}_language_quality")
        fig,axs=plt.subplots(1,len(models),figsize=(3.45*len(models),3.5),squeeze=False)
        for ax,m in zip(axs[0],models):
            mat=np.full((len(langs),len(langs)),np.nan)
            for r in pair:
                if r["dataset"]==ds and r["model"]==m and r["mode"]=="english" and r["prompt"]=="0" and r["sample"]=="0":
                    i=langs.index(r["lang_a"]);j=langs.index(r["lang_b"]);mat[i,j]=mat[j,i]=val(r,"joint_no_hit")
            im=ax.imshow(mat,vmin=0,vmax=1,cmap="magma_r")
            for i,j in np.ndindex(mat.shape):
                if np.isfinite(mat[i,j]):ax.text(j,i,f"{mat[i,j]:.2f}",ha="center",va="center",fontsize=7,color="white" if mat[i,j]>.55 else "black")
            ax.set_xticks(range(len(langs)),langs,rotation=45,ha="right");ax.set_yticks(range(len(langs)),langs);ax.set_title(m)
        fig.colorbar(im,ax=list(axs[0]),fraction=.02,pad=.03,label="Joint zero-hit rate")
        fig.suptitle(ds+" | correlated failure (English output)")
        fig.savefig(out/f"02_{ds}_joint_errors.pdf",bbox_inches="tight");fig.savefig(out/f"02_{ds}_joint_errors.png",dpi=220,bbox_inches="tight");plt.close(fig)
        fig,ax=plt.subplots(figsize=(7,3.8))
        for i,m in enumerate(models):
            rs=[r for r in support if r["dataset"]==ds and r["model"]==m and r["mode"]=="english" and r["prompt"]=="0" and r["sample"]=="0"]
            total=sum(val(r,"n_facts") for r in rs);hist={int(r["support"]):val(r,"n_facts") for r in rs}
            xs=list(range(len(langs)+1));ax.plot(xs,[hist.get(x,0)/total if total else np.nan for x in xs],marker="o",label=m,color=palette(i))
        ax.set_xlabel("Number of question languages recovering a gold fact");ax.set_ylabel("Share of gold facts");ax.set_xticks(range(len(langs)+1));ax.set_title(ds+" | gold-fact language support");ax.legend(frameon=False)
        save(fig,out,f"03_{ds}_fact_support")
        for model in models:
            e=[r for r in ens if r["dataset"]==ds and r["model"]==model and r["prompt"]=="0"]
            if not e:continue
            policies=["english_repeat","random_languages","fixed_languages","top_accuracy_languages","complementary_languages"]
            fig,axs=plt.subplots(1,2,figsize=(10,3.7))
            for i,pol in enumerate(policies):
                rr=sorted([r for r in e if r["policy"]==pol and r["method"]=="majority"],key=lambda r:int(r["k"]))
                axs[0].plot([int(r["k"]) for r in rr],[val(r,"f1") for r in rr],marker="o",label=pol.replace("_"," "),color=palette(i))
                rr=sorted([r for r in e if r["policy"]==pol and r["method"]=="union"],key=lambda r:int(r["k"]))
                axs[1].plot([int(r["k"]) for r in rr],[val(r,"oracle_recall") for r in rr],marker="o",label=pol.replace("_"," "),color=palette(i))
            axs[0].set_ylabel("Macro F1 (majority)");axs[1].set_ylabel("Oracle gold recall (candidate pool)")
            for ax in axs:ax.set_xlabel("Number of sampled generations");ax.set_ylim(0,1.04)
            axs[1].legend(frameon=False,fontsize=7,loc="best");fig.suptitle(f"{ds} | {model} | equal draw budgets")
            save(fig,out,f"04_{ds}_{model}_budget")
            fig,ax=plt.subplots(figsize=(7,4))
            for i,method in enumerate(["majority","half","weighted"]):
                rr=sorted([r for r in e if r["policy"]=="complementary_languages" and r["method"]==method],key=lambda r:int(r["k"]))
                ax.plot([int(r["k"]) for r in rr],[val(r,"collapse_loss") for r in rr],marker="o",label=method,color=palette(i))
            ax.set_xlabel("Number of sampled generations");ax.set_ylabel("Available gold facts discarded");ax.set_ylim(0,1.04);ax.set_title(f"{ds} | {model} | consensus loss");ax.legend(frameon=False)
            save(fig,out,f"05_{ds}_{model}_collapse")
