import collections,csv,itertools,json,math,random,statistics
from pathlib import Path
import numpy as np
from .common import *
from .scoring import *
from .runner import connect

def mean(xs):
    xs=[float(x) for x in xs if x is not None and math.isfinite(float(x))]
    return float(np.mean(xs)) if xs else None
def ratio(a,b):return a/b if b else None
def fields_avg(rs,fields):
    return {f:mean([r.get(f) for r in rs]) for f in fields}
def csv_write(path,rs,fields=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if fields is None:fields=list(dict.fromkeys(k for r in rs for k in r))
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        if not fields:return
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader()
        for r in rs:w.writerow({k:jd(v) if isinstance(v,(dict,list,tuple)) else v for k,v in r.items()})
def grouped(rs,keys):
    d=collections.defaultdict(list)
    for r in rs:d[tuple(r[k] for k in keys)].append(r)
    return d
def summarize(rs,keys,metrics):
    return [{**dict(zip(keys,k)),"n":len(v),**fields_avg(v,metrics)} for k,v in sorted(grouped(rs,keys).items())]
def phi(xs,ys):
    if len(set(xs))<2 or len(set(ys))<2:return None
    return float(np.corrcoef(xs,ys)[0,1])
def jaccard(a,b):return len(a&b)/len(a|b) if a|b else None
def learn_languages(qs,by,model,ds,langs):
    # DEV ONLY. Estimate per-language F1 and unique correct-fact coverage at prompt 0/sample 1.
    dev=[q for q in qs if q["dataset"]==ds and q["split"]=="dev"]
    maps={l:{} for l in langs}; quality={l:[] for l in langs}
    for q in dev:
        rr=[by.get((q["qid"],model,l,"english",0,1)) for l in langs]
        if any(r is None for r in rr):continue
        for l,r in zip(langs,rr):
            maps[l][q["qid"]]=set(r["matches"]);quality[l].append(r["f1"])
    if not any(quality.values()):
        raise RuntimeError(f"No complete dev questions for {model}/{ds}")
    acc={l:float(np.mean(quality[l])) for l in langs}
    order=sorted(langs,key=lambda l:(-acc[l],l))
    selected=[];covered=collections.defaultdict(set)
    while len(selected)<len(langs):
        def gain(l):
            return sum(len(v-covered[qid]) for qid,v in maps[l].items())
        l=sorted([x for x in langs if x not in selected],key=lambda l:(-gain(l),-acc[l],l))[0]
        selected.append(l)
        for qid,v in maps[l].items():covered[qid].update(v)
    # Pseudocount regularization towards .5; positive weights.
    weights={l:(sum(quality[l])+1)/(len(quality[l])+2) for l in langs}
    return {"accuracy_order":order,"complementary_order":selected,"weights":weights,"dev_f1":acc,"n_dev_complete":len(quality[langs[0]])}
def bootstrap(a,b,seed,n_boot):
    d=np.array(a,dtype=float)-np.array(b,dtype=float)
    if not len(d):return {"n":0,"delta":None,"lo":None,"hi":None,"p":None}
    rng=np.random.default_rng(seed)
    boots=[]; null=[]
    for start in range(0,n_boot,250):
        z=min(250,n_boot-start)
        boots.extend(d[rng.integers(0,len(d),(z,len(d)))].mean(axis=1))
        null.extend((rng.choice([-1,1],(z,len(d)))*d).mean(axis=1))
    m=float(d.mean())
    return {"n":len(d),"delta":m,"lo":float(np.quantile(boots,.025)),"hi":float(np.quantile(boots,.975)),
            "p":(1+sum(abs(x)>=abs(m)-1e-12 for x in null))/(1+len(null))}
def holm(rows):
    inds=sorted([i for i,r in enumerate(rows) if r.get("p") is not None],key=lambda i:rows[i]["p"])
    last=0.
    for rank,i in enumerate(inds):
        last=max(last,min(1.,rows[i]["p"]*(len(inds)-rank)));rows[i]["p_holm"]=last
def analyze(run,allow_partial=False,n_boot=2000):
    run=Path(run);out=run/"analysis";out.mkdir(exist_ok=True)
    manifest=json.loads((run/"manifest.json").read_text());cfg=manifest["config"]
    qs=read_jsonl(run/"questions.jsonl");items={q["qid"]:q for q in qs}
    with connect(run/"jobs.sqlite") as db:
        statuses=dict(db.execute("SELECT status,COUNT(*) FROM jobs GROUP BY status"))
        if any(statuses.get(s,0) for s in ["pending","failed"]) and not allow_partial:
            raise RuntimeError(f"Run incomplete {statuses}; use --allow-partial only for preliminary analysis.")
        results=list(db.execute("SELECT * FROM jobs WHERE status='done'"))
    if not results:raise RuntimeError("No completed generations")
    print(f"Scoring {len(results):,} generations",flush=True)
    scored=[];by={}; audit_candidates=collections.defaultdict(list)
    for j in results:
        q=items[j["qid"]];l="en" if j["mode"]=="english" else j["lang"]
        pred=json.loads(j["pred"]);s=score(pred,q,l);relaxed=score(pred,q,l,True)
        r={k:j[k] for k in ["id","qid","dataset","model","lang","mode","prompt","sample","parse","input_tokens","output_tokens","elapsed","truncated"]}
        r.update(split=q["split"],task=q["task"],answer_type=q["answer_type"],sampling="greedy" if j["sample"]==0 else "sampled",pred=pred,**s,
                 relaxed_f1=relaxed["f1"],relaxed_recall=relaxed["recall"],valid=int(j["parse"]!="invalid"),strict_format=int(j["parse"]=="strict"),
                 total_tokens=j["input_tokens"]+j["output_tokens"],no_gold_hit=int(s["tp"]==0))
        scored.append(r);by[(j["qid"],j["model"],j["lang"],j["mode"],j["prompt"],j["sample"])]=r
        if q["split"]=="test" and (s["unmatched"] or s["ambiguous"] or j["parse"]=="invalid"):
            audit_candidates[(q["dataset"],j["model"],j["lang"],j["mode"])].append((r,j["raw"]))
    write_jsonl(out/"E01_scored_generations.jsonl",scored)
    test=[r for r in scored if r["split"]=="test"]
    metric=["precision","recall","f1","any_correct","exact_set","no_gold_hit","relaxed_f1","valid","strict_format","truncated","input_tokens","output_tokens","total_tokens","elapsed"]
    csv_write(out/"E01_language_quality.csv",summarize(test,["dataset","model","lang","mode","prompt","sampling"],metric))
    csv_write(out/"E01_answer_type.csv",summarize(test,["dataset","model","lang","mode","answer_type"],metric))
    # E02 paired cross-language diagnostic (same question/model/prompt/sample).
    pairs=[];supports=[];coverage=[];controls=[];stability=[]
    for q in qs:
        if q["split"]!="test":continue
        langs=[l for l in cfg["languages"] if l in q["questions"]];ds=q["dataset"];qid=q["qid"]
        for m in cfg["models"]:
            for mode in cfg["modes"]:
                for p in range(cfg["prompts"]):
                    for s in range(cfg["samples"]):
                        rows={l:by.get((qid,m,l,mode,p,s)) for l in langs}
                        if not all(rows.values()):continue
                        for a,b in itertools.combinations(langs,2):
                            x,y=rows[a],rows[b];xa,ya=set(x["matches"]),set(y["matches"])
                            px={norm(z) for z in x["pred"]};py={norm(z) for z in y["pred"]}
                            # Raw string overlap interpretable primarily for same output language.
                            wrong_x={norm(z) for z in x["unmatched"]};wrong_y={norm(z) for z in y["unmatched"]}
                            pairs.append({"qid":qid,"dataset":ds,"model":m,"mode":mode,"prompt":p,"sample":s,"lang_a":a,"lang_b":b,
                              "gold_overlap":jaccard(xa,ya),"joint_no_hit":int(not xa and not ya),"a_no_hit":int(not xa),"b_no_hit":int(not ya),
                              "a_only_correct_facts":len(xa-ya),"b_only_correct_facts":len(ya-xa),
                              "surface_jaccard":jaccard(px,py) if mode=="english" else None,
                              "same_nonempty_surface_set":int(bool(px) and px==py) if mode=="english" else None,
                              "shared_unmatched_surface":int(bool(wrong_x&wrong_y)) if mode=="english" else None,
                              "f1_delta_a_minus_b":x["f1"]-y["f1"]})
                        hitsets={l:set(r["matches"]) for l,r in rows.items()};u=set().union(*hitsets.values())
                        for f in q["facts"]:
                            supporting=[l for l in langs if f["id"] in hitsets[l]]
                            supports.append({"qid":qid,"dataset":ds,"model":m,"mode":mode,"prompt":p,"sample":s,"fact":f["id"],"n_languages":len(langs),"support":len(supporting),"supporting_languages":supporting,"english_hit":int("en" in supporting)})
                        en=hitsets["en"]
                        coverage.append({"qid":qid,"dataset":ds,"model":m,"mode":mode,"prompt":p,"sample":s,"n_languages":len(langs),
                                         "oracle_recall":len(u)/len(q["facts"]),"english_recall":len(en)/len(q["facts"]),
                                         "oracle_gain_over_en":len(u-en)/len(q["facts"]),"exclusive_language_facts":sum(sum(f in h for h in hitsets.values())==1 for f in u),
                                         "all_language_correct_facts":len(set.intersection(*hitsets.values()))})
                # Within-language stochastic instability; samples are repeated measurements.
                for l in langs:
                    for p in range(cfg["prompts"]):
                        rr=[by.get((qid,m,l,mode,p,s)) for s in range(1,cfg["samples"])]
                        if not rr or not all(rr):continue
                        ss=[set(x["matches"]) for x in rr]
                        stability.append({"qid":qid,"dataset":ds,"model":m,"lang":l,"mode":mode,"prompt":p,"n_samples":len(rr),
                            "mean_f1":mean([x["f1"] for x in rr]),"oracle_recall":len(set.union(*ss))/len(q["facts"]),
                            "all_sample_hits":int(all(x["tp"]>0 for x in rr)),
                            "stable_nonempty_surface":int(bool(rr[0]["pred"]) and all({norm(z) for z in x["pred"]}=={norm(z) for z in rr[0]["pred"]} for x in rr)),
                            "stable_no_gold_hit":int(bool(rr[0]["pred"]) and all(x["tp"]==0 and {norm(z) for z in x["pred"]}=={norm(z) for z in rr[0]["pred"]} for x in rr))})
            if "english" in cfg["modes"] and "native" in cfg["modes"]:
                for l in langs:
                    for p in range(cfg["prompts"]):
                        for s in range(cfg["samples"]):
                            a=by.get((qid,m,l,"english",p,s));b=by.get((qid,m,l,"native",p,s))
                            if a and b:controls.append({"qid":qid,"dataset":ds,"model":m,"lang":l,"prompt":p,"sample":s,
                                "native_f1":b["f1"],"english_f1":a["f1"],"native_minus_english":b["f1"]-a["f1"],"native_relaxed_f1":b["relaxed_f1"],
                                "gold_hit_overlap":jaccard(set(a["matches"]),set(b["matches"]))})
    write_jsonl(out/"E02_pairwise_items.jsonl",pairs)
    ps=[]
    for k,v in sorted(grouped(pairs,["dataset","model","mode","prompt","sample","lang_a","lang_b"]).items()):
        ps.append({**dict(zip(["dataset","model","mode","prompt","sample","lang_a","lang_b"],k)),"n_questions":len(v),**fields_avg(v,["gold_overlap","joint_no_hit","a_only_correct_facts","b_only_correct_facts","surface_jaccard","same_nonempty_surface_set","shared_unmatched_surface","f1_delta_a_minus_b"]),
                   "error_phi":phi([r["a_no_hit"] for r in v],[r["b_no_hit"] for r in v])})
    csv_write(out/"E02_pairwise_summary.csv",ps)
    write_jsonl(out/"E03_fact_support.jsonl",supports)
    sf=[]
    for k,v in sorted(grouped(supports,["dataset","model","mode","prompt","sample","support","n_languages"]).items()):
        sf.append({**dict(zip(["dataset","model","mode","prompt","sample","support","n_languages"],k)),"n_facts":len(v)})
    csv_write(out/"E03_fact_support_hist.csv",sf)
    write_jsonl(out/"E03_oracle_items.jsonl",coverage)
    csv_write(out/"E03_oracle_summary.csv",summarize(coverage,["dataset","model","mode","prompt","sample"],["oracle_recall","english_recall","oracle_gain_over_en","exclusive_language_facts","all_language_correct_facts"]))
    write_jsonl(out/"E04_output_language_items.jsonl",controls)
    csv_write(out/"E04_output_language_control.csv",summarize(controls,["dataset","model","lang","prompt","sample"],["native_f1","english_f1","native_minus_english","native_relaxed_f1","gold_hit_overlap"]))
    csv_write(out/"E05_within_language_stability.csv",summarize(stability,["dataset","model","lang","mode","prompt"],["mean_f1","oracle_recall","all_sample_hits","stable_nonempty_surface","stable_no_gold_hit"]))
    print("Learning language selections on dev questions only",flush=True)
    datasets=sorted({q["dataset"] for q in qs})
    selection={}
    for ds in datasets:
        ls=[l for l in cfg["languages"] if l in next(q for q in qs if q["dataset"]==ds)["questions"]]
        for m in cfg["models"]:
            # All selections calibrated on the same aligned dev questions.
            try:selection[(ds,m)]=learn_languages(qs,by,m,ds,ls)
            except RuntimeError:
                if not allow_partial:raise
                print(f"Skipping unsupported dev selection: {ds}/{m}",flush=True)
    atomic_json(out/"E06_dev_language_selection.json",{f"{ds}/{m}":v for (ds,m),v in selection.items()})
    # Fixed number of stochastic draws (no greedy-vs-sampled confound), English response format.
    agg=[]
    for q in qs:
        if q["split"]!="test":continue
        ds=q["dataset"];qid=q["qid"];ls=[l for l in cfg["languages"] if l in q["questions"]];single=q["task"]=="single"
        max_k=min(len(ls),cfg["samples"]-1)
        for m in cfg["models"]:
            sel=selection.get((ds,m))
            if sel is None:continue
            for p in range(cfg["prompts"]):
                # Include only fully matched items for fair paired algorithm comparisons at every k.
                pool={(l,s):by.get((qid,m,l,"english",p,s)) for l in ls for s in range(1,max_k+1)}
                if not all(pool.values()):continue
                for k in range(1,max_k+1):
                    rnd=ls[:];random.Random(seed_of(cfg["seed"],ds,m,qid,p,k,"lang-order")).shuffle(rnd)
                    policies={"english_repeat":["en"]*k,"random_languages":rnd[:k],
                        "fixed_languages":ls[:k],"top_accuracy_languages":sel["accuracy_order"][:k],
                        "complementary_languages":sel["complementary_order"][:k]}
                    for policy,chosen in policies.items():
                        rr=[pool[(l,i+1)] for i,l in enumerate(chosen)]
                        preds=[r["pred"] for r in rr]
                        w=[sel["weights"][l] for l in chosen]
                        avail=set().union(*(set(r["matches"]) for r in rr))
                        for method in ["first","union","majority","half","plurality","weighted"]:
                            answer=combine(preds,method,w,single)
                            z=score(answer,q,"en");hits=set(z["matches"])
                            agg.append({"qid":qid,"dataset":ds,"model":m,"prompt":p,"k":k,"policy":policy,"method":method,
                                "languages":chosen,"pred":answer,"precision":z["precision"],"recall":z["recall"],"f1":z["f1"],"exact_set":z["exact_set"],"any_correct":z["any_correct"],"n_pred":z["n_pred"],
                                "oracle_recall":len(avail)/len(q["facts"]),"collapse_loss":ratio(len(avail-hits),len(avail)),
                                "available_correct":len(avail),"lost_correct":len(avail-hits),"unmatched_selected":len(z["unmatched"]),
                                "input_tokens":sum(r["input_tokens"] for r in rr),"output_tokens":sum(r["output_tokens"] for r in rr),
                                "total_tokens":sum(r["total_tokens"] for r in rr),"elapsed":sum(r["elapsed"] for r in rr)})
    write_jsonl(out/"E07_budgeted_ensemble_items.jsonl",agg)
    agmetrics=["precision","recall","f1","exact_set","any_correct","n_pred","oracle_recall","collapse_loss","available_correct","lost_correct","unmatched_selected","input_tokens","output_tokens","total_tokens","elapsed"]
    summ=summarize(agg,["dataset","model","prompt","k","policy","method"],agmetrics)
    csv_write(out/"E07_budgeted_ensemble.csv",summ)
    csv_write(out/"E08_consensus_collapse.csv",[r for r in summ if r["method"] in {"union","majority","half","weighted"}])
    csv_write(out/"E09_token_cost.csv",[{k:r[k] for k in ["dataset","model","prompt","k","policy","method","n","f1","recall","total_tokens","input_tokens","output_tokens","elapsed"]} for r in summ])
    # E10: compare the proposed selection and same-language English control with paired bootstrap.
    comparisons=[]
    for k,v in sorted(grouped(agg,["dataset","model","prompt","k","method"]).items()):
        ds,m,p,kk,method=k
        if kk<2 or method not in {"union","majority","weighted","plurality"}:continue
        index={(r["qid"],r["policy"]):r for r in v}
        for baseline in ["english_repeat","top_accuracy_languages","random_languages"]:
            ids=sorted({r["qid"] for r in v if (r["qid"],baseline) in index and (r["qid"],"complementary_languages") in index})
            for met in ["f1","recall"]:
                a=[index[(i,"complementary_languages")][met] for i in ids]
                b=[index[(i,baseline)][met] for i in ids]
                comparisons.append({"dataset":ds,"model":m,"prompt":p,"k":kk,"method":method,"contrast":"complementary_languages - "+baseline,
                                    "metric":met,**bootstrap(a,b,seed_of(cfg["seed"],k,baseline,met),n_boot)})
    # Primary descriptive contrasts, one observation per test question.
    for (ds,m,mode),v in sorted(grouped([r for r in coverage if r["prompt"]==0 and r["sample"]==0],["dataset","model","mode"]).items()):
        comparisons.append({"dataset":ds,"model":m,"prompt":0,"k":v[0]["n_languages"],"method":"oracle_diagnostic",
                            "contrast":f"all_languages - English ({mode})","metric":"recall",
                            **bootstrap([r["oracle_recall"] for r in v],[r["english_recall"] for r in v],seed_of(cfg["seed"],ds,m,mode),n_boot)})
    for (ds,m,l),v in sorted(grouped([r for r in controls if r["prompt"]==0 and r["sample"]==0],["dataset","model","lang"]).items()):
        comparisons.append({"dataset":ds,"model":m,"prompt":0,"k":1,"method":"output_control","contrast":f"native - English output ({l})","metric":"f1",
                            **bootstrap([r["native_f1"] for r in v],[r["english_f1"] for r in v],seed_of(cfg["seed"],ds,m,l),n_boot)})
    holm(comparisons);csv_write(out/"E10_paired_inference.csv",comparisons)
    # E11 across-model transfer: use language ordering calibrated on another model, never target test references.
    trans=[]
    for q in qs:
        if q["split"]!="test":continue
        ds=q["dataset"];qid=q["qid"];ls=[l for l in cfg["languages"] if l in q["questions"]];k=min(len(ls),cfg["samples"]-1)
        for target in cfg["models"]:
            for source in cfg["models"]:
                sel=selection.get((ds,source))
                if not sel:continue
                for p in range(cfg["prompts"]):
                    chosen=sel["complementary_order"][:k]
                    rr=[by.get((qid,target,l,"english",p,i+1)) for i,l in enumerate(chosen)]
                    if not all(rr):continue
                    for method in ["union","majority","weighted"]:
                        pred=combine([r["pred"] for r in rr],method,[sel["weights"][l] for l in chosen],q["task"]=="single")
                        s=score(pred,q,"en")
                        trans.append({"qid":qid,"dataset":ds,"source_model":source,"target_model":target,"prompt":p,"k":k,"method":method,"f1":s["f1"],"recall":s["recall"],"precision":s["precision"]})
    csv_write(out/"E11_cross_model_transfer.csv",summarize(trans,["dataset","source_model","target_model","prompt","k","method"],["f1","recall","precision"]))
    # E12 outcome audit: stratified exact-match failures for manual annotation; no automatic adjudication.
    audit=[]
    for key,candidates in sorted(audit_candidates.items()):
        random.Random(seed_of(cfg["seed"],key,"audit")).shuffle(candidates)
        for r,raw in candidates[:5]:
            q=items[r["qid"]]
            audit.append({"id":r["id"],"qid":r["qid"],"dataset":r["dataset"],"model":r["model"],"lang":r["lang"],"mode":r["mode"],"question":q["questions"][r["lang"]],
                          "english_question":q["questions"]["en"],"raw":raw,"pred":r["pred"],"gold":q["facts"],"unmatched":r["unmatched"],
                          "ambiguous":r["ambiguous"],"manual_correct_unmatched":"","translation_issue":"","notes":""})
    csv_write(out/"E12_manual_audit.csv",audit)
    report={"mock":cfg["mock"],"complete":not any(statuses.get(s,0) for s in ["failed","pending"]),"job_status":statuses,"n_questions":dict(collections.Counter(q["dataset"]+"/"+q["split"] for q in qs)),
            "n_scored":len(scored),"n_test_scored":len(test),"n_ensemble_rows":len(agg),"n_audit":len(audit),"bootstrap_replicates":n_boot,
            "limitations":["Exact-match lower bound; unmatched may include valid alternatives, especially QALD with dated gold.","MKQA aliases count as one semantic answer, never multiple facts.","No gold data used for blind aggregation; oracle coverage is diagnostic only.","Native-language overlap uses gold fact identities, not raw string overlap.","Budget matched on number of sampled generations; measured token cost may differ.","Test selections trained on dev questions; prompt/sample strata remain separate."]}
    atomic_json(out/"REPORT.json",report)
    from .plots import make_plots
    make_plots(out)
    print(f"Analysis completed: {out} | {len(agg):,} ensemble records",flush=True)
