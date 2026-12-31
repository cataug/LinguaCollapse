import collections, json, math, re
from .common import norm,unique_strings
def parse_response(raw):
    # Strict JSON array first. Allow a single recoverable JSON array wrapped in prose/fences.
    # No comma splitting: commas can be part of names. Preserve malformed output as failure.
    t=re.sub(r"<think>.*?</think>","",raw,flags=re.S).strip()
    if "</think>" in t:t=t.rsplit("</think>",1)[-1].strip()
    def valid(o):
        return isinstance(o,list) and all(isinstance(s,str) for s in o)
    try:
        o=json.loads(t)
        if valid(o):return unique_strings(o),"strict"
    except (ValueError,TypeError):pass
    matches=[]
    decoder=json.JSONDecoder()
    for i,c in enumerate(t):
        if c=="[":
            try:
                o,_=decoder.raw_decode(t[i:])
                if valid(o):matches.append(o)
            except ValueError:pass
    if len(matches)==1:return unique_strings(matches[0]),"recovered"
    return [],"invalid"
def alias_index(item,lang,all_languages=False):
    idx=collections.defaultdict(set)
    for f in item["facts"]:
        vals=f["aliases"]
        texts=[x for xs in vals.values() for x in xs] if all_languages else vals.get(lang,[])
        for x in texts:idx[norm(x)].add(f["id"])
        # Exact QID output is valid for QALD, but prompt never requests IDs.
        if re.fullmatch("Q[0-9]+",f["id"]):idx[norm(f["id"])].add(f["id"])
    return idx
def score(pred,item,lang,all_languages=False):
    pred=unique_strings(pred);idx=alias_index(item,lang,all_languages)
    hits=set(); unmatched=[]; ambiguous=[]; duplicate_alias=[]
    for p in pred:
        ids=idx.get(norm(p),set())
        if len(ids)==1:
            i=next(iter(ids))
            if i in hits:duplicate_alias.append(p)
            hits.add(i)
        elif len(ids)>1:ambiguous.append(p)
        else:unmatched.append(p)
    # Duplicate aliases count against precision rather than masquerading as extra facts.
    tp=len(hits);n=len(pred);g=len(item["facts"])
    precision=tp/n if n else 0.;recall=tp/g if g else 0.
    return {"tp":tp,"n_pred":n,"n_gold":g,"precision":precision,"recall":recall,
            "f1":2*precision*recall/(precision+recall) if precision+recall else 0.,
            "exact_set":int(tp==g and n==g),"any_correct":int(tp>0),"matches":sorted(hits),
            "unmatched":unmatched,"ambiguous":ambiguous,"duplicate_alias":duplicate_alias}
def combine(predictions,method,weights=None,single=False):
    # Candidate grouping is blind to gold references. Only normalized output strings are used.
    n=len(predictions);weights=list(weights) if weights is not None else [1.]*n
    support=collections.defaultdict(float);count=collections.Counter();rep={}
    for xs,w in zip(predictions,weights):
        for x in unique_strings(xs):
            k=norm(x);rep.setdefault(k,x);support[k]+=w;count[k]+=1
    ranked=sorted(support,key=lambda k:(-support[k],-count[k],k))
    if method=="union":selected=ranked
    elif method=="majority":selected=[k for k in ranked if count[k]>n/2]
    elif method=="half":selected=[k for k in ranked if count[k]>=math.ceil(n/2)]
    elif method=="weighted":selected=[k for k in ranked if support[k]>sum(weights)/2]
    elif method=="plurality":
        selected=ranked[:1] if single else [k for k in ranked if count[k]>=min(2,n)]
    elif method=="top1":selected=ranked[:1]
    elif method=="first":return predictions[0] if predictions else []
    else:raise ValueError(method)
    # Single-answer primary voting selects at most one, union kept as diagnostic candidate pool.
    if single and method!="union":selected=selected[:1]
    return [rep[k] for k in selected]
