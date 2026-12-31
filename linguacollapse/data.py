import collections, gzip, json, random, re, time, urllib.parse, urllib.request
from pathlib import Path
from .common import *

MKQA_URL="https://raw.githubusercontent.com/apple/ml-mkqa/main/dataset/mkqa.jsonl.gz"
QALD_URL="https://raw.githubusercontent.com/KGQA/QALD-10/main/data/qald_10/qald_10.json"
QALD_ALT="https://raw.githubusercontent.com/KGQA/QALD_10/main/data/qald_10/qald_10.json"
USER_AGENT="LinguaCollapseResearch/1.0 (academic evaluation; cached requests)"
def request(url,timeout=60):
    for i in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":USER_AGENT,"Accept":"*/*"}),timeout=timeout) as f:return f.read()
        except Exception as e:
            if i==2:raise RuntimeError(f"Download failed: {url}: {e}") from e
            time.sleep(2**i)
def download(path,urls):
    path=Path(path)
    if path.exists() and path.stat().st_size:return
    path.parent.mkdir(parents=True,exist_ok=True)
    for url in urls:
        try:
            b=request(url); tmp=path.with_suffix(path.suffix+".tmp");tmp.write_bytes(b);tmp.replace(path)
            print(f"Downloaded {path.name}: {len(b):,} bytes",flush=True);return
        except RuntimeError as e: print(e,flush=True)
    raise RuntimeError(f"Cannot download {path}; put the official source at this path, then rerun.")
def parse_mkqa(raw,langs):
    # Entity / short phrase only. All references are alternative acceptable answers, not separate facts.
    q=raw.get("queries",{}); a=raw.get("answers",{})
    if not all(q.get(l) and a.get(l) for l in langs):return None
    types={x.get("type") for l in langs for x in a[l]}
    if not types or not types <= {"entity","short_phrase"}:return None
    aliases={}
    for l in langs:
        xs=[]
        for x in a[l]:
            xs.extend([x.get("text"),*(x.get("aliases") or [])])
        aliases[l]=unique_strings(xs)
    if not all(aliases.values()):return None
    return {"qid":"mkqa:"+str(raw["example_id"]),"dataset":"mkqa","task":"single","questions":{l:q[l] for l in langs},"facts":[{"id":"answer","aliases":aliases}],"answer_type":"entity" if "entity" in types else "short_phrase"}
def qald_questions(raw,langs):
    q={}
    for x in raw.get("question",[]):
        l=lang_code(x.get("language",""))
        s=x.get("string")
        if isinstance(s,str) and s.strip():q.setdefault(l,s.strip())
    if not all(l in q for l in langs):return None
    ids=set()
    for block in raw.get("answers",[]):
        bindings=block.get("results",{}).get("bindings",[])
        if "boolean" in block:return None
        for b in bindings:
            # One URI-valued binding only: exclude multi-column and literal answer queries.
            if len(b)!=1:return None
            v=next(iter(b.values()))
            m=re.fullmatch(r"https?://www\.wikidata\.org/entity/(Q[1-9][0-9]*)",v.get("value",""))
            if not m:return None
            ids.add(m.group(1))
    if not 2<=len(ids)<=20:return None
    return {"qid":"qald:"+str(raw["id"]),"dataset":"qald10","task":"multi","questions":{l:q[l] for l in langs},"entity_ids":sorted(ids),"answer_type":"entity_list"}
def get_labels(ids,langs,path,offline=False):
    path=Path(path)
    cache=json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    wdlangs=["zh" if l=="zh_cn" else l for l in langs]
    requested=sorted(set(wdlangs+ (["zh-hans","zh-cn"] if "zh_cn" in langs else [])))
    missing=[i for i in sorted(ids) if i not in cache or any(l not in cache[i] for l in langs)]
    for start in range(0,len(missing),50):
        if offline:raise RuntimeError(f"Need Wikidata alias cache {path}: {len(missing)} entities missing")
        batch=missing[start:start+50]
        query=urllib.parse.urlencode({"action":"wbgetentities","ids":"|".join(batch),"props":"labels|aliases","languages":"|".join(requested),"format":"json","formatversion":"2","maxlag":"5"})
        r=json.loads(request("https://www.wikidata.org/w/api.php?"+query))
        if "error" in r or "entities" not in r:raise RuntimeError(f"Wikidata API: {r.get('error',r)}")
        for i in batch:
            e=r["entities"].get(i,{})
            cache.setdefault(i,{})
            for l,w in zip(langs,wdlangs):
                variants=["zh","zh-hans","zh-cn"] if l=="zh_cn" else [w]
                labels=[e.get("labels",{}).get(v,{}).get("value") for v in variants]
                alias=[x.get("value") for v in variants for x in e.get("aliases",{}).get(v,[])]
                cache[i][l]=unique_strings([*labels,*alias])
        atomic_json(path,cache)
        print(f"Wikidata aliases: {min(start+50,len(missing))}/{len(missing)} new",flush=True)
        time.sleep(.25)
    return cache
def prep_real(rawdir,cfg,seed,offline=False):
    rawdir=Path(rawdir);rawdir.mkdir(parents=True,exist_ok=True)
    mk=rawdir/"mkqa.jsonl.gz";qa=rawdir/"qald_10.json";aliases=rawdir/"wikidata_aliases.json"
    if not offline:download(mk,[MKQA_URL]);download(qa,[QALD_URL,QALD_ALT])
    langs=cfg["languages"]; qlangs=[l for l in QALD_LANG if l in langs]
    if "en" not in langs or len(qlangs)<2:raise ValueError("Need en and >=1 QALD translation language")
    mrows=[]; total=0
    with gzip.open(mk,"rt",encoding="utf-8") as f:
        for line in f:
            total+=1;r=parse_mkqa(json.loads(line),langs)
            if r:mrows.append(r)
    qraw=json.loads(qa.read_text(encoding="utf-8"))
    src=qraw["questions"] if isinstance(qraw,dict) else qraw
    qrows=[r for x in src if (r:=qald_questions(x,qlangs))]
    if not mrows or not qrows:raise RuntimeError(f"No eligible items: mkqa={len(mrows)} qald={len(qrows)}; inspect source schema.")
    all_ids={i for r in qrows for i in r["entity_ids"]}
    cache=get_labels(all_ids,qlangs,aliases,offline)
    qready=[]
    for r in qrows:
        facts=[{"id":i,"aliases":{l:cache[i][l] for l in qlangs}} for i in r.pop("entity_ids")]
        # Keep fully labeled gold sets in all chosen languages; do NOT silently drop gold items.
        if all(f["aliases"][l] for f in facts for l in qlangs):
            # Reject ambiguous English exact labels shared by multiple facts.
            em=collections.defaultdict(set)
            for f in facts:
                for x in f["aliases"]["en"]:em[norm(x)].add(f["id"])
            if all(len(v)==1 for v in em.values()):
                r["facts"]=facts;qready.append(r)
    if not qready:raise RuntimeError("No fully labeled, unambiguous QALD items.")
    def select(rs,n,tag):
        rs=sorted(rs,key=lambda r:r["qid"])
        random.Random(seed_of(seed,tag)).shuffle(rs)
        return rs[:n] if n else rs
    rows=select(mrows,cfg["mkqa"],"mkqa")+select(qready,cfg["qald"],"qald")
    meta={"raw_total":{"mkqa":total,"qald10":len(src)},"eligible":{"mkqa":len(mrows),"qald_before_alias_filter":len(qrows),"qald10":len(qready)},"selected":dict(collections.Counter(r["dataset"] for r in rows)),"sha256":{p.name:hash_file(p) for p in [mk,qa,aliases]},"sources":{"mkqa":MKQA_URL,"qald":QALD_URL,"aliases":"Wikidata API; snapshot cached locally; date of preparation not graph dump date"}}
    return split_questions(rows,seed),meta
def prep_mock(cfg,seed):
    rows=[]
    for ds,task,n in [("mkqa","single",cfg["mkqa"]),("qald10","multi",cfg["qald"])]:
        for i in range(n):
            ls=cfg["languages"] if ds=="mkqa" else [l for l in QALD_LANG if l in cfg["languages"]]
            facts=[{"id":f"F{j}","aliases":{l:[f"FACT_{i}_{j}"] for l in ls}} for j in range(1,2 if task=="single" else 4)]
            rows.append({"qid":f"{ds}:mock{i}","dataset":ds,"task":task,"questions":{l:f"[{l}] synthetic prompt {i}" for l in ls},"facts":facts,"answer_type":"synthetic"})
    return split_questions(rows,seed),{"mock":True}
