import hashlib, json, os, random, re, unicodedata
from pathlib import Path

LANG = {"en":"English","de":"German","ru":"Russian","es":"Spanish","ar":"Arabic","zh_cn":"Simplified Chinese","ja":"Japanese","fi":"Finnish","tr":"Turkish","vi":"Vietnamese","ko":"Korean","fr":"French"}
MK_LANG = ["en","de","ru","es","ar","zh_cn","ja","fi"]
QALD_LANG = ["en","de","ru","zh_cn"]
MODELS = {
    "qwen": {"hf":"Qwen/Qwen3-8B","names":["Qwen3-8B","Qwen__Qwen3-8B","qwen3-8b"],"env":"QWEN_PATH"},
    "gemma": {"hf":"google/gemma-3-12b-it","names":["Gemma-3-12B-it","Gemma-3-12B-IT","google__gemma-3-12b-it","gemma-3-12b-it"],"env":"GEMMA_PATH"},
    "mistral": {"hf":"mistralai/Mistral-7B-Instruct-v0.3","names":["Mistral-7B-Instruct-v0.3","mistralai__Mistral-7B-Instruct-v0.3"],"env":"MISTRAL_PATH"},
}
PROFILES = {
 "smoke":{"mkqa":12,"qald":6,"languages":["en","ru","zh_cn","de"],"prompts":1,"samples":2,"modes":["english","native"]},
 "fast":{"mkqa":100,"qald":30,"languages":["en","ru","zh_cn","de"],"prompts":1,"samples":3,"modes":["english","native"]},
 "pilot":{"mkqa":250,"qald":60,"languages":MK_LANG,"prompts":2,"samples":4,"modes":["english","native"]},
 "full":{"mkqa":1000,"qald":0,"languages":MK_LANG,"prompts":2,"samples":5,"modes":["english","native"]},
 "mock":{"mkqa":12,"qald":12,"languages":["en","ru","zh_cn","de"],"prompts":2,"samples":4,"modes":["english","native"]},
}
def jd(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"))
def digest(x):
    return hashlib.sha256(jd(x).encode()).hexdigest()
def seed_of(*parts):
    return int(digest(parts)[:8],16)
def hash_file(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for buf in iter(lambda:f.read(1024*1024),b""): h.update(buf)
    return h.hexdigest()
def atomic_json(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    os.replace(tmp,path)
def write_jsonl(path,rows):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("w",encoding="utf-8") as f:
        for row in rows:f.write(jd(row)+"\n")
    os.replace(tmp,path)
def read_jsonl(path):
    with open(path,encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]
def norm(s):
    # Conservative: preserve diacritics and meaningful punctuation; normalize whitespace/dashes/quotes.
    s=unicodedata.normalize("NFKC",str(s)).casefold().strip()
    s=s.translate(str.maketrans({"’":"'","‘":"'","“":'"',"”":'"',"–":"-","—":"-","−":"-"}))
    s=re.sub(r"\s+"," ",s)
    return s.strip(" \t\n\r\"'.,;:!?。！？、")
def unique_strings(xs):
    found={}
    for x in xs:
        if isinstance(x,str) and norm(x):found.setdefault(norm(x),x.strip())
    return list(found.values())
def lang_code(s):
    s=s.lower().replace("-","_")
    return "zh_cn" if s in {"zh","zh_cn","zh_hans"} else s.split("_")[0]
def split_questions(rows,seed):
    # Disjoint question IDs; stratified by dataset (never split translated variants).
    by={}
    for r in rows:by.setdefault(r["dataset"],[]).append(r)
    for ds,rs in by.items():
        rs.sort(key=lambda r:r["qid"])
        random.Random(seed_of(seed,ds,"split")).shuffle(rs)
        n=max(1,round(.2*len(rs))) if len(rs)>1 else 0
        for i,r in enumerate(rs):r["split"]="dev" if i<n else "test"
    return sorted(rows,key=lambda r:(r["dataset"],r["qid"]))
def resolve_model(key,root):
    m=MODELS[key]; candidates=[]
    if os.getenv(m["env"]):candidates=[Path(os.environ[m["env"]]).expanduser()]
    else:
        roots=[Path(root)/"models",Path.home()/"RIFT/models",Path.home()/"TimeBound/models",Path.home()/"PromptStressLab/models",Path.home()/"Forensics/models"]
        for base in roots:
            candidates.extend(base/n for n in m["names"])
        cache=Path(os.environ.get("HF_HOME",str(Path.home()/".cache/huggingface")))/"hub"/("models--"+m["hf"].replace("/","--"))/"snapshots"
        if cache.exists():candidates.extend(sorted(cache.iterdir(),key=lambda x:x.stat().st_mtime,reverse=True))
    for p in candidates:
        if (p/"config.json").exists():return p.resolve()
        if (p/"snapshots").is_dir():
            for s in sorted((p/"snapshots").iterdir(),key=lambda x:x.stat().st_mtime,reverse=True):
                if (s/"config.json").exists():return s.resolve()
    raise FileNotFoundError(f"{key}: local model not found; export {m['env']}=/absolute/path/to/model (searched {candidates})")
def model_fingerprint(path):
    path=Path(path)
    files=[]
    for p in sorted(path.iterdir()):
        if p.is_file() and (p.suffix in {".json",".safetensors",".bin",".model",".jinja"}):
            files.append([p.name,p.stat().st_size,hash_file(p) if p.suffix in {".json",".jinja"} else p.stat().st_mtime_ns])
    return {"path":str(path),"files":files,"fingerprint":digest(files)}
