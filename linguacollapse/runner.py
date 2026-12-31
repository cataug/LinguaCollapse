import collections, contextlib, gc, json, os, random, sqlite3, sys, time, traceback
from pathlib import Path
from .common import *
from .scoring import parse_response

SCHEMA="""
CREATE TABLE IF NOT EXISTS jobs (
 id TEXT PRIMARY KEY, qid TEXT NOT NULL, dataset TEXT NOT NULL, model TEXT NOT NULL,
 lang TEXT NOT NULL, mode TEXT NOT NULL, prompt INTEGER NOT NULL, sample INTEGER NOT NULL,
 status TEXT NOT NULL DEFAULT 'pending', attempts INTEGER NOT NULL DEFAULT 0,
 raw TEXT, pred TEXT, parse TEXT, input_tokens INTEGER, output_tokens INTEGER,
 elapsed REAL, batch_seed INTEGER, truncated INTEGER, error TEXT, finished REAL
);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status,model);
CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT NOT NULL);
"""
def connect(path):
    c=sqlite3.connect(path,timeout=60);c.row_factory=sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL");c.execute("PRAGMA synchronous=NORMAL")
    c.executescript(SCHEMA);return c
def make_job(item,m,l,mode,p,s):
    key=[item["qid"],m,l,mode,p,s]
    return (digest(key)[:32],item["qid"],item["dataset"],m,l,mode,p,s)
def plan(run,cfg,items,model_meta):
    run=Path(run);run.mkdir(parents=True,exist_ok=True)
    identity={"config":cfg,"data_sha256":hash_file(run/"questions.jsonl"),"models":model_meta,"pipeline_version":"1.0.0"}
    path=run/"manifest.json"
    if path.exists() and json.loads(path.read_text())!=identity:
        raise RuntimeError("Run identity changed. Use a new --run-dir or restore the original config/data/model files.")
    atomic_json(path,identity)
    jobs=[make_job(r,m,l,mode,p,s) for r in items for m in cfg["models"] for l in r["questions"] for mode in cfg["modes"] for p in range(cfg["prompts"]) for s in range(cfg["samples"])]
    with connect(run/"jobs.sqlite") as db:
        db.executemany("INSERT OR IGNORE INTO jobs(id,qid,dataset,model,lang,mode,prompt,sample) VALUES(?,?,?,?,?,?,?,?)",jobs)
        n=db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
        if n!=len(jobs):raise RuntimeError(f"Existing job set differs: {n} vs {len(jobs)}")
    print(f"Planned {len(jobs):,} generations; {len(items)} aligned questions; models={cfg['models']}",flush=True)
def prompt_text(item,j):
    outlang="en" if j["mode"]=="english" else j["lang"]
    q=item["questions"][j["lang"]]
    multiple=item["task"]=="multi"
    if j["prompt"]==0:
        task="List all distinct correct entities you know that answer the question." if multiple else "Give the single best factual answer."
        instr=f"{task} Answer in {LANG[outlang]}. Return only a JSON array of short answer strings. If you do not know, return []. Do not include reasoning, citations or explanations."
        return f"{instr}\nQuestion: {q}"
    task="Find every distinct entity that satisfies the question." if multiple else "Identify the one factual answer."
    instr=f"{task} Use {LANG[outlang]} for the answer text. Output a JSON list of strings only; put one answer in each element. For an unknown answer, output an empty list. No explanation."
    return f"Question:\n{q}\n\n{instr}"
def mock_answer(item,j):
    rng=random.Random(seed_of(j["id"],"mock"))
    # Correlated and complementary errors, only for exercising pipeline.
    ids=[f["aliases"]["en"][0] for f in item["facts"]]
    if item["task"]=="single":
        pred=ids if rng.random() < (.75 if j["lang"]=="en" else .62) else ["WRONG_MOCK"]
    else:
        pred=[x for x in ids if rng.random()<(.72 if j["lang"]=="en" else .62)]
        if rng.random()<.3:pred.append("WRONG_MOCK")
    raw=jd(pred)
    if rng.random()<.02:raw="not a JSON response"
    xs,parse=parse_response(raw)
    return (raw,jd(xs),parse,36+len(j["lang"]),len(raw.split())+3,.001,seed_of(j["id"]),0)
class HFGenerator:
    def __init__(self,key,path,cfg):
        import torch
        import transformers
        from transformers import AutoConfig,AutoTokenizer,AutoModelForCausalLM
        self.torch=torch; self.cfg=cfg;self.key=key
        if not torch.cuda.is_available():raise RuntimeError("CUDA unavailable; for CPU-only pipeline test use mock profile.")
        torch.cuda.set_device(0)
        free,total=torch.cuda.mem_get_info(0)
        required={"mistral":16,"qwen":18,"gemma":26}[key]*1024**3
        print(f"GPU free {free/1024**3:.2f} / {total/1024**3:.2f} GiB; approximate required {required/1024**3:.0f} GiB for BF16",flush=True)
        if free<required and not cfg.get("ignore_vram_check"):raise RuntimeError("Insufficient free GPU memory. Finish other GPU jobs or run only a fitting model; --ignore-vram-check is explicit override.")
        self.tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True,trust_remote_code=False)
        self.template=self.tok
        if key=="gemma" and not getattr(self.tok,"chat_template",None):
            from transformers import AutoProcessor
            self.template=AutoProcessor.from_pretrained(str(path),local_files_only=True,trust_remote_code=False)
        self.tok.padding_side="left"
        if self.tok.pad_token_id is None:self.tok.pad_token=self.tok.eos_token
        if self.tok.pad_token_id is None:raise RuntimeError("Tokenizer lacks pad/eos ID")
        ac=AutoConfig.from_pretrained(str(path),local_files_only=True,trust_remote_code=False)
        cls=AutoModelForCausalLM
        if getattr(ac,"model_type","")=="gemma3" and hasattr(ac,"vision_config"):
            cls=getattr(transformers,"AutoModelForImageTextToText",None) or getattr(transformers,"AutoModelForVision2Seq")
        self.model=cls.from_pretrained(str(path),local_files_only=True,trust_remote_code=False,torch_dtype=torch.bfloat16,device_map={"":0},low_cpu_mem_usage=True)
        self.model.eval()
        self.device=next(self.model.parameters()).device
        self.eos=self.model.generation_config.eos_token_id
    def render(self,text):
        kw={"tokenize":False,"add_generation_prompt":True}
        if self.key=="qwen":kw["enable_thinking"]=False
        if self.key=="gemma":
            msg=[{"role":"user","content":[{"type":"text","text":text}]}]
        else:msg=[{"role":"user","content":text}]
        try:return self.template.apply_chat_template(msg,**kw)
        except (TypeError,ValueError):
            if self.key!="gemma":raise
            return self.template.apply_chat_template([{"role":"user","content":text}],**kw)
    def generate(self,jobs,items):
        t=self.torch;cfg=self.cfg
        inputs=[self.render(prompt_text(items[j["qid"]],j)) for j in jobs]
        enc=self.tok(inputs,return_tensors="pt",padding=True,add_special_tokens=False,truncation=False)
        n_in=enc["attention_mask"].sum(dim=1).tolist();width=enc["input_ids"].shape[1]
        maxnew=cfg["max_new_multi"] if jobs[0]["dataset"]=="qald10" else cfg["max_new_single"]
        if width+maxnew>cfg["max_context"]:raise RuntimeError(f"Context limit exceeded: {width}+{maxnew}>{cfg['max_context']}")
        enc={k:v.to(self.device) for k,v in enc.items() if k in {"input_ids","attention_mask"}}
        seed=seed_of(cfg["seed"],*[j["id"] for j in jobs])
        t.manual_seed(seed);t.cuda.manual_seed_all(seed)
        do_sample=jobs[0]["sample"]>0
        kw={"max_new_tokens":maxnew,"do_sample":do_sample,"pad_token_id":self.tok.pad_token_id,"use_cache":True}
        if self.eos is not None:kw["eos_token_id"]=self.eos
        if do_sample:kw.update(temperature=cfg["temperature"],top_p=cfg["top_p"],top_k=0)
        # Clear inherited sampling options for greedy if the checkpoint sets them.
        else:kw.update(temperature=1.,top_p=1.,top_k=0)
        start=time.perf_counter()
        with t.inference_mode():out=self.model.generate(**enc,**kw)
        t.cuda.synchronize()
        elapsed=(time.perf_counter()-start)/len(jobs)
        tails=out[:,width:].detach().cpu().tolist()
        eos=set(self.eos if isinstance(self.eos,list) else [self.eos])-{None}
        rows=[]
        for ids,ni in zip(tails,n_in):
            stop=next((k+1 for k,x in enumerate(ids) if x in eos),len(ids))
            ids=ids[:stop]
            while ids and ids[-1]==self.tok.pad_token_id and ids[-1] not in eos:ids.pop()
            raw=self.tok.decode(ids,skip_special_tokens=True)
            pred,parse=parse_response(raw)
            trunc=int(len(ids)>=maxnew and not (ids and ids[-1] in eos))
            rows.append((raw,jd(pred),parse,ni,len(ids),elapsed,seed,trunc))
        return rows
    def close(self):
        del self.model
        gc.collect();self.torch.cuda.empty_cache()
def store_success(db,jobs,rows):
    now=time.time()
    with db:
        db.executemany("""UPDATE jobs SET status='done',attempts=attempts+1,raw=?,pred=?,parse=?,input_tokens=?,output_tokens=?,elapsed=?,batch_seed=?,truncated=?,error=NULL,finished=? WHERE id=?""",[(*row,now,j["id"]) for j,row in zip(jobs,rows)])
def store_failure(db,jobs,err):
    with db:
        db.executemany("UPDATE jobs SET status='failed',attempts=attempts+1,error=?,finished=? WHERE id=?",[(str(err)[:3000],time.time(),j["id"]) for j in jobs])
def run_generate(run,cfg,items,model_meta,retry_failed=False,limit=0,only_model=None):
    # Exclusive generation lock; monitor and analysis can read safely.
    import fcntl
    run=Path(run);lock=open(run/"generate.lock","a+")
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError("Another generator owns this run.")
    items={r["qid"]:r for r in items};db=connect(run/"jobs.sqlite")
    if retry_failed:
        with db:db.execute("UPDATE jobs SET status='pending' WHERE status='failed'")
    done0=db.execute("SELECT COUNT(*) FROM jobs WHERE status='done'").fetchone()[0]
    count=0;last=0
    for m in cfg["models"]:
        if only_model and m!=only_model:continue
        remaining=list(db.execute("SELECT * FROM jobs WHERE model=? AND status='pending' ORDER BY dataset,sample,lang,mode,prompt,qid",(m,)))
        if not remaining:continue
        print(f"\n{m}: {len(remaining):,} pending",flush=True)
        g=None if cfg["mock"] else HFGenerator(m,model_meta[m]["path"],cfg)
        def process(batch):
            try:
                rows=[mock_answer(items[j["qid"]],j) for j in batch] if g is None else g.generate(batch,items)
                store_success(db,batch,rows)
            except Exception as e:
                oom="out of memory" in str(e).lower()
                if oom and g is not None:
                    gc.collect();g.torch.cuda.empty_cache()
                if oom and len(batch)>1:
                    mid=len(batch)//2;print(f"OOM: split {len(batch)} -> {mid}+{len(batch)-mid}",flush=True)
                    process(batch[:mid]);process(batch[mid:]);return
                store_failure(db,batch,e)
                print(f"FAILED {batch[0]['id']}: {e}",file=sys.stderr,flush=True)
                # Repeated systemic failure should not mark thousands of jobs failed.
                raise
        try:
            groups=collections.defaultdict(list)
            for j in remaining:groups[(j["dataset"],j["sample"],j["lang"],j["mode"],j["prompt"])].append(j)
            for group in groups.values():
                for offset in range(0,len(group),cfg["batch_size"]):
                    batch=group[offset:offset+cfg["batch_size"]]
                    if limit:batch=batch[:max(0,limit-count)]
                    if not batch:break
                    process(batch);count+=len(batch)
                    if time.monotonic()-last>5:
                        print(f"completed this session={count:,} | total={done0+count:,}",flush=True);last=time.monotonic()
                    if limit and count>=limit:return
        finally:
            if g is not None:g.close()
    db.close();lock.close()
def monitor(run,watch=False):
    run=Path(run)
    if not (run/"jobs.sqlite").exists():raise FileNotFoundError("Run plan missing")
    prev=None
    while True:
        with connect(run/"jobs.sqlite") as db:
            rows=list(db.execute("SELECT model,dataset,status,COUNT(*) n FROM jobs GROUP BY model,dataset,status"))
            agg=collections.defaultdict(collections.Counter)
            for r in rows:agg[(r["model"],r["dataset"])][r["status"]]=r["n"]
            total=sum(sum(c.values()) for c in agg.values());done=sum(c["done"] for c in agg.values());failed=sum(c["failed"] for c in agg.values())
            now=time.time()
            speed=(done-prev[0])/(now-prev[1])*60 if prev else None
            if prev is None:
                recent=db.execute("SELECT COUNT(*) FROM jobs WHERE status='done' AND finished>?",(now-60,)).fetchone()[0]
                speed=recent
            prev=(done,now)
            if watch and sys.stdout.isatty():print("\033[2J\033[H",end="")
            eta=f"{(total-done-failed)/speed/60:.2f} h" if speed and speed>0 else "—"
            print(f"LINGUACOLLAPSE | {time.strftime('%Y-%m-%d %H:%M:%S')} | {done:,}/{total:,} ({100*done/max(total,1):.2f}%) | {speed:.1f}/min | ETA {eta} | failed={failed}")
            for (m,ds),c in sorted(agg.items()):
                n=sum(c.values());frac=c["done"]/n;bar="█"*int(frac*25)+"░"*(25-int(frac*25))
                print(f"{m:8} {ds:8} {bar} {c['done']:>7,}/{n:<7,} {100*frac:6.2f}% fail={c['failed']}")
        if not watch or done+failed==total:break
        time.sleep(5)
