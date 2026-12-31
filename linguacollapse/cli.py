import argparse,collections,copy,json,os,platform,sys
from pathlib import Path
from .common import *
from .data import prep_real,prep_mock
from .runner import plan,run_generate,monitor,connect

def main(argv=None):
    p=argparse.ArgumentParser(description="LinguaCollapse: controlled multilingual factual QA experiments")
    p.add_argument("command",choices=["doctor","prepare","plan","generate","monitor","analyze","all","export"])
    p.add_argument("--profile",choices=PROFILES,default="pilot")
    p.add_argument("--root",default=str(Path(__file__).resolve().parents[1]))
    p.add_argument("--run-dir")
    p.add_argument("--models",default="qwen,gemma,mistral")
    p.add_argument("--languages",help="Comma separated, include en (QALD requires at least one of ru,de,zh_cn)")
    p.add_argument("--mkqa",type=int,help="Number of eligible items; 0=all")
    p.add_argument("--qald",type=int,help="Number of eligible items; 0=all")
    p.add_argument("--samples",type=int,help="Total per prompt (sample 0 greedy, others stochastic)")
    p.add_argument("--prompts",type=int,choices=[1,2])
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--temperature",type=float,default=.7)
    p.add_argument("--top-p",type=float,default=.9)
    p.add_argument("--max-context",type=int,default=2048)
    p.add_argument("--max-new-single",type=int,default=80)
    p.add_argument("--max-new-multi",type=int,default=256)
    p.add_argument("--ignore-vram-check",action="store_true")
    p.add_argument("--offline-data",action="store_true")
    p.add_argument("--retry-failed",action="store_true")
    p.add_argument("--only-model",choices=list(MODELS),help="Generate one planned model without modifying the experiment identity")
    p.add_argument("--limit",type=int,default=0,help="Stop generation after this many additional jobs")
    p.add_argument("--watch",action="store_true")
    p.add_argument("--allow-partial",action="store_true")
    p.add_argument("--bootstrap",type=int,default=2000)
    args=p.parse_args(argv);root=Path(args.root).resolve()
    run=Path(args.run_dir).expanduser().resolve() if args.run_dir else root/"outputs"/args.profile
    if args.command=="monitor":monitor(run,args.watch);return
    if args.command=="analyze":
        from .analysis import analyze
        analyze(run,args.allow_partial,args.bootstrap);return
    if args.command=="export":
        with connect(run/"jobs.sqlite") as db:
            write_jsonl(run/"generations.jsonl",(dict(r) for r in db.execute("SELECT * FROM jobs WHERE status='done'")))
        print(run/"generations.jsonl");return
    cfg=copy.deepcopy(PROFILES[args.profile]);cfg.update({"profile":args.profile,"models":args.models.split(","),"seed":args.seed,
        "batch_size":args.batch_size,"temperature":args.temperature,"top_p":args.top_p,"max_context":args.max_context,
        "max_new_single":args.max_new_single,"max_new_multi":args.max_new_multi,"ignore_vram_check":args.ignore_vram_check,"mock":args.profile=="mock"})
    for k in ["mkqa","qald","samples","prompts"]:
        if getattr(args,k) is not None:cfg[k]=getattr(args,k)
    if args.languages:cfg["languages"]=args.languages.split(",")
    if len(set(cfg["models"]))!=len(cfg["models"]) or any(m not in MODELS for m in cfg["models"]):p.error("Invalid or repeated model")
    if any(l not in LANG for l in cfg["languages"]) or len(set(cfg["languages"]))!=len(cfg["languages"]) or "en" not in cfg["languages"]:p.error("Invalid or repeated language, or missing en")
    if cfg["samples"]<2 or cfg["batch_size"]<1 or cfg["mkqa"]<0 or cfg["qald"]<0 or not 0<cfg["temperature"] or not 0<cfg["top_p"]<=1:p.error("Invalid experiment settings")
    if args.command=="doctor":
        print(f"Python {sys.version}\nProject: {root}\nRun: {run}\nSystem: {platform.platform()}")
        try:
            import torch,transformers,accelerate
            print(f"torch {torch.__version__}; transformers {transformers.__version__}; accelerate {accelerate.__version__}; CUDA {torch.version.cuda}")
            if torch.cuda.is_available():
                free,total=torch.cuda.mem_get_info(0);print(f"GPU: {torch.cuda.get_device_name(0)} | {free/2**30:.2f}/{total/2**30:.2f} GiB free")
            else:print("CUDA unavailable")
        except ImportError as e:print(f"Inference dependency missing: {e}")
        bad=0
        for m in cfg["models"]:
            try:print(f"{m}: {resolve_model(m,root)}")
            except FileNotFoundError as e:print(e);bad+=1
        if bad and not cfg["mock"]:sys.exit(2)
        return
    run.mkdir(parents=True,exist_ok=True)
    if args.command in {"prepare","all"} and not (run/"questions.jsonl").exists():
        rows,meta=prep_mock(cfg,args.seed) if cfg["mock"] else prep_real(root/"data/raw",cfg,args.seed,args.offline_data)
        write_jsonl(run/"questions.jsonl",rows)
        atomic_json(run/"data_manifest.json",{"config_data":{k:cfg[k] for k in ["mkqa","qald","languages","seed","mock"]},**meta})
        print("Prepared",dict(collections.Counter((r["dataset"]+"/"+r["split"]) for r in rows)),flush=True)
    if not (run/"questions.jsonl").exists():raise RuntimeError("Run prepare first")
    dm=json.loads((run/"data_manifest.json").read_text())
    if dm["config_data"]!={k:cfg[k] for k in ["mkqa","qald","languages","seed","mock"]}:raise RuntimeError("Question selection changed; use a new --run-dir")
    if args.command=="prepare":return
    rows=read_jsonl(run/"questions.jsonl")
    model_meta={m:{"path":"mock","fingerprint":"mock"} if cfg["mock"] else model_fingerprint(resolve_model(m,root)) for m in cfg["models"]}
    plan(run,cfg,rows,model_meta)
    if args.command in {"generate","all"}:
        run_generate(run,cfg,rows,model_meta,args.retry_failed,args.limit,args.only_model)
        monitor(run)
    if args.command=="all" and not args.limit and not args.only_model:
        from .analysis import analyze
        analyze(run,args.allow_partial,args.bootstrap)
if __name__=="__main__":main()
