import argparse, csv, json, sqlite3, itertools as it, random, re, math, unicodedata
from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean
from functools import lru_cache
from linguacollapse.scoring import score

P=argparse.ArgumentParser(); P.add_argument('--run-dir',default='outputs/fast5'); P.add_argument('--out',default='STATS/REVISION'); P.add_argument('--bootstrap',type=int,default=2000); a=P.parse_args()
root=Path(a.run_dir); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
qs={q['qid']:q for q in map(json.loads,(root/'questions.jsonl').read_text().splitlines())}
con=sqlite3.connect(f"file:{(root/'jobs.sqlite').resolve()}?mode=ro",uri=True); con.row_factory=sqlite3.Row
jobs=[dict(r) for r in con.execute('select * from jobs')]; con.close()
L=('en','de','ru','zh_cn'); tables=defaultdict(list)
def emit(t,**kw): tables[t].append(kw)
def norm(x): return ' '.join(unicodedata.normalize('NFKC',str(x)).casefold().split())
def metrics(pred,q,lang,relaxed=True):
 s=score(pred,q,lang,relaxed); return {k:float(s[k]) for k in ('precision','recall','f1')}
def avg(x): return mean(x) if x else float('nan')
blocks=defaultdict(dict); errors=[]
for j in jobs:
 if j['status']!='done': continue
 q=qs[j['qid']]; lang='en' if j['mode']=='english' else j['lang']; raw=str(j.get('raw') or '')
 try:
  pred=json.loads(j['pred']); assert isinstance(pred,list), 'prediction is not list'
  s=score(pred,q,lang); r=score(pred,q,lang,True)
 except Exception as e:
  errors.append(dict(qid=j['qid'],model=j['model'],error=str(e))); continue
 key=(q['dataset'],q['split'],j['model'],j['mode'],j['qid'],j['prompt'])
 blocks[key][j['lang'],j['sample']]=dict(j,pred=pred,strict=s,relaxed=r,lang_eval=lang)
 base=dict(dataset=q['dataset'],split=q['split'],model=j['model'],mode=j['mode'],qid=j['qid'],lang=j['lang'],sample=j['sample'])
 emit('A01_format',**base,parse=j['parse'],think_tag=int('<think>' in raw),unclosed_think=int('<think>' in raw and '</think>' not in raw),raw_chars=len(raw),raw=raw if j['parse']!='strict' else '')
 if s['f1']!=r['f1']:
  emit('A02_scoring_audit',**base,strict=s['f1'],relaxed=r['f1'],pred=pred,facts=q['facts'])
 for mode in ('strict','relaxed'):
  z=s if mode=='strict' else r
  emit('A05_quality',**base,scoring=mode,parse=j['parse'],f1=z['f1'],recall=z['recall'],precision=z['precision'])
print('Loaded blocks',len(blocks),'errors',len(errors),flush=True)
# Real aggregation uses normalized answer strings, never gold labels.
def aggregate(rr,threshold):
 counts=Counter(); originals={}
 for r in rr:
  local={norm(x):x for x in r['pred'] if norm(x)}
  counts.update(local.keys()); originals.update(local)
 return [originals[x] for x in sorted(counts) if counts[x]>=threshold]
def oracle(rr,q,threshold,scoring):
 c=Counter(x for r in rr for x in set(r[scoring]['matches']))
 return sum(v>=threshold for v in c.values())/max(1,len(q['facts']))
# Cache repeated aggregate scoring; relaxed matching is the common multilingual evaluator.
@lru_cache(maxsize=200000)
def evaluate(qid,pred_json): return metrics(json.loads(pred_json),qs[qid],'en',True)
def eval_agg(rr,qid,t): return evaluate(qid,json.dumps(aggregate(rr,t),ensure_ascii=False,sort_keys=True))
selection=defaultdict(list); comparisons=defaultdict(list)
for idx,(key,b) in enumerate(sorted(blocks.items(),key=lambda z:str(z[0]))):
 ds,split,model,mode,qid,prompt=key; q=qs[qid]; ss=sorted(s for l,s in b if l=='en'); ss=[s for s in ss if all((l,s) in b for l in L)]
 if len(ss)<4: continue
 base=dict(dataset=ds,split=split,model=model,mode=mode,qid=qid,prompt=prompt)
 for k in (2,3,4):
  candidates={'mono':[tuple(('en',s) for s in v) for v in it.combinations(ss,k)],'multi':[tuple((l,s) for l in ('en',)+v) for v in it.combinations(L[1:],k-1) for s in ss]}
  for subset in it.combinations(L[1:],k-1):
   ll=('en',)+subset
   for s in ss:
    rr=[b[l,s] for l in ll]; m=eval_agg(rr,qid,1)
    selection[ds,split,model,mode,k,ll].append(dict(qid=qid,**m,oracle=oracle(rr,q,1,'relaxed')))
  for valid_only in (False,True):
   # Complete-case control: identical blocks for mono and multi.
   if valid_only and any(b[l,s]['parse']!='strict' for l in L for s in ss): continue
   for scoring in ('strict','relaxed'):
    for threshold in sorted({1,k//2+1,k}):
     results={}
     for kind,combos in candidates.items():
      vals=[]
      for combo in combos:
       rr=[b[x] for x in combo]; z=eval_agg(rr,qid,threshold)
       vals.append(dict(**z,oracle=oracle(rr,q,threshold,scoring)))
      results[kind]={m:avg([v[m] for v in vals]) for m in vals[0]}
      emit('A03_A04_A05_aggregation',**base,k=k,kind=kind,threshold=threshold,valid_only=valid_only,oracle_scoring=scoring,**results[kind])
     for metric in ('oracle','f1','recall','precision'):
      comparisons[ds,split,model,mode,k,threshold,valid_only,scoring,metric].append((qid,results['multi'][metric]-results['mono'][metric]))
 # A06/A08: matched pair diversity and quality; empty unions separate.
 for kind,pairs in [('mono',[(('en',s),('en',t)) for s,t in it.combinations(ss,2)]),('multi',[((l,s),(m,s)) for l,m in it.combinations(L,2) for s in ss])]:
  for x,y in pairs:
   u,v=b[x],b[y]; A=set(u['relaxed']['matches']); B=set(v['relaxed']['matches']); U=A|B
   emit('A06_A08_diversity',**base,kind=kind,lang1=x[0],lang2=y[0],sample1=x[1],sample2=y[1],jaccard=len(A&B)/len(U) if U else None,both_empty=int(not U),quality=(u['relaxed']['f1']+v['relaxed']['f1'])/2,unique=len(A^B),oracle_gain=(len(U)-max(len(A),len(B)))/max(1,len(q['facts'])))
 if idx%50==0: print('Blocks',idx,'/',len(blocks),flush=True)
# A07/A10: train subset selection on dev only; evaluate fixed subsets on test.
for ds,split,model,mode,k,ll in sorted(selection):
 if split!='test': continue
 test=selection[ds,split,model,mode,k,ll]
 # one result per target condition
 if ll!=min(x[5] for x in selection if x[:5]==(ds,split,model,mode,k)): continue
 target={x[5]:v for x,v in selection.items() if x[:5]==(ds,'test',model,mode,k)}
 for source_ds,source_model in sorted({(x[0],x[2]) for x in selection if x[1]=='dev' and x[3:5]==(mode,k)}):
  train={x[5]:v for x,v in selection.items() if x[:5]==(source_ds,'dev',source_model,mode,k)}
  common=sorted(set(train)&set(target))
  if not common: continue
  for method,chosen in [('CALS_oracle_dev',max(common,key=lambda l:avg([r['oracle'] for r in train[l]]))),('Best_subset_F1_dev',max(common,key=lambda l:avg([r['f1'] for r in train[l]]))),('Random_subset',None)]:
   vv=target[chosen] if chosen else [r for l in common for r in target[l]]
   emit('A07_A10_selection',dataset=ds,model=model,mode=mode,k=k,source_dataset=source_ds,source_model=source_model,method=method,languages=chosen,**{m:avg([r[m] for r in vv]) for m in ('f1','precision','recall','oracle')})
# A09: paired question-level bootstrap and sign-flip randomization; Holm across reported tests.
rng=random.Random(42); stats=[]
for key,rr in sorted(comparisons.items()):
 ds,split,model,mode,k,t,valid,scoring,metric=key
 if split!='test': continue
 per=defaultdict(list)
 for qid,d in rr: per[qid].append(d)
 v=[avg(x) for x in per.values()]; obs=avg(v); n=len(v)
 boot=sorted(avg(rng.choices(v,k=n)) for _ in range(a.bootstrap)); p=(1+sum(abs(avg([x*rng.choice((-1,1)) for x in v]))>=abs(obs)-1e-12 for _ in range(a.bootstrap)))/(a.bootstrap+1)
 stats.append(dict(dataset=ds,model=model,mode=mode,k=k,threshold=t,valid_only=valid,oracle_scoring=scoring,metric=metric,n_questions=n,delta=obs,ci_low=boot[int(.025*a.bootstrap)],ci_high=boot[min(a.bootstrap-1,int(.975*a.bootstrap))],p=p))
last=0
for i,r in enumerate(sorted(stats,key=lambda r:r['p'])):
 last=max(last,min(1,r['p']*(len(stats)-i))); r['p_holm']=last
 tables['A09_statistics'].append(r)
# A11/A12 status, A13 inspect token fields without inventing token counts.
for (m,s),n in Counter((j['model'],j['status']) for j in jobs).items(): emit('A11_status',model=m,status=s,n=n)
fields=sorted({k for j in jobs for k in j if 'token' in k.lower()})
for j in jobs:
 if j['status']=='done' and fields: emit('A13_token_fields',model=j['model'],qid=j['qid'],lang=j['lang'],mode=j['mode'],sample=j['sample'],**{k:j.get(k) for k in fields})
tables['errors']=errors
for name,rr in tables.items():
 if not rr: continue
 keys=list(dict.fromkeys(k for r in rr for k in r))
 with (out/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rr)
 print(name,len(rr),flush=True)
(out/'manifest.json').write_text(json.dumps(dict(jobs=len(jobs),done=sum(j['status']=='done' for j in jobs),blocks=len(blocks),errors=len(errors),token_fields=fields,limitations=['String aggregation does not merge cross-language aliases before voting','Relaxed scorer requires manual validation','CALS is fixed subset selection on dev, not per-question adaptive selection','A12 requires new generation; A13 only audits recorded token fields','Complete-case control may select easier questions']),indent=2))
print('DONE',out)
