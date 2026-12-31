#!/usr/bin/env python3

import argparse
import csv
import hashlib
import itertools as it
import json
import math
import re
import sqlite3
import time
import unicodedata

from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from linguacollapse.scoring import score


# ============================================================
# CONFIG
# ============================================================

P = argparse.ArgumentParser()

P.add_argument("--run-dir", default="outputs/fast5")
P.add_argument("--out", default="STATS/REVISION_V3_FINAL")
P.add_argument("--previous", default="STATS/REVISION_V2_SEMANTIC")
P.add_argument("--encoder", default="models/multilingual-e5-base")
P.add_argument("--bootstrap", type=int, default=10000)
P.add_argument("--permutations", type=int, default=100000)
P.add_argument("--seed", type=int, default=42)

A = P.parse_args()

ROOT = Path(A.run_dir)
OUT = Path(A.out)
PREVIOUS = Path(A.previous)

OUT.mkdir(parents=True, exist_ok=True)

START = time.time()

RNG = np.random.default_rng(A.seed)

LANGS = ("en", "de", "ru", "zh_cn")
KS = (2, 3, 4)
ALIGNMENTS = ("canonical", 0.80, 0.85, 0.90, 0.95)

TABLES = defaultdict(list)


def log(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def section(x):
    print("\n" + "=" * 100, flush=True)
    log(x)
    print("=" * 100, flush=True)


def emit(name, **r):
    TABLES[name].append(r)


def avg(x):
    x = [
        float(v) for v in x
        if v is not None and math.isfinite(float(v))
    ]
    return float(np.mean(x)) if x else float("nan")


def progress(i, n, start, label=""):

    p = (i + 1) / max(n, 1)
    elapsed = time.time() - start
    eta = elapsed / max(p, 1e-10) - elapsed

    bar = "█" * int(30*p)
    bar += "░" * (30-len(bar))

    log(
        f"[{bar}]",
        f"{i+1:,}/{n:,}",
        f"{100*p:.2f}%",
        f"ETA={eta/60:.2f}min",
        label
    )


def save(name):

    rows = TABLES[name]

    if not rows:
        log("[EMPTY]", name)
        return

    fields = list(dict.fromkeys(
        k for r in rows for k in r
    ))

    target = OUT / (name+".csv")
    temp = OUT / (name+".tmp")

    with temp.open("w", encoding="utf-8", newline="") as f:

        w = csv.DictWriter(f, fieldnames=fields)

        w.writeheader()
        w.writerows(rows)

    temp.replace(target)

    log("[TABLE]", name, f"rows={len(rows):,}")


# ============================================================
# C00: READ EXISTING DATABASE
# ============================================================

section("C00: LOAD DATABASE")

QS = {
    q["qid"]: q
    for q in map(
        json.loads,
        (ROOT/"questions.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    )
}

con = sqlite3.connect(
    f"file:{(ROOT/'jobs.sqlite').resolve()}?mode=ro",
    uri=True,
    timeout=60
)

con.row_factory = sqlite3.Row

JOBS = [
    dict(r)
    for r in con.execute("SELECT * FROM jobs")
]

con.close()

status = Counter(
    (r["model"], r["status"])
    for r in JOBS
)

for (m,s),n in sorted(status.items()):
    log(m,s,n)

BLOCKS = defaultdict(dict)

TEXTS = set()
ERRORS = []

for j in JOBS:

    if j["status"] != "done":
        continue

    try:

        q = QS[j["qid"]]

        pred = json.loads(j["pred"])

        if not isinstance(pred,list):
            raise ValueError("Invalid prediction type")

        pred = [
            str(x).strip()
            for x in pred
            if x is not None and str(x).strip()
        ]

        z = score(
            pred,q,"en",True
        )

        row = dict(
            j,
            pred=pred,
            matches=set(z["matches"]),
            precision=float(z["precision"]),
            recall=float(z["recall"]),
            f1=float(z["f1"])
        )

        key = (
            q["dataset"],
            q["split"],
            j["model"],
            j["mode"],
            j["qid"],
            j["prompt"]
        )

        cell = (
            j["lang"],j["sample"]
        )

        if cell in BLOCKS[key]:
            raise RuntimeError("Duplicate aligned cell")

        BLOCKS[key][cell] = row

        TEXTS.update(pred)

    except Exception as e:

        ERRORS.append(dict(
            qid=j.get("qid"),
            model=j.get("model"),
            error=repr(e)
        ))

DEV = [
    (key,b)
    for key,b in BLOCKS.items()
    if key[1]=="dev"
]

TEST = [
    (key,b)
    for key,b in BLOCKS.items()
    if key[1]=="test"
]

TABLES["C00_errors"] = ERRORS

log("Jobs:",len(JOBS))
log("Questions:",len(QS))
log("DEV blocks:",len(DEV))
log("TEST blocks:",len(TEST))
log("Errors:",len(ERRORS))

if ERRORS:
    save("C00_errors")
    raise RuntimeError("Database audit failed")

if not DEV or not TEST:
    raise RuntimeError("Missing DEV or TEST blocks")


# ============================================================
# C01: REUSE EXACT EMBEDDING CACHE
# ============================================================

section("C01: LOAD MULTILINGUAL EMBEDDINGS")

encoder_path = Path(A.encoder)

texts = sorted(TEXTS)

signature = hashlib.sha256(
    (
        str(encoder_path.resolve())
        + "\n"
        + "\n".join(texts)
        + "\nmean_pool_v2"
    ).encode()
).hexdigest()[:20]

cache = PREVIOUS / f"embeddings_{signature}.npz"

if cache.exists():

    log("Using existing cache:",cache)

    with np.load(cache,allow_pickle=False) as z:
        vectors = z["vectors"]

else:

    log("Cache missing; rebuilding embeddings on CPU")

    import torch

    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(8)

    tokenizer = AutoTokenizer.from_pretrained(
        str(encoder_path),
        local_files_only=True
    )

    encoder = AutoModel.from_pretrained(
        str(encoder_path),
        local_files_only=True
    ).cpu().eval()

    vv = []

    for i in range(0,len(texts),64):

        batch = texts[i:i+64]

        if "e5" in str(encoder_path).lower():
            batch = ["query: "+s for s in batch]

        z = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        )

        with torch.inference_mode():

            h = encoder(**z).last_hidden_state

            mask = z["attention_mask"].unsqueeze(-1)

            v = (
                (h*mask).sum(dim=1)
                / mask.sum(dim=1).clamp(min=1)
            )

            v = torch.nn.functional.normalize(v,dim=1)

        vv.append(v.cpu().numpy())

        if i%256==0:
            log(
                "Embeddings:",
                min(i+64,len(texts)),
                "/",
                len(texts)
            )

    vectors = np.concatenate(vv,axis=0)

    np.savez_compressed(
        OUT/f"embeddings_{signature}.npz",
        vectors=vectors
    )

    del encoder

if len(vectors)!=len(texts):
    raise RuntimeError("Embedding cache mismatch")

EMBED = dict(zip(texts,vectors))

log("Loaded embeddings:",len(EMBED))


@lru_cache(maxsize=200000)
def canonical(s):

    s = unicodedata.normalize("NFKC",str(s))
    s = s.casefold().strip()
    s = re.sub(r"\s+"," ",s)

    return s.strip(" \t\n\"'.,;:!?")


@lru_cache(maxsize=500000)
def similarity(x,y):

    if canonical(x)==canonical(y):
        return 1.0

    return float(EMBED[x]@EMBED[y])


def equivalent(x,y,alignment):

    if canonical(x)==canonical(y):
        return True

    if alignment=="canonical":
        return False

    a = re.findall(r"\d+",canonical(x))
    b = re.findall(r"\d+",canonical(y))

    if (a or b) and a!=b:
        return False

    return similarity(x,y)>=alignment


def cluster(rr,alignment):

    items = []

    for i,r in enumerate(rr):

        seen = set()

        for text in r["pred"]:

            n = canonical(text)

            if n in seen:
                continue

            seen.add(n)
            items.append((text,i))

    items.sort(
        key=lambda x:(canonical(x[0]),x[1])
    )

    clusters = []

    for item in items:

        target = None

        for c in clusters:

            if all(
                equivalent(
                    item[0],x[0],alignment
                )
                for x in c
            ):
                target = c
                break

        if target is None:
            clusters.append([item])
        else:
            target.append(item)

    return clusters


def representative(c,rr):

    freq = Counter(
        canonical(x) for x,i in c
    )

    return max(
        c,
        key=lambda z:(
            freq[canonical(z[0])],
            rr[z[1]]["parse"]=="strict",
            rr[z[1]]["lang"]=="en",
            -len(z[0])
        )
    )[0]


@lru_cache(maxsize=300000)
def eval_cached(qid,pred):

    z = score(
        list(pred),QS[qid],"en",True
    )

    return (
        float(z["precision"]),
        float(z["recall"]),
        float(z["f1"])
    )


def evaluate(qid,pred):

    return eval_cached(
        qid,
        tuple(sorted(set(pred)))
    )


def samples(b):

    return sorted(
        set.intersection(*[
            {
                s for l,s in b
                if l==lang
            }
            for lang in LANGS
        ])
    )


def combinations(b,k):

    ss = samples(b)

    mono = [
        tuple(("en",s) for s in v)
        for v in it.combinations(ss,k)
    ]

    multi = [
        tuple((l,s) for l in ("en",)+v)
        for v in it.combinations(LANGS[1:],k-1)
        for s in ss
    ]

    return {
        "mono_en":mono,
        "multi_en":multi
    }


# ============================================================
# C03/C04: EXACT MARGINAL NULL MODEL
# ============================================================

section("C03/C04: EXPECTED CONSENSUS LOSS")


def pb(probs):

    d = np.array([1.0])

    for p in probs:
        d = np.convolve(d,[1-p,p])

    return d


def hypergeom_distribution(n,h,k):

    denominator = math.comb(n,k)

    d = np.zeros(k+1)

    for j in range(k+1):

        if j<=h and k-j<=n-h:

            d[j] = (
                math.comb(h,j)
                * math.comb(n-h,k-j)
                / denominator
            )

    return d


def summarize_distribution(d,k):

    union = 1-d[0]

    majority = float(
        d[k//2+1:].sum()
    )

    return np.array([
        union,
        majority,
        union-majority
    ])


def observed(rr,n):

    counts = Counter(
        f for r in rr for f in r["matches"]
    )

    union = len(counts)/n

    majority = sum(
        v>=len(rr)//2+1
        for v in counts.values()
    )/n

    return np.array([
        union,
        majority,
        union-majority
    ])


T0 = time.time()

for idx,(key,b) in enumerate(TEST):

    ds,split,model,mode,qid,prompt = key

    ss = samples(b)

    n = len(QS[qid]["facts"])

    if not n or len(ss)<4:
        continue

    facts = set().union(*[
        b[l,s]["matches"]
        for l in LANGS
        for s in ss
    ])

    if len(facts)>n:
        raise RuntimeError(
            f"Too many matched facts: {qid}"
        )

    hits = {
        (l,f):sum(
            f in b[l,s]["matches"]
            for s in ss
        )
        for l in LANGS
        for f in facts
    }

    for k in KS:

        groups = combinations(b,k)

        mono_observed = np.mean([
            observed(
                [b[x] for x in combo],n
            )
            for combo in groups["mono_en"]
        ],axis=0)

        multi_observed = np.mean([
            observed(
                [b[x] for x in combo],n
            )
            for combo in groups["multi_en"]
        ],axis=0)

        mono_wr = np.zeros(3)
        mono_exact = np.zeros(3)

        for f in facts:

            h = hits["en",f]

            p = h/len(ss)

            mono_wr += summarize_distribution(
                pb([p]*k),k
            )

            mono_exact += summarize_distribution(
                hypergeom_distribution(
                    len(ss),h,k
                ),k
            )

        mono_wr /= n
        mono_exact /= n

        expected_multi = []

        for subset in it.combinations(
            LANGS[1:],k-1
        ):

            ll = ("en",)+subset

            val = np.zeros(3)

            for f in facts:

                probs = [
                    hits[l,f]/len(ss)
                    for l in ll
                ]

                val += summarize_distribution(
                    pb(probs),k
                )

            expected_multi.append(val/n)

        multi_null = np.mean(
            expected_multi,
            axis=0
        )

        # A decomposition of the excess loss:
        #
        # 1. Different marginal language accuracy.
        # 2. Finite-sample correction for mono.
        # 3. Dependence / alignment of multi samples.

        observed_excess = (
            multi_observed[2]
            - mono_observed[2]
        )

        marginal_effect = (
            multi_null[2]
            - mono_wr[2]
        )

        finite_correction = (
            mono_wr[2]
            - mono_exact[2]
        )

        multi_residual = (
            multi_observed[2]
            - multi_null[2]
        )

        mono_error = (
            mono_observed[2]
            - mono_exact[2]
        )

        identity = abs(
            observed_excess
            - marginal_effect
            - finite_correction
            - multi_residual
            + mono_error
        )

        emit(
            "C03_C04_null_decomposition",
            dataset=ds,
            model=model,
            mode=mode,
            qid=qid,
            prompt=prompt,
            k=k,
            fact_count=n,
            stratum=(
                "single_fact"
                if n==1 else "multi_fact"
            ),
            mono_observed_loss=mono_observed[2],
            mono_exact_loss=mono_exact[2],
            multi_observed_loss=multi_observed[2],
            multi_expected_loss=multi_null[2],
            observed_excess=observed_excess,
            marginal_effect=marginal_effect,
            finite_sample_correction=finite_correction,
            multi_residual=multi_residual,
            mono_verification_error=mono_error,
            identity_error=identity
        )

    if idx%20==0 or idx==len(TEST)-1:

        progress(
            idx,len(TEST),T0,
            "null model"
        )

save("C03_C04_null_decomposition")

max_error = max(
    r["identity_error"]
    for r in TABLES["C03_C04_null_decomposition"]
)

max_mono_error = max(
    abs(r["mono_verification_error"])
    for r in TABLES["C03_C04_null_decomposition"]
)

log("Decomposition identity error:",max_error)
log("Exact mono null error:",max_mono_error)

if max_error>1e-8 or max_mono_error>1e-8:
    raise RuntimeError("Null-model verification failed")


# ============================================================
# C01: DEV-ONLY ALIGNMENT CALIBRATION
# ============================================================

section("C01: CALIBRATE ALIGNMENT ON DEV")

cal = defaultdict(
    lambda:defaultdict(list)
)

for key,b in DEV:

    ds,split,model,mode,qid,prompt = key

    for k in KS:

        for kind,combos in combinations(b,k).items():

            for combo in combos:

                rr = [b[x] for x in combo]

                for align in ALIGNMENTS:

                    cl = cluster(rr,align)

                    reps = [
                        representative(c,rr)
                        for c in cl
                    ]

                    support = [
                        len(set(i for _,i in c))
                        for c in cl
                    ]

                    majority = [
                        r for r,n in zip(reps,support)
                        if n>=k//2+1
                    ]

                    for method,pred in (
                        ("union",reps),
                        ("majority",majority)
                    ):

                        _,_,f1 = evaluate(
                            qid,pred
                        )

                        cal[
                            align,method
                        ][qid].append(f1)

align_scores = {}

for align in ALIGNMENTS:

    vals = []

    for method in ("union","majority"):

        qq = cal[align,method]

        value = avg(
            avg(v)
            for v in qq.values()
        )

        vals.append(value)

        emit(
            "C01_alignment_calibration",
            alignment=align,
            method=method,
            dev_questions=len(qq),
            dev_f1=value
        )

        log(
            "Alignment:",align,
            method,
            f"F1={value:.4f}"
        )

    align_scores[align] = avg(vals)

ALIGN = max(
    ALIGNMENTS,
    key=lambda x:align_scores[x]
)

log("Selected alignment:",ALIGN)

save("C01_alignment_calibration")


# ============================================================
# C02: MANUAL AUDIT SAMPLE
# ============================================================

section("C02: SAMPLE SEMANTIC MERGES")

audit = PREVIOUS/"B02_semantic_merge_audit.csv"

if audit.exists():

    with audit.open() as f:
        rows = list(csv.DictReader(f))

    gg = defaultdict(list)

    for r in rows:

        gg[
            r["dataset"],
            r["alignment"]
        ].append(r)

    for key,rr in gg.items():

        ids = RNG.choice(
            len(rr),
            size=min(25,len(rr)),
            replace=False
        )

        for i in ids:

            r = dict(rr[int(i)])

            r["manual_equivalent"] = ""
            r["manual_notes"] = ""

            TABLES["C02_manual_audit"].append(r)

save("C02_manual_audit")


# ============================================================
# C05/C07: CONSTRUCT CANDIDATE DATA
# ============================================================

section("C05/C07: BUILD CANDIDATE DATA")

DATA = []

T0 = time.time()

all_blocks = DEV+TEST

for idx,(key,b) in enumerate(all_blocks):

    ds,split,model,mode,qid,prompt = key

    for k in KS:

        for kind,combos in combinations(b,k).items():

            for combo in combos:

                rr = [b[x] for x in combo]

                cl = cluster(
                    rr,ALIGN
                )

                candidates = []

                for c in cl:

                    rep = representative(c,rr)

                    p,r,f1 = evaluate(
                        qid,[rep]
                    )

                    candidates.append(dict(
                        text=rep,
                        support=sorted(set(
                            i for _,i in c
                        )),
                        correct=int(r>0)
                    ))

                DATA.append(dict(
                    dataset=ds,
                    split=split,
                    model=model,
                    mode=mode,
                    qid=qid,
                    prompt=prompt,
                    k=k,
                    kind=kind,
                    responses=rr,
                    candidates=candidates
                ))

    if idx%20==0 or idx==len(all_blocks)-1:

        progress(
            idx,len(all_blocks),T0,
            "candidate generation"
        )

D = [r for r in DATA if r["split"]=="dev"]
T = [r for r in DATA if r["split"]=="test"]

log("Candidate sets:",len(DATA))


# ============================================================
# C07/C08: RELIABILITY AND RETRAINABLE CLASSIFIER
# ============================================================

def get_reliability(blocks):

    g = defaultdict(list)

    for key,b in blocks:

        ds,split,model,mode,qid,prompt = key

        for r in b.values():

            l = r["lang"]

            for key2 in (
                (ds,model,mode,l),
                ("*",model,mode,l),
                ("*","*",mode,l)
            ):

                g[key2].append(
                    r["precision"]
                )

    return {
        k:(sum(v)+1)/(len(v)+2)
        for k,v in g.items()
    }


def lookup(rel,row,l):

    for key in (
        (
            row["dataset"],
            row["model"],
            row["mode"],l
        ),
        (
            "*",row["model"],
            row["mode"],l
        ),
        (
            "*","*",
            row["mode"],l
        )
    ):

        if key in rel:
            return rel[key]

    return 0.5


def features(row,rel):

    rr = row["responses"]

    weights = [
        lookup(rel,row,r["lang"])
        for r in rr
    ]

    X = []

    for c in row["candidates"]:

        ids = c["support"]

        ws = [weights[i] for i in ids]

        langs = {
            rr[i]["lang"] for i in ids
        }

        X.append([
            len(ids)/len(rr),
            len(langs)/len(set(
                r["lang"] for r in rr
            )),
            avg(ws),
            max(ws),
            sum(ws)/max(sum(weights),1e-10),
            float("en" in langs),
            float(len(ids)==1),
            avg(
                rr[i]["parse"]=="strict"
                for i in ids
            ),
            math.log1p(len(c["text"])),
            math.log1p(len(rr))
        ])

    return np.asarray(
        X,dtype=np.float64
    ).reshape(-1,10)


FEATURES = {
    "full":list(range(10)),
    "no_reliability":[0,1,5,6,7,8,9],
    "no_support":[2,3,7,8,9],
    "support_only":[0,1,6,9]
}


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-30,30)))


def fit(rows,rel,name):

    cols = FEATURES[name]

    X = []
    y = []
    qids = []

    for row in rows:

        xx = features(
            row,rel
        )[:,cols]

        for x,c in zip(
            xx,row["candidates"]
        ):

            X.append(x)
            y.append(c["correct"])
            qids.append(row["qid"])

    if len(X)<10 or len(set(y))<2:
        return None

    X = np.asarray(X)
    y = np.asarray(y)

    counts = Counter(qids)

    weights = np.array([
        1/counts[q]
        for q in qids
    ])

    weights /= weights.sum()

    mu = X.mean(axis=0)
    sd = X.std(axis=0)

    sd[sd<1e-8] = 1

    X = (X-mu)/sd

    X = np.column_stack([
        np.ones(len(X)),X
    ])

    w = np.zeros(X.shape[1])

    for _ in range(400):

        pred = sigmoid(X@w)

        penalty = w.copy()
        penalty[0] = 0

        grad = (
            X.T@((pred-y)*weights)
            + 0.05*penalty
        )

        w -= 0.08*grad

    return cols,mu,sd,w


def predict(row,rel,model):

    if not row["candidates"]:
        return np.array([])

    cols,mu,sd,w = model

    X = features(
        row,rel
    )[:,cols]

    X = (X-mu)/sd

    X = np.column_stack([
        np.ones(len(X)),X
    ])

    return sigmoid(X@w)


def choose(row,probs,t):

    return [
        c["text"]
        for c,p in zip(
            row["candidates"],probs
        )
        if p>=t
    ]


def best_response(row,rel):

    r = max(
        row["responses"],
        key=lambda r:(
            bool(r["pred"]),
            lookup(rel,row,r["lang"]),
            r["parse"]=="strict"
        )
    )

    return r["pred"]


# ============================================================
# C08: QUESTION-GROUPED OOF CALIBRATION
# ============================================================

section("C08: RETRAINED ABLATIONS AND DEV OOF")

qids = sorted(set(
    r["qid"] for r in D
))

RNG.shuffle(qids)

folds = np.array_split(
    qids,min(5,len(qids))
)

GRID = [
    round(float(t),2)
    for t in np.arange(0.10,0.91,0.05)
]

OOF = defaultdict(
    lambda:defaultdict(list)
)

for fi,fold in enumerate(folds):

    ids = set(fold.tolist())

    train = [
        r for r in D
        if r["qid"] not in ids
    ]

    val = [
        r for r in D
        if r["qid"] in ids
    ]

    rel = get_reliability([
        (key,b)
        for key,b in DEV
        if key[4] not in ids
    ])

    for name in FEATURES:

        model = fit(train,rel,name)

        if model is None:
            continue

        for row in val:

            probs = predict(
                row,rel,model
            )

            for threshold in GRID:

                pred = choose(
                    row,probs,threshold
                )

                _,_,f1 = evaluate(
                    row["qid"],pred
                )

                OOF[
                    name,
                    row["k"],
                    row["kind"],
                    threshold
                ][row["qid"]].append(f1)

        log(
            "OOF fold",fi+1,
            "/",len(folds),
            name,
            "train=",len(train),
            "val=",len(val)
        )

THRESHOLDS = {}

for base in sorted(set(
    x[:-1] for x in OOF
)):

    choices = []

    for threshold in GRID:

        qq = OOF.get(
            base+(threshold,),{}
        )

        if qq:

            choices.append((
                avg(
                    avg(v)
                    for v in qq.values()
                ),
                threshold
            ))

    if not choices:
        continue

    value,t = max(
        choices,
        key=lambda x:(
            x[0],-abs(x[1]-0.5)
        )
    )

    THRESHOLDS[base] = t

    name,k,kind = base

    emit(
        "C08_oof_calibration",
        features=name,
        k=k,
        kind=kind,
        threshold=t,
        oof_f1=value
    )

save("C08_oof_calibration")


# ============================================================
# C07: FINAL TEST METHODS
# ============================================================

section("C07: FINAL METHODS")

REL = get_reliability(DEV)

MODELS = {
    name:fit(D,REL,name)
    for name in FEATURES
}

T0 = time.time()

for idx,row in enumerate(T):

    k = row["k"]

    reps = [
        c["text"]
        for c in row["candidates"]
    ]

    support = [
        len(c["support"])
        for c in row["candidates"]
    ]

    pred = {
        "union":reps,
        "majority":[
            r for r,n in zip(reps,support)
            if n>=k//2+1
        ],
        "at_least_two":[
            r for r,n in zip(reps,support)
            if n>=2
        ],
        "best_response":best_response(
            row,REL
        )
    }

    X = features(row,REL)

    pred["weighted_vote"] = [
        r for r,x in zip(reps,X)
        if x[4]>=0.5
    ]

    for name,model in MODELS.items():

        if model is None:
            continue

        probs = predict(
            row,REL,model
        )

        t = THRESHOLDS.get(
            (name,k,row["kind"]),
            0.5
        )

        pred["calsf_"+name] = choose(
            row,probs,t
        )

    correct = {
        c["text"]
        for c in row["candidates"]
        if c["correct"]
    }

    incorrect = set(reps)-correct

    for method,pp in pred.items():

        p,r,f1 = evaluate(
            row["qid"],pp
        )

        pp = set(pp)

        emit(
            "C07_final_results",
            dataset=row["dataset"],
            model=row["model"],
            mode=row["mode"],
            qid=row["qid"],
            prompt=row["prompt"],
            k=k,
            kind=row["kind"],
            method=method,
            precision=p,
            recall=r,
            f1=f1,
            correct_candidates=len(correct),
            incorrect_candidates=len(incorrect),
            correct_retained=len(correct&pp),
            incorrect_retained=len(incorrect&pp),
            correct_lost=len(correct-pp)
        )

    if idx%250==0 or idx==len(T)-1:

        progress(
            idx,len(T),T0,
            "final test"
        )

save("C07_final_results")


# ============================================================
# C11: TRANSFER EXPERIMENTS
# ============================================================

section("C11: CROSS-MODEL AND CROSS-DATASET TRANSFER")

for field,index in (
    ("model",2),
    ("dataset",0)
):

    targets = sorted(set(
        r[field] for r in T
    ))

    for target in targets:

        train = [
            r for r in D
            if r[field]!=target
        ]

        test = [
            r for r in T
            if r[field]==target
            and r["kind"]=="multi_en"
        ]

        rel = get_reliability([
            (key,b)
            for key,b in DEV
            if key[index]!=target
        ])

        model = fit(
            train,rel,"full"
        )

        if model is None:
            continue

        for row in test:

            probs = predict(
                row,rel,model
            )

            pred = choose(
                row,probs,0.5
            )

            p,r,f1 = evaluate(
                row["qid"],pred
            )

            _,_,baseline = evaluate(
                row["qid"],
                best_response(row,rel)
            )

            emit(
                "C11_transfer",
                transfer="leave_"+field+"_out",
                target=target,
                dataset=row["dataset"],
                model=row["model"],
                mode=row["mode"],
                qid=row["qid"],
                prompt=row["prompt"],
                k=row["k"],
                precision=p,
                recall=r,
                f1=f1,
                baseline_f1=baseline,
                delta_f1=f1-baseline
            )

        log(
            "Transfer:",
            field,target,
            "train=",len(train),
            "test=",len(test)
        )

save("C11_transfer")


# ============================================================
# FINAL SUMMARIES
# ============================================================

section("FINAL SUMMARY TABLES")


def summarize(rows,fields,metrics):

    g = defaultdict(
        lambda:defaultdict(list)
    )

    for r in rows:

        key = tuple(
            r[f] for f in fields
        )

        g[key][r["qid"]].append(r)

    result = []

    for key,qq in sorted(g.items()):

        row = dict(zip(fields,key))

        row["n_questions"] = len(qq)

        for metric in metrics:

            row[metric] = avg(
                avg(
                    r.get(metric)
                    for r in rr
                )
                for rr in qq.values()
            )

        result.append(row)

    return result


NULL_METRICS = [
    "observed_excess",
    "marginal_effect",
    "finite_sample_correction",
    "multi_residual",
    "identity_error"
]

TABLES["SUMMARY_null_model"] = summarize(
    TABLES["C03_C04_null_decomposition"],
    ["dataset","model","mode","k"],
    NULL_METRICS
)

TABLES["SUMMARY_fact_strata"] = summarize(
    TABLES["C03_C04_null_decomposition"],
    ["dataset","model","mode","k","stratum"],
    NULL_METRICS
)

TABLES["SUMMARY_final_methods"] = summarize(
    TABLES["C07_final_results"],
    ["dataset","model","mode","k","kind","method"],
    [
        "precision",
        "recall",
        "f1",
        "correct_candidates",
        "incorrect_candidates",
        "correct_retained",
        "incorrect_retained",
        "correct_lost"
    ]
)

TABLES["SUMMARY_transfer"] = summarize(
    TABLES["C11_transfer"],
    ["transfer","target","dataset","model","mode","k"],
    ["f1","baseline_f1","delta_f1"]
)

for name in list(TABLES):

    if name.startswith("SUMMARY"):
        save(name)


# ============================================================
# FINAL PAIRED STATISTICAL TESTS
# ============================================================

section("FINAL STATISTICAL TESTS")

CONTRASTS = defaultdict(
    lambda:defaultdict(list)
)

for r in TABLES["C03_C04_null_decomposition"]:

    if r["k"]!=4:
        continue

    for metric in (
        "observed_excess",
        "multi_residual"
    ):

        CONTRASTS[
            metric,
            r["dataset"],
            r["model"],
            r["mode"]
        ][r["qid"]].append(r[metric])

gg = defaultdict(
    lambda:defaultdict(list)
)

for r in TABLES["C07_final_results"]:

    if r["k"]!=4:
        continue

    gg[
        r["dataset"],
        r["model"],
        r["mode"],
        r["qid"]
    ][
        r["kind"],r["method"]
    ].append(r["f1"])

for key,g in gg.items():

    ds,model,mode,qid = key

    a = g.get(
        ("multi_en","calsf_full"),
        []
    )

    if not a:
        continue

    for kind,method in (
        ("mono_en","best_response"),
        ("multi_en","best_response"),
        ("multi_en","weighted_vote"),
        ("multi_en","calsf_no_reliability"),
        ("multi_en","calsf_no_support"),
        ("multi_en","calsf_support_only")
    ):

        b = g.get(
            (kind,method),
            []
        )

        if b:

            CONTRASTS[
                "calsf_vs_"+kind+"_"+method,
                ds,model,mode
            ][qid].append(
                avg(a)-avg(b)
            )


def paired_test(values):

    v = np.asarray(
        values,
        dtype=np.float64
    )

    n = len(v)

    observed = float(v.mean())

    boots = []

    for i in range(0,A.bootstrap,2048):

        size = min(
            2048,A.bootstrap-i
        )

        ids = RNG.integers(
            0,n,size=(size,n)
        )

        boots.append(
            v[ids].mean(axis=1)
        )

    boot = np.concatenate(boots)

    nz = v[
        np.abs(v)>1e-12
    ]

    exceed = 0

    if len(nz)<=16:

        total = 2**len(nz)

        for i in range(0,total,4096):

            ids = np.arange(
                i,min(i+4096,total),
                dtype=np.uint64
            )

            bits = (
                ids[:,None]
                >> np.arange(
                    len(nz),
                    dtype=np.uint64
                )
            )&1

            signs = bits.astype(
                np.float64
            )*2-1

            sim = (signs@nz)/n

            exceed += int(np.sum(
                np.abs(sim)
                >=abs(observed)-1e-12
            ))

        p = exceed/total

    else:

        for i in range(
            0,A.permutations,4096
        ):

            size = min(
                4096,A.permutations-i
            )

            signs = RNG.integers(
                0,2,
                size=(size,len(nz)),
                dtype=np.int8
            ).astype(np.float64)*2-1

            sim = (signs@nz)/n

            exceed += int(np.sum(
                np.abs(sim)
                >=abs(observed)-1e-12
            ))

        p = (
            exceed+1
        )/(
            A.permutations+1
        )

    return dict(
        n_questions=n,
        delta=observed,
        ci_low=float(
            np.quantile(boot,.025)
        ),
        ci_high=float(
            np.quantile(boot,.975)
        ),
        p=float(p)
    )


items = sorted(
    CONTRASTS.items()
)

T0 = time.time()

for idx,(key,qq) in enumerate(items):

    hypothesis,ds,model,mode = key

    values = [
        avg(v)
        for v in qq.values()
    ]

    if len(values)<2:
        continue

    emit(
        "FINAL_statistics",
        hypothesis=hypothesis,
        dataset=ds,
        model=model,
        mode=mode,
        **paired_test(values)
    )

    if idx%5==0 or idx==len(items)-1:

        progress(
            idx,len(items),T0,
            "statistics"
        )


def holm(rows,field):

    previous = 0.0

    for i,r in enumerate(
        sorted(rows,key=lambda x:x["p"])
    ):

        previous = max(
            previous,
            min(
                1.0,
                r["p"]*(len(rows)-i)
            )
        )

        r[field] = previous


STATS = TABLES["FINAL_statistics"]

holm(STATS,"p_holm_global")

for name in sorted(set(
    r["hypothesis"] for r in STATS
)):

    holm(
        [
            r for r in STATS
            if r["hypothesis"]==name
        ],
        "p_holm_family"
    )

save("FINAL_statistics")


# ============================================================
# PRINT DECISIVE RESULTS
# ============================================================

section("R01: EXPECTED VS OBSERVED CONSENSUS LOSS")

for r in TABLES["SUMMARY_null_model"]:

    if r["k"]!=4:
        continue

    print(
        r["dataset"],
        r["model"],
        r["mode"],
        "Nq="+str(r["n_questions"]),
        "Observed=%+.4f" % r["observed_excess"],
        "Marginal=%+.4f" % r["marginal_effect"],
        "Finite=%+.4f" % r["finite_sample_correction"],
        "Residual=%+.4f" % r["multi_residual"]
    )


section("R02: SINGLE VS MULTIPLE FACTS")

for r in TABLES["SUMMARY_fact_strata"]:

    if r["k"]!=4:
        continue

    print(
        r["dataset"],
        r["model"],
        r["mode"],
        r["stratum"],
        "Nq="+str(r["n_questions"]),
        "Observed=%+.4f" % r["observed_excess"],
        "Marginal=%+.4f" % r["marginal_effect"],
        "Residual=%+.4f" % r["multi_residual"]
    )


section("R03: FINAL METHOD RANKING")

g = defaultdict(list)

for r in TABLES["SUMMARY_final_methods"]:

    g[
        r["k"],
        r["kind"],
        r["method"]
    ].append(r["f1"])

for key,v in sorted(g.items()):

    print(
        *key,
        "F1=%.4f" % avg(v)
    )


section("R04: FINAL CALS-F RESULTS K=4")

for r in TABLES["SUMMARY_final_methods"]:

    if r["k"]!=4:
        continue

    print(
        r["dataset"],
        r["model"],
        r["mode"],
        r["kind"],
        r["method"],
        "P=%.4f" % r["precision"],
        "R=%.4f" % r["recall"],
        "F1=%.4f" % r["f1"]
    )


section("R05: FINAL STATISTICAL INFERENCE")

for r in STATS:

    print(
        r["hypothesis"],
        r["dataset"],
        r["model"],
        r["mode"],
        "Nq="+str(r["n_questions"]),
        "Delta=%+.4f" % r["delta"],
        "CI=[%+.4f,%+.4f]" % (
            r["ci_low"],r["ci_high"]
        ),
        "HolmFamily=%.7f" % r["p_holm_family"],
        "HolmGlobal=%.7f" % r["p_holm_global"]
    )


section("R06: TRANSFER")

for r in TABLES["SUMMARY_transfer"]:

    if r["k"]!=4:
        continue

    print(
        r["transfer"],
        r["target"],
        r["dataset"],
        r["model"],
        r["mode"],
        "F1=%.4f" % r["f1"],
        "Baseline=%.4f" % r["baseline_f1"],
        "Delta=%+.4f" % r["delta_f1"]
    )


section("FINAL MANIFEST")

manifest = dict(
    version="LinguaCollapse V3 FINAL",
    jobs=len(JOBS),
    completed_jobs=sum(
        r["status"]=="done"
        for r in JOBS
    ),
    questions=len(QS),
    dev_blocks=len(DEV),
    test_blocks=len(TEST),
    candidate_sets=len(DATA),
    alignment=ALIGN,
    errors=len(ERRORS),
    null_identity_error=max_error,
    mono_exact_error=max_mono_error,
    elapsed_seconds=time.time()-START,
    tables={
        k:len(v)
        for k,v in TABLES.items()
    },
    limitations=[
        "Empirical null uses observed per-question marginals.",
        "Five repetitions per language limit probability estimation.",
        "Multi residual measures departure from independent sample resampling, not causal language effects.",
        "Alignment calibration uses answer F1 rather than verified entity equivalence.",
        "Alignment selection precedes OOF threshold tuning.",
        "Transfer shares alignment selected on pooled development data.",
        "Scoring and semantic merge audits remain manual.",
        "All results remain exploratory on previously inspected test questions.",
        "Fresh confirmatory data and paraphrase controls are not included."
    ]
)

(OUT/"manifest.json").write_text(
    json.dumps(manifest,indent=2),
    encoding="utf-8"
)

print(
    json.dumps(manifest,indent=2),
    flush=True
)

log("DONE:",OUT.resolve())

