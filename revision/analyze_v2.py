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
# CONFIGURATION
# ============================================================

P = argparse.ArgumentParser()

P.add_argument("--run-dir", default="outputs/fast5")
P.add_argument("--out", default="STATS/REVISION_V2")
P.add_argument("--encoder", default="")
P.add_argument("--require-semantic", action="store_true")
P.add_argument("--threads", type=int, default=8)
P.add_argument("--bootstrap", type=int, default=10000)
P.add_argument("--permutations", type=int, default=100000)
P.add_argument("--secondary-permutations", type=int, default=20000)
P.add_argument("--seed", type=int, default=42)
P.add_argument("--max-new-tokens", type=int, default=0)
P.add_argument("--accuracy-tolerance", type=float, default=0.05)
P.add_argument("--token-tolerance", type=float, default=0.10)

A = P.parse_args()

ROOT = Path(A.run_dir)
OUT = Path(A.out)

OUT.mkdir(parents=True, exist_ok=True)

LANGS = ("en", "de", "ru", "zh_cn")

KS = (2, 3, 4)

SEM_THRESHOLDS = (0.80, 0.85, 0.90, 0.95)

RNG = np.random.default_rng(A.seed)

TABLES = defaultdict(list)

LIMITATIONS = []

START = time.time()


def log(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def section(x):
    print("\n" + "=" * 105, flush=True)
    log(x)
    print("=" * 105, flush=True)


def emit(table, **row):
    TABLES[table].append(row)


def finite(v):
    try:
        return math.isfinite(float(v))
    except Exception:
        return False


def avg(values):
    values = [
        float(v)
        for v in values
        if finite(v)
    ]

    return (
        float(np.mean(values))
        if values else float("nan")
    )


def js(x):
    return json.dumps(x, ensure_ascii=False, default=str)


def number(x):
    return float(x) if finite(x) else None


def progress(i, n, start, label=""):

    p = (i + 1) / max(n, 1)
    elapsed = time.time() - start
    eta = elapsed / max(p, 1e-12) - elapsed

    bar = "█" * int(p * 30)
    bar += "░" * (30 - len(bar))

    log(
        f"[{bar}]",
        f"{i+1:,}/{n:,}",
        f"{100*p:.2f}%",
        f"ETA={eta/60:.2f} min",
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

    target = OUT / f"{name}.csv"
    temp = OUT / f"{name}.tmp"

    with temp.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)

    temp.replace(target)

    log("[TABLE]", name, f"rows={len(rows):,}")


# ============================================================
# B00: LOAD DATABASE
# ============================================================

section("B00: LOAD EXISTING GENERATIONS")

QS = {
    q["qid"]: q
    for q in map(
        json.loads,
        (ROOT / "questions.jsonl").read_text(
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

for (model, status), n in sorted(Counter(
    (r["model"], r["status"])
    for r in JOBS
).items()):

    emit(
        "B14_generation_status",
        model=model,
        status=status,
        n=n
    )

    log(model, status, n)

save("B14_generation_status")

BLOCKS = defaultdict(dict)
TEXTS = set()
ERRORS = []

for j in JOBS:

    if j["status"] != "done":
        continue

    try:

        q = QS[j["qid"]]

        pred = json.loads(j["pred"])

        if not isinstance(pred, list):
            raise ValueError("Prediction is not a list")

        pred = [
            str(x).strip()
            for x in pred
            if x is not None and str(x).strip()
        ]

        target = (
            "en"
            if j["mode"] == "english"
            else j["lang"]
        )

        strict = score(pred, q, target)

        relaxed = score(pred, q, target, True)

        # Common multilingual evaluation convention.
        # Used consistently for all aggregation arms.

        common = score(pred, q, "en", True)

        row = dict(
            j,
            pred=pred,
            strict=strict,
            relaxed=relaxed,
            common=common
        )

        key = (
            q["dataset"],
            q["split"],
            j["model"],
            j["mode"],
            j["qid"],
            j["prompt"]
        )

        BLOCKS[key][
            j["lang"], j["sample"]
        ] = row

        TEXTS.update(pred)

    except Exception as e:

        ERRORS.append(dict(
            qid=j.get("qid"),
            model=j.get("model"),
            error=repr(e)
        ))

TABLES["B00_errors"] = ERRORS

log("Questions:", len(QS))
log("Aligned blocks:", len(BLOCKS))
log("Unique answer strings:", len(TEXTS))
log("Load errors:", len(ERRORS))

if not BLOCKS:
    raise RuntimeError("No completed generations found")


# ============================================================
# B01: GOLD-INDEPENDENT CANONICALIZATION
# ============================================================

section("B01: LEXICAL CANONICALIZATION")


@lru_cache(maxsize=200000)
def norm(s):

    s = unicodedata.normalize("NFKC", str(s))
    s = s.casefold().strip()

    return re.sub(r"\s+", " ", s)


@lru_cache(maxsize=200000)
def canonical(s):

    x = norm(s)

    x = x.strip(" \t\n\"'.,;:!?")

    x = x.replace("−", "-")
    x = x.replace("–", "-")

    # Normalize simple numeric representations.
    # Do not indiscriminately remove punctuation.

    if re.fullmatch(r"[+-]?\d+", x):

        try:
            return str(int(x))
        except Exception:
            pass

    # Decimal point representation.
    # Commas are deliberately not converted because
    # their meaning differs across languages.

    if re.fullmatch(r"[+-]?\d+\.\d+", x):

        try:
            from decimal import Decimal
            return str(Decimal(x).normalize())
        except Exception:
            pass

    # ISO-like dates.

    m = re.fullmatch(
        r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})",
        x
    )

    if m:

        from datetime import date

        try:
            return date(*map(int, m.groups())).isoformat()
        except ValueError:
            pass

    # Explicit Wikidata identifiers, when supplied
    # in the prediction itself.

    m = re.fullmatch(
        r"(?:https?://www\.wikidata\.org/entity/)?q(\d+)",
        x
    )

    if m:
        return "wikidata:q" + m.group(1)

    return x


# ============================================================
# B02/B18: MULTILINGUAL EMBEDDING MODEL
# ============================================================

section("B02/B18: MULTILINGUAL ENCODER")


def discover_encoder():

    if A.encoder:

        p = Path(A.encoder).expanduser()

        if not p.is_dir():
            raise FileNotFoundError(p)

        return p

    cache = Path.home() / ".cache/huggingface/hub"

    candidates = [
        "models--sentence-transformers--paraphrase-multilingual-mpnet-base-v2",
        "models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2",
        "models--intfloat--multilingual-e5-base",
        "models--intfloat--multilingual-e5-large",
        "models--intfloat--multilingual-e5-small"
    ]

    for name in candidates:

        root = cache / name / "snapshots"

        if not root.exists():
            continue

        for p in sorted(
            root.iterdir(),
            reverse=True
        ):

            if (
                (p/"config.json").exists()
                and (
                    (p/"model.safetensors").exists()
                    or (p/"pytorch_model.bin").exists()
                    or list(p.glob("model-*.safetensors"))
                )
            ):
                return p

    local = [
        Path.home() / "LinguaCollapse/models/multilingual-e5-base",
        Path.home() / "LinguaCollapse/models/multilingual-mpnet"
    ]

    for p in local:
        if (p/"config.json").exists():
            return p

    return None


ENCODER = discover_encoder()

EMBED = {}
SEMANTIC = False

if ENCODER is not None:

    try:

        import torch

        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(A.threads)

        log("Using local encoder:", ENCODER)

        texts = sorted(TEXTS)

        signature = hashlib.sha256(
            (
                str(ENCODER.resolve())
                + "\n"
                + "\n".join(texts)
                + "\nmean_pool_v2"
            ).encode()
        ).hexdigest()[:20]

        cache = OUT / f"embeddings_{signature}.npz"

        if cache.exists():

            log("Loading cached embeddings")
            vectors = np.load(
                cache,
                allow_pickle=False
            )["vectors"]

        else:

            tok = AutoTokenizer.from_pretrained(
                str(ENCODER),
                local_files_only=True
            )

            enc = AutoModel.from_pretrained(
                str(ENCODER),
                local_files_only=True
            ).cpu().eval()

            vectors = []

            batch_size = 64
            t0 = time.time()

            with torch.inference_mode():

                for i in range(
                    0, len(texts), batch_size
                ):

                    batch = texts[i:i+batch_size]

                    if "e5" in str(ENCODER).lower():
                        batch = [
                            "query: " + s
                            for s in batch
                        ]

                    z = tok(
                        batch,
                        padding=True,
                        truncation=True,
                        max_length=128,
                        return_tensors="pt"
                    )

                    h = enc(**z).last_hidden_state

                    mask = z[
                        "attention_mask"
                    ].unsqueeze(-1)

                    v = (
                        (h*mask).sum(dim=1)
                        / mask.sum(dim=1).clamp(min=1)
                    )

                    v = torch.nn.functional.normalize(
                        v,
                        dim=1
                    )

                    vectors.append(
                        v.cpu().numpy()
                    )

                    if i % 256 == 0:

                        progress(
                            min(
                                i+len(batch)-1,
                                len(texts)-1
                            ),
                            len(texts),
                            t0,
                            "multilingual embeddings"
                        )

            vectors = np.concatenate(
                vectors,
                axis=0
            )

            np.savez_compressed(
                cache,
                vectors=vectors
            )

            del enc

        if len(vectors) != len(texts):
            raise RuntimeError("Embedding cache mismatch")

        EMBED = dict(zip(texts, vectors))

        SEMANTIC = True

        log("Embeddings ready:", len(EMBED))

    except Exception as e:

        log("ENCODER ERROR:", repr(e))

        LIMITATIONS.append(
            "Semantic encoder failed: " + repr(e)
        )

else:

    log("No multilingual encoder found")

    LIMITATIONS.append(
        "Semantic experiments not performed: "
        "no multilingual encoder available."
    )

if A.require_semantic and not SEMANTIC:

    raise RuntimeError(
        "Semantic encoder required but unavailable. "
        "Supply --encoder with a valid local path."
    )


ALIGNMENTS = ["string", "canonical"]

if SEMANTIC:

    ALIGNMENTS.extend(
        f"semantic_{t:.2f}"
        for t in SEM_THRESHOLDS
    )

MAIN_ALIGNMENT = (
    "semantic_0.90"
    if SEMANTIC
    else "canonical"
)

log("Available alignments:", ALIGNMENTS)
log("Main alignment:", MAIN_ALIGNMENT)


@lru_cache(maxsize=500000)
def similarity(x, y):

    if canonical(x) == canonical(y):
        return 1.0

    if x not in EMBED or y not in EMBED:
        return -1.0

    return float(EMBED[x] @ EMBED[y])


@lru_cache(maxsize=100000)
def numeric_signature(x):

    return tuple(
        re.findall(
            r"\d+(?:\.\d+)?",
            canonical(x)
        )
    )


def equivalent(x, y, alignment):

    if alignment == "string":
        return norm(x) == norm(y)

    if canonical(x) == canonical(y):
        return True

    if not alignment.startswith("semantic_"):
        return False

    # Avoid merging numerically conflicting answers.

    nx = numeric_signature(x)
    ny = numeric_signature(y)

    if (nx or ny) and nx != ny:
        return False

    threshold = float(
        alignment.split("_")[-1]
    )

    return similarity(x, y) >= threshold


# Complete-link clustering.
# No gold answers are used to construct clusters.

def cluster(rr, alignment):

    candidates = []

    for i, r in enumerate(rr):

        seen = set()

        for text in r["pred"]:

            key = (
                norm(text)
                if alignment == "string"
                else canonical(text)
            )

            if key in seen:
                continue

            seen.add(key)

            candidates.append(dict(
                text=text,
                source=i,
                lang=r["lang"],
                parse=r["parse"]
            ))

    candidates.sort(
        key=lambda x: (
            canonical(x["text"]),
            x["source"]
        )
    )

    clusters = []

    for c in candidates:

        target = None

        for cl in clusters:

            if all(
                equivalent(
                    c["text"],
                    v["text"],
                    alignment
                )
                for v in cl
            ):

                target = cl
                break

        if target is None:
            clusters.append([c])
        else:
            target.append(c)

    return clusters


def representative(cl):

    frequency = Counter(
        norm(x["text"]) for x in cl
    )

    best = max(
        cl,
        key=lambda x: (
            frequency[norm(x["text"])],
            x["parse"] == "strict",
            x["lang"] == "en",
            -len(x["text"])
        )
    )

    return best["text"]


# ============================================================
# B04/B05/B13: GENERATION AND SCORING AUDIT
# ============================================================

section("B04/B05/B13: LANGUAGE, FORMAT AND SCORING AUDIT")


def script_type(s):

    counts = {
        "latin": len(re.findall(r"[A-Za-zÀ-ž]", s)),
        "cyrillic": len(re.findall(r"[\u0400-\u052f]", s)),
        "han": len(re.findall(r"[\u3400-\u9fff]", s))
    }

    n = sum(counts.values())

    if not n:
        return "undetermined"

    best = max(counts, key=counts.get)

    if counts[best]/n < 0.80:
        return "mixed"

    return best


for key, b in BLOCKS.items():

    ds, split, model, mode, qid, prompt = key

    for r in b.values():

        target = (
            "en" if mode == "english" else r["lang"]
        )

        expected_script = {
            "en": "latin",
            "de": "latin",
            "ru": "cyrillic",
            "zh_cn": "han"
        }.get(target, "unknown")

        raw = str(r.get("raw") or "")

        observed = script_type(
            " ".join(r["pred"])
        )

        if observed == "undetermined":
            compatible = None
        else:
            compatible = int(
                observed == expected_script
            )

        out_tokens = number(
            r.get("output_tokens")
        )

        cap_hit = (
            int(out_tokens >= A.max_new_tokens)
            if A.max_new_tokens > 0
            and out_tokens is not None
            else None
        )

        base = dict(
            dataset=ds,
            split=split,
            model=model,
            mode=mode,
            qid=qid,
            prompt=prompt,
            lang=r["lang"],
            sample=r["sample"]
        )

        emit(
            "B04_language_audit",
            **base,
            expected_language=target,
            expected_script=expected_script,
            observed_script=observed,
            script_compatible=compatible
        )

        emit(
            "B05_generation_audit",
            **base,
            parse=r["parse"],
            markdown_fence=int("```" in raw),
            think_tag=int("<think>" in raw),
            unclosed_think=int(
                "<think>" in raw
                and "</think>" not in raw
            ),
            input_tokens=number(
                r.get("input_tokens")
            ),
            output_tokens=out_tokens,
            verified_cap_hit=cap_hit,
            raw_chars=len(raw),
            strict_f1=r["strict"]["f1"],
            relaxed_f1=r["relaxed"]["f1"],
            common_f1=r["common"]["f1"],
            raw=raw if r["parse"] != "strict" else ""
        )

        if (
            r["strict"]["f1"]
            != r["relaxed"]["f1"]
        ):

            emit(
                "B13_scoring_manual_audit",
                **base,
                raw=raw,
                prediction=js(r["pred"]),
                facts=js(QS[qid]["facts"]),
                strict_f1=r["strict"]["f1"],
                relaxed_f1=r["relaxed"]["f1"],
                delta=(
                    r["relaxed"]["f1"]
                    - r["strict"]["f1"]
                ),
                manual_correct="",
                alias_valid="",
                missing_gold="",
                notes=""
            )

for t in (
    "B04_language_audit",
    "B05_generation_audit",
    "B13_scoring_manual_audit"
):
    save(t)


# ============================================================
# COMMON SCORING
# ============================================================

@lru_cache(maxsize=300000)
def evaluate(qid, predictions):

    z = score(
        list(predictions),
        QS[qid],
        "en",
        True
    )

    return {
        "precision": float(z["precision"]),
        "recall": float(z["recall"]),
        "f1": float(z["f1"])
    }


def eval_pred(qid, pred):

    return evaluate(
        qid,
        tuple(sorted(set(pred)))
    )


def oracle(rr, qid, threshold=1):

    votes = Counter(
        f
        for r in rr
        for f in set(
            r["common"]["matches"]
        )
    )

    return sum(
        n >= threshold
        for n in votes.values()
    ) / max(1, len(QS[qid]["facts"]))


def token_cost(rr):

    inp = [
        number(r.get("input_tokens"))
        for r in rr
    ]

    out = [
        number(r.get("output_tokens"))
        for r in rr
    ]

    if any(v is None or v < 0 for v in inp+out):
        return None

    return sum(inp) + sum(out)


def get_groups(b, k):

    samples = {
        l: set(
            s for lang, s in b if lang == l
        )
        for l in LANGS
    }

    ss = sorted(
        set.intersection(*samples.values())
    )

    if len(ss) < k:
        return {}

    result = defaultdict(list)

    # B11: all monolingual controls.

    for l in LANGS:

        for v in it.combinations(ss, k):

            result["mono_"+l].append(
                tuple((l,s) for s in v)
            )

    for ll in it.combinations(LANGS, k):

        for s in ss:

            combo = tuple(
                (l,s) for l in ll
            )

            result["multi_all"].append(combo)

            if "en" in ll:
                result["multi_en"].append(combo)

    return result


# ============================================================
# B07/B08: DEV-ONLY RELIABILITY MODEL
# ============================================================

section("B07/B08: LEARN FACT RELIABILITY")

DEV = [
    (key,b)
    for key,b in BLOCKS.items()
    if key[1] == "dev"
]

TEST = [
    (key,b)
    for key,b in BLOCKS.items()
    if key[1] == "test"
]

RELIABILITY = defaultdict(list)

for key,b in DEV:

    ds, split, model, mode, qid, prompt = key

    for r in b.values():

        RELIABILITY[
            ds,model,mode,r["lang"]
        ].append(r["common"]["precision"])

REL = {
    k:(sum(v)+1)/(len(v)+2)
    for k,v in RELIABILITY.items()
}


def features(cl, rr, source):

    ds, model, mode = source

    ids = sorted(set(
        c["source"] for c in cl
    ))

    langs = {
        rr[i]["lang"] for i in ids
    }

    reliability = [
        REL.get(
            (ds,model,mode,rr[i]["lang"]),
            0.5
        )
        for i in ids
    ]

    all_weights = [
        REL.get(
            (ds,model,mode,r["lang"]),
            0.5
        )
        for r in rr
    ]

    return np.array([
        len(ids)/len(rr),
        len(langs)/len(set(
            r["lang"] for r in rr
        )),
        avg(reliability),
        max(reliability),
        sum(reliability)/max(
            sum(all_weights), 1e-10
        ),
        float("en" in langs),
        float(len(ids) == 1),
        avg(
            rr[i]["parse"] == "strict"
            for i in ids
        ),
        math.log1p(
            len(representative(cl))
        ),
        math.log1p(len(rr))
    ], dtype=np.float64)


def sigmoid(z):

    return 1 / (
        1 + np.exp(-np.clip(z,-30,30))
    )


def fit_model(X, y, weights):

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    if len(X) < 10 or len(np.unique(y)) < 2:
        return None

    weights = np.asarray(
        weights,
        dtype=np.float64
    )

    weights /= weights.sum()

    mu = X.mean(axis=0)
    sd = X.std(axis=0)

    sd[sd < 1e-8] = 1

    Z = (X-mu)/sd

    Z = np.column_stack([
        np.ones(len(Z)),
        Z
    ])

    w = np.zeros(Z.shape[1])

    # L2-regularized logistic regression.

    for _ in range(600):

        p = sigmoid(Z@w)

        penalty = w.copy()
        penalty[0] = 0

        gradient = (
            Z.T @ ((p-y)*weights)
            + 0.05*penalty
        )

        w -= 0.08*gradient

    return mu,sd,w


def predict(model, X):

    mu,sd,w = model

    Z = (
        np.asarray(X,dtype=np.float64)-mu
    )/sd

    Z = np.column_stack([
        np.ones(len(Z)),
        Z
    ])

    return sigmoid(Z@w)


TRAIN = defaultdict(list)

for key,b in DEV:

    ds, split, model, mode, qid, prompt = key

    source = (ds,model,mode)

    for k in KS:

        groups = get_groups(b,k)

        combos = list(dict.fromkeys(
            combo
            for kind in groups
            if kind.startswith("mono_")
            or kind == "multi_all"
            for combo in groups[kind]
        ))

        for combo in combos:

            rr = [b[x] for x in combo]

            clusters = cluster(
                rr,
                MAIN_ALIGNMENT
            )

            for cl in clusters:

                rep = representative(cl)

                x = features(cl,rr,source)

                # Gold labels only on DEV.

                y = int(
                    eval_pred(qid,[rep])["recall"] > 0
                )

                TRAIN[source].append(
                    (qid,x,y)
                )


MODELS = {}

for source,rows in TRAIN.items():

    counts = Counter(
        qid for qid,_,_ in rows
    )

    X = [
        x for _,x,_ in rows
    ]

    y = [
        y for _,_,y in rows
    ]

    # Prevent questions producing many candidate
    # clusters from dominating training.

    weights = [
        1/counts[qid]
        for qid,_,_ in rows
    ]

    MODELS[source] = fit_model(
        X,y,weights
    )

    emit(
        "B08_training",
        dataset=source[0],
        model=source[1],
        mode=source[2],
        dev_questions=len(counts),
        candidates=len(y),
        positive=sum(y),
        fitted=int(
            MODELS[source] is not None
        ),
        alignment=MAIN_ALIGNMENT
    )

    log(
        "CALS-F",source,
        "dev_questions=",len(counts),
        "candidates=",len(y),
        "positive=",sum(y)
    )

save("B08_training")


# ============================================================
# B09: THRESHOLD TUNING ON DEV ONLY
# ============================================================

section("B09: DEV THRESHOLD SELECTION")

GRID = [
    round(float(t),2)
    for t in np.arange(0.10,0.91,0.05)
]

DEV_METRICS = defaultdict(
    lambda:defaultdict(list)
)

for key,b in DEV:

    ds, split, model, mode, qid, prompt = key

    source = (ds,model,mode)

    fitted = MODELS.get(source)

    if fitted is None:
        continue

    for k in KS:

        groups = get_groups(b,k)

        for kind in ("mono_en","multi_en"):

            for combo in groups.get(kind,[]):

                rr = [
                    b[x] for x in combo
                ]

                cl = cluster(
                    rr,MAIN_ALIGNMENT
                )

                reps = [
                    representative(c)
                    for c in cl
                ]

                if cl:

                    X = np.stack([
                        features(c,rr,source)
                        for c in cl
                    ])

                    probs = predict(
                        fitted,X
                    )

                    weighted = X[:,4]

                else:

                    probs = []
                    weighted = []

                for method,probabilities in (
                    ("calsf",probs),
                    ("weighted_vote",weighted)
                ):

                    for threshold in GRID:

                        pred = [
                            r for r,p in zip(
                                reps,probabilities
                            )
                            if p >= threshold
                        ]

                        f1 = eval_pred(
                            qid,pred
                        )["f1"]

                        DEV_METRICS[
                            source,k,kind,
                            method,threshold
                        ][qid].append(f1)


THRESHOLDS = {}

conditions = sorted({
    x[:-1] for x in DEV_METRICS
})

for cond in conditions:

    candidates = []

    for threshold in GRID:

        values = DEV_METRICS.get(
            cond+(threshold,),
            {}
        )

        if not values:
            continue

        f1 = avg(
            avg(v)
            for v in values.values()
        )

        candidates.append(
            (f1,threshold)
        )

    if not candidates:
        continue

    value,threshold = max(
        candidates,
        key=lambda z:(
            z[0],
            -abs(z[1]-0.5)
        )
    )

    THRESHOLDS[cond] = threshold

    source,k,kind,method = cond

    emit(
        "B09_thresholds",
        dataset=source[0],
        model=source[1],
        mode=source[2],
        k=k,
        kind=kind,
        method=method,
        threshold=threshold,
        dev_f1=value
    )

save("B09_thresholds")


# ============================================================
# B03/B07/B08: AGGREGATION STRATEGIES
# ============================================================

def aggregate(rr, cl, source, k, kind, alignment):

    reps = [
        representative(c)
        for c in cl
    ]

    support = [
        len(set(
            x["source"] for x in c
        ))
        for c in cl
    ]

    results = {
        "union": reps,
        "majority": [
            r for r,n in zip(reps,support)
            if n >= k//2+1
        ],
        "intersection": [
            r for r,n in zip(reps,support)
            if n == k
        ],
        "at_least_two": [
            r for r,n in zip(reps,support)
            if n >= 2
        ]
    }

    # Include strong single-answer baseline.
    # Choose only by dev language reliability
    # and observed format validity.

    best_response = max(
        rr,
        key=lambda r:(
            bool(r["pred"]),
            REL.get(
                (*source,r["lang"]),
                0.5
            ),
            r["parse"] == "strict"
        )
    )

    results["best_response"] = (
        best_response["pred"]
    )

    if alignment != MAIN_ALIGNMENT:
        return results

    arm = (
        "multi_en"
        if kind.startswith("multi")
        else "mono_en"
    )

    if not cl:

        results["weighted_vote"] = []

        if MODELS.get(source) is not None:
            results["calsf"] = []

        return results

    X = np.stack([
        features(c,rr,source)
        for c in cl
    ])

    w = THRESHOLDS.get(
        (source,k,arm,"weighted_vote"),
        0.50
    )

    results["weighted_vote"] = [
        r for r,x in zip(reps,X)
        if x[4] >= w
    ]

    fitted = MODELS.get(source)

    if fitted is not None:

        probs = predict(fitted,X)

        t = THRESHOLDS.get(
            (source,k,arm,"calsf"),
            0.50
        )

        results["calsf"] = [
            r for r,p in zip(reps,probs)
            if p >= t
        ]

        # Ablation: no weighting from different
        # language reliability.

        X_without_rel = X.copy()

        mu = fitted[0]

        X_without_rel[:,2:5] = mu[2:5]

        ablated = predict(
            fitted,
            X_without_rel
        )

        results["calsf_no_reliability"] = [
            r for r,p in zip(reps,ablated)
            if p >= t
        ]

    return results


# ============================================================
# TEST EXPERIMENTS
# ============================================================

section("B03/B07/B08/B11/B12/B18: FULL TEST ANALYSIS")

T0 = time.time()

MERGE_SEEN = set()

AUDIT_LIMIT = 5000

for idx,(key,b) in enumerate(TEST):

    ds,split,model,mode,qid,prompt = key

    source = (ds,model,mode)

    base = dict(
        dataset=ds,
        model=model,
        mode=mode,
        qid=qid,
        prompt=prompt
    )

    for k in KS:

        groups = get_groups(b,k)

        for kind,combos in groups.items():

            if not combos:
                continue

            accum = defaultdict(list)

            for combo in combos:

                rr = [
                    b[x] for x in combo
                ]

                o_union = oracle(
                    rr,qid,1
                )

                o_majority = oracle(
                    rr,qid,k//2+1
                )

                cost = token_cost(rr)

                individual_recalls = [
                    r["common"]["recall"]
                    for r in rr
                ]

                mean_recall = avg(
                    individual_recalls
                )

                recall_sd = float(
                    np.std(individual_recalls)
                )

                valid = all(
                    r["parse"] == "strict"
                    for r in rr
                )

                detail = dict(
                    oracle_union=o_union,
                    oracle_majority=o_majority,
                    oracle_loss=o_union-o_majority,
                    relative_oracle_loss=(
                        (o_union-o_majority)/o_union
                        if o_union>0
                        else None
                    ),
                    mean_individual_recall=mean_recall,
                    individual_recall_sd=recall_sd,
                    token_cost=cost,
                    valid=int(valid)
                )

                # B16, B06:
                # keep individual combinations.

                if kind in (
                    "mono_en",
                    "multi_en"
                ):

                    emit(
                        "B16_combination_controls",
                        **base,
                        k=k,
                        kind=kind,
                        combo=js(combo),
                        **detail
                    )

                for alignment in ALIGNMENTS:

                    cl = cluster(
                        rr,alignment
                    )

                    pp = aggregate(
                        rr,cl,source,k,
                        kind,alignment
                    )

                    for method,pred in pp.items():

                        m = eval_pred(
                            qid,pred
                        )

                        row = dict(
                            **detail,
                            **m,
                            n_clusters=len(cl),
                            n_selected=len(pred)
                        )

                        accum[
                            alignment,method,"all"
                        ].append(row)

                        if valid:

                            accum[
                                alignment,method,"valid"
                            ].append(row)

                        if (
                            alignment == MAIN_ALIGNMENT
                            and kind in (
                                "mono_en",
                                "multi_en"
                            )
                            and method in (
                                "union",
                                "majority",
                                "calsf",
                                "weighted_vote"
                            )
                            and cost is not None
                        ):

                            emit(
                                "B06_combination_costs",
                                **base,
                                k=k,
                                kind=kind,
                                combo=js(combo),
                                method=method,
                                **row
                            )

                    # Manual semantic merge audit.

                    if (
                        alignment.startswith("semantic")
                        and len(MERGE_SEEN)<AUDIT_LIMIT
                    ):

                        for c in cl:

                            variants = tuple(sorted(set(
                                x["text"]
                                for x in c
                            )))

                            if len(variants)<2:
                                continue

                            audit_key = (
                                qid,
                                alignment,
                                variants
                            )

                            if audit_key in MERGE_SEEN:
                                continue

                            if len(MERGE_SEEN)>=AUDIT_LIMIT:
                                break

                            MERGE_SEEN.add(audit_key)

                            sims = [
                                similarity(x,y)
                                for x,y in it.combinations(
                                    variants,2
                                )
                            ]

                            emit(
                                "B02_semantic_merge_audit",
                                **base,
                                k=k,
                                kind=kind,
                                alignment=alignment,
                                variants=js(variants),
                                representative=representative(c),
                                min_similarity=min(sims),
                                manual_equivalent="",
                                notes=""
                            )

            for (
                alignment,method,scope
            ),rows in accum.items():

                summary = {
                    field:avg(
                        r[field]
                        for r in rows
                    )
                    for field in rows[0]
                }

                emit(
                    "B03_aggregation",
                    **base,
                    k=k,
                    kind=kind,
                    alignment=alignment,
                    method=method,
                    scope=scope,
                    combinations=len(rows),
                    **summary
                )

    if idx%5 == 0 or idx == len(TEST)-1:

        progress(
            idx,len(TEST),T0,
            f"rows={len(TABLES['B03_aggregation']):,}"
        )

for name in (
    "B03_aggregation",
    "B02_semantic_merge_audit",
    "B06_combination_costs",
    "B16_combination_controls"
):
    save(name)


# ============================================================
# B06: TOKEN-MATCHED RETROSPECTIVE COMPARISON
# ============================================================

section("B06: TOKEN-MATCHED COMPARISONS")

cost_groups = defaultdict(list)

for r in TABLES["B06_combination_costs"]:

    key = (
        r["dataset"],
        r["model"],
        r["mode"],
        r["qid"],
        r["prompt"],
        r["k"],
        r["method"]
    )

    cost_groups[key].append(r)

for key,rows in cost_groups.items():

    ds,model,mode,qid,prompt,k,method = key

    mono = [
        r for r in rows
        if r["kind"] == "mono_en"
    ]

    multi = [
        r for r in rows
        if r["kind"] == "multi_en"
    ]

    matches = []

    for u in multi:

        if not mono:
            continue

        v = min(
            mono,
            key=lambda r:abs(
                r["token_cost"]
                - u["token_cost"]
            )
        )

        discrepancy = abs(
            u["token_cost"]
            - v["token_cost"]
        ) / max(
            u["token_cost"],
            v["token_cost"],
            1
        )

        if discrepancy>A.token_tolerance:
            continue

        matches.append((u,v))

    emit(
        "B06_token_matched",
        dataset=ds,
        model=model,
        mode=mode,
        qid=qid,
        prompt=prompt,
        k=k,
        method=method,
        available_multi=len(multi),
        matched=len(matches),
        match_rate=(
            len(matches)/len(multi)
            if multi else 0
        ),
        mono_tokens=avg(
            v["token_cost"] for u,v in matches
        ),
        multi_tokens=avg(
            u["token_cost"] for u,v in matches
        ),
        mono_f1=avg(
            v["f1"] for u,v in matches
        ),
        multi_f1=avg(
            u["f1"] for u,v in matches
        ),
        delta_f1=avg(
            u["f1"]-v["f1"]
            for u,v in matches
        ),
        delta_oracle=avg(
            u["oracle_union"]-v["oracle_union"]
            for u,v in matches
        )
    )

save("B06_token_matched")


# ============================================================
# B16: ACCURACY-MATCHED CONSENSUS
# ============================================================

section("B16: ACCURACY-MATCHED CONSENSUS")

accuracy_groups = defaultdict(list)

for r in TABLES["B16_combination_controls"]:

    key = (
        r["dataset"],
        r["model"],
        r["mode"],
        r["qid"],
        r["prompt"],
        r["k"]
    )

    accuracy_groups[key].append(r)

for key,rows in accuracy_groups.items():

    ds,model,mode,qid,prompt,k = key

    mono = [
        r for r in rows
        if r["kind"] == "mono_en"
    ]

    multi = [
        r for r in rows
        if r["kind"] == "multi_en"
    ]

    for matching in (
        "mean_accuracy",
        "mean_and_dispersion"
    ):

        pairs = []

        for u in multi:

            if not mono:
                continue

            def distance(v):

                d = abs(
                    u["mean_individual_recall"]
                    - v["mean_individual_recall"]
                )

                if matching == "mean_and_dispersion":

                    d += abs(
                        u["individual_recall_sd"]
                        - v["individual_recall_sd"]
                    )

                return d

            v = min(mono,key=distance)

            if distance(v)>A.accuracy_tolerance:
                continue

            pairs.append((u,v))

        emit(
            "B16_accuracy_matched",
            dataset=ds,
            model=model,
            mode=mode,
            qid=qid,
            prompt=prompt,
            k=k,
            matching=matching,
            available_multi=len(multi),
            matched=len(pairs),
            match_rate=(
                len(pairs)/len(multi)
                if multi else 0
            ),
            mono_accuracy=avg(
                v["mean_individual_recall"]
                for u,v in pairs
            ),
            multi_accuracy=avg(
                u["mean_individual_recall"]
                for u,v in pairs
            ),
            mono_dispersion=avg(
                v["individual_recall_sd"]
                for u,v in pairs
            ),
            multi_dispersion=avg(
                u["individual_recall_sd"]
                for u,v in pairs
            ),
            mono_loss=avg(
                v["oracle_loss"]
                for u,v in pairs
            ),
            multi_loss=avg(
                u["oracle_loss"]
                for u,v in pairs
            ),
            excess_loss=avg(
                u["oracle_loss"]-v["oracle_loss"]
                for u,v in pairs
            ),
            excess_relative_loss=avg(
                u["relative_oracle_loss"]
                - v["relative_oracle_loss"]
                for u,v in pairs
                if u["relative_oracle_loss"] is not None
                and v["relative_oracle_loss"] is not None
            )
        )

save("B16_accuracy_matched")


# ============================================================
# B12: KNOWLEDGE LOSS DECOMPOSITION
# ============================================================

section("B12: KNOWLEDGE LOSS DECOMPOSITION")

ROWS = TABLES["B03_aggregation"]

INDEX = {}

for r in ROWS:

    key = (
        r["dataset"],
        r["model"],
        r["mode"],
        r["qid"],
        r["prompt"],
        r["k"],
        r["kind"],
        r["alignment"],
        r["scope"],
        r["method"]
    )

    INDEX[key] = r

for key,u in INDEX.items():

    if key[-1] != "union":
        continue

    m = INDEX.get(
        key[:-1]+("majority",)
    )

    if m is None:
        continue

    ds,model,mode,qid,prompt,k,kind,align,scope,_ = key

    emit(
        "B12_loss_decomposition",
        dataset=ds,
        model=model,
        mode=mode,
        qid=qid,
        prompt=prompt,
        k=k,
        kind=kind,
        alignment=align,
        scope=scope,
        oracle_union=u["oracle_union"],
        oracle_majority=u["oracle_majority"],
        oracle_loss=u["oracle_loss"],
        real_union_recall=u["recall"],
        real_majority_recall=m["recall"],
        real_loss=u["recall"]-m["recall"],
        union_recovery_gap=(
            u["oracle_union"]-u["recall"]
        ),
        majority_recovery_gap=(
            u["oracle_majority"]-m["recall"]
        ),
        union_f1=u["f1"],
        majority_f1=m["f1"]
    )

save("B12_loss_decomposition")


# ============================================================
# B10: STATISTICAL CONTRASTS
# ============================================================

section("B10: BUILD PAIRED CONTRASTS")

CONTRASTS = defaultdict(
    lambda:defaultdict(list)
)


def add(name,condition,qid,delta):

    if finite(delta):

        CONTRASTS[
            name,*condition
        ][qid].append(float(delta))


for key,u in INDEX.items():

    ds,model,mode,qid,prompt,k,kind,align,scope,method = key

    if kind!="multi_en" or scope!="all":
        continue

    m = INDEX.get((
        ds,model,mode,qid,prompt,k,
        "mono_en",align,scope,method
    ))

    if m is None:
        continue

    cond = (
        ds,model,mode,k,align,method
    )

    # Real downstream quality.

    add(
        "multi_minus_mono_f1",
        cond,qid,
        u["f1"]-m["f1"]
    )

    if (
        method=="union"
        and align==MAIN_ALIGNMENT
    ):

        add(
            "oracle_complementarity",
            cond,qid,
            u["oracle_union"]
            -m["oracle_union"]
        )

        add(
            "excess_consensus_loss",
            cond,qid,
            u["oracle_loss"]
            -m["oracle_loss"]
        )

    if (
        method=="calsf"
        and align==MAIN_ALIGNMENT
    ):

        for baseline in (
            "union",
            "majority",
            "weighted_vote",
            "best_response"
        ):

            v = INDEX.get(
                key[:-1]+(baseline,)
            )

            if v:

                add(
                    "calsf_minus_multi_"+baseline,
                    cond,qid,
                    u["f1"]-v["f1"]
                )

            v = INDEX.get((
                ds,model,mode,qid,prompt,k,
                "mono_en",align,scope,baseline
            ))

            if v:

                add(
                    "calsf_minus_english_"+baseline,
                    cond,qid,
                    u["f1"]-v["f1"]
                )

    if (
        align.startswith("semantic")
        and method in ("union","majority")
    ):

        v = INDEX.get((
            ds,model,mode,qid,prompt,k,
            kind,"string",scope,method
        ))

        if v:

            add(
                "semantic_minus_string_f1",
                cond,qid,
                u["f1"]-v["f1"]
            )

for r in TABLES["B16_accuracy_matched"]:

    if not r["matched"]:
        continue

    add(
        "accuracy_matched_excess_loss",
        (
            r["dataset"],
            r["model"],
            r["mode"],
            r["k"],
            MAIN_ALIGNMENT,
            r["matching"]
        ),
        r["qid"],
        r["excess_loss"]
    )

for r in TABLES["B06_token_matched"]:

    if not r["matched"]:
        continue

    add(
        "token_matched_f1",
        (
            r["dataset"],
            r["model"],
            r["mode"],
            r["k"],
            MAIN_ALIGNMENT,
            r["method"]
        ),
        r["qid"],
        r["delta_f1"]
    )


# ============================================================
# B10: VECTORIZED BOOTSTRAP AND SIGN-FLIP TEST
# ============================================================

section("B10: RUN STATISTICAL TESTS")


def paired_test(values,nperm,nboot):

    v = np.asarray(
        values,
        dtype=np.float64
    )

    n = len(v)

    observed = float(v.mean())

    boot = []

    for i in range(0,nboot,2048):

        size = min(2048,nboot-i)

        ii = RNG.integers(
            0,n,
            size=(size,n)
        )

        boot.append(
            v[ii].mean(axis=1)
        )

    boot = np.concatenate(boot)

    nz = v[np.abs(v)>1e-12]

    m = len(nz)

    exceed = 0

    # Exact sign-flip test when feasible.

    if m<=16:

        total = 2**m

        for i in range(0,total,4096):

            ids = np.arange(
                i,min(i+4096,total),
                dtype=np.uint64
            )

            bits = (
                ids[:,None]
                >> np.arange(
                    m,dtype=np.uint64
                )
            )&1

            signs = (
                bits.astype(np.float64)*2-1
            )

            simulated = (
                signs@nz
            )/n

            exceed += int(np.sum(
                np.abs(simulated)
                >= abs(observed)-1e-12
            ))

        p = exceed/total

        method = "exact_sign_flip"
        iterations = total

    else:

        for i in range(0,nperm,4096):

            size = min(4096,nperm-i)

            signs = RNG.integers(
                0,2,
                size=(size,m),
                dtype=np.int8
            ).astype(np.float64)*2-1

            simulated = (
                signs@nz
            )/n

            exceed += int(np.sum(
                np.abs(simulated)
                >= abs(observed)-1e-12
            ))

        p = (exceed+1)/(nperm+1)

        method = "monte_carlo_sign_flip"
        iterations = nperm

    return dict(
        n_questions=n,
        delta=observed,
        ci_low=float(
            np.quantile(boot,.025)
        ),
        ci_high=float(
            np.quantile(boot,.975)
        ),
        p=float(p),
        test=method,
        iterations=iterations,
        win_rate=float(
            np.mean(v>1e-12)
        ),
        tie_rate=float(
            np.mean(np.abs(v)<=1e-12)
        ),
        loss_rate=float(
            np.mean(v< -1e-12)
        )
    )


items = sorted(
    CONTRASTS.items()
)

T0 = time.time()

for idx,(key,qq) in enumerate(items):

    name,ds,model,mode,k,align,method = key

    v = [
        avg(d)
        for d in qq.values()
    ]

    if len(v)<2:
        continue

    primary = (
        k==4
        and align==MAIN_ALIGNMENT
        and (
            name in (
                "oracle_complementarity",
                "excess_consensus_loss",
                "calsf_minus_english_union"
            )
            or (
                name=="accuracy_matched_excess_loss"
                and method=="mean_accuracy"
            )
        )
    )

    result = paired_test(
        v,
        A.permutations if primary
        else A.secondary_permutations,
        A.bootstrap if primary
        else min(A.bootstrap,3000)
    )

    emit(
        "B10_statistics",
        hypothesis=name,
        dataset=ds,
        model=model,
        mode=mode,
        k=k,
        alignment=align,
        method=method,
        primary_exploratory=int(primary),
        **result
    )

    if idx%10==0 or idx==len(items)-1:

        progress(
            idx,len(items),T0,
            "statistical inference"
        )


STATS = TABLES["B10_statistics"]


def holm(rows,field):

    previous = 0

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


holm(STATS,"p_holm_global")

PRIMARY = [
    r for r in STATS
    if r["primary_exploratory"]
]

holm(
    PRIMARY,
    "p_holm_primary_exploratory"
)

families = defaultdict(list)

for r in STATS:

    families[
        r["hypothesis"],
        r["k"],
        r["alignment"],
        r["method"]
    ].append(r)

for family in families.values():

    holm(
        family,
        "p_holm_family"
    )

save("B10_statistics")


# ============================================================
# QUESTION-LEVEL SUMMARY TABLES
# ============================================================

section("SUMMARY TABLES")


def summarize(rows,fields,metrics):

    groups = defaultdict(
        lambda:defaultdict(list)
    )

    for r in rows:

        key = tuple(
            r[f] for f in fields
        )

        groups[key][r["qid"]].append(r)

    result = []

    for key,qq in sorted(groups.items()):

        row = dict(zip(fields,key))

        row["n_questions"] = len(qq)

        for metric in metrics:

            values = [
                avg(
                    r.get(metric)
                    for r in rr
                )
                for rr in qq.values()
            ]

            row[metric] = avg(values)

            row[metric+"_nq"] = sum(
                finite(v) for v in values
            )

        result.append(row)

    return result


TABLES["SUMMARY_aggregation"] = summarize(
    ROWS,
    [
        "dataset","model","mode","k",
        "kind","alignment","scope","method"
    ],
    [
        "precision","recall","f1",
        "oracle_union","oracle_majority",
        "oracle_loss","mean_individual_recall",
        "individual_recall_sd",
        "token_cost","n_clusters","n_selected"
    ]
)

TABLES["SUMMARY_loss"] = summarize(
    TABLES["B12_loss_decomposition"],
    [
        "dataset","model","mode","k",
        "kind","alignment","scope"
    ],
    [
        "oracle_loss",
        "real_loss",
        "union_recovery_gap",
        "majority_recovery_gap",
        "union_f1",
        "majority_f1"
    ]
)

TABLES["SUMMARY_token_matched"] = summarize(
    TABLES["B06_token_matched"],
    [
        "dataset","model","mode",
        "k","method"
    ],
    [
        "match_rate",
        "mono_tokens","multi_tokens",
        "mono_f1","multi_f1",
        "delta_f1","delta_oracle"
    ]
)

TABLES["SUMMARY_accuracy_matched"] = summarize(
    TABLES["B16_accuracy_matched"],
    [
        "dataset","model","mode",
        "k","matching"
    ],
    [
        "match_rate",
        "mono_accuracy",
        "multi_accuracy",
        "mono_dispersion",
        "multi_dispersion",
        "mono_loss",
        "multi_loss",
        "excess_loss",
        "excess_relative_loss"
    ]
)

TABLES["SUMMARY_semantic_sensitivity"] = [
    r for r in TABLES["SUMMARY_aggregation"]
    if r["alignment"].startswith("semantic")
    and r["kind"]=="multi_en"
    and r["method"] in (
        "union","majority"
    )
    and r["scope"]=="all"
]

for name in list(TABLES):

    if name.startswith("SUMMARY"):
        save(name)


# ============================================================
# PRINT COMPACT RESEARCH RESULTS
# ============================================================

section("R01: GENERATION FORMAT AUDIT")

g = defaultdict(list)

for r in TABLES["B05_generation_audit"]:

    if r["split"]=="test":

        g[
            r["dataset"],
            r["model"],
            r["mode"],
            r["lang"]
        ].append(r)

for key,rr in sorted(g.items()):

    counts = Counter(
        r["parse"] for r in rr
    )

    log(
        *key,
        f"N={len(rr)}",
        f"strict={counts['strict']/len(rr):.4f}",
        f"recovered={counts['recovered']/len(rr):.4f}",
        f"invalid={counts['invalid']/len(rr):.4f}",
        f"output_tokens={avg(r['output_tokens'] for r in rr):.1f}",
        f"markdown={sum(r['markdown_fence'] for r in rr)}"
    )


section("R02: MAIN AGGREGATION RESULTS")

for r in TABLES["SUMMARY_aggregation"]:

    if (
        r["alignment"]!=MAIN_ALIGNMENT
        or r["scope"]!="all"
        or r["kind"] not in (
            "mono_en","multi_en"
        )
        or r["method"] not in (
            "union","majority",
            "weighted_vote","calsf",
            "best_response"
        )
    ):
        continue

    print(
        f"{r['dataset']:8s}",
        f"{r['model']:9s}",
        f"{r['mode']:8s}",
        f"K={r['k']}",
        f"{r['kind']:10s}",
        f"{r['method']:16s}",
        f"P={r['precision']:.4f}",
        f"R={r['recall']:.4f}",
        f"F1={r['f1']:.4f}",
        f"Oracle={r['oracle_union']:.4f}",
        f"Nq={r['n_questions']}"
    )


section("R03: PRIMARY STATISTICAL CONTRASTS")

for r in PRIMARY:

    print(
        r["hypothesis"],
        r["dataset"],
        r["model"],
        r["mode"],
        "K="+str(r["k"]),
        "Nq="+str(r["n_questions"]),
        "Delta=%+.4f" % r["delta"],
        "CI=[%+.4f,%+.4f]" % (
            r["ci_low"],r["ci_high"]
        ),
        "p=%.7f" % r["p"],
        "HolmPrimary=%.7f" % (
            r["p_holm_primary_exploratory"]
        ),
        "HolmGlobal=%.7f" % (
            r["p_holm_global"]
        )
    )


section("R04: ALL MONOLINGUAL CONTROLS")

for r in TABLES["SUMMARY_aggregation"]:

    if (
        r["alignment"]!=MAIN_ALIGNMENT
        or r["scope"]!="all"
        or r["k"]!=4
        or r["method"]!="union"
    ):
        continue

    print(
        r["dataset"],
        r["model"],
        r["mode"],
        r["kind"],
        "F1=%.4f" % r["f1"],
        "Recall=%.4f" % r["recall"],
        "Oracle=%.4f" % r["oracle_union"]
    )


section("R05: ACCURACY-MATCHED CONSENSUS LOSS")

for r in TABLES["SUMMARY_accuracy_matched"]:

    if r["k"]!=4:
        continue

    print(
        r["dataset"],
        r["model"],
        r["mode"],
        r["matching"],
        "Nq="+str(r["excess_loss_nq"]),
        "MatchRate=%.4f" % r["match_rate"],
        "MonoAcc=%.4f" % r["mono_accuracy"],
        "MultiAcc=%.4f" % r["multi_accuracy"],
        "MonoLoss=%.4f" % r["mono_loss"],
        "MultiLoss=%.4f" % r["multi_loss"],
        "ExcessLoss=%+.4f" % r["excess_loss"]
    )


section("R06: TOKEN-MATCHED PERFORMANCE")

for r in TABLES["SUMMARY_token_matched"]:

    if r["k"]!=4:
        continue

    print(
        r["dataset"],
        r["model"],
        r["mode"],
        r["method"],
        "Nq="+str(r["delta_f1_nq"]),
        "MatchRate=%.4f" % r["match_rate"],
        "MonoTokens=%.1f" % r["mono_tokens"],
        "MultiTokens=%.1f" % r["multi_tokens"],
        "MonoF1=%.4f" % r["mono_f1"],
        "MultiF1=%.4f" % r["multi_f1"],
        "Delta=%+.4f" % r["delta_f1"]
    )


section("R07: SEMANTIC THRESHOLD SENSITIVITY")

if not SEMANTIC:

    print(
        "SKIPPED: multilingual encoder unavailable"
    )

else:

    for r in TABLES[
        "SUMMARY_semantic_sensitivity"
    ]:

        if r["k"]!=4:
            continue

        print(
            r["dataset"],
            r["model"],
            r["mode"],
            r["alignment"],
            r["method"],
            "F1=%.4f" % r["f1"],
            "Recall=%.4f" % r["recall"],
            "Clusters=%.2f" % r["n_clusters"]
        )


section("R08: CALS-F ABLATION")

for r in TABLES["SUMMARY_aggregation"]:

    if (
        r["alignment"]!=MAIN_ALIGNMENT
        or r["scope"]!="all"
        or r["kind"]!="multi_en"
        or r["method"] not in (
            "calsf",
            "calsf_no_reliability",
            "weighted_vote",
            "best_response"
        )
    ):
        continue

    print(
        r["dataset"],
        r["model"],
        r["mode"],
        "K="+str(r["k"]),
        r["method"],
        "F1=%.4f" % r["f1"],
        "P=%.4f" % r["precision"],
        "R=%.4f" % r["recall"]
    )


# ============================================================
# FINAL MANIFEST
# ============================================================

LIMITATIONS.extend([

    "B01 is lexical canonicalization, not verified entity linking.",

    "B02 embedding similarity is not proof of factual equivalence.",

    "B04 is script compatibility, not full language identification.",

    "B05 length-cap diagnosis requires a verified max_new_tokens.",

    "B06 uses retrospective nearest-cost matching, with replacement.",

    "B16 uses gold-derived individual recall only for retrospective analysis.",

    "B16 matching uses replacement and can select a restricted subset.",

    "B08 CALS-F is post-generation candidate selection, not adaptive language acquisition.",

    "Training labels depend on the existing relaxed scorer.",

    "Threshold selection reuses development data.",

    "CALS-F comparisons are exploratory, pending external confirmation.",

    "B13 creates a manual audit queue and does not validate scoring automatically.",

    "The hypothesis family was selected after inspecting previous experiments.",

    "B17 requires a separate paraphrase-generation control if not already available.",

    "B15 scaling is intentionally deferred."

])

manifest = dict(
    version="LinguaCollapse Revision V2",
    jobs=len(JOBS),
    completed_jobs=sum(
        r["status"]=="done"
        for r in JOBS
    ),
    questions=len(QS),
    dev_blocks=len(DEV),
    test_blocks=len(TEST),
    load_errors=len(ERRORS),
    semantic_available=SEMANTIC,
    encoder=str(ENCODER) if ENCODER else None,
    main_alignment=MAIN_ALIGNMENT,
    alignments=ALIGNMENTS,
    elapsed_seconds=time.time()-START,
    tables={
        k:len(v)
        for k,v in TABLES.items()
    },
    limitations=LIMITATIONS
)

for name in list(TABLES):
    save(name)

(OUT/"manifest.json").write_text(
    json.dumps(
        manifest,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

section("FINAL MANIFEST")

print(
    json.dumps(
        manifest,
        ensure_ascii=False,
        indent=2
    ),
    flush=True
)

log("DONE:",OUT.resolve())

