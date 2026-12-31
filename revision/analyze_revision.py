import argparse
import csv
import json
import sqlite3
import itertools as it
import random
import unicodedata
import time
from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean
from functools import lru_cache

from linguacollapse.scoring import score

P = argparse.ArgumentParser()
P.add_argument('--run-dir', default='outputs/fast5')
P.add_argument('--out', default='STATS/REVISION')
P.add_argument('--bootstrap', type=int, default=2000)
a = P.parse_args()

root = Path(a.run_dir)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

START = time.time()
L = ('en', 'de', 'ru', 'zh_cn')
tables = defaultdict(list)

def log(*args):
    print(time.strftime('%H:%M:%S'), *args, flush=True)

def section(name):
    print('\n' + '=' * 100, flush=True)
    log(name)
    print('=' * 100, flush=True)

def emit(table, **kw):
    tables[table].append(kw)

def avg(xs):
    return mean(xs) if xs else float('nan')

def norm(x):
    return ' '.join(
        unicodedata.normalize(
            'NFKC', str(x)
        ).casefold().split()
    )

def metrics(pred, q, lang, relaxed=True):
    s = score(pred, q, lang, relaxed)
    return {
        k: float(s[k])
        for k in ('precision', 'recall', 'f1')
    }

section('A00: LOAD EXISTING GENERATIONS')

qs = {
    q['qid']: q
    for q in map(
        json.loads,
        (root / 'questions.jsonl').read_text().splitlines()
    )
}

con = sqlite3.connect(
    f"file:{(root/'jobs.sqlite').resolve()}?mode=ro",
    uri=True,
    timeout=60
)
con.row_factory = sqlite3.Row

jobs = [dict(r) for r in con.execute('SELECT * FROM jobs')]
con.close()

status = Counter(
    (j['model'], j['status']) for j in jobs
)

for (m, s), n in sorted(status.items()):
    log(m, s, n)
    emit('A11_status', model=m, status=s, n=n)

log('Questions:', len(qs))
log('Database rows:', len(jobs))
log('Question splits:', Counter(
    (q['dataset'], q['split'])
    for q in qs.values()
))

blocks = defaultdict(dict)
errors = []

section('A01/A02/A05: FORMAT, SCORING AND QUALITY')

for idx, j in enumerate(jobs):
    if j['status'] != 'done':
        continue

    q = qs[j['qid']]
    lang = 'en' if j['mode'] == 'english' else j['lang']
    raw = str(j.get('raw') or '')

    try:
        pred = json.loads(j['pred'])
        if not isinstance(pred, list):
            raise ValueError('Prediction is not a list')

        s = score(pred, q, lang)
        r = score(pred, q, lang, True)

    except Exception as e:
        errors.append(dict(
            qid=j['qid'],
            model=j['model'],
            error=str(e)
        ))
        continue

    key = (
        q['dataset'], q['split'],
        j['model'], j['mode'],
        j['qid'], j['prompt']
    )

    blocks[key][j['lang'], j['sample']] = dict(
        j,
        pred=pred,
        strict=s,
        relaxed=r,
        lang_eval=lang
    )

    base = dict(
        dataset=q['dataset'],
        split=q['split'],
        model=j['model'],
        mode=j['mode'],
        qid=j['qid'],
        lang=j['lang'],
        sample=j['sample'],
        prompt=j['prompt']
    )

    emit(
        'A01_format',
        **base,
        parse=j['parse'],
        think_tag=int('<think>' in raw),
        unclosed_think=int(
            '<think>' in raw and '</think>' not in raw
        ),
        raw_chars=len(raw),
        raw=raw if j['parse'] != 'strict' else ''
    )

    if s['f1'] != r['f1']:
        emit(
            'A02_scoring_audit',
            **base,
            strict=s['f1'],
            relaxed=r['f1'],
            delta=r['f1']-s['f1'],
            pred=json.dumps(pred, ensure_ascii=False),
            facts=json.dumps(q['facts'], ensure_ascii=False)
        )

    for scoring in ('strict', 'relaxed'):
        z = s if scoring == 'strict' else r

        emit(
            'A05_quality',
            **base,
            scoring=scoring,
            parse=j['parse'],
            f1=z['f1'],
            recall=z['recall'],
            precision=z['precision']
        )

    if idx % 1000 == 0:
        log('Loaded', idx, '/', len(jobs))

log('Aligned blocks:', len(blocks))
log('Scoring errors:', len(errors))

# ============================================================
# REAL AGGREGATION
# No gold answers are used to construct aggregated predictions.
# ============================================================

def aggregate(rr, threshold):
    counts = Counter()
    originals = {}

    for r in rr:
        local = {
            norm(x): x
            for x in r['pred']
            if norm(x)
        }

        counts.update(local.keys())
        originals.update(local)

    return [
        originals[x]
        for x in sorted(counts)
        if counts[x] >= threshold
    ]

# Gold-aware oracle is diagnostic only.

def oracle(rr, q, threshold, scoring):
    c = Counter(
        x
        for r in rr
        for x in set(r[scoring]['matches'])
    )

    return (
        sum(v >= threshold for v in c.values())
        / max(1, len(q['facts']))
    )

@lru_cache(maxsize=200000)
def evaluate(qid, pred_json):
    return metrics(
        json.loads(pred_json),
        qs[qid],
        'en',
        True
    )

def eval_agg(rr, qid, threshold):
    pred = aggregate(rr, threshold)

    return evaluate(
        qid,
        json.dumps(
            pred,
            ensure_ascii=False,
            sort_keys=True
        )
    )

selection = defaultdict(list)
comparisons = defaultdict(list)
mono_selection = defaultdict(list)

section('A03/A04/A05/A06/A08: MATCHED-BUDGET ANALYSIS')

ordered_blocks = sorted(
    blocks.items(),
    key=lambda z: str(z[0])
)

skipped = 0

for idx, (key, b) in enumerate(ordered_blocks):

    ds, split, model, mode, qid, prompt = key
    q = qs[qid]

    ss = sorted(
        s for l, s in b if l == 'en'
    )

    ss = [
        s for s in ss
        if all((l, s) in b for l in L)
    ]

    if len(ss) < 4:
        skipped += 1
        continue

    base = dict(
        dataset=ds,
        split=split,
        model=model,
        mode=mode,
        qid=qid,
        prompt=prompt
    )

    for k in (2, 3, 4):

        candidates = {
            'mono': [
                tuple(('en', s) for s in v)
                for v in it.combinations(ss, k)
            ],
            'multi': [
                tuple((l, s) for l in ('en',) + v)
                for v in it.combinations(L[1:], k-1)
                for s in ss
            ]
        }

        # English-only selection baseline.

        for combo in candidates['mono']:
            rr = [b[x] for x in combo]
            m = eval_agg(rr, qid, 1)

            mono_selection[
                ds, split, model, mode, k
            ].append(dict(
                qid=qid,
                **m,
                oracle=oracle(rr, q, 1, 'relaxed')
            ))

        # Candidate language subsets for CALS.

        for subset in it.combinations(L[1:], k-1):

            ll = ('en',) + subset

            for s in ss:

                rr = [b[l, s] for l in ll]
                m = eval_agg(rr, qid, 1)

                selection[
                    ds, split, model, mode, k, ll
                ].append(dict(
                    qid=qid,
                    **m,
                    oracle=oracle(rr, q, 1, 'relaxed')
                ))

        for valid_only in (False, True):

            # Complete-case control.
            # Both arms use exactly the same question blocks.

            if valid_only and any(
                b[l, s]['parse'] != 'strict'
                for l in L
                for s in ss
            ):
                continue

            for scoring in ('strict', 'relaxed'):

                for threshold in sorted({
                    1, k//2 + 1, k
                }):

                    results = {}

                    for kind, combos in candidates.items():

                        vals = []

                        for combo in combos:

                            rr = [b[x] for x in combo]
                            z = eval_agg(
                                rr, qid, threshold
                            )

                            vals.append(dict(
                                **z,
                                oracle=oracle(
                                    rr, q,
                                    threshold,
                                    scoring
                                )
                            ))

                        results[kind] = {
                            m: avg([v[m] for v in vals])
                            for m in vals[0]
                        }

                        emit(
                            'A03_A04_A05_aggregation',
                            **base,
                            k=k,
                            kind=kind,
                            threshold=threshold,
                            valid_only=valid_only,
                            oracle_scoring=scoring,
                            **results[kind]
                        )

                    for metric in (
                        'oracle',
                        'f1',
                        'recall',
                        'precision'
                    ):

                        delta = (
                            results['multi'][metric]
                            - results['mono'][metric]
                        )

                        comparisons[
                            ds, split, model, mode,
                            k, threshold, valid_only,
                            scoring, metric
                        ].append((qid, delta))

    # A06/A08: within-language vs cross-language diversity.

    mono_pairs = [
        (('en', s), ('en', t))
        for s, t in it.combinations(ss, 2)
    ]

    multi_pairs = [
        ((l, s), (m, s))
        for l, m in it.combinations(L, 2)
        for s in ss
    ]

    for kind, pairs in (
        ('mono', mono_pairs),
        ('multi', multi_pairs)
    ):

        for x, y in pairs:

            u, v = b[x], b[y]

            A = set(u['relaxed']['matches'])
            B = set(v['relaxed']['matches'])
            U = A | B

            emit(
                'A06_A08_diversity',
                **base,
                kind=kind,
                lang1=x[0],
                lang2=y[0],
                sample1=x[1],
                sample2=y[1],
                jaccard=len(A & B)/len(U) if U else None,
                both_empty=int(not U),
                quality=(
                    u['relaxed']['f1']
                    + v['relaxed']['f1']
                )/2,
                unique=len(A ^ B),
                oracle_gain=(
                    len(U)-max(len(A), len(B))
                )/max(1, len(q['facts']))
            )

    if idx % 10 == 0 or idx == len(ordered_blocks)-1:

        elapsed = time.time()-START
        progress = (idx+1)/len(ordered_blocks)
        eta = elapsed/progress-elapsed

        bar = (
            '█'*int(progress*30)
            + '░'*(30-int(progress*30))
        )

        log(
            f'[{bar}]',
            f'{idx+1}/{len(ordered_blocks)}',
            f'{progress*100:.2f}%',
            f'ETA={eta/60:.1f} min',
            f'cache={evaluate.cache_info().currsize}'
        )

log('Skipped incomplete blocks:', skipped)

# ============================================================
# A07/A10: DEV-ONLY LANGUAGE SELECTION AND TRANSFER
# ============================================================

section('A07/A10: CALS AND TRANSFER')

conditions = sorted({
    (ds, model, mode, k)
    for ds, split, model, mode, k, ll in selection
    if split == 'test'
})

def summarize(vv):
    return {
        m: avg([r[m] for r in vv])
        for m in ('f1', 'precision', 'recall', 'oracle')
    }

for ds, model, mode, k in conditions:

    target = {
        x[5]: v
        for x, v in selection.items()
        if x[:5] == (ds, 'test', model, mode, k)
    }

    sources = sorted({
        (x[0], x[2])
        for x in selection
        if x[1] == 'dev'
        and x[3:5] == (mode, k)
    })

    for source_ds, source_model in sources:

        train = {
            x[5]: v
            for x, v in selection.items()
            if x[:5] == (
                source_ds, 'dev',
                source_model, mode, k
            )
        }

        common = sorted(set(train) & set(target))

        if not common:
            continue

        cals = max(
            common,
            key=lambda l: avg([
                r['oracle'] for r in train[l]
            ])
        )

        best_f1 = max(
            common,
            key=lambda l: avg([
                r['f1'] for r in train[l]
            ])
        )

        # Individual language quality on source dev.

        language_quality = defaultdict(list)

        for key, b in blocks.items():

            d, sp, m, mo, qid, prompt = key

            if (
                d != source_ds
                or sp != 'dev'
                or m != source_model
                or mo != mode
            ):
                continue

            for (lang, sample), r in b.items():
                language_quality[lang].append(
                    r['relaxed']['f1']
                )

        ranked = sorted(
            L[1:],
            key=lambda l: avg(language_quality[l]),
            reverse=True
        )

        best_individual = tuple(
            ['en'] + [
                l for l in L[1:]
                if l in ranked[:k-1]
            ]
        )

        methods = [
            ('CALS_oracle_dev', cals),
            ('Best_subset_F1_dev', best_f1),
            ('Best_individual_languages', best_individual),
            ('Random_subset', None),
            ('English_only', ('en',)*k)
        ]

        for method, chosen in methods:

            if method == 'English_only':

                vv = mono_selection[
                    ds, 'test', model, mode, k
                ]

            elif chosen is None:

                vv = [
                    r for l in common
                    for r in target[l]
                ]

            elif chosen in target:

                vv = target[chosen]

            else:
                continue

            if not vv:
                continue

            emit(
                'A07_A10_selection',
                dataset=ds,
                model=model,
                mode=mode,
                k=k,
                source_dataset=source_ds,
                source_model=source_model,
                method=method,
                languages=json.dumps(chosen),
                n_questions=len({
                    r['qid'] for r in vv
                }),
                **summarize(vv)
            )

    log('CALS:', ds, model, mode, 'K=', k)

# ============================================================
# A09: QUESTION-LEVEL STATISTICAL INFERENCE
# ============================================================

section('A09: BOOTSTRAP, PERMUTATION AND HOLM')

rng = random.Random(42)
stats = []

test_comparisons = [
    (key, rr)
    for key, rr in sorted(comparisons.items())
    if key[1] == 'test'
]

for idx, (key, rr) in enumerate(test_comparisons):

    ds, split, model, mode, k, t, valid, scoring, metric = key

    per = defaultdict(list)

    for qid, d in rr:
        per[qid].append(d)

    v = [avg(x) for x in per.values()]
    n = len(v)

    if not n:
        continue

    obs = avg(v)

    boot = sorted(
        avg(rng.choices(v, k=n))
        for _ in range(a.bootstrap)
    )

    exceed = sum(
        abs(avg([
            x*rng.choice((-1, 1))
            for x in v
        ])) >= abs(obs)-1e-12
        for _ in range(a.bootstrap)
    )

    p = (1+exceed)/(a.bootstrap+1)

    stats.append(dict(
        dataset=ds,
        model=model,
        mode=mode,
        k=k,
        threshold=t,
        valid_only=valid,
        oracle_scoring=scoring,
        metric=metric,
        n_questions=n,
        delta=obs,
        ci_low=boot[int(.025*a.bootstrap)],
        ci_high=boot[
            min(
                a.bootstrap-1,
                int(.975*a.bootstrap)
            )
        ],
        p=p,
        win_rate=avg([x>1e-12 for x in v]),
        tie_rate=avg([abs(x)<=1e-12 for x in v]),
        loss_rate=avg([x< -1e-12 for x in v])
    ))

    if idx % 25 == 0:
        log(
            'Statistical tests',
            idx+1, '/', len(test_comparisons)
        )

# Global Holm correction.

last = 0

for i, r in enumerate(
    sorted(stats, key=lambda r: r['p'])
):

    last = max(
        last,
        min(1, r['p']*(len(stats)-i))
    )

    r['p_holm'] = last

# Separate primary family:
# all-test, relaxed oracle, union, K=4.

primary = [
    r for r in stats
    if not r['valid_only']
    and r['oracle_scoring'] == 'relaxed'
    and r['threshold'] == 1
    and r['k'] == 4
    and r['metric'] == 'oracle'
]

last = 0

for i, r in enumerate(
    sorted(primary, key=lambda r: r['p'])
):

    last = max(
        last,
        min(1, r['p']*(len(primary)-i))
    )

    r['p_holm_primary_exploratory'] = last

tables['A09_statistics'] = stats

# ============================================================
# A13: TOKEN BUDGET AVAILABILITY
# ============================================================

section('A13: TOKEN ACCOUNTING')

fields = sorted({
    k
    for j in jobs
    for k in j
    if 'token' in k.lower()
})

log('Available token fields:', fields)

for j in jobs:

    if j['status'] == 'done' and fields:

        emit(
            'A13_token_fields',
            model=j['model'],
            qid=j['qid'],
            lang=j['lang'],
            mode=j['mode'],
            sample=j['sample'],
            **{k: j.get(k) for k in fields}
        )

tables['errors'] = errors

# ============================================================
# EXPORT ALL RESULTS
# ============================================================

section('EXPORT CSV TABLES')

for name, rr in tables.items():

    if not rr:
        continue

    keys = list(dict.fromkeys(
        k for r in rr for k in r
    ))

    destination = out/(name+'.csv')

    with destination.open(
        'w',
        newline='',
        encoding='utf-8'
    ) as f:

        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rr)

    log('[TABLE]', name, 'rows=', len(rr))

manifest = dict(
    jobs=len(jobs),
    done=sum(j['status']=='done' for j in jobs),
    questions=len(qs),
    blocks=len(blocks),
    skipped_blocks=skipped,
    errors=len(errors),
    token_fields=fields,
    elapsed_seconds=time.time()-START,
    limitations=[
        'String aggregation does not merge multilingual aliases before voting',
        'Relaxed scorer requires manual validation',
        'CALS uses fixed subsets selected on dev',
        'A12 requires additional generation',
        'A13 audits recorded token fields only',
        'Complete-case control may select easier questions',
        'Primary statistical family is exploratory',
        'Equal generation counts are not equal token counts'
    ]
)

(out/'manifest.json').write_text(
    json.dumps(manifest, indent=2),
    encoding='utf-8'
)

# ============================================================
# PRINT COMPACT RESEARCH REPORT
# ============================================================

section('R01: FORMAT ADHERENCE')

g = defaultdict(list)

for r in tables['A01_format']:
    if r['split'] == 'test':
        g[
            r['dataset'], r['model'],
            r['mode'], r['lang']
        ].append(r)

for key, rr in sorted(g.items()):

    c = Counter(r['parse'] for r in rr)

    print(
        *key,
        'N=', len(rr),
        'Strict=%.2f%%' % (
            100*c['strict']/len(rr)
        ),
        'Invalid=%.2f%%' % (
            100*c['invalid']/len(rr)
        ),
        'ThinkTags=', sum(
            r['think_tag'] for r in rr
        ),
        'UnclosedThink=', sum(
            r['unclosed_think'] for r in rr
        )
    )

section('R02: SCORING AUDIT')

g = defaultdict(list)

for r in tables['A02_scoring_audit']:
    if r['split'] == 'test':
        g[
            r['dataset'], r['model'],
            r['mode'], r['lang']
        ].append(r)

for key, rr in sorted(g.items()):

    print(
        *key,
        'Disagreements=', len(rr),
        'MeanGap=%.4f' % avg([
            r['delta'] for r in rr
        ]),
        'RescuedZero=', sum(
            r['strict']==0 and r['relaxed']>0
            for r in rr
        )
    )

section('R03: EQUAL-BUDGET ORACLE AND REAL F1')

for r in stats:

    if (
        r['valid_only']
        or r['oracle_scoring'] != 'relaxed'
        or r['threshold'] != 1
        or r['metric'] not in ('oracle', 'f1')
    ):
        continue

    print(
        f"{r['dataset']:8s}",
        f"{r['model']:8s}",
        f"{r['mode']:8s}",
        f"K={r['k']}",
        f"{r['metric']:8s}",
        f"Nq={r['n_questions']:3d}",
        f"Delta={r['delta']:+.4f}",
        f"CI=[{r['ci_low']:+.4f},"
        f"{r['ci_high']:+.4f}]",
        f"p={r['p']:.5f}",
        f"Holm={r['p_holm']:.5f}"
    )

section('R04: MONOLINGUAL VS MULTILINGUAL CONSENSUS')

g = defaultdict(list)

for r in tables['A03_A04_A05_aggregation']:

    if (
        r['split'] == 'test'
        and not r['valid_only']
        and r['oracle_scoring'] == 'relaxed'
        and r['k'] == 4
    ):

        key = (
            r['dataset'], r['model'], r['mode'],
            r['kind'], r['threshold']
        )

        g[key].append(r)

for key, rr in sorted(g.items()):

    print(
        *key,
        'P=%.4f' % avg([
            r['precision'] for r in rr
        ]),
        'R=%.4f' % avg([
            r['recall'] for r in rr
        ]),
        'F1=%.4f' % avg([
            r['f1'] for r in rr
        ]),
        'Oracle=%.4f' % avg([
            r['oracle'] for r in rr
        ])
    )

section('R05: EXCESS CONSENSUS LOSS')

for ds, model, mode, k in conditions:

    if k != 4:
        continue

    mono_u = g.get((ds, model, mode, 'mono', 1))
    mono_m = g.get((ds, model, mode, 'mono', 3))
    multi_u = g.get((ds, model, mode, 'multi', 1))
    multi_m = g.get((ds, model, mode, 'multi', 3))

    if not all([mono_u, mono_m, multi_u, multi_m]):
        continue

    mono_loss = (
        avg([r['oracle'] for r in mono_u])
        - avg([r['oracle'] for r in mono_m])
    )

    multi_loss = (
        avg([r['oracle'] for r in multi_u])
        - avg([r['oracle'] for r in multi_m])
    )

    print(
        ds, model, mode,
        f'MonoLoss={mono_loss:.4f}',
        f'MultiLoss={multi_loss:.4f}',
        f'ExcessLoss={multi_loss-mono_loss:+.4f}'
    )

section('R06: VALID-FORMAT CONTROL')

for r in stats:

    if (
        r['valid_only']
        and r['oracle_scoring'] == 'relaxed'
        and r['threshold'] == 1
        and r['k'] == 4
        and r['metric'] in ('oracle', 'f1')
    ):

        print(
            r['dataset'],
            r['model'],
            r['mode'],
            r['metric'],
            f"Nq={r['n_questions']}",
            f"Delta={r['delta']:+.4f}",
            f"CI=[{r['ci_low']:+.4f},"
            f"{r['ci_high']:+.4f}]"
        )

section('R07: CALS VS BASELINES')

for r in tables['A07_A10_selection']:

    if (
        r['source_dataset'] != r['dataset']
        or r['source_model'] != r['model']
    ):
        continue

    print(
        f"{r['dataset']:8s}",
        f"{r['model']:8s}",
        f"{r['mode']:8s}",
        f"K={r['k']}",
        f"{r['method']:27s}",
        f"F1={r['f1']:.4f}",
        f"P={r['precision']:.4f}",
        f"R={r['recall']:.4f}",
        f"Oracle={r['oracle']:.4f}",
        r['languages']
    )

section('R08: DIVERSITY VS QUALITY')

g = defaultdict(list)

for r in tables['A06_A08_diversity']:

    if r['split'] == 'test':

        g[
            r['dataset'], r['model'],
            r['mode'], r['kind']
        ].append(r)

for key, rr in sorted(g.items()):

    jac = [
        r['jaccard']
        for r in rr
        if r['jaccard'] is not None
    ]

    print(
        *key,
        f"N={len(rr)}",
        f"Jaccard={avg(jac):.4f}",
        f"BothEmpty={avg([r['both_empty'] for r in rr]):.4f}",
        f"Quality={avg([r['quality'] for r in rr]):.4f}",
        f"Unique={avg([r['unique'] for r in rr]):.4f}",
        f"OracleGain={avg([r['oracle_gain'] for r in rr]):.4f}"
    )

section('R09: TRANSFER RESULTS')

for r in tables['A07_A10_selection']:

    if r['method'] != 'CALS_oracle_dev':
        continue

    if (
        r['source_dataset'] == r['dataset']
        and r['source_model'] == r['model']
    ):
        continue

    print(
        f"{r['source_dataset']}/{r['source_model']}",
        '->',
        f"{r['dataset']}/{r['model']}",
        r['mode'],
        f"K={r['k']}",
        f"F1={r['f1']:.4f}",
        f"Recall={r['recall']:.4f}",
        f"Oracle={r['oracle']:.4f}",
        r['languages']
    )

section('FINAL MANIFEST')

print(json.dumps(manifest, indent=2))
log('DONE:', out.resolve())

