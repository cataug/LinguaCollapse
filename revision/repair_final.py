import csv
import gc
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import sys
import time
import types

from pathlib import Path
from collections import Counter, defaultdict
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

SRC = ROOT / "outputs/confirm_acl_v1"
V2 = ROOT / "outputs/confirm_acl_v2"

DST = ROOT / "outputs/confirm_acl_repaired"

BATCH = int(os.environ.get("LC_BATCH", "8"))
RETRY_QA = os.environ.get("LC_RETRY_QA", "1") == "1"

assert BATCH > 0

def log(*args):
    print(
        time.strftime("%Y-%m-%d %H:%M:%S"),
        *args,
        flush=True
    )

def header(text):
    print("\n" + "=" * 90, flush=True)
    print(text, flush=True)
    print("=" * 90, flush=True)

def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()

def readonly(path):

    db = sqlite3.connect(
        f"file:{path.resolve()}?mode=ro",
        uri=True,
        timeout=60
    )

    db.row_factory = sqlite3.Row

    return db

def write_json(path, data):

    tmp = path.with_suffix(".tmp")

    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    tmp.replace(path)

def status(db, stage=None):

    sql = """
        SELECT stage, model, status, COUNT(*) AS n
        FROM tasks
    """

    params = []

    if stage is not None:

        sql += " WHERE stage=?"
        params.append(stage)

    sql += """
        GROUP BY stage, model, status
        ORDER BY stage, model, status
    """

    rows = list(db.execute(sql, params))

    for row in rows:

        print(
            f"{row['stage']:14s} "
            f"{row['model']:12s} "
            f"{row['status']:10s} "
            f"{row['n']:8,d}",
            flush=True
        )

    return rows

# ============================================================
# 1. LOAD AND PATCH ORIGINAL RUNNER WITHOUT MODIFYING IT
# ============================================================

header("01. VALIDATING ORIGINAL RUNNER")

source_file = ROOT / "revision/final_acl.py"

assert source_file.exists(), source_file

source = source_file.read_text(encoding="utf-8")

old_budget = (
    'maxnew=256 if stage in ("paraphrase","generate") else 96\n'
    '        if stage=="generate" and '
    'all(x["task"]=="single" for x in p): maxnew=80'
)

new_budget = (
    'maxnew=384 if stage=="judge" else 256\n'
    '        if stage=="generate": '
    'maxnew=256 if all(x["task"]=="single" for x in p) else 512'
)

patches = [

    (
        old_budget,
        new_budget
    ),

    (
        "execute(batch);count+=n_pending",

        'execute([r for r in batch '
        'if r["status"]=="pending"]);count+=n_pending'
    ),

]

for old, new in patches:

    if source.count(old) != 1:

        raise RuntimeError(
            "Unexpected original runner version. "
            "Patch not applied:\n" + old
        )

    source = source.replace(old, new)

assert "maxnew=80" not in source

runner = types.ModuleType("lingua_repaired_runner")

runner.__file__ = str(source_file)

sys.modules[runner.__name__] = runner

exec(
    compile(source, str(source_file), "exec"),
    runner.__dict__
)

log("[PASS] Original runner preserved")
log("[PASS] Single QA token limit: 256")
log("[PASS] Multi QA token limit: 512")
log("[PASS] Judge token limit: 384")
log("[PASS] Pending-only inference")

original_decode = runner.decode

# ============================================================
# 2. CONSERVATIVE JSON RECOVERY
# ============================================================

def recover(raw):

    if raw is None:

        return None

    text = str(raw).strip()

    if not text:
        return None

    # Do not interpret unfinished thinking as an answer.

    if "<think>" in text and "</think>" not in text:

        return None

    text = re.sub(
        r"<think>.*?</think>",
        "",
        text,
        flags=re.S
    ).strip()

    if "</think>" in text:

        text = text.rsplit("</think>", 1)[-1].strip()

    # Complete Markdown wrapper only.

    match = re.fullmatch(
        r"```(?:json)?\s*(.*?)\s*```",
        text,
        flags=re.S | re.I
    )

    if match:

        text = match.group(1).strip()

    def flatten(value):

        if isinstance(value, str):

            return [value]

        if type(value) is int:

            return [str(value)]

        if type(value) is float and math.isfinite(value):

            return [json.dumps(value)]

        if isinstance(value, list):

            result = []

            for child in value:

                part = flatten(child)

                if part is None:

                    return None

                result.extend(part)

            return result

        if isinstance(value, dict):

            # Only unambiguous answer wrappers.
            # Do not interpret arbitrary object fields.

            if set(value) == {"answer"}:

                return flatten(value["answer"])

            if set(value) == {"answers"}:

                return flatten(value["answers"])

        return None

    variants = [

        text,

        text.translate(
            str.maketrans({
                "“": '"',
                "”": '"',
                "„": '"',
                "‟": '"',
            })
        )

    ]

    for candidate in dict.fromkeys(variants):

        try:

            obj = json.loads(candidate)

        except (ValueError, TypeError):

            continue

        if not isinstance(obj, (list, dict)):

            continue

        answer = flatten(obj)

        if answer is None:

            continue

        return runner.unique_strings(answer)

    # Do not invent missing closing brackets,
    # complete truncated words or split prose.

    return None


def repaired_decode(stage, payload, raw):

    result = original_decode(stage, payload, raw)

    if result is not None:

        return result

    if stage != "generate":

        return None

    answer = recover(raw)

    if answer is None:

        return None

    return {

        "pred": answer,

        "parse": "recovered"

    }


runner.decode = repaired_decode

assert recover('[{"answer":"New Delhi"}]') == ["New Delhi"]
assert recover('[["Berlin"]]') == ["Berlin"]
assert recover('[“Кубизм”]') == ["Кубизм"]
assert recover('["The Hobbit",1937]') == ["The Hobbit", "1937"]
assert recover('```json\n["Paris"]\n```') == ["Paris"]
assert recover('["London') is None
assert recover('[{"reason":"unknown"}]') is None
assert recover('[true]') is None
assert recover('[]') == []

log("[PASS] Parser unit tests")

# ============================================================
# 3. PRESERVE V1 AND CREATE REPAIR WORKSPACE
# ============================================================

header("02. DATABASE INITIALIZATION")

for name in [

    "protocol.json",

    "questions.jsonl",

    "final.sqlite"

]:

    assert (SRC / name).exists(), SRC / name

protocol_hash = sha256(SRC / "protocol.json")

questions_hash = sha256(SRC / "questions.jsonl")

if not DST.exists():

    temp = DST.with_name(DST.name + ".initializing")

    if temp.exists():

        raise RuntimeError(
            f"Partial initialization found: {temp}. "
            "Inspect it before proceeding."
        )

    temp.mkdir(parents=True)

    for name in ["protocol.json", "questions.jsonl"]:

        shutil.copy2(SRC / name, temp / name)

    with readonly(SRC / "final.sqlite") as a:

        with sqlite3.connect(temp / "final.sqlite") as b:

            a.backup(b)

    temp.rename(DST)

    log("[PASS] Original database copied using SQLite backup")

else:

    log("[RESUME] Existing repair workspace")

assert sha256(DST / "protocol.json") == protocol_hash

assert sha256(DST / "questions.jsonl") == questions_hash

cfg, questions = runner.load_protocol(

    SimpleNamespace(mock=False),

    DST

)

cfg["batch"] = BATCH

db = runner.db_open(DST)

with db:

    db.execute("""

        CREATE TABLE IF NOT EXISTS repair_state(

            key TEXT PRIMARY KEY,

            value TEXT NOT NULL

        )

    """)

def get_state(key):

    row = db.execute(

        "SELECT value FROM repair_state WHERE key=?",

        (key,)

    ).fetchone()

    return None if row is None else row["value"]

def set_state(key, value):

    db.execute(

        """

        INSERT INTO repair_state(key,value)
        VALUES(?,?)

        ON CONFLICT(key)
        DO UPDATE SET value=excluded.value

        """,

        (key, str(value))

    )

with readonly(SRC / "final.sqlite") as old:

    old_qa = list(old.execute("""

        SELECT *

        FROM tasks

        WHERE stage='generate'

        ORDER BY id

    """))

    assert len(old_qa) == 29685, len(old_qa)

    assert all(
        row["status"] in ("done", "invalid")
        for row in old_qa
    )

original_invalid = [

    row for row in old_qa

    if row["status"] == "invalid"

]

original_valid = [

    row for row in old_qa

    if row["status"] == "done"

]

log("Original QA:", len(old_qa))

log("Originally valid:", len(original_valid))

log("Originally invalid:", len(original_invalid))

status(db)

# ============================================================
# 4. CPU RECOVERY
# ============================================================

header("03. CPU RECOVERY OF ORIGINAL INVALID OUTPUTS")

if get_state("cpu_prepared") is None:

    counts = Counter()

    with db:

        db.execute("""

            CREATE TABLE IF NOT EXISTS qa_repair_original(

                id TEXT PRIMARY KEY,

                model TEXT NOT NULL,

                payload TEXT NOT NULL,

                raw TEXT,

                result TEXT,

                n_in INTEGER,

                n_out INTEGER,

                attempts INTEGER,

                repair_method TEXT NOT NULL

            )

        """)

        for row in original_invalid:

            answer = recover(row["raw"])

            if answer is not None:

                method = "cpu_recovered"

                result = json.dumps({

                    "pred": answer,

                    "parse": "recovered"

                }, ensure_ascii=False)

                db.execute("""

                    UPDATE tasks

                    SET status='done',

                        result=?,

                        error=NULL

                    WHERE id=?

                """, (result, row["id"]))

            else:

                method = (
                    "gpu_retry_planned"
                    if RETRY_QA
                    else "unrecoverable"
                )

                if RETRY_QA:

                    db.execute("""

                        UPDATE tasks

                        SET status='pending'

                        WHERE id=?

                    """, (row["id"],))

            db.execute("""

                INSERT INTO qa_repair_original

                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)

            """, (

                row["id"],

                row["model"],

                row["payload"],

                row["raw"],

                row["result"],

                row["n_in"],

                row["n_out"],

                row["attempts"],

                method

            ))

            counts[(row["model"], method)] += 1

        set_state("cpu_prepared", "1")

        set_state("retry_policy", int(RETRY_QA))

    for (model, method), n in sorted(counts.items()):

        print(f"{model:12} {method:24} {n:6,d}")

else:

    log("[RESUME] CPU recovery already completed")

print("\nCPU RECOVERY SUMMARY")

for row in db.execute("""

    SELECT model,repair_method,COUNT(*) n

    FROM qa_repair_original

    GROUP BY model,repair_method

    ORDER BY model,repair_method

"""):

    print(

        f"{row['model']:12s} "

        f"{row['repair_method']:24s} "

        f"{row['n']:6,d}"

    )

print()

status(db, "generate")

# ============================================================
# 5. RETRY ONLY UNRECOVERABLE QA
# ============================================================

header("04. TARGETED GPU RECOVERY")

args = SimpleNamespace(

    only_model=None,

    retry_invalid=False,

    limit=0,

    mock=False

)

pending = db.execute("""

    SELECT COUNT(*)

    FROM tasks

    WHERE stage='generate'

    AND status='pending'

""").fetchone()[0]

log("Actual QA generations requiring GPU:", pending)

if pending:

    runner.run_stage(

        args,

        cfg,

        db,

        "generate"

    )

else:

    log("[SKIP] No pending QA generations")

runner.complete(db, "generate")

# ============================================================
# 6. CHECK THAT ORIGINALLY VALID OUTPUTS WERE NOT MODIFIED
# ============================================================

header("05. QA INTEGRITY VERIFICATION")

for old in original_valid:

    current = db.execute(

        "SELECT * FROM tasks WHERE id=?",

        (old["id"],)

    ).fetchone()

    assert current is not None

    assert dict(old) == dict(current), (

        "Originally valid generation modified",

        old["id"]

    )

current_n = db.execute("""

    SELECT COUNT(*)

    FROM tasks

    WHERE stage='generate'

""").fetchone()[0]

assert current_n == len(old_qa)

log("[PASS] All originally valid generations unchanged")

log("[PASS] QA sample size unchanged:", current_n)

summary = Counter()

details = []

for row in db.execute("""

    SELECT a.*, t.status AS final_status,

           t.attempts AS final_attempts,

           t.n_out AS final_n_out

    FROM qa_repair_original a

    JOIN tasks t ON a.id=t.id

    ORDER BY a.model,a.id

"""):

    if row["repair_method"] == "cpu_recovered":

        outcome = "cpu_recovered"

    elif (

        row["final_status"] == "done"

        and row["final_attempts"] > row["attempts"]

    ):

        outcome = "gpu_recovered"

    else:

        outcome = "still_invalid"

    payload = json.loads(row["payload"])

    summary[(row["model"], outcome)] += 1

    details.append({

        "id": row["id"],

        "qid": payload["qid"],

        "dataset": payload["dataset"],

        "model": row["model"],

        "arm": payload["arm"],

        "repeat": payload["repeat"],

        "outcome": outcome,

        "original_tokens": row["n_out"],

        "final_tokens": row["final_n_out"],

        "retry_attempts": (

            row["final_attempts"] - row["attempts"]

        ),

    })

for (model, outcome), n in sorted(summary.items()):

    print(f"{model:12s} {outcome:20s} {n:6,d}")

repair_stats = DST / "REPAIR_STATS"

repair_stats.mkdir(exist_ok=True)

with (repair_stats / "QA_RECOVERY.csv").open(

    "w", encoding="utf-8", newline=""

) as f:

    fields = [

        "id", "qid", "dataset", "model",

        "arm", "repeat", "outcome",

        "original_tokens", "final_tokens",

        "retry_attempts"

    ]

    writer = csv.DictWriter(f, fieldnames=fields)

    writer.writeheader()

    writer.writerows(details)

status(db, "generate")

# ============================================================
# 7. REUSE VALID JUDGE OUTPUTS AND PLAN ONLY MISSING VOTES
# ============================================================

header("06. INCREMENTAL LLM JUDGE PLANNING")

generation_rows = runner.generation_data(db)

candidates = defaultdict(set)

for row in generation_rows:

    candidates[row["qid"]].update(row["pred"])

qmap = {q["qid"]: q for q in questions}

def reference_facts(q):

    return [

        {

            "index": i + 1,

            "aliases": list(dict.fromkeys(

                alias

                for values in fact["aliases"].values()

                for alias in values

            ))[:40],

            "id": fact["id"]

        }

        for i, fact in enumerate(q["facts"])

    ]

if get_state("judge_planned") is None:

    reused_v2 = 0

    v2_compatible = (

        (V2 / "final.sqlite").exists()

        and (V2 / "protocol.json").exists()

        and (V2 / "questions.jsonl").exists()

        and sha256(V2 / "protocol.json") == protocol_hash

        and sha256(V2 / "questions.jsonl") == questions_hash

    )

    with db:

        if v2_compatible:

            log("Compatible V2 judge database found")

            with readonly(V2 / "final.sqlite") as v2db:

                for row in v2db.execute("""

                    SELECT *

                    FROM tasks

                    WHERE stage='judge'

                    AND status='done'

                """):

                    existing = db.execute("""

                        SELECT *

                        FROM tasks

                        WHERE id=?

                    """, (row["id"],)).fetchone()

                    if existing is None:

                        continue

                    if existing["status"] == "done":

                        continue

                    if existing["payload"] != row["payload"]:

                        continue

                    if existing["model"] != row["model"]:

                        continue

                    payload = json.loads(row["payload"])

                    labels = json.loads(row["result"])

                    if (

                        not isinstance(labels, list)

                        or len(labels) != len(payload["texts"])

                        or any(

                            type(x) is not int

                            or x < -1

                            or x > len(payload["gold"])

                            for x in labels

                        )

                    ):

                        continue

                    db.execute("""

                        UPDATE tasks

                        SET status='done',

                            raw=?,

                            result=?,

                            n_in=?,

                            n_out=?,

                            attempts=?,

                            error=NULL

                        WHERE id=?

                    """, (

                        row["raw"],

                        row["result"],

                        row["n_in"],

                        row["n_out"],

                        row["attempts"],

                        row["id"]

                    ))

                    reused_v2 += 1

        else:

            log("No compatible V2 cache; using V1 judge results")

        log("Additional successful V2 judge tasks reused:", reused_v2)

        # Remove unsuccessful judge batches only in repair copy.
        # Original databases remain untouched.

        db.execute("""

            DELETE FROM tasks

            WHERE stage='judge'

            AND status!='done'

        """)

        covered = defaultdict(set)

        existing_judge_calls = 0

        for row in db.execute("""

            SELECT *

            FROM tasks

            WHERE stage='judge'

            AND status='done'

        """):

            p = json.loads(row["payload"])

            labels = json.loads(row["result"])

            assert len(labels) == len(p["texts"])

            assert all(

                type(x) is int

                and -1 <= x <= len(p["gold"])

                for x in labels

            )

            assert set(p["texts"]).issubset(

                candidates[p["qid"]]

            ), ("Unexpected cached candidate", row["id"])

            k = (p["qid"], row["model"])

            assert not (

                covered[k] & set(p["texts"])

            ), ("Duplicate cached votes", row["id"])

            covered[k].update(p["texts"])

            existing_judge_calls += 1

        planned = 0

        for qid in sorted(candidates):

            q = qmap[qid]

            gold = reference_facts(q)

            for judge in cfg["judges"]:

                missing = sorted(

                    candidates[qid] - covered[(qid, judge)],

                    key=lambda s: (

                        runner.stable(cfg["seed"], qid, s),

                        s

                    )

                )

                for i in range(0, len(missing), 8):

                    texts = missing[i:i+8]

                    payload = {

                        "qid": qid,

                        "dataset": q["dataset"],

                        "question": q["questions"]["en"],

                        "gold": gold,

                        "texts": texts

                    }

                    runner.add(

                        db,

                        "judge",

                        judge,

                        payload

                    )

                    planned += 1

        set_state("judge_planned", "1")

        set_state("v2_judges_reused", reused_v2)

    log("Existing valid judge calls retained:", existing_judge_calls)

    log("New judge calls planned:", planned)

else:

    log("[RESUME] Judge planning already completed")

status(db, "judge")

# ============================================================
# 8. RUN ONLY MISSING JUDGE TASKS
# ============================================================

header("07. LLM JUDGE EXECUTION")

pending_judges = db.execute("""

    SELECT COUNT(*)

    FROM tasks

    WHERE stage='judge'

    AND status='pending'

""").fetchone()[0]

log("Pending judge calls:", pending_judges)

if pending_judges:

    runner.run_stage(

        args,

        cfg,

        db,

        "judge"

    )

else:

    log("[SKIP] No pending judge calls")

runner.complete(db, "judge")

# Confirm each distinct candidate is covered
# exactly once per configured judge.

observed = Counter()

for row in db.execute("""

    SELECT *

    FROM tasks

    WHERE stage='judge'

"""):

    p = json.loads(row["payload"])

    for candidate in p["texts"]:

        observed[

            (p["qid"], row["model"], candidate)

        ] += 1

for qid, values in candidates.items():

    for judge in cfg["judges"]:

        for candidate in values:

            assert observed[(qid, judge, candidate)] == 1, (

                qid,

                judge,

                candidate

            )

expected_votes = (

    sum(len(v) for v in candidates.values())

    * len(cfg["judges"])

)

assert sum(observed.values()) == expected_votes

log("[PASS] Complete candidate/judge task coverage")

log("Candidate-judge pairs:", expected_votes)

status(db, "judge")

# ============================================================
# 9. FULL FINAL ANALYSIS
# ============================================================

header("08. FINAL STATISTICS AND FIGURES")

manifest = DST / "COMPLETED.json"

if not manifest.exists():

    gc.collect()

    runner.analyze(

        args,

        cfg,

        questions,

        db,

        DST

    )

else:

    log("[RESUME] Final analysis already completed")

assert manifest.exists()

report = json.loads(manifest.read_text())

assert report["generations"] == len(old_qa)

# ============================================================
# 10. FINAL REPORT
# ============================================================

header("09. FINAL RECOVERY SUMMARY")

final = {}

for model in cfg["models"]:

    first = [

        row for row in old_qa

        if row["model"] == model

    ]

    n = len(first)

    before = sum(

        row["status"] == "invalid"

        for row in first

    )

    after = db.execute("""

        SELECT COUNT(*)

        FROM tasks

        WHERE stage='generate'

        AND model=?

        AND status='invalid'

    """, (model,)).fetchone()[0]

    final[model] = {

        "total": n,

        "original_invalid": before,

        "cpu_recovered": summary[(model, "cpu_recovered")],

        "gpu_recovered": summary[(model, "gpu_recovered")],

        "remaining_invalid": after,

        "original_invalid_rate": before / n,

        "final_invalid_rate": after / n,

    }

    print(

        f"{model:12s} "

        f"before={before:5,d} ({before/n:7.2%}) "

        f"after={after:5,d} ({after/n:7.2%}) "

        f"CPU={final[model]['cpu_recovered']:5,d} "

        f"GPU={final[model]['gpu_recovered']:5,d}"

    )

write_json(

    DST / "REPAIR_MANIFEST.json",

    {

        "source": str(SRC),

        "source_protocol_sha256": protocol_hash,

        "source_questions_sha256": questions_hash,

        "source_runner_sha256": sha256(source_file),

        "qa": final,

        "judge_models": cfg["judges"],

        "v2_judge_tasks_reused": int(

            get_state("v2_judges_reused") or 0

        ),

        "total_generations": len(old_qa),

        "candidate_judge_pairs": expected_votes,

        "qa_retry_enabled": (

            get_state("retry_policy") == "1"

        ),

        "single_retry_tokens": 256,

        "multi_retry_tokens": 512,

        "judge_tokens": 384,

        "repair_is_sensitivity_analysis": True,

        "original_valid_qa_preserved": True,

        "original_v1_v2_v3_preserved": True,

    }

)

header("10. FINAL GENERATION STATUS")

status(db)

header("11. FINAL OUTPUT FILES")

for directory in [

    DST / "STATS",

    DST / "FIGURES",

    DST / "REPAIR_STATS"

]:

    if not directory.exists():

        continue

    print(f"\n{directory}")

    for path in sorted(directory.iterdir()):

        if path.is_file():

            print(

                f"{path.name:55s} "

                f"{path.stat().st_size / 1024:10.1f} KiB"

            )

assert sha256(SRC / "protocol.json") == protocol_hash

assert sha256(SRC / "questions.jsonl") == questions_hash

db.close()

header("LINGUACOLLAPSE REPAIR COMPLETE")

log("[PASS] Original experiment preserved")

log("[PASS] Targeted QA recovery completed")

log("[PASS] Judge tasks completed")

log("[PASS] Final analysis completed")

log("RESULT DIRECTORY:", DST)

