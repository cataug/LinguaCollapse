import csv
import json
import re
import sqlite3
from pathlib import Path
from collections import Counter

ROOT = Path("outputs/confirm_acl_v3")
DB = ROOT / "final.sqlite"

def recover(raw):

    s = str(raw or "").strip()

    if not s:
        return None

    if "<think>" in s and "</think>" not in s:
        return None

    s = re.sub(
        r"<think>.*?</think>", "", s, flags=re.S
    ).strip()

    if "</think>" in s:
        s = s.rsplit("</think>", 1)[-1].strip()

    m = re.fullmatch(
        r"```(?:json)?\s*(.*?)\s*```",
        s, flags=re.S | re.I
    )

    if m:
        s = m.group(1).strip()

    try:
        obj = json.loads(s)
    except Exception:
        return None

    if isinstance(obj, str):
        obj = [obj]

    elif isinstance(obj, dict):

        if len(obj) != 1:
            return None

        key, value = next(iter(obj.items()))

        if key.lower() not in {
            "answer", "answers", "response"
        }:
            return None

        obj = [value] if isinstance(value, str) else value

    if not isinstance(obj, list):
        return None

    if not all(
        isinstance(x, str) and x.strip()
        for x in obj
    ):
        return None

    return list(dict.fromkeys(x.strip() for x in obj))

assert DB.exists()
assert not (ROOT / "COMPLETED.json").exists()

archive = ROOT / "QA_ORIGINAL_INVALID.jsonl"
report = ROOT / "QA_CPU_RECOVERY.csv"

assert not archive.exists(), "Recovery already initialized"

counts = Counter()
audit = []

with sqlite3.connect(DB) as con:

    con.row_factory = sqlite3.Row

    rows = con.execute("""
        SELECT *
        FROM tasks
        WHERE stage='generate'
        AND status='invalid'
    """).fetchall()

    with archive.open("x") as f:
        for r in rows:
            f.write(
                json.dumps(dict(r), ensure_ascii=False)
                + "\n"
            )

    for r in rows:

        pred = recover(r["raw"])
        model = r["model"]

        counts[(model, "original_invalid")] += 1

        if pred is None:
            counts[(model, "remaining")] += 1
            continue

        result = {
            "pred": pred,
            "parse": "cpu_recovered"
        }

        con.execute("""
            UPDATE tasks
            SET status='done',
                result=?,
                error=NULL
            WHERE id=?
              AND stage='generate'
              AND status='invalid'
        """, (
            json.dumps(result, ensure_ascii=False),
            r["id"]
        ))

        counts[(model, "recovered")] += 1

        audit.append({
            "id": r["id"],
            "model": model,
            "raw": r["raw"],
            "recovered": json.dumps(
                pred, ensure_ascii=False
            ),
        })

    with report.open("w") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["id", "model", "raw", "recovered"]
        )
        w.writeheader()
        w.writerows(audit)

    print("\n========== CPU RECOVERY ==========")

    for (model, status), n in sorted(counts.items()):
        print(model, status, n)

    print("\n========== CURRENT QA STATUS ==========")

    for row in con.execute("""
        SELECT model, status, count(*)
        FROM tasks
        WHERE stage='generate'
        GROUP BY model,status
    """):
        print(*row)

print("[PASS] Original raw responses preserved")
print("[PASS] CPU recovery completed")
