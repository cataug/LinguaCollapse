import csv
import json
import re
import sqlite3
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path("outputs/confirm_acl_v1")
OUT = Path("STATS/QA_RECOVERY")
OUT.mkdir(parents=True, exist_ok=True)

def classify(raw, tokens):
    raw = str(raw or "").strip()

    if not raw:
        return "empty_output"

    if "<think>" in raw and "</think>" not in raw:
        return "unfinished_reasoning"

    clean = re.sub(
        r"<think>.*?</think>", "", raw, flags=re.S
    ).strip()

    if "</think>" in clean:
        clean = clean.rsplit("</think>", 1)[-1].strip()

    if not clean:
        return "reasoning_without_answer"

    if tokens >= 255:
        return "possible_token_limit"

    if clean.startswith("```"):
        return "markdown_wrapper"

    if clean.startswith("[") and not clean.endswith("]"):
        return "unfinished_array"

    try:
        x = json.loads(clean)

        if isinstance(x, str):
            return "json_string"

        if isinstance(x, dict):
            return "json_object"

        if isinstance(x, list):
            return "invalid_array_content"

        return "other_json"

    except Exception:
        pass

    if "[" in clean and "]" in clean:
        return "embedded_array"

    return "plain_text_or_other"

def write_csv(name, rows):
    if not rows:
        return

    with (OUT / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

with sqlite3.connect(
    f"file:{(ROOT/'final.sqlite').resolve()}?mode=ro",
    uri=True
) as con:

    con.row_factory = sqlite3.Row

    rows = con.execute("""
        SELECT *
        FROM tasks
        WHERE stage='generate'
    """).fetchall()

groups = defaultdict(Counter)
causes = Counter()
invalid = []

for r in rows:

    p = json.loads(r["payload"])

    keys = {
        "model": r["model"],
        "dataset": p.get("dataset", ""),
        "arm": p.get("arm", ""),
        "task": p.get("task", ""),
        "outlang": p.get("outlang", ""),
        "repeat": p.get("repeat", ""),
    }

    for k, v in keys.items():
        groups[(r["model"], k, str(v))][r["status"]] += 1

    if r["status"] != "invalid":
        continue

    raw = r["raw"] or ""
    n_out = int(r["n_out"] or 0)
    reason = classify(raw, n_out)

    causes[(r["model"], reason)] += 1

    invalid.append({
        "id": r["id"],
        **keys,
        "reason": reason,
        "n_out": n_out,
        "question": p.get("text", ""),
        "raw": raw,
    })

summary = []

print("\n========== INVALID GENERATIONS ==========")

for (model, reason), n in sorted(causes.items()):
    print(f"{model:10s} {reason:30s} {n:6d}")

print("\n========== INVALID RATE BY CONDITION ==========")

for (model, field, value), c in sorted(groups.items()):
    total = sum(c.values())
    rate = c["invalid"] / max(total, 1)

    row = {
        "model": model,
        "field": field,
        "value": value,
        "total": total,
        "done": c["done"],
        "invalid": c["invalid"],
        "invalid_rate": rate,
    }

    summary.append(row)

    print(
        f"{model:8s} {field:10s} {value:20s} "
        f"{c['invalid']:5d}/{total:5d} "
        f"{100*rate:7.2f}%"
    )

write_csv("INVALID_GENERATIONS.csv", invalid)
write_csv("INVALID_RATES.csv", summary)

write_csv("INVALID_CAUSES.csv", [
    {"model": m, "reason": r, "count": n}
    for (m, r), n in sorted(causes.items())
])

print("\n========== RAW EXAMPLES ==========")

seen = Counter()

for r in invalid:
    key = (r["model"], r["reason"])

    if seen[key] >= 3:
        continue

    seen[key] += 1

    print("\nMODEL:", r["model"])
    print("REASON:", r["reason"])
    print("TOKENS:", r["n_out"])
    print("QUESTION:", r["question"])
    print("RAW:", repr(r["raw"][:1500]))

print("\nTOTAL QA:", len(rows))
print("TOTAL INVALID:", len(invalid))
print("OUTPUT:", OUT)
print("[PASS] Diagnostic audit completed")
