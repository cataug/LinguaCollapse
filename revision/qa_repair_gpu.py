import argparse
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import final_acl_v3 as runner

parser = argparse.ArgumentParser()

parser.add_argument(
    "--model",
    choices=["qwen", "mistral", "gemma"],
    required=True
)

parser.add_argument("--batch", type=int, default=8)
parser.add_argument("--limit", type=int, default=0)

args = parser.parse_args()

root = Path("outputs/confirm_acl_v3")

assert not (root / "COMPLETED.json").exists()

cfg = json.loads(
    (root / "protocol.json").read_text()
)

cfg["batch"] = args.batch

with sqlite3.connect(root / "final.sqlite") as db:

    db.row_factory = sqlite3.Row

    opts = SimpleNamespace(
        only_model=args.model,
        retry_invalid=False,
        limit=args.limit,
    )

    runner.run_stage(
        opts, cfg, db, "generate"
    )

    print("\n========== CURRENT QA STATUS ==========")

    for r in db.execute("""
        SELECT model,status,count(*)
        FROM tasks
        WHERE stage='generate'
        GROUP BY model,status
    """):
        print(*r)
