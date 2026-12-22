"""Keep whole answerable/unanswerable question groups, chosen by a hash of the id."""

import hashlib
import sys

sys.stdin.reconfigure(encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")
import json

rate = float(sys.argv[1])
seen = kept = 0
for line in sys.stdin:
    seen += 1
    qid = json.loads(line)["id"]
    if int(hashlib.sha256(qid.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < rate:
        sys.stdout.write(line)
        kept += 1
print(f"seen={seen} kept={kept}", file=sys.stderr)
