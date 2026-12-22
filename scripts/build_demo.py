"""Run the live pipeline on randomly drawn test questions and save them for the page."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pathwarrant.pipeline import PathWarrant
from pathwarrant.splits import load
from pathwarrant.stats import exact_match

pairs: dict[str, dict] = {}
for e in load("test"):
    pairs.setdefault(e.qid, {})["complete" if e.answerable else "broken"] = e
# A fixed random draw per hop count, not hand-picked, so failures show up too.
rng = np.random.default_rng(7)
chosen = []
for hops, count in ((2, 6), (3, 4), (4, 2)):
    ids = sorted(q for q, v in pairs.items() if v["complete"].hops == hops)
    chosen += list(rng.choice(ids, count, replace=False))

engine = PathWarrant()
examples = []
for qid in chosen:
    versions, good = {}, {}
    for name, e in pairs[qid].items():
        r = engine.ask(e.question, e.passages)
        versions[name] = {
            "passages": [{"idx": p.idx, "title": p.title, "text": p.text} for p in e.passages],
            "result": asdict(r),
        }
        right = exact_match(r.candidate, e.answers)
        good[name] = (r.answered and right) if name == "complete" else not r.answered
        print(
            f"{e.hops}hop {name:8} p={r.confidence:.2f} answered={r.answered} span_correct={right}"
        )
    first = pairs[qid]["complete"]
    examples.append(
        {
            "question": first.question,
            "answer": first.answers[0],
            "hops": first.hops,
            "showcase": all(good.values()),
            "versions": versions,
        }
    )

metrics = json.loads(Path("results/metrics.json").read_text())
metrics.pop("curves")
Path("web/examples.json").write_text(json.dumps({"examples": examples, "metrics": metrics}))
