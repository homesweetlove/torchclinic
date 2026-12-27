"""Aggregate a directory created by run.py."""

import gzip
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median, stdev


def ratio(a, b):
    return a / b if b else None


def score(records, key):
    tp = fp = tn = fn = 0
    for r in records:
        truth = set(r["truth"])
        flags = set(r["bottlenecks"][key]) - {"(root)"}
        tp += len(flags & truth)
        fp += len(flags - truth)
        fn += len(truth - flags)
        tn += r["width"] - len(truth | flags)
    return dict(
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        accuracy=ratio(tp + tn, tp + tn + fp + fn),
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
        fpr=ratio(fp, fp + tn),
        fnr=ratio(fn, tp + fn),
    )


def metrics(records):
    latency = [r["latency"]["p50"] for r in records]
    top = Counter(r["bottlenecks"]["ranking"][0]["layer"] for r in records)
    return dict(
        p50_ms=median(latency),
        across_cv=stdev(latency) / mean(latency),
        within_cv=median(r["latency"]["cv"] for r in records),
        top1=top,
        agreement=max(top.values()) / len(records),
        hook_pct=100 * median(r["hook_overhead"]["overhead_ratio"] for r in records),
        wall_s=median(r["wall_s"] for r in records),
        rss_mib=median(max(r["rss"]) - r["rss"][0] for r in records) / 2**20,
        raw=sum(len(r["bottlenecks"].get("raw_flagged", r["bottlenecks"]["flagged"])) for r in records),
        alerts=sum(len(r["bottlenecks"]["flagged"]) for r in records),
    )


def main(root):
    def load(name):
        with gzip.open(root / (name + ".jsonl.gz"), "rt") as f:
            return [json.loads(line) for line in f]

    suite, old, new = map(load, ["suite", "old", "new"])
    assert len(suite) == 57 and len(old) == len(new) == 3
    assert old[0]["environment"]["torchclinic"] == "0.1.0"
    synthetic = [r for r in suite if r["width"]]
    natural = sorted({r["name"] for r in suite if not r["width"]})
    assert len(natural) == 10 and len(synthetic) == 27
    result = {
        "errors": [(r["name"], r["seed"], r["errors"]) for r in suite + old + new if r["errors"]],
        "comparison": {"old": metrics(old), "new": metrics(new)},
        "architectures": {n: metrics([r for r in suite if r["name"] == n]) for n in natural},
        "synthetic": {
            str(d): {k: score([r for r in synthetic if d == "all" or r["delay"] == d], k) for k in ["raw_flagged", "flagged"]}
            for d in ["all", 0, 20, 1000]
        },
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
