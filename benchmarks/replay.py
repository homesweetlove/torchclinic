"""Run with the 0.1.0 src directory on PYTHONPATH to verify paired flags."""

import gzip
import json
import sys

import numpy as np

import torchclinic
from torchclinic.algorithms.bottleneck import detect

if __name__ == "__main__":
    assert torchclinic.__version__ == "0.1.0"
    with gzip.open(sys.argv[1], "rt") as records:
        count = 0
        for record in records:
            run = json.loads(record)
            shares = run["shares"]
            result = detect({}, (list(shares), np.array(list(shares.values())).T), None, None)
            assert result["flagged"] == run["bottlenecks"]["raw_flagged"]
            count += 1
        assert count == 57
        print(f"{count} raw flag lists identical to 0.1.0")
