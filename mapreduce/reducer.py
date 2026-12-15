#!/usr/bin/env python3
# reducer.py - Reduce step: sums the counts per path and prints the top 20 paths.
# Hadoop Streaming delivers the mapper output sorted by key, but summing into a dict
# also works when the input is not sorted (e.g. the local test pipeline below).
#   local test:  python mapper.py < ../log.txt | sort | python reducer.py
import sys
from collections import defaultdict

counts = defaultdict(int)
for line in sys.stdin:
    line = line.rstrip("\n")
    if not line:
        continue
    path, count = line.split("\t", 1)
    counts[path] += int(count)

for path, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:20]:
    print(f"{path}\t{c}")
