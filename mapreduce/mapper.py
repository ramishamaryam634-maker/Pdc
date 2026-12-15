#!/usr/bin/env python3
# mapper.py - Map step: emits (path, 1) for every request line of the access log.
# Adapted from the Appendix C starter: the regex now accepts any HTTP method, and
# malformed lines are skipped instead of crashing the task.
import re
import sys

PATTERN = re.compile(r'"[A-Z]+ (\S+) HTTP/[\d.]+"')

for line in sys.stdin:
    m = PATTERN.search(line)
    if m:
        print(f"{m.group(1)}\t1")
