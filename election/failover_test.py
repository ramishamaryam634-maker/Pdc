"""Fault-tolerance test for Part-II.

1. Starts 5 separate node processes (node.py --id 0..4) and waits until all agree on a leader.
2. Saves a copy of election_log.txt as election_log_before.txt.
3. Kills the current leader's PROCESS (Popen.kill = TerminateProcess on Windows / SIGKILL on
   Linux, i.e. kill -9 - no clean shutdown, no goodbye message).
4. Polls the survivors (status RPC, read-only) until every one of them reports the same new
   leader, and checks it is the highest id still alive. Must happen within 10 s.
5. Repeats the kill once more, then stops all nodes.
No surviving node is ever restarted. Results go to failover_result.json.

Usage: python election/failover_test.py [--kills 2]
"""
import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import time
import xmlrpc.client

from node import append_line

HERE = os.path.dirname(os.path.abspath(__file__))
N, BASE = 5, 9000
LOG = "election_log.txt"


def mark(text):
    ts = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
    line = f"{ts}  TEST   {text}"
    print(line, flush=True)
    append_line(LOG, line)


def status(i):
    try:
        import http.client

        class T(xmlrpc.client.Transport):
            def make_connection(self, host):
                return http.client.HTTPConnection(host, timeout=0.5)
        return xmlrpc.client.ServerProxy(f"http://127.0.0.1:{BASE + i}", transport=T()).status()["leader"]
    except Exception:
        return None


def wait_agreement(alive, limit):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < limit:
        leaders = {i: status(i) for i in alive}
        vals = set(leaders.values())
        if len(vals) == 1 and None not in vals and next(iter(vals)) in alive:
            return vals.pop(), time.perf_counter() - t0
        time.sleep(0.1)
    return None, time.perf_counter() - t0


def main():
    try:
        run()
    finally:                       # never leave node processes behind
        for p in PROCS:
            if p.poll() is None:
                p.kill()


PROCS = []


def run():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kills", type=int, default=2)
    a = ap.parse_args()
    for f in (LOG, LOG + ".lock", "election_log_before.txt"):
        if os.path.exists(f):
            os.remove(f)

    procs = {}
    for i in range(N):
        procs[i] = subprocess.Popen([sys.executable, os.path.join(HERE, "node.py"), "--id", str(i),
                                     "--log", LOG], stdout=subprocess.DEVNULL)
        PROCS.append(procs[i])
        time.sleep(0.3)
    alive = list(range(N))
    time.sleep(2)  # let the start-up elections settle
    leader, t = wait_agreement(alive, 20)
    mark(f"cluster of {N} nodes converged: leader = node{leader} (pids {[p.pid for p in procs.values()]})")
    time.sleep(3)  # let a few heartbeats flow
    shutil.copy(LOG, "election_log_before.txt")

    results = {"initial_leader": leader, "kills": []}
    for k in range(a.kills):
        mark(f"KILLING leader node{leader} (pid {procs[leader].pid}) with SIGKILL/TerminateProcess")
        t_kill = time.perf_counter()
        procs[leader].kill()
        procs[leader].wait()
        alive.remove(leader)
        new_leader, _ = wait_agreement(alive, 15)   # a leader every survivor agrees on AND alive
        dt = time.perf_counter() - t_kill
        ok = new_leader == max(alive) and dt <= 10
        mark(f"all survivors {['node%d' % i for i in alive]} agree: NEW LEADER = node{new_leader} "
             f"{dt:.2f}s after the kill  [{'PASS' if ok else 'FAIL'}: highest alive = node{max(alive)}, limit 10 s]")
        results["kills"].append({"killed": leader, "survivors": list(alive), "new_leader": new_leader,
                                 "highest_alive": max(alive), "seconds_to_new_leader": round(dt, 2),
                                 "pass": ok})
        if new_leader is None:
            break
        leader = new_leader
        time.sleep(3)

    for i in alive:
        procs[i].kill()
        procs[i].wait()
    mark("test finished, remaining nodes stopped")
    with open("failover_result.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
