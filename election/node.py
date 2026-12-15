"""Part-II: one cluster node running the Bully leader-election algorithm over XML-RPC.

RPC layer: Python's built-in xmlrpc.server / xmlrpc.client (no extra install, every call is
a real request/response over TCP, and a per-call socket timeout lets a dead peer be
detected quickly).

Messages (all are RPC methods on every node, port 9000 + id):
    election(sender)     ELECTION  - "I am holding an election". Answered by returning "OK".
    coordinator(leader)  COORDINATOR - "I am the new leader".
    heartbeat(sender)    HEARTBEAT - sent every 1 s by each follower to the current leader.

Rules:
  * A follower that misses 3 heartbeats in a row assumes the leader is dead and starts an
    election.
  * Election: send ELECTION to every node with a higher id. If any answers OK, wait for its
    COORDINATOR (re-elect if it never comes). If none answers within the timeout, declare
    yourself leader and send COORDINATOR to everybody.
  * A node receiving ELECTION from a lower id answers OK and starts its own election.
Every message sent/received is appended to election_log.txt with a timestamp.

Usage: python election/node.py --id 3 [--n 5] [--base-port 9000] [--log election_log.txt]
"""
import argparse
import datetime
import http.client
import os
import socket
import threading
import time
import xmlrpc.client
from socketserver import ThreadingMixIn
from xmlrpc.server import SimpleXMLRPCRequestHandler, SimpleXMLRPCServer

if os.name == "nt":
    import msvcrt

    def _lock(f):
        f.seek(0)
        while True:                      # non-blocking try + 5 ms back-off
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                return
            except OSError:
                time.sleep(0.005)

    def _unlock(f):
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _lock(f):
        fcntl.flock(f, fcntl.LOCK_EX)

    def _unlock(f):
        fcntl.flock(f, fcntl.LOCK_UN)

_LOG_THREAD_LOCK = threading.Lock()


def append_line(path, line):
    """Append one line to a file shared by 5 processes without lines getting mixed:
    a thread lock (inside this node) + an OS file lock on <path>.lock (between nodes)."""
    with _LOG_THREAD_LOCK, open(path + ".lock", "a+") as lk:
        _lock(lk)
        try:
            with open(path, "a") as f:
                f.write(line + "\n")
        finally:
            _unlock(lk)

HEARTBEAT_EVERY = 1.0     # seconds between heartbeats
MISSES_ALLOWED = 3        # missed heartbeats before an election is started
RPC_TIMEOUT = 0.8         # seconds before a peer is treated as unreachable
COORD_WAIT = 4.0          # how long to wait for COORDINATOR after receiving an OK


class TimeoutTransport(xmlrpc.client.Transport):
    def __init__(self, timeout):
        super().__init__()
        self.timeout = timeout

    def make_connection(self, host):
        return http.client.HTTPConnection(host, timeout=self.timeout)


class QuietHandler(SimpleXMLRPCRequestHandler):
    def log_message(self, *args):
        pass


class ThreadedServer(ThreadingMixIn, SimpleXMLRPCServer):
    daemon_threads = True
    allow_reuse_address = False


class Node:
    def __init__(self, node_id, n, base_port, log_path, host="127.0.0.1"):
        self.id, self.n, self.base_port, self.host = node_id, n, base_port, host
        self.peers = {i: f"http://{host}:{base_port + i}" for i in range(n) if i != node_id}
        self.log_path = log_path
        self.leader = None
        self.misses = 0
        self.lock = threading.Lock()
        self.electing = False
        self.coord_event = threading.Event()

    # ------------------------------------------------------------------ logging
    def log(self, text):
        ts = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
        line = f"{ts}  node{self.id}  {text}"
        print(line, flush=True)
        append_line(self.log_path, line)

    def proxy(self, peer):
        return xmlrpc.client.ServerProxy(self.peers[peer], transport=TimeoutTransport(RPC_TIMEOUT),
                                         allow_none=True)

    # ------------------------------------------------------------------ RPC methods (received)
    def rpc_election(self, sender):
        self.log(f"recv ELECTION from node{sender} -> reply OK")
        threading.Thread(target=self.start_election, args=(f"ELECTION from node{sender}",),
                         daemon=True).start()
        return "OK"

    def rpc_coordinator(self, leader):
        self.log(f"recv COORDINATOR from node{leader} -> leader is node{leader}")
        with self.lock:
            self.leader = leader
            self.misses = 0
            self.electing = False
        self.coord_event.set()
        if leader < self.id:   # Bully rule: a live higher node takes the leadership back
            threading.Thread(target=self.start_election, args=(f"lower node{leader} claimed leadership",),
                             daemon=True).start()
        return True

    def rpc_heartbeat(self, sender):
        return self.leader == self.id   # True only if I really am the leader

    def rpc_status(self):
        return {"id": self.id, "leader": self.leader}

    # ------------------------------------------------------------------ election (Bully)
    def start_election(self, reason):
        with self.lock:
            if self.electing:
                return
            self.electing = True
            self.leader = None
            self.coord_event.clear()
        self.log(f"START ELECTION ({reason})")
        while True:
            higher = [p for p in self.peers if p > self.id]
            got_ok = False
            for p in higher:
                self.log(f"send ELECTION to node{p}")
                try:
                    if self.proxy(p).election(self.id) == "OK":
                        self.log(f"recv OK from node{p}")
                        got_ok = True
                except (OSError, socket.timeout, xmlrpc.client.Error, http.client.HTTPException):
                    self.log(f"no answer from node{p} (unreachable)")
            if not got_ok:
                self.become_leader()
                return
            # a higher node took over: wait for its COORDINATOR, else hold the election again
            if self.coord_event.wait(COORD_WAIT):
                return
            self.log("no COORDINATOR received in time -> restarting election")

    def become_leader(self):
        with self.lock:
            self.leader = self.id
            self.electing = False
        self.log(f"*** I am the LEADER (node{self.id}) -> send COORDINATOR to all")
        self.coord_event.set()
        for p in self.peers:
            self.log(f"send COORDINATOR to node{p}")
            try:
                self.proxy(p).coordinator(self.id)
            except (OSError, socket.timeout, xmlrpc.client.Error, http.client.HTTPException):
                self.log(f"node{p} unreachable (COORDINATOR not delivered)")

    # ------------------------------------------------------------------ failure detector
    def heartbeat_loop(self):
        while True:
            time.sleep(HEARTBEAT_EVERY)
            with self.lock:
                leader, electing = self.leader, self.electing
            if leader is None or leader == self.id or electing:
                continue
            try:
                ok = self.proxy(leader).heartbeat(self.id)
                if not ok:
                    raise ConnectionError("peer says it is not the leader")
                self.misses = 0
            except (OSError, socket.timeout, xmlrpc.client.Error, http.client.HTTPException,
                    ConnectionError):
                self.misses += 1
                self.log(f"missed heartbeat {self.misses}/{MISSES_ALLOWED} from leader node{leader}")
                if self.misses >= MISSES_ALLOWED:
                    self.misses = 0
                    self.log(f"LEADER node{leader} DETECTED AS FAILED")
                    threading.Thread(target=self.start_election,
                                     args=(f"leader node{leader} failed",), daemon=True).start()

    # ------------------------------------------------------------------ main
    def serve(self):
        server = ThreadedServer((self.host, self.base_port + self.id), requestHandler=QuietHandler,
                                logRequests=False, allow_none=True)
        server.register_function(self.rpc_election, "election")
        server.register_function(self.rpc_coordinator, "coordinator")
        server.register_function(self.rpc_heartbeat, "heartbeat")
        server.register_function(self.rpc_status, "status")
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.log(f"UP on port {self.base_port + self.id} (pid {os.getpid()})")
        time.sleep(0.5)
        threading.Thread(target=self.heartbeat_loop, daemon=True).start()
        self.start_election("node started")
        while True:
            time.sleep(3600)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", type=int, required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--base-port", type=int, default=9000)
    ap.add_argument("--log", default="election_log.txt")
    a = ap.parse_args()
    Node(a.id, a.n, a.base_port, a.log).serve()
