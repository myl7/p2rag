#!/usr/bin/env python3
"""Driver for measurement runs on one host, with strict material lifecycle.

Safety rules:
- query material lives in /dev/shm/p2rag-impl-<pid>, one query and one
  attempt at a time; deleted in try/finally, at atexit, and on SIGTERM;
  stale directories from dead pids are removed at the start of each run;
- provision one attempt only; on a restart-exhausted run (server exit 3),
  regenerate fresh material and rerun that query (counted as regens);
- never wrap this driver in `timeout` - it enforces its own timeouts and
  cleans up;
- before every run: MemAvailable >= 300 GB and 1-minute load < 40;
- S0/S1 pinned with --preferred (not --membind);
- material bytes created/deleted and peak /dev/shm use logged per run;
- if an external watchdog killed our processes or removed our material
  directory, the batch is marked failed and cleaned up, not retried.
"""

import argparse
import atexit
import csv
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../.."))
BIN = os.path.join(ROOT, "build/proto")
REPO_SETUP = os.path.expanduser("~/app/p2rag-impl/setup")

CSV_FIELDS = [
    "run_id", "ts", "git", "cmdline", "topology", "N", "k", "in_bits",
    "threads", "delay_ms", "bw_mbps", "repeat", "party", "verify_ok",
    "e2e_ms", "dot_wall_ms", "dot_wait_ms", "shuffle_wall_ms",
    "level1_wall_ms", "level1_wait_ms", "level2_wall_ms", "level2_wait_ms",
    "level3_wall_ms", "level3_wait_ms", "final_wall_ms", "final_wait_ms",
    "restarts", "rounds_total", "evals", "provisioned_mb", "used_mb",
    "bytes_dot", "bytes_shuffle", "bytes_level1", "bytes_level2",
    "bytes_level3", "bytes_final",
    "mat_created_mb", "mat_deleted_mb", "shm_peak_mb", "load1",
    "mem_avail_gb", "load1_peer", "mem_avail_gb_peer", "dealer_s", "regens",
    "q_wall_ms", "pir_answer_ms", "pir_req_mb", "pir_ans_mb", "pir_keygen_ms",
    "pir_transfer_ms", "pir_decode_ms", "pir_docs",
]

CSV_FILE = None
_MATERIAL_DIRS = set()


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=True, check=True, text=True, **kw)


def sh_dealer(cmd, tries=2):
    """Dealer call that must never kill the matrix: retry once, then
    raise DealerError so the caller can record and move on."""
    class DealerError(RuntimeError):
        pass
    last = ""
    for attempt in range(tries):
        r = subprocess.run(cmd, shell=True, capture_output=True,
                           text=True)
        if r.returncode == 0:
            return r
        last = (r.stderr or r.stdout or "")[-400:]
        print(f"  dealer attempt {attempt + 1} failed (rc={r.returncode}); "
              f"{'retrying' if attempt + 1 < tries else 'giving up'}",
              flush=True)
        subprocess.run("pkill -x p2rag_dealer; pkill -x p2rag_server; "
                       "pkill -x p2rag_user; true", shell=True)
        time.sleep(2)
    raise DealerError(f"dealer failed: {last}")


def _rm_material():
    while _MATERIAL_DIRS:
        d = _MATERIAL_DIRS.pop()
        shutil.rmtree(d, ignore_errors=True)


def _kill_children():
    # Kill our child processes first: a dealer interrupted mid-write
    # would recreate its output directory after we remove it.
    subprocess.run("pkill -x p2rag_dealer; pkill -x p2rag_server; "
                   "pkill -x p2rag_user; true", shell=True)
    time.sleep(0.5)  # let doomed writers exit before removal


def _sigterm_handler(signum, frame):
    _kill_children()
    # Do not remove here: raising SystemExit unwinds run_point's
    # finally (which rmtree's), and atexit re-checks afterwards.
    sys.exit(128 + signum)


atexit.register(_rm_material)
signal.signal(signal.SIGTERM, _sigterm_handler)
signal.signal(signal.SIGINT, _sigterm_handler)


def mem_avail_gb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    return 0.0


def dir_bytes(path):
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                total += os.lstat(os.path.join(root, fn)).st_size
            except OSError:
                pass
    return total


def cleanup_stale_material():
    """Remove our /dev/shm/p2rag-impl-* dirs whose pid is gone."""
    if not os.path.isdir("/dev/shm"):
        return
    for d in list(os.listdir("/dev/shm")):
        if not d.startswith("p2rag-impl-"):
            continue
        pid = d[len("p2rag-impl-"):]
        if not pid.isdigit():
            continue
        try:
            os.kill(int(pid), 0)
        except ProcessLookupError:
            shutil.rmtree(os.path.join("/dev/shm", d), ignore_errors=True)
            print(f"  cleaned stale material {d}")
        except PermissionError:
            pass  # alive


def wait_host(max_minutes=120):
    for _ in range(max_minutes):
        with open("/proc/loadavg") as f:
            load1 = float(f.read().split()[0])
        if load1 >= 40:
            print(f"  host busy (load {load1:.1f} >= 40); waiting 60s",
                  flush=True)
            time.sleep(60)
            continue
        ma = mem_avail_gb()
        if ma < 300:
            print(f"  MemAvailable {ma:.0f}G < 300G; waiting 60s", flush=True)
            time.sleep(60)
            continue
        return load1, ma
    raise RuntimeError("host still busy after waiting")


def git_hash():
    with open(os.path.join(ROOT, "GIT_HASH")) as f:
        return f.read().strip()


def host_load_mem():
    """1-minute load and MemAvailable (GB) of this host, right now."""
    with open("/proc/loadavg") as f:
        load1 = float(f.read().split()[0])
    return load1, mem_avail_gb()


def free_port():
    import socket
    s = socket.socket()
    s.bind(("", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def setup_dir(N, ties=False):
    name = f"N{N}" + ("_ties" if ties else "")
    return os.path.join(REPO_SETUP, name)


def check_setup_layout(d):
    dealer_file = os.path.join(d, "dealer", "dealer.bin")
    if (os.path.exists(os.path.join(d, "dealer", "X.bin")) or
            os.path.exists(os.path.join(d, "dealer", "owner_map.jsonl")) or
            (os.path.exists(dealer_file) and os.path.getsize(dealer_file) != 36) or
            (os.path.exists(os.path.join(d, "public.bin")) and
             not os.path.exists(os.path.join(d, "owner", "X.bin")))):
        raise RuntimeError(f"legacy or incomplete setup at {d}; keep it private and "
                           "select a fresh REPO_SETUP directory")


def ensure_setup(N, ties=False):
    d = setup_dir(N, ties)
    check_setup_layout(d)
    if not os.path.exists(os.path.join(d, "public.bin")) or \
            not os.path.exists(os.path.join(d, "s0", "K.bin")):
        os.makedirs(REPO_SETUP, exist_ok=True)
        sh(f"{BIN}/p2rag_dealer setup --dir {d} --N {N} --L 512 "
           f"--seed {os.urandom(16).hex()}" + (" --ties 1" if ties else ""))
    return d


def _wait_ready(path, timeout=900):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with open(path) as f:
                if "READY" in f.read():
                    return
        except FileNotFoundError:
            pass
        time.sleep(0.2)
    raise RuntimeError(f"server not ready: {path}")


def _user_rows(path):
    rows = []
    if os.path.exists(path):
        with open(path) as f:
            rows = [json.loads(x) for x in f if x.strip()]
    return rows


def _write_rows(csvw, stats_files, verify_path, tag, git, cmd0, N, k,
                threads, delay_ms, bw_mbps, dealer_s, regens, mat_created,
                mat_deleted, shm_peak, load1, ma, q_wall_ms=0.0):
    user_rows = _user_rows(verify_path)

    def fld(st, name, scale=1.0):
        v = st.get(name, "")
        if v == "" or v is None:
            return ""
        return float(v) * scale

    for party, sf in enumerate(stats_files):
        if not os.path.exists(sf):
            continue
        with open(sf) as f:
            for qi, line in enumerate(f):
                if not line.strip():
                    continue
                st = json.loads(line)
                vrow = user_rows[qi] if qi < len(user_rows) else {}
                csvw.writerow({
                    "run_id": tag, "ts": int(time.time()), "git": git,
                    "cmdline": cmd0[:200], "topology": "local", "N": N,
                    "k": k,
                    "in_bits": st.get("in_bits", ""),
                    "threads": threads,
                    "delay_ms": delay_ms, "bw_mbps": bw_mbps,
                    "repeat": st.get("query", qi), "party": party,
                    "verify_ok":
                        1 if vrow.get("mismatches", 99) == 0 else 0,
                    "e2e_ms": fld(st, "e2e_ns", 1e-6),
                    "restarts": st.get("restarts", ""),
                    "rounds_total": st.get("rounds_total", ""),
                    "evals": st.get("evals", ""),
                    "provisioned_mb":
                        (st.get("provisioned_bytes", 0) or 0) / 2**20,
                    "used_mb": (st.get("used_bytes", 0) or 0) / 2**20,
                    "dot_wall_ms": fld(st, "dot_wall_ns", 1e-6),
                    "dot_wait_ms": fld(st, "dot_wait_ns", 1e-6),
                    "shuffle_wall_ms": fld(st, "shuffle_wall_ns", 1e-6),
                    "level1_wall_ms": fld(st, "level1_wall_ns", 1e-6),
                    "level1_wait_ms": fld(st, "level1_wait_ns", 1e-6),
                    "level2_wall_ms": fld(st, "level2_wall_ns", 1e-6),
                    "level2_wait_ms": fld(st, "level2_wait_ns", 1e-6),
                    "level3_wall_ms": fld(st, "level3_wall_ns", 1e-6),
                    "level3_wait_ms": fld(st, "level3_wait_ns", 1e-6),
                    "final_wall_ms": fld(st, "final_wall_ns", 1e-6),
                    "final_wait_ms": fld(st, "final_wait_ns", 1e-6),
                    "bytes_dot": st.get("bytes_dot", ""),
                    "bytes_shuffle": st.get("bytes_shuffle", ""),
                    "bytes_level1": st.get("bytes_level1", ""),
                    "bytes_level2": st.get("bytes_level2", ""),
                    "bytes_level3": st.get("bytes_level3", ""),
                    "bytes_final": st.get("bytes_final", ""),
                    "mat_created_mb": mat_created / 2**20,
                    "mat_deleted_mb": mat_deleted / 2**20,
                    "shm_peak_mb": shm_peak / 2**20,
                    "load1": load1, "mem_avail_gb": ma,
                    "load1_peer": "", "mem_avail_gb_peer": "",
                    "dealer_s": dealer_s, "regens": regens,
                    "q_wall_ms": q_wall_ms,
                    "pir_answer_ms": fld(st, "pir_answer_ns", 1e-6),
                    "pir_req_mb": (st.get("pir_req_bytes", 0) or 0) / 2**20,
                    "pir_ans_mb": (st.get("pir_ans_bytes", 0) or 0) / 2**20,
                    "pir_keygen_ms": vrow.get("pir_keygen_ms", ""),
                    "pir_transfer_ms": vrow.get("pir_transfer_ms", ""),
                    "pir_decode_ms": vrow.get("pir_decode_ms", ""),
                    "pir_docs": vrow.get("pir_docs", ""),
                })


SERVER_SHARE_FILES = {"E.bin", "B.bin", "K.bin", "store.bin", "qid_mark",
                      "qid_mark.tmp"}


def read_qid_mark(host_run, share_dir):
    """The server's durable qid mark in share_dir (0 when absent)."""
    out = host_run(f"cat {share_dir}/qid_mark 2>/dev/null").strip()
    return int(out) if out.isdigit() else 0


def _local_cat(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True,
                          text=True).stdout
MATERIAL_RE = re.compile(r"^q\d+a\d+\.(bin|used)$")


def assert_server_dirs(party, share_dir, qdir):
    """Server `party` may see only its own files: its corpus shares in
    share_dir and its per-attempt material in qdir. Anything else (the
    other server's files, dealer-private files, the public file copied in)
    stops the run."""
    extra = set(os.listdir(share_dir)) - SERVER_SHARE_FILES
    extra |= {f for f in os.listdir(qdir) if not MATERIAL_RE.match(f)}
    if extra:
        raise RuntimeError(f"server {party} directories hold foreign files: "
                           f"{sorted(extra)}")


def _launch_once(cmd0, cmd1, cmdu, tag, timeout_s):
    """One launch attempt. Returns (rc0, rc1, rcu, pu, err)."""
    p0 = p1 = None
    log0 = open(f"/tmp/p2rag_{tag}_s0.log", "w")
    log1 = open(f"/tmp/p2rag_{tag}_s1.log", "w")
    try:
        p0 = subprocess.Popen(cmd0, shell=True, stdout=log0, stderr=log0)
        try:
            _wait_ready(f"/tmp/p2rag_{tag}_s0.log")
        except RuntimeError as e:
            return None, None, None, None, f"s0: {e}"
        p1 = subprocess.Popen(cmd1, shell=True, stdout=log1, stderr=log1)
        try:
            _wait_ready(f"/tmp/p2rag_{tag}_s1.log")
        except RuntimeError as e:
            return None, None, None, None, f"s1: {e}"
        try:
            pu = subprocess.run(cmdu, shell=True, capture_output=True,
                                text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired as e:
            return None, None, None, None, "user timeout"
        rc0 = p0.wait(timeout=timeout_s)
        rc1 = p1.wait(timeout=timeout_s)
        return rc0, rc1, pu.returncode, pu, None
    finally:
        for p in (p0, p1):
            if p is not None and p.poll() is None:
                p.terminate()
        log0.close()
        log1.close()


def _run_servers(builder, tag, timeout_s=3600, tries=5):
    """Launches both servers and the user, retrying with fresh ports when a
    bind fails or a server never becomes ready. builder(ports) returns
    (cmd0, cmd1, cmdu). Returns (rc0, rc1, rcu, pu, attempts)."""
    last_err = None
    for attempt in range(tries):
        ports = (free_port(), free_port(), free_port())
        cmd0, cmd1, cmdu = builder(ports)
        rc0, rc1, rcu, pu, err = _launch_once(cmd0, cmd1, cmdu,
                                              f"{tag}_try{attempt}",
                                              timeout_s)
        if err is None:
            return rc0, rc1, rcu, pu, attempt + 1
        last_err = err
        print(f"  launch attempt {attempt + 1} failed ({err}); "
              f"retrying with fresh ports", flush=True)
        time.sleep(2)
    raise RuntimeError(f"server launch failed after {tries} tries: "
                       f"{last_err}")


def copy_results():
    dst = os.environ.get("P2RAG_RESULTS_DIR")
    if not dst:
        return
    os.makedirs(dst, exist_ok=True)
    src = os.path.join(ROOT, "results")
    for fn in os.listdir(src):
        if fn.endswith(".csv"):
            shutil.copy2(os.path.join(src, fn), os.path.join(dst, fn))


def _query_once(N, k, threads, delay_ns, bw_bps, setup, tmp_setup,
                qid, tag, user_seed):
    """One query with 1-attempt material. Returns dict or 'watchdog'.

    Material files are deleted here right after the run so at most one
    query's files ever exist."""
    # Per-query host state, recorded with every measurement row.
    qload1, qmem = host_load_mem()
    # Both servers start at the larger durable qid mark; the material is
    # provisioned for that qid (a used qid is never served again).
    qid = max(read_qid_mark(_local_cat, os.path.join(setup, f"s{b}"))
              for b in (0, 1))
    sh(f"mkdir -p {tmp_setup}/s0 {tmp_setup}/s1")
    t0 = time.time()
    sh_dealer(f"{BIN}/p2rag_dealer material --dir {setup} --out {tmp_setup} --N {N} "
              f"--k {k} --queries 1 --attempts 1 --qid-start {qid} "
              f"--seed {os.urandom(16).hex()}")
    dealer_s = time.time() - t0
    created = dir_bytes(tmp_setup)
    stats0 = f"/tmp/p2rag_{tag}_s0.jsonl"
    stats1 = f"/tmp/p2rag_{tag}_s1.jsonl"
    verify = f"/tmp/p2rag_{tag}_user.jsonl"
    for f in (stats0, stats1, verify):
        if os.path.exists(f):
            os.remove(f)

    cmd0_ref = [""]
    # Each server gets the public parameter file and its own directories
    # only; the run aborts if either directory holds anything else.
    for b in (0, 1):
        assert_server_dirs(b, os.path.join(setup, f"s{b}"),
                           os.path.join(tmp_setup, f"s{b}"))

    def builder(ports):
        port_peer, port_u0, port_u1 = ports
        cmd0 = (f"numactl --physcpubind=0-35 --preferred=0 "
                f"{BIN}/p2rag_server --party 0 --public {setup}/public.bin "
                f"--share-dir {setup}/s0 --qdir {tmp_setup}/s0 "
                f"--N {N} --queries 1 "
                f"--qid-start {qid} --peer-port {port_peer} "
                f"--user-port {port_u0} --threads {threads} "
                f"--delay-ns {delay_ns} --bw-bytes-per-s {int(bw_bps)} "
                f"--attempts 1 --out {stats0}")
        cmd0_ref[0] = cmd0
        cmd1 = (f"numactl --physcpubind=36-71 --preferred=1 "
                f"{BIN}/p2rag_server --party 1 --public {setup}/public.bin "
                f"--share-dir {setup}/s1 --qdir {tmp_setup}/s1 "
                f"--N {N} --queries 1 "
                f"--qid-start {qid} --peer-host 127.0.0.1 "
                f"--peer-port {port_peer} --user-port {port_u1} "
                f"--threads {threads} --delay-ns {delay_ns} "
                f"--bw-bytes-per-s {int(bw_bps)} --attempts 1 "
                f"--out {stats1}")
        cmdu = (f"{BIN}/p2rag_user --port0 {port_u0} --port1 {port_u1} "
                f"--queries 1 --N {N} --k {k} "
                f"--x-file {setup}/owner/X.bin "
                f"--public {setup}/public.bin "
                f"--out {verify} --seed {os.urandom(16).hex()}")
        return cmd0, cmd1, cmdu

    kind = "fail"
    try:
        rc0, rc1, rcu, pu, _ = _run_servers(builder, tag)
        if rc0 == 0 and rc1 == 0 and rcu == 3:
            # Restart exhaustion: the servers sent the failure status and
            # kept serving; the user reports it with exit status 3.
            kind = "restart"
        elif rc0 == 0 and rc1 == 0 and rcu == 0:
            kind = "ok"
        elif not os.path.exists(tmp_setup):
            print("  watchdog removed our material; aborting batch",
                  file=sys.stderr)
            kind = "watchdog"
        else:
            print(f"  run failed rc0={rc0} rc1={rc1} u={rcu}\n"
                  f"{pu.stdout[-600:]}\n{pu.stderr[-600:]}", file=sys.stderr)
    finally:
        # Delete this query's material immediately (before any return).
        for p in ("s0", "s1"):
            for ext in ("bin", "used"):
                f = os.path.join(tmp_setup, p, f"q{qid}a0.{ext}")
                if os.path.exists(f):
                    os.remove(f)
    return {"kind": kind, "created": created, "deleted": created,
            "stats": (stats0, stats1), "verify": verify,
            "cmd0": cmd0_ref[0], "dealer_s": dealer_s,
            "load1": qload1, "mem_avail_gb": qmem}


def run_point(csvw, git, N, k, threads, delay_ns, bw_bps, queries,
              setup, tag, done):
    if done is not None and tag in done:
        print(f"  [{tag}] already in csv, skipping")
        return
    load1, ma = wait_host()
    cleanup_stale_material()
    tmp_setup = f"/dev/shm/p2rag-impl-{os.getpid()}"
    os.makedirs(tmp_setup, exist_ok=True)
    _MATERIAL_DIRS.add(tmp_setup)
    ok_all = True
    user_seed = os.urandom(16).hex()
    try:
        for qi in range(queries):
            regens = 0
            r = None
            qw0 = time.time()
            for attempt in range(4):
                try:
                    r = _query_once(N, k, threads, delay_ns, bw_bps,
                                    setup, tmp_setup, qi,
                                    f"{tag}_q{qi}", user_seed)
                except RuntimeError as e:
                    print(f"  q{qi} launch/dealer error ({e}); retrying",
                          flush=True)
                    r = {"kind": "fail"}
                    continue
                if r["kind"] in ("ok", "watchdog"):
                    break
                if r["kind"] == "restart":
                    regens += 1
                    continue
                break
            if r is None or r["kind"] != "ok":
                ok_all = False
                print(f"  [{tag}] q{qi} ended as "
                      f"{r['kind'] if r else 'none'}", file=sys.stderr)
                if r and r["kind"] == "watchdog":
                    return
                continue
            _write_rows(csvw, r["stats"], r["verify"], f"{tag}_q{qi}", git,
                        r["cmd0"], N, k, threads, delay_ns / 1e6,
                        bw_bps * 8 / 1e6 if bw_bps > 0 else 0,
                        r["dealer_s"], regens, r["created"], r["deleted"],
                        r["created"], r["load1"], r["mem_avail_gb"],
                        q_wall_ms=(time.time() - qw0) * 1e3)
            CSV_FILE.flush()
            copy_results()
        print(f"  [{tag}] {queries}q verify {'ok' if ok_all else 'FAIL'} "
              f"(load {load1:.0f} mem {ma:.0f}G)")
    finally:
        shutil.rmtree(tmp_setup, ignore_errors=True)
        _MATERIAL_DIRS.discard(tmp_setup)


# ---------------------------------------------------------------------------
# F6 measurement harness: persistent deployments, one CSV row per query.
#
# A deployment is one S0/S1 pair started once per point; the user binary
# runs once per query (a fresh process with a fresh --seed and user id), so
# every query has its own user randomness and its own connection. Material
# is generated per qid by the dealer before a batch of at most 4 queries,
# outside the timed region; the servers
# retire every qid's files after its frame exchange and the driver removes
# whatever is left. Timed queries run while holding the shared benchmark
# lock (flock on BENCH_LOCK), one point at a time; material is generated
# between queries while the lock is held.
#
# Machine conditions: load1 includes our own servers' threads, so the
# co-tenant load of a host is measured as the mean of procs_running - 1
# over 20 samples in 0.2 s right before and right after each query, while
# our servers are idle between queries. A query with a co-tenant load above
# COTENANT_MAX on any host is marked invalid and replaced by another query.

import fcntl  # noqa: E402
import random  # noqa: E402
import shlex  # noqa: E402

# The shared benchmark lock; P2RAG_BENCH_LOCK overrides it for smoke runs
# of the harness itself (their rows are not measurements).
BENCH_LOCK = os.environ.get("P2RAG_BENCH_LOCK", os.path.expanduser("~/data/bench.lock"))
COTENANT_MAX = 16.0
# P2RAG_F6_RESULTS redirects every F6 stage (re-measurements).
F6_RESULTS = os.environ.get("P2RAG_F6_RESULTS",
                            os.path.join(ROOT, "results", "F6"))
REMOTE_ROOT = "~/app/p2rag-impl"

# Column -> meaning, written to results/F6/columns.csv next to the data.
F6_COLUMNS = [
    ("point", "point tag (experiment, N, k, threads, network)"),
    ("dep", "deployment tag within the point (interleaved runs have two)"),
    ("phase", "warmup or measured"),
    ("valid", "1 if every host's co-tenant load stayed <= 16 and the query verified"),
    ("ts", "unix time at the query start"),
    ("git", "source tree hash"),
    ("topology", "local (one host) or cross (S1 on the second host)"),
    ("net", "network setting name (none, lan, wan_user, two_region, real)"),
    ("N", "corpus size"),
    ("k", "documents requested"),
    ("threads", "threads per server"),
    ("attempts", "attempt budget A provisioned per query"),
    ("ss_delay_ms", "server-server one-way delay of the shim (ms)"),
    ("ss_bw_mbps", "server-server shim bandwidth (Mbit/s, 0 = unlimited)"),
    ("us_delay_ms", "user-server one-way delay of the shim (ms)"),
    ("us_bw_mbps", "user-server shim bandwidth (Mbit/s, 0 = unlimited)"),
    ("qid", "server qid of the request"),
    ("user_id", "user id of the request (one per user process)"),
    ("verify_ok", "1: top-k equals the plaintext top-k and all k documents decrypted"),
    ("mismatches", "user-side mismatch code (0 = exact)"),
    ("pir_docs", "documents decrypted by the user"),
    ("failed", "1 if every attempt restarted (query failed)"),
    ("restarts", "attempts that restarted in this query"),
    ("u_total_ms", "user: request sent to last document decrypted"),
    ("u_select_ms", "user: request sent to both reply headers received"),
    ("u_release_ms", "user: reply headers to payload rows received and ordered"),
    ("u_pir_ms", "user: PIR fetch (key generation, transfer, decryption)"),
    ("u_pir_keygen_ms", "user: PIR request generation (placement, positions; DPF keys before IT-PIR, the two bit vectors after)"),
    ("u_pir_transfer_ms", "user: PIR request sent to answers received (includes server answer)"),
    ("u_pir_decode_ms", "user: XOR of the answers and GCM decryption"),
    ("s0_select_ms", "S0 selection time (first frame to payload ready, all attempts)"),
    ("s1_select_ms", "S1 selection time"),
    ("s0_check_ms", "S0: request half read to public checks decided"),
    ("s0_serve_ms", "S0: request half read to payload sent"),
    ("s0_dot_ms", "S0 dot-product phase wall time"),
    ("s0_shuffle_ms", "S0 shuffle phase wall time"),
    ("s0_level1_ms", "S0 level 1 wall time"),
    ("s0_level2_ms", "S0 level 2 wall time"),
    ("s0_level3_ms", "S0 level 3 wall time"),
    ("s0_final_ms", "S0 final stage wall time"),
    ("s0_shim_wait_ms", "S0 time spent waiting in the shim (emulated network)"),
    ("s0_pir_answer_ms", "S0 PIR answer computation"),
    ("s1_pir_answer_ms", "S1 PIR answer computation"),
    ("ss_rounds", "inter-server messages sent by S0 in the selection (rounds)"),
    ("ss_s0_bytes", "inter-server payload bytes sent by S0 (selection phases)"),
    ("ss_s1_bytes", "inter-server payload bytes sent by S1 (selection phases)"),
    ("ss_bytes_dot", "S0+S1 bytes, dot-product phase"),
    ("ss_bytes_shuffle", "S0+S1 bytes, shuffle"),
    ("ss_bytes_level1", "S0+S1 bytes, level 1"),
    ("ss_bytes_level2", "S0+S1 bytes, level 2"),
    ("ss_bytes_level3", "S0+S1 bytes, level 3"),
    ("ss_bytes_final", "S0+S1 bytes, final stage"),
    ("us_query_up_bytes", "user->S0 bytes of the query request (each server link carries the same)"),
    ("us_query_down_bytes", "S0->user bytes of the reply header and payload rows"),
    ("us_pir_up_bytes", "user->S0 bytes of the PIR batch"),
    ("us_pir_down_bytes", "S0->user bytes of the PIR answer"),
    ("us_msgs_up", "user->S0 messages (rounds)"),
    ("us_msgs_down", "S0->user messages"),
    ("s0_prov_mb", "S0 material provisioned for this query (MiB, all attempts loaded)"),
    ("s0_used_mb", "S0 material used (MiB)"),
    ("s1_prov_mb", "S1 material provisioned (MiB)"),
    ("s1_used_mb", "S1 material used (MiB)"),
    ("s0_mat_file_mb", "S0 material file bytes per attempt (MiB)"),
    ("dealer_s", "dealer time to generate this qid's material (both servers, all attempts)"),
    ("dealer_peak_rss_mb", "dealer peak RSS (MiB)"),
    ("s0_peak_rss_mb", "S0 process peak RSS so far (MiB, mmapped corpus included)"),
    ("s1_peak_rss_mb", "S1 process peak RSS so far (MiB)"),
    ("u_peak_rss_mb", "user process peak RSS before the verification (MiB)"),
    ("load1_start", "host A (S0, user) 1-minute load at the query start"),
    ("load1_end", "host A 1-minute load at the query end"),
    ("mem_avail_gb_start", "host A MemAvailable at the start (GB)"),
    ("mem_avail_gb_end", "host A MemAvailable at the end (GB)"),
    ("cot_start", "host A co-tenant runnable threads at the start (mean of procs_running - 1)"),
    ("cot_end", "host A co-tenant runnable threads at the end"),
    ("peer_load1_start", "host B (S1) load1 at the start (cross runs; else empty)"),
    ("peer_load1_end", "host B load1 at the end"),
    ("peer_mem_avail_gb_start", "host B MemAvailable at the start"),
    ("peer_mem_avail_gb_end", "host B MemAvailable at the end"),
    ("peer_cot_start", "host B co-tenant runnable threads at the start"),
    ("peer_cot_end", "host B co-tenant runnable threads at the end"),
    ("probe_rtt_ms", "measured link RTT before the point (cross runs)"),
    ("probe_up_mbps", "measured link bandwidth A->B before the point"),
    ("probe_down_mbps", "measured link bandwidth B->A before the point"),
]
F6_FIELDS = [c for c, _ in F6_COLUMNS]

# One-time costs per deployment start / corpus.
F6_ONETIME_FIELDS = [
    "ts", "kind", "N", "host", "party", "threads", "seconds", "peak_rss_mb",
    "map_ms", "pretouch_ms", "keys_ms", "pir_layout_ms", "pir_layouts",
    "E_mb", "B_mb", "K_mb", "store_mb", "note",
]

NETS = {
    # name: (ss_delay_ms, ss_bw_mbps, us_delay_ms, us_bw_mbps)
    "none": (0.0, 0.0, 0.0, 0.0),
    "lan": (0.25, 10000.0, 0.25, 10000.0),
    "wan_user": (0.25, 10000.0, 25.0, 100.0),
    "two_region": (15.0, 1000.0, 25.0, 100.0),
}


class PointInvalid(RuntimeError):
    """A measured query failed verification: the point is invalid."""


class Host:
    """Runs shell commands locally (name None) or over ssh."""

    def __init__(self, name=None, root=None):
        self.name = name
        self.root = root or (ROOT if name is None else REMOTE_ROOT)
        self.bin = f"{self.root}/build/proto"

    def run(self, cmd, timeout=None):
        if self.name is None:
            return subprocess.run(cmd, shell=True, capture_output=True,
                                  text=True, timeout=timeout,
                                  executable="/bin/bash")
        return subprocess.run(["ssh", self.name, cmd], capture_output=True,
                              text=True, timeout=timeout)

    def popen(self, cmd):
        if self.name is None:
            return subprocess.Popen(cmd, shell=True, stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, text=True,
                                    executable="/bin/bash")
        return subprocess.Popen(["ssh", self.name, cmd],
                                stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, text=True)

    def spawn(self, cmd, log):
        """Starts cmd in its own session; returns its pgid (= pid)."""
        r = self.run(f"setsid bash -c {shlex.quote(cmd)} > {log} 2>&1 "
                     f"< /dev/null & echo $!")
        return int(r.stdout.strip().split()[-1])

    def kill_group(self, pgid):
        # Our own process: the session leader is the bash we spawned or,
        # when bash exec'd it, our binary.
        r = self.run(f"readlink /proc/{pgid}/exe")
        exe = r.stdout.strip()
        if exe.endswith("/bash") or "/build/proto/p2rag_" in exe:
            self.run(f"kill -- -{pgid}; sleep 0.5; kill -9 -- -{pgid} "
                     f"2>/dev/null; true")

    def ip(self):
        if self.name is None:
            return "127.0.0.1"
        return self.run("hostname -I").stdout.split()[0]

    def state(self):
        """(load1, MemAvailable GB, co-tenant runnable threads)."""
        r = self.run("cut -d' ' -f1 /proc/loadavg; "
                     "awk '/MemAvailable/{print $2}' /proc/meminfo; "
                     "for i in $(seq 20); do awk '/procs_running/{print $2}' "
                     "/proc/stat; sleep 0.01; done")
        lines = r.stdout.split("\n")
        load1 = float(lines[0].split()[0])
        mem = int(lines[1]) / 1024 / 1024
        runs = [int(x) for x in lines[2:] if x.strip()]
        cot = max(0.0, sum(runs) / max(1, len(runs)) - 1.0)
        return load1, mem, cot

    def free_port(self):
        if self.name is None:
            return free_port()
        r = self.run("python3 -c 'import socket; s=socket.socket(); "
                     "s.bind((\"\",0)); print(s.getsockname()[1])'")
        return int(r.stdout.strip())


class BenchLock:
    """The shared benchmark lock (flock on BENCH_LOCK on the lock host),
    held by a helper process; released by closing its stdin."""

    def __init__(self, host):
        self.host = host
        self.p = None

    def __enter__(self):
        t0 = time.time()
        self.p = self.host.popen(
            f"exec flock {BENCH_LOCK} -c 'echo LOCKED; cat > /dev/null'")
        line = self.p.stdout.readline()
        if "LOCKED" not in line:
            raise RuntimeError("bench lock helper failed")
        self.waited_s = time.time() - t0
        return self

    def __exit__(self, *a):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=30)
        except Exception:
            self.p.kill()
        return False


def _ms(st, key):
    v = st.get(key)
    return "" if v is None or v == "" else float(v) / 1e6


def _num(v, scale=1.0):
    return "" if v is None or v == "" else float(v) * scale


class Deployment:
    """One S0/S1 pair. h0 runs S0 and the user, h1 runs S1 (same host for
    single-host runs). setup0/setup1 are the setup roots on h0/h1."""

    def __init__(self, tag, N, threads, attempts, h0, h1, setup0, setup1,
                 bind0, bind1, bind_user, net="none", rawdir=None,
                 profile_file="", qid_mark_dir=None):
        self.tag, self.N, self.threads, self.attempts = tag, N, threads, attempts
        # Ablation: an alternative profile table for the dealer and both
        # servers ("" = the compiled table).
        self.pf = f" --profile-file {profile_file}" if profile_file else ""
        self.h0, self.h1, self.setup0, self.setup1 = h0, h1, setup0, setup1
        self.bind0, self.bind1, self.bind_user = bind0, bind1, bind_user
        self.net = net
        self.cross = h1.name != h0.name
        d = NETS.get(net, NETS["none"])
        self.ss_delay_ms, self.ss_bw_mbps, self.us_delay_ms, self.us_bw_mbps = d
        self.qid = 0
        self.pg = [None, None]
        self.rawdir = rawdir
        self.startup = [{}, {}]
        uniq = f"{os.getpid()}-{tag}"
        self.mat = [f"/dev/shm/p2rag-impl-f6-{uniq}",
                    f"/dev/shm/p2rag-impl-f6-{uniq}"]
        self.logs = [f"/tmp/p2rag_f6_{uniq}_s0.log",
                     f"/tmp/p2rag_f6_{uniq}_s1.log"]
        self.stats = [f"/tmp/p2rag_f6_{uniq}_s0.jsonl",
                      f"/tmp/p2rag_f6_{uniq}_s1.jsonl"]
        self.user_out = f"/tmp/p2rag_f6_{uniq}_user.jsonl"
        self.layout_cache = f"/tmp/p2rag_f6_layouts"
        self.mat_bytes_attempt = [0, 0]
        # Concurrent deployments on one setup (throughput) need their own
        # qid mark files: a shared <share-dir>/qid_mark races on its
        # temporary file. None keeps the server default.
        self.qid_marks = None if qid_mark_dir is None else [
            os.path.join(qid_mark_dir, f"{tag}_s{b}.mark") for b in (0, 1)]

    @staticmethod
    def _bps(mbps):
        return int(mbps * 1e6 / 8) if mbps > 0 else 0

    def _shim(self):
        return (f"--delay-ns {int(self.ss_delay_ms * 1e6)} "
                f"--bw-bytes-per-s {self._bps(self.ss_bw_mbps)} "
                f"--user-delay-ns {int(self.us_delay_ms * 1e6)} "
                f"--user-bw-bytes-per-s {self._bps(self.us_bw_mbps)}")

    def start(self):
        for b, h in ((0, self.h0), (1, self.h1)):
            h.run(f"rm -rf {self.mat[b]}; mkdir -p {self.mat[b]}/s0 "
                  f"{self.mat[b]}/s1; mkdir -p {self.layout_cache}; "
                  f"rm -f {self.stats[b]}")
        self.h0.run(f"rm -f {self.user_out}")
        self.port_peer = self.h0.free_port()
        self.port_u = [self.h0.free_port(), self.h1.free_port()]
        self.ip = [self.h0.ip(), self.h1.ip()] if self.cross else \
            ["127.0.0.1", "127.0.0.1"]
        # Both servers start at the larger of their durable qid marks.
        hs = ((0, self.h0, self.setup0), (1, self.h1, self.setup1))
        self.qid = max(read_qid_mark(lambda c: h.run(c).stdout,
                                     f"{setup}/s{b}") for b, h, setup in hs)
        mark = ["", ""]
        if self.qid_marks:
            # Own mark files, never below the shared marks.
            for b, h, _ in hs:
                m = self.qid_marks[b]
                cur = h.run(f"cat {m} 2>/dev/null").stdout.strip()
                self.qid = max(self.qid, int(cur or 0))
            for b, h, _ in hs:
                m = self.qid_marks[b]
                h.run(f"mkdir -p {os.path.dirname(m)}; "
                      f"[ -s {m} ] || echo {self.qid} > {m}")
                mark[b] = f" --qid-mark {m}"
        common = (f"--N {self.N} --queries 1000000000 --threads "
                  f"{self.threads} --attempts {self.attempts} "
                  f"--qid-start {self.qid} {self._shim()}{self.pf}")
        cmd0 = (f"{self.bind0} {self.h0.bin}/p2rag_server --party 0 "
                f"--public {self.setup0}/public.bin --share-dir "
                f"{self.setup0}/s0 --qdir {self.mat[0]}/s0 "
                f"--peer-port {self.port_peer} --user-port {self.port_u[0]} "
                f"{common}{mark[0]} --out {self.stats[0]}")
        cmd1 = (f"{self.bind1} {self.h1.bin}/p2rag_server --party 1 "
                f"--public {self.setup1}/public.bin --share-dir "
                f"{self.setup1}/s1 --qdir {self.mat[1]}/s1 "
                f"--peer-host {self.ip[0]} --peer-port {self.port_peer} "
                f"--user-port {self.port_u[1]} {common}{mark[1]} "
                f"--out {self.stats[1]}")
        self.cmds = (cmd0, cmd1)
        if not self.cross:
            for b in (0, 1):
                assert_server_dirs(b, os.path.join(self.setup0, f"s{b}"),
                                   os.path.join(self.mat[0], f"s{b}"))
        self.pg[0] = self.h0.spawn(cmd0, self.logs[0])
        self._wait_ready(0)
        self.pg[1] = self.h1.spawn(cmd1, self.logs[1])
        self._wait_ready(1)

    def _wait_ready(self, b, timeout=1800):
        h = self.h0 if b == 0 else self.h1
        deadline = time.time() + timeout
        while time.time() < deadline:
            out = h.run(f"cat {self.logs[b]}").stdout
            if "READY" in out:
                for line in out.splitlines():
                    if line.startswith("STARTUP "):
                        self.startup[b] = json.loads(line[8:])
                return
            if "rror" in out or "cannot" in out:
                raise RuntimeError(f"server {b} failed: {out[-500:]}")
            time.sleep(1)
        raise RuntimeError(f"server {b} not ready")

    def alive(self):
        for b, h in ((0, self.h0), (1, self.h1)):
            if self.pg[b] is None:
                return False
            if h.run(f"kill -0 {self.pg[b]} 2>/dev/null && echo y"
                     ).stdout.strip() != "y":
                return False
        return True

    def stop(self):
        for b, h in ((0, self.h0), (1, self.h1)):
            if self.pg[b] is not None:
                h.kill_group(self.pg[b])
                self.pg[b] = None
        for b, h in ((0, self.h0), (1, self.h1)):
            h.run(f"rm -rf {self.mat[b]}")
        if self.rawdir:
            os.makedirs(self.rawdir, exist_ok=True)
            for b, h in ((0, self.h0), (1, self.h1)):
                for src in (self.stats[b], self.logs[b]):
                    out = h.run(f"cat {src}").stdout
                    with open(os.path.join(self.rawdir, f"{self.tag}_"
                              f"{os.path.basename(src).split('_', 3)[-1]}"),
                              "w") as f:
                        f.write(out)

    def gen_material(self, qid, k):
        """Dealer material for one qid (all attempts, both servers).
        Returns (seconds, peak RSS MiB)."""
        seed = os.urandom(16).hex()
        secs, rss = 0.0, 0.0
        hosts = [(self.h0, self.setup0, self.mat[0], "s1")]
        if self.cross:
            hosts.append((self.h1, self.setup1, self.mat[1], "s0"))
        for h, setup, mat, other in hosts:
            cmd = (f"OMP_NUM_THREADS={os.environ.get('P2RAG_DEALER_THREADS', '32')} /usr/bin/time -f 'TIME %e %M' "
                   f"{h.bin}/p2rag_dealer material --dir {setup} --out {mat} "
                   f"--N {self.N} --k {k} --queries 1 --attempts "
                   f"{self.attempts} --qid-start {qid} --seed {seed}{self.pf}")
            r = h.run(cmd)
            m = re.search(r"TIME ([\d.]+) (\d+)", r.stderr)
            if r.returncode != 0 or m is None:
                raise RuntimeError(f"dealer failed: {r.stderr[-400:]}")
            secs = max(secs, float(m.group(1)))
            rss = max(rss, int(m.group(2)) / 1024)
            if self.cross:
                h.run(f"rm -f {mat}/{other}/q*")
        if not self.mat_bytes_attempt[0]:
            for b, h in ((0, self.h0), (1, self.h1)):
                r = h.run(f"stat -c %s {self.mat[b]}/s{b}/q{qid}a0.bin")
                self.mat_bytes_attempt[b] = int(r.stdout.strip() or 0)
        return secs, rss

    def drop_material(self, qid):
        for b, h in ((0, self.h0), (1, self.h1)):
            h.run(f"rm -f {self.mat[b]}/s0/q{qid}a* {self.mat[b]}/s1/q{qid}a*")

    def user_cmd(self, k, user_id, nq, seed, out, defer):
        return (f"{self.bind_user} {self.h0.bin}/p2rag_user --host0 {self.ip[0]} "
                f"--port0 {self.port_u[0]} --host1 {self.ip[1]} --port1 "
                f"{self.port_u[1]} --queries {nq} --N {self.N} --k {k} "
                f"--x-file {self.setup0}/owner/X.bin --public "
                f"{self.setup0}/public.bin --layout-cache {self.layout_cache} "
                f"--out {out} --seed {seed} --user-id {user_id} "
                f"--defer-verify {1 if defer else 0}")

    def run_user(self, k, user_id):
        cmd = (f"rm -f {self.user_out}; "
               f"{self.bind_user} {self.h0.bin}/p2rag_user --host0 {self.ip[0]} "
               f"--port0 {self.port_u[0]} --host1 {self.ip[1]} --port1 "
               f"{self.port_u[1]} --queries 1 --N {self.N} --k {k} "
               f"--x-file {self.setup0}/owner/X.bin --public "
               f"{self.setup0}/public.bin --layout-cache {self.layout_cache} "
               f"--out {self.user_out} --seed {os.urandom(16).hex()} "
               f"--user-id {user_id} "
               f"--delay-ns {int(self.us_delay_ms * 1e6)} "
               f"--bw-bytes-per-s {self._bps(self.us_bw_mbps)}")
        r = self.h0.run(cmd, timeout=7200)
        out = self.h0.run(f"cat {self.user_out}").stdout.strip()
        row = json.loads(out.splitlines()[-1]) if out else {}
        return r.returncode, row, r.stdout[-800:] + r.stderr[-800:]

    def server_row(self, b, qid, tries=20):
        h = self.h0 if b == 0 else self.h1
        for _ in range(tries):
            out = h.run(f"cat {self.stats[b]}").stdout
            for line in out.splitlines():
                if line.strip():
                    st = json.loads(line)
                    if st.get("qid") == qid:
                        return st
            time.sleep(0.2)
        return {}


def f6_row(dep, point, phase, k, qid, uid, urc, urow, s0, s1, mat_s,
           mat_rss, a0, a1, b0, b1, probe, git):
    ph = ("dot", "shuffle", "level1", "level2", "level3", "final")

    def ssb(st):
        return sum(int(st.get(f"bytes_{p}", 0) or 0) for p in ph)
    failed = 1 if urow.get("failed") else 0
    verify_ok = 1 if (urc == 0 and urow.get("mismatches") == 0
                      and urow.get("pir_ok") == 1
                      and urow.get("pir_docs") == k) else 0
    cot_ok = max(a0[2], a1[2]) <= COTENANT_MAX
    if b0 is not None:
        cot_ok = cot_ok and max(b0[2], b1[2]) <= COTENANT_MAX
    row = {
        "point": point, "dep": dep.tag, "phase": phase,
        "valid": 1 if (verify_ok and cot_ok) else 0,
        "ts": int(time.time()), "git": git,
        "topology": "cross" if dep.cross else "local", "net": dep.net,
        "N": dep.N, "k": k, "threads": dep.threads,
        "attempts": dep.attempts,
        "ss_delay_ms": dep.ss_delay_ms, "ss_bw_mbps": dep.ss_bw_mbps,
        "us_delay_ms": dep.us_delay_ms, "us_bw_mbps": dep.us_bw_mbps,
        "qid": qid, "user_id": uid, "verify_ok": verify_ok,
        "mismatches": urow.get("mismatches", ""),
        "pir_docs": urow.get("pir_docs", ""), "failed": failed,
        "restarts": s0.get("restarts", ""),
        "u_total_ms": urow.get("u_total_ms", ""),
        "u_select_ms": urow.get("u_select_ms", ""),
        "u_release_ms": urow.get("u_release_ms", ""),
        "u_pir_ms": urow.get("u_pir_ms", ""),
        "u_pir_keygen_ms": urow.get("pir_keygen_ms", ""),
        "u_pir_transfer_ms": urow.get("pir_transfer_ms", ""),
        "u_pir_decode_ms": urow.get("pir_decode_ms", ""),
        "s0_select_ms": _ms(s0, "e2e_ns"), "s1_select_ms": _ms(s1, "e2e_ns"),
        "s0_check_ms": _ms(s0, "wait_check_ns"),
        "s0_serve_ms": _ms(s0, "serve_ns"),
        "s0_dot_ms": _ms(s0, "dot_wall_ns"),
        "s0_shuffle_ms": _ms(s0, "shuffle_wall_ns"),
        "s0_level1_ms": _ms(s0, "level1_wall_ns"),
        "s0_level2_ms": _ms(s0, "level2_wall_ns"),
        "s0_level3_ms": _ms(s0, "level3_wall_ns"),
        "s0_final_ms": _ms(s0, "final_wall_ns"),
        "s0_shim_wait_ms": (sum(float(s0.get(f"{p}_wait_ns", 0) or 0)
                                for p in ("dot", "shuffle", "level1",
                                          "level2", "level3", "final"))
                            / 1e6 if s0 else ""),
        "s0_pir_answer_ms": _ms(s0, "pir_answer_ns"),
        "s1_pir_answer_ms": _ms(s1, "pir_answer_ns"),
        "ss_rounds": s0.get("rounds_total", ""),
        "ss_s0_bytes": ssb(s0) if s0 else "",
        "ss_s1_bytes": ssb(s1) if s1 else "",
        "us_query_up_bytes": urow.get("u_query_up_bytes", ""),
        "us_query_down_bytes": urow.get("u_query_down_bytes", ""),
        "us_pir_up_bytes": urow.get("u_pir_up_bytes", ""),
        "us_pir_down_bytes": urow.get("u_pir_down_bytes", ""),
        "us_msgs_up": urow.get("u_msgs_up", ""),
        "us_msgs_down": urow.get("u_msgs_down", ""),
        "s0_prov_mb": _num(s0.get("provisioned_bytes"), 2**-20),
        "s0_used_mb": _num(s0.get("used_bytes"), 2**-20),
        "s1_prov_mb": _num(s1.get("provisioned_bytes"), 2**-20),
        "s1_used_mb": _num(s1.get("used_bytes"), 2**-20),
        "s0_mat_file_mb": dep.mat_bytes_attempt[0] / 2**20,
        "dealer_s": mat_s, "dealer_peak_rss_mb": mat_rss,
        "s0_peak_rss_mb": _num(s0.get("peak_rss_kb"), 1 / 1024),
        "s1_peak_rss_mb": _num(s1.get("peak_rss_kb"), 1 / 1024),
        "u_peak_rss_mb": _num(urow.get("u_peak_rss_kb"), 1 / 1024),
        "load1_start": a0[0], "load1_end": a1[0],
        "mem_avail_gb_start": round(a0[1], 1),
        "mem_avail_gb_end": round(a1[1], 1),
        "cot_start": round(a0[2], 2), "cot_end": round(a1[2], 2),
    }
    for p in ph:
        row[f"ss_bytes_{p}"] = (int(s0.get(f"bytes_{p}", 0) or 0) +
                                int(s1.get(f"bytes_{p}", 0) or 0)) \
            if s0 else ""
    if b0 is not None:
        row.update({
            "peer_load1_start": b0[0], "peer_load1_end": b1[0],
            "peer_mem_avail_gb_start": round(b0[1], 1),
            "peer_mem_avail_gb_end": round(b1[1], 1),
            "peer_cot_start": round(b0[2], 2),
            "peer_cot_end": round(b1[2], 2)})
    if probe:
        row.update({"probe_rtt_ms": probe.get("rtt_med_ms", ""),
                    "probe_up_mbps": probe.get("up_mbps", ""),
                    "probe_down_mbps": probe.get("down_mbps", "")})
    return row


class F6Csv:
    """Appends rows to results/F6/<name>.csv (header row and the column
    table in columns.csv)."""

    def __init__(self, name, fields=None, results=F6_RESULTS):
        os.makedirs(results, exist_ok=True)
        self.path = os.path.join(results, name)
        self.fields = fields or F6_FIELDS
        new = not os.path.exists(self.path)
        self.f = open(self.path, "a", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=self.fields,
                                extrasaction="ignore")
        if new:
            self.w.writeheader()
        cols = os.path.join(results, "columns.csv")
        with open(cols, "w", newline="") as f:
            cw = csv.writer(f)
            cw.writerow(["column", "meaning"])
            cw.writerows(F6_COLUMNS)

    def write(self, row):
        self.w.writerow(row)
        self.f.flush()

    def prune_incomplete(self, measured=20, drop=()):
        """Removes the rows of points that have fewer than `measured`
        valid measured rows (an interrupted point reruns from scratch) and
        of the points named in drop."""
        done = self.done_points(measured) - set(drop)
        with open(self.path) as f:
            rows = list(csv.DictReader(f))
        keep = [r for r in rows if r["point"] in done]
        if len(keep) == len(rows):
            return
        self.f.close()
        with open(self.path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(keep)
        self.f = open(self.path, "a", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=self.fields,
                                extrasaction="ignore")
        print(f"pruned {len(rows) - len(keep)} rows of incomplete or "
              f"dropped points from {self.path}", flush=True)

    def done_points(self, measured=20):
        """Points with >= measured valid measured rows per deployment."""
        cnt = {}
        with open(self.path) as f:
            for r in csv.DictReader(f):
                if r.get("phase") == "measured" and r.get("valid") == "1":
                    key = (r["point"], r["dep"])
                    cnt[key] = cnt.get(key, 0) + 1
        pts = {}
        for (p, d), c in cnt.items():
            pts.setdefault(p, []).append(c)
        return {p for p, cs in pts.items() if min(cs) >= measured}


def run_f6_point(out, deps, point, k, git, lock_host, n_warm=2, n_meas=20,
                 batch=4, max_queries=None, probe=None, peer_state=True,
                 mat_budget_gb=80, sample=True):
    """Runs one point on started deployments: n_warm warm-up queries per
    deployment, then queries until each has n_meas valid measured ones.
    With two deployments their queries alternate. Returns the counts.
    lock_host None runs without the benchmark lock and sample False without
    the host-state samples (untimed runs: the restart study)."""
    import contextlib
    no_state = (0.0, 0.0, 0.0)
    # The lock is held for the whole point (one wait per point; the
    # material of each batch is generated while holding it, between
    # queries, never during one).
    with (BenchLock(lock_host) if lock_host is not None
          else contextlib.nullcontext()):
        return _run_f6_point_locked(
            out, deps, point, k, git, n_warm, n_meas, batch, max_queries,
            probe, peer_state, mat_budget_gb, sample, no_state)


def _run_f6_point_locked(out, deps, point, k, git, n_warm, n_meas, batch,
                         max_queries, probe, peer_state, mat_budget_gb, sample,
                         no_state):
    import contextlib
    # P2RAG_MAX_QUERIES raises the default cap (a busy shared host makes
    # most queries invalid by the co-tenant rule).
    max_queries = max_queries or int(os.environ.get("P2RAG_MAX_QUERIES", 0)) \
        or 3 * (n_warm + n_meas)
    done = {d.tag: 0 for d in deps}
    sent = {d.tag: 0 for d in deps}
    start = {d.tag: d.qid for d in deps}
    uid = random.randrange(1, 2**40)
    while min(done.values()) < n_meas:
        open_deps = [d for d in deps if done[d.tag] < n_meas and
                     sent[d.tag] < max_queries]
        if not open_deps:
            break
        # Batch size: at most `batch` queries and mat_budget_gb of material
        # (known after the first query of each deployment).
        per_q = max((d.mat_bytes_attempt[0] + d.mat_bytes_attempt[1]) *
                    d.attempts / 1e9 for d in open_deps)
        cap = 1 if per_q == 0 else max(1, min(batch,
                                              int(mat_budget_gb // per_q)))
        todo = []
        while len(todo) < cap:
            added = False
            for d in open_deps:
                if len(todo) < cap and sent[d.tag] < max_queries and \
                        done[d.tag] + sum(1 for x in todo if x is d) < \
                        n_meas + max(0, n_warm - (d.qid - start[d.tag])):
                    todo.append(d)
                    sent[d.tag] += 1
                    added = True
            if not added:
                break
        if not todo:
            break
        # Material per query, outside the lock and the timed region.
        qids, mats = [], []
        for i, d in enumerate(todo):
            qid = d.qid + sum(1 for x in todo[:i] if x is d)
            mats.append(d.gen_material(qid, k))
            qids.append(qid)
        with contextlib.nullcontext():
            for d, qid, (msecs, mrss) in zip(todo, qids, mats):
                phase = "warmup" if qid - start[d.tag] < n_warm else \
                    "measured"
                a0 = d.h0.state() if sample else no_state
                b0 = d.h1.state() if d.cross and peer_state and sample \
                    else None
                uid += 1
                urc, urow, tail = d.run_user(k, uid)
                a1 = d.h0.state() if sample else no_state
                b1 = d.h1.state() if d.cross and peer_state and sample \
                    else None
                if urow.get("qid") is not None and urow["qid"] != qid:
                    raise RuntimeError(f"qid desync: user {urow['qid']} "
                                       f"driver {qid}")
                d.qid = qid + 1
                s0 = d.server_row(0, qid)
                s1 = d.server_row(1, qid)
                row = f6_row(d, point, phase, k, qid, uid, urc, urow, s0, s1,
                             msecs, mrss, a0, a1, b0, b1, probe, git)
                out.write(row)
                d.drop_material(qid)
                if not row["verify_ok"] and not row["failed"]:
                    raise PointInvalid(f"[{point}/{d.tag}] q{qid} failed "
                                       f"verification (rc {urc}): {tail}")
                if phase == "measured" and row["valid"]:
                    done[d.tag] += 1
                if not sample and qid % 50:
                    continue
                print(f"  [{point}/{d.tag}] q{qid} {phase} "
                      f"u_total={row['u_total_ms']} ms valid={row['valid']} "
                      f"cot={row['cot_start']}/{row['cot_end']} "
                      f"done={done[d.tag]}", flush=True)
        for d in deps:
            if not d.alive():
                raise RuntimeError(f"deployment {d.tag} died")
    return done


# Each server is bound to its NUMA node (all of the node's hardware
# threads), so the scheduler can move a server thread off a core a
# co-tenant occupies; binding 36 threads to the node's 36 physical cores
# made every barrier wait for a descheduled thread.
F6_GROUP_MAX_N = 2**20
S0_BIND = os.environ.get("P2RAG_S0_BIND", "numactl --cpunodebind=0 --preferred=0")
S1_BIND = os.environ.get("P2RAG_S1_BIND", "numactl --cpunodebind=1 --preferred=1")
USER_BIND = "numactl --cpunodebind=0 --preferred=0"


def f6_setup(N, onetime, L=512):
    """The F6 corpus for N (synthetic, document length L), created once. Both
    servers' E.bin are one file (hard link), so the page cache holds E
    once for both servers."""
    d = os.path.join(REPO_SETUP, f"F6_N{N}" if L == 512 else f"F6_L{L}_N{N}")
    check_setup_layout(d)
    if os.path.exists(os.path.join(d, "public.bin")) and \
            os.path.exists(os.path.join(d, "s1", "K.bin")):
        return d
    shutil.rmtree(d, ignore_errors=True)
    r = subprocess.run(
        f"/usr/bin/time -f 'TIME %e %M' {BIN}/p2rag_dealer setup --dir {d} "
        f"--N {N} --L {L} --seed {os.urandom(16).hex()}", shell=True,
        capture_output=True, text=True)
    m = re.search(r"TIME ([\d.]+) (\d+)", r.stderr)
    if r.returncode != 0 or m is None:
        raise RuntimeError(f"setup failed: {r.stderr[-400:]}")
    e0, e1 = os.path.join(d, "s0", "E.bin"), os.path.join(d, "s1", "E.bin")
    same = subprocess.run(f"cmp -s {e0} {e1}", shell=True).returncode == 0
    if not same:
        raise RuntimeError("E.bin differs between the servers")
    os.remove(e1)
    os.link(e0, e1)

    def mb(p):
        return os.path.getsize(os.path.join(d, p)) / 2**20
    onetime.write({
        "ts": int(time.time()), "kind": "dealer_setup", "N": N,
        "host": "local", "seconds": float(m.group(1)),
        "peak_rss_mb": int(m.group(2)) / 1024,
        "E_mb": mb("s0/E.bin"), "B_mb": mb("s0/B.bin"),
        "K_mb": mb("s0/K.bin"), "store_mb": mb("s0/store.bin"),
        "note": f"L={L}; per server: E (shared file), B share, K shares, store"})
    return d


def f6_record_startup(onetime, dep, note=""):
    for b in (0, 1):
        st = dep.startup[b]
        onetime.write({
            "ts": int(time.time()), "kind": "server_startup", "N": dep.N,
            "host": dep.h0.name if b == 0 else dep.h1.name, "party": b,
            "threads": dep.threads,
            "peak_rss_mb": st.get("peak_rss_kb", 0) / 1024,
            "map_ms": st.get("map_ms"), "pretouch_ms": st.get("pretouch_ms"),
            "keys_ms": st.get("keys_ms"),
            "pir_layout_ms": st.get("pir_layout_ms"),
            "pir_layouts": st.get("pir_layouts"), "note": note})


def f6_ks(N, ks):
    return [k for k in ks if k <= N // 32]


TPUT_FIELDS = ["point", "N", "k", "P", "threads", "attempts", "queries_per_dep",
               "completed", "failed", "waves", "wall_s", "qps",
               "u_total_mean_ms", "u_total_p50_ms", "u_total_p95_ms",
               "dealer_s_total", "cot_max", "load1_max", "verify_ok"]


def _cpus(lo, n, ht):
    return ",".join(str(c) for c in list(range(lo, lo + n)) +
                    list(range(lo + ht, lo + ht + n)))


def f6_throughput(args, git):
    """P independent deployments on this host with 36/P threads per
    server, all running queries at once. Each wave generates W queries'
    material per deployment (outside the lock), then every deployment's
    user runs W queries back to back while all run concurrently (inside the
    lock); throughput is the completed queries over the summed wave wall
    times. Deployment i's S0 runs on node-0 cores [i*t, (i+1)*t) and their
    hardware-thread siblings, its S1 on the node-1 cores likewise. The user
    defers the plaintext check (--defer-verify) and the driver checks every
    query afterwards with --verify-rows, outside the timed region."""
    import concurrent.futures as cf
    import statistics
    out = F6Csv("throughput_queries.csv")
    summ = F6Csv("throughput.csv", TPUT_FIELDS)
    onetime = F6Csv("onetime.csv", F6_ONETIME_FIELDS)
    done = set()
    with open(summ.path) as f:
        for r in csv.DictReader(f):
            done.add(r["point"])
    local = Host()
    k = 16
    for N in [int(x) for x in args.ns.split(",")]:
        setup = f6_setup(N, onetime)
        for P in [int(x) for x in args.ps.split(",")]:
            point = f"tput_N{N}_P{P}"
            if point in done:
                continue
            wait_host()
            t = 36 // P
            deps = []
            for i in range(P):
                b0 = f"numactl --physcpubind={_cpus(i * t, t, 72)} --preferred=0"
                b1 = (f"numactl --physcpubind={_cpus(36 + i * t, t, 72)} "
                      f"--preferred=1")
                deps.append(Deployment(f"p{P}_{i}_N{N}", N, t, 1, local, local,
                                       setup, setup, b0, b1, USER_BIND,
                                       rawdir=os.path.join(F6_RESULTS, "raw"),
                                       qid_mark_dir=os.path.join(
                                           setup, "qid_marks_tput")))
            completed = failed = waves = 0
            wall = dealer_total = 0.0
            lat, cots, loads = [], [], []
            verify_all = True
            point_lock = BenchLock(local)
            try:
                for d in deps:
                    d.start()
                # One lock for the whole point (dealer waves included).
                point_lock.__enter__()
                per_q = 0.0
                # Servers start at their durable qid mark, so count the
                # queries of this point from each deployment's first qid.
                q0 = {d.tag: d.qid for d in deps}
                ran = lambda: min(d.qid - q0[d.tag] for d in deps)
                while ran() < args.tput_queries:
                    W = 1 if per_q == 0 else max(1, min(4, int(
                        args.mat_budget_gb // (P * per_q))))
                    W = min(W, args.tput_queries - ran())
                    jobs = [(d, d.qid + w) for d in deps for w in range(W)]
                    t_d = time.time()
                    with cf.ThreadPoolExecutor(8) as ex:
                        list(ex.map(lambda j: j[0].gen_material(j[1], k), jobs))
                    dealer_total += time.time() - t_d
                    per_q = (deps[0].mat_bytes_attempt[0] +
                             deps[0].mat_bytes_attempt[1]) / 1e9
                    seeds = [os.urandom(16).hex() for _ in deps]
                    outs = [f"/tmp/p2rag_f6_tput_{os.getpid()}_{i}.jsonl"
                            for i in range(P)]
                    for o in outs:
                        if os.path.exists(o):
                            os.remove(o)
                    if True:
                        a0 = local.state()
                        t0 = time.time()
                        procs = [subprocess.Popen(
                            d.user_cmd(k, random.randrange(1, 2**40), W,
                                       seeds[i], outs[i], True),
                            shell=True, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
                            for i, d in enumerate(deps)]
                        rcs = [p.wait() for p in procs]
                        t1 = time.time()
                        a1 = local.state()
                    waves += 1
                    wall += t1 - t0
                    cots += [a0[2], a1[2]]
                    loads += [a0[0], a1[0]]
                    for i, d in enumerate(deps):
                        rows = _user_rows(outs[i])
                        has_rows = any(not r.get("failed") for r in rows)
                        vr = subprocess.run("true", shell=True, capture_output=True,
                                            text=True) if not has_rows \
                            else subprocess.run(
                            f"{BIN}/p2rag_user --verify-rows {outs[i]} --N {N} "
                            f"--k {k} --x-file {setup}/owner/X.bin --seed "
                            f"{seeds[i]}", shell=True, capture_output=True,
                            text=True)
                        ok_rows = [r for r in rows if r.get("mismatches") == 0
                                   and r.get("pir_docs") == k]
                        n_failed = sum(1 for r in rows if r.get("failed"))
                        if vr.returncode != 0 or rcs[i] not in (0, 3) or \
                                len(ok_rows) + n_failed != W:
                            verify_all = False
                            raise PointInvalid(
                                f"{point}/{d.tag}: verify rc {vr.returncode} "
                                f"user rc {rcs[i]}: {vr.stdout[-300:]}")
                        for r in rows:
                            qid = r.get("qid")
                            s0 = d.server_row(0, qid)
                            s1 = d.server_row(1, qid)
                            row = f6_row(d, point, "measured", k, qid, 0,
                                         0 if not r.get("failed") else 3, r,
                                         s0, s1, "", "", a0, a1, None, None,
                                         None, git)
                            out.write(row)
                            if not r.get("failed"):
                                lat.append(float(r["u_total_ms"]))
                            d.drop_material(qid)
                        completed += len(ok_rows)
                        failed += n_failed
                        d.qid += W
                    print(f"  [{point}] wave {waves}: W={W} "
                          f"{t1 - t0:.2f}s cot {a0[2]:.1f}/{a1[2]:.1f} "
                          f"done {ran()}", flush=True)
            finally:
                if point_lock.p is not None:
                    point_lock.__exit__(None, None, None)
                for d in deps:
                    d.stop()
            lat.sort()
            summ.write({
                "point": point, "N": N, "k": k, "P": P, "threads": t,
                "attempts": 1, "queries_per_dep": args.tput_queries,
                "completed": completed, "failed": failed, "waves": waves,
                "wall_s": round(wall, 2),
                "qps": round(completed / wall, 3) if wall else "",
                "u_total_mean_ms": round(statistics.mean(lat), 1) if lat else "",
                "u_total_p50_ms": round(quant_f6(lat, .5), 1) if lat else "",
                "u_total_p95_ms": round(quant_f6(lat, .95), 1) if lat else "",
                "dealer_s_total": round(dealer_total, 1),
                "cot_max": max(cots) if cots else "",
                "load1_max": max(loads) if loads else "",
                "verify_ok": 1 if verify_all else 0})


def quant_f6(v, q):
    import math
    v = sorted(v)
    return v[min(len(v) - 1, max(0, int(math.ceil(q * len(v))) - 1))]


def f6_main(args, git):
    if args.stage == "tput":
        f6_throughput(args, git)
        return
    if args.stage == "abl":
        f6_ablation(args, git)
        return
    if args.stage == "largek":
        f6_largek(args, git)
        return
    if args.stage == "itpir":
        f6_largek(args, git, results=IT_RESULTS, prefix="it")
        return
    if args.stage == "net" and "," in args.net:
        for net in args.net.split(","):
            args.net = net
            f6_main(args, git)
            args.drop = ""  # dropped points are rerun by the first call only
        return
    out = F6Csv(args.csv)
    onetime = F6Csv("onetime.csv", F6_ONETIME_FIELDS)
    if args.stage != "restart":
        out.prune_incomplete(args.measured, [x for x in args.drop.split(",") if x])
    done = out.done_points(args.measured)
    local = Host()
    rawdir = os.path.join(F6_RESULTS, "raw")
    ns = [int(x) for x in args.ns.split(",")]
    ks = [int(x) for x in args.ks.split(",")]
    for N in ns:
        sfx = "" if args.L == 512 else f"_L{args.L}"
        if args.stage == "lat36":
            pts = [(f"lat_N{N}_k{k}_t{args.threads}{sfx}", k)
                   for k in f6_ks(N, ks)]
        elif args.stage == "lat1":
            pts = [(f"thr_N{N}_k{k}{sfx}", k) for k in f6_ks(N, ks)]
        elif args.stage == "net":
            pts = [(f"net_{args.net}_N{N}_k{k}", k) for k in f6_ks(N, ks)]
        elif args.stage == "restart":
            pts = [(f"restart_N{N}_k{k}", k) for k in f6_ks(N, ks)]
        else:
            raise SystemExit(f"unknown stage {args.stage}")
        pts = [(p, k) for p, k in pts if p not in done]
        if not pts:
            print(f"N={N}: all points done")
            continue
        wait_host()
        setup = f6_setup(N, onetime, args.L)
        if args.stage == "lat1":
            specs = [("t36", 36), ("t1", 1)]
        else:
            specs = [(f"t{args.threads}", args.threads)]
        net = args.net if args.stage == "net" else "none"
        deps = [Deployment(f"{tag}_N{N}_{net}{sfx}", N, t, args.attempts, local,
                           local, setup, setup, S0_BIND, S1_BIND, USER_BIND,
                           net=net, rawdir=rawdir) for tag, t in specs]
        try:
            for d in deps:
                d.start()
                f6_record_startup(onetime, d, note=f"{args.stage} {d.tag}")
            # The lock is held for all of N's points at once when they are
            # short (N <= 2^20, minutes), else per point.
            import contextlib
            group = N <= F6_GROUP_MAX_N and args.stage != "restart"
            glock = BenchLock(local) if group else contextlib.nullcontext()
            plock = None if group else local
            with glock:
                for p, k in pts:
                    try:
                        if args.stage == "restart":
                            # Not a timing measurement: no host samples and
                            # every verified query counts; the lock is held
                            # anyway so the study's load disturbs nobody.
                            run_f6_point(out, deps, p, k, git, local, n_warm=0,
                                         n_meas=args.measured, sample=False,
                                         max_queries=2 * args.measured,
                                         mat_budget_gb=args.mat_budget_gb)
                            continue
                        run_f6_point(out, deps, p, k, git, plock,
                                     n_warm=args.warmup, n_meas=args.measured,
                                     mat_budget_gb=args.mat_budget_gb)
                    except PointInvalid as e:
                        print(f"POINT INVALID: {e}", file=sys.stderr,
                              flush=True)
                        raise
        finally:
            for d in deps:
                d.stop()


ABL_RESULTS = os.environ.get("P2RAG_ABL_RESULTS",
                             os.path.join(ROOT, "results", "ablation"))


def f6_ablation(args, git):
    """Profile ablation: the retrieval profile (compiled table) against the
    general-rank baseline tables proto/profiles/baseline_<name>.txt, on the
    method of lat36 (one deployment per (N, profile), 2 warm-up and 20
    measured verified queries per k, the bench lock held per (N, profile)).
    Point tag abl_<profile>_N<N>_k<k>_t<threads>_L<L>."""
    out = F6Csv(args.csv, results=ABL_RESULTS)
    onetime = F6Csv("onetime.csv", F6_ONETIME_FIELDS, results=ABL_RESULTS)
    out.prune_incomplete(args.measured, [x for x in args.drop.split(",") if x])
    done = out.done_points(args.measured)
    local = Host()
    rawdir = os.path.join(ABL_RESULTS, "raw")
    ks = [int(x) for x in args.ks.split(",")]
    for N in [int(x) for x in args.ns.split(",")]:
        for prof in [x for x in args.profiles.split(",") if x]:
            pf = "" if prof == "retrieval" else os.path.join(
                ROOT, "proto", "profiles", f"baseline_{prof}.txt")
            if pf and not os.path.exists(pf):
                raise SystemExit(f"no profile table {pf}")
            pts = [(f"abl_{prof}_N{N}_k{k}_t{args.threads}_L{args.L}", k)
                   for k in f6_ks(N, ks)]
            pts = [(p, k) for p, k in pts if p not in done]
            if not pts:
                print(f"N={N} {prof}: all points done")
                continue
            wait_host()
            setup = f6_setup(N, onetime, args.L)
            d = Deployment(f"t{args.threads}_N{N}_{prof}_L{args.L}", N,
                           args.threads, args.attempts, local, local, setup,
                           setup, S0_BIND, S1_BIND, USER_BIND, rawdir=rawdir,
                           profile_file=pf)
            try:
                d.start()
                f6_record_startup(onetime, d, note=f"abl {prof}")
                with BenchLock(local):
                    for p, k in pts:
                        run_f6_point(out, [d], p, k, git, None,
                                     n_warm=args.warmup, n_meas=args.measured,
                                     mat_budget_gb=args.mat_budget_gb)
            finally:
                d.stop()


LK_RESULTS = os.path.join(ROOT, "results", "largek")
IT_RESULTS = os.path.join(ROOT, "results", "itpir")


def f6_largek(args, git, results=LK_RESULTS, prefix="lk"):
    """Large-k sweep: the compiled table, including the large-k rows above
    k = 1024 (no k <= N/32 filter), on the method of lat36 (one deployment
    per N, 2 warm-up and --measured verified queries per k, the bench lock
    held per N). Point tag lk_N<N>_k<k>_t<threads>_L<L>."""
    out = F6Csv(args.csv, results=results)
    onetime = F6Csv("onetime.csv", F6_ONETIME_FIELDS, results=results)
    out.prune_incomplete(args.measured, [x for x in args.drop.split(",") if x])
    done = out.done_points(args.measured)
    local = Host()
    rawdir = os.path.join(results, "raw")
    ks = [int(x) for x in args.ks.split(",")]
    for N in [int(x) for x in args.ns.split(",")]:
        pts = [(f"{prefix}_N{N}_k{k}_t{args.threads}_L{args.L}", k)
               for k in ks if k <= N // 4]
        pts = [(p, k) for p, k in pts if p not in done]
        if not pts:
            print(f"N={N}: all points done")
            continue
        wait_host()
        setup = f6_setup(N, onetime, args.L)
        d = Deployment(f"{prefix}_t{args.threads}_N{N}_L{args.L}", N, args.threads,
                       args.attempts, local, local, setup, setup, S0_BIND,
                       S1_BIND, USER_BIND, rawdir=rawdir)
        try:
            d.start()
            f6_record_startup(onetime, d, note=f"{args.stage} t{args.threads}")
            with BenchLock(local):
                for p, k in pts:
                    # Material per query is known after the first query;
                    # reset it so each k sizes its own batches.
                    d.mat_bytes_attempt = [0, 0]
                    run_f6_point(out, [d], p, k, git, None,
                                 n_warm=args.warmup, n_meas=args.measured,
                                 mat_budget_gb=args.mat_budget_gb)
        finally:
            d.stop()


def main():
    global CSV_FILE
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["single", "sanity", "matrix", "f6"])
    ap.add_argument("--csv", required=True)
    ap.add_argument("--N", type=int, default=16384)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--threads", type=int, default=36)
    ap.add_argument("--delay-ms", type=float, default=0)
    ap.add_argument("--bw-mbps", type=float, default=0)
    ap.add_argument("--queries", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--ties", action="store_true")
    ap.add_argument("--setup", default="",
                    help="use this setup dir instead of REPO_SETUP/N<N>")
    ap.add_argument("--tag", default="")
    # F6 harness (kind f6).
    ap.add_argument("--stage", default="lat36",
                    help="f6: lat36 | lat1 (1 vs 36 threads, interleaved) | net")
    ap.add_argument("--ns", default="16384,65536,262144,1048576,4194304")
    ap.add_argument("--ks", default="1,10,16,100,1024")
    ap.add_argument("--net", default="none", help="f6 net: " + ",".join(NETS))
    ap.add_argument("--attempts", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--measured", type=int, default=20)
    ap.add_argument("--ps", default="1,4,36", help="f6 tput: deployments")
    ap.add_argument("--L", type=int, default=512, help="f6: document length")
    ap.add_argument("--drop", default="",
                    help="f6: points whose rows are deleted and rerun")
    ap.add_argument("--tput-queries", type=int, default=100)
    ap.add_argument("--mat-budget-gb", type=float, default=120)
    ap.add_argument("--profiles", default="retrieval,gr_p2",
                    help="f6 abl: retrieval and baseline_<name>.txt tables")
    args = ap.parse_args()
    if args.kind == "f6":
        f6_main(args, git_hash())
        return

    git = git_hash()
    cleanup_stale_material()
    done = set()
    if os.path.exists(args.csv):
        with open(args.csv) as f:
            for r in csv.DictReader(f):
                done.add(r["run_id"].rsplit("_q", 1)[0])
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    csv_path = args.csv
    if not os.path.isabs(csv_path) and not csv_path.startswith("results/"):
        csv_path = os.path.join(ROOT, "results", csv_path)
    csv_path = os.path.abspath(csv_path)
    new_csv = not os.path.exists(csv_path)
    csvf = open(csv_path, "a", newline="")
    CSV_FILE = csvf
    csvw = csv.DictWriter(csvf, fieldnames=CSV_FIELDS)
    if new_csv:
        csvw.writeheader()

    if args.kind == "single":
        setup = args.setup if args.setup else ensure_setup(args.N, args.ties)
        bw = int(args.bw_mbps * 1e6 / 8) if args.bw_mbps > 0 else 0
        tag = args.tag or (f"single_N{args.N}_k{args.k}"
                           f"_t{args.threads}_d{args.delay_ms}"
                           f"_bw{args.bw_mbps}")
        run_point(csvw, git, args.N, args.k, args.threads,
                  int(args.delay_ms * 1e6), bw, args.queries, setup, tag,
                  done)
    elif args.kind == "sanity":
        for N, qn in ((2**14, 20), (2**18, 3)):
            setup = ensure_setup(N)
            tag = f"sanity_N{N}_k16"
            run_point(csvw, git, N, 16, 8, 0, 0, qn, setup, tag, done)
    elif args.kind == "matrix":
        # Latency matrix: N x k x RTT x 5 repeats on the fixed profile
        # table (the dealer and servers resolve (N, k) from the table).
        for N in (2**14, 2**16, 2**18, 2**20):
            setup = ensure_setup(N)
            for k in (1, 16, 100, 1024):
                if k > N // 32:
                    continue
                for d in (0.0, 0.5, 5.0, 16.5):
                    tag = f"mx_N{N}_k{k}_t36_d{d}"
                    try:
                        run_point(csvw, git, N, k, 36, int(d * 1e6), 0,
                                  args.repeats, setup, tag, done)
                    except RuntimeError as e:
                        print(f"  [{tag}] FAILED: {e}", file=sys.stderr)
            copy_results()
    csvf.close()
    copy_results()
    print("done")


if __name__ == "__main__":
    main()
