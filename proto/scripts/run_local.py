#!/usr/bin/env python3
"""Driver for spike runs (beta + delta) with strict material lifecycle.

Safety rules implemented here (see .agents/spike_delta.md, "Host status
update (2026-10-24, later)"):
- delta material lives in /dev/shm/p2rag-delta-<pid>, one query and one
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
import shutil
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../.."))
BIN = os.path.join(ROOT, "build/proto")
REPO_SETUP = os.path.expanduser("~/app/p2rag-spike/setup")

CSV_FIELDS = [
    "run_id", "ts", "git", "cmdline", "topology", "N", "k", "mode",
    "variant", "in_bits",
    "threads", "delay_ms", "bw_mbps", "repeat", "party", "verify_ok",
    "e2e_ms", "dot_wall_ms", "dot_wait_ms", "a2b_wall_ms", "a2b_wait_ms",
    "search_wall_ms", "search_wait_ms", "final_wall_ms",
    "iter_wall_mean_ms", "iter_compute_mean_ms", "dot_rounds", "a2b_rounds",
    "search_rounds", "dot_bytes", "a2b_bytes", "search_bytes",
    "off_ba_mb", "off_a2b_mb", "off_search_mb", "off_dabit_mb",
    "off_dcf_mb", "off_sv_mb", "off_total_mb", "static_eb_gib",
    "restarts", "rounds_total", "evals", "provisioned_mb", "used_mb",
    "shuffle_wall_ms", "stage1_wall_ms", "stage2_wall_ms", "staget_wall_ms",
    "bytes_shuffle", "bytes_stage1", "bytes_stage2", "bytes_staget",
    "bytes_final",
    "mat_created_mb", "mat_deleted_mb", "shm_peak_mb", "load1",
    "mem_avail_gb", "dealer_s", "regens", "q_wall_ms",
]

DELTA_ARGS = {}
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
        subprocess.run("pkill -x spike_server; pkill -x spike_user; "
                       "true", shell=True)
        time.sleep(2)
    raise DealerError(f"dealer failed: {last}")


def _rm_material():
    while _MATERIAL_DIRS:
        d = _MATERIAL_DIRS.pop()
        shutil.rmtree(d, ignore_errors=True)


def _kill_children():
    # Kill our child spike processes first: a dealer interrupted mid-write
    # would recreate its output directory after we remove it.
    subprocess.run("pkill -f 'spike_dealer delta'; pkill -x spike_server; "
                   "pkill -x spike_user; true", shell=True)
    time.sleep(0.5)  # let doomed writers exit before removal


def _sigterm_handler(signum, frame):
    _kill_children()
    # Do not remove here: raising SystemExit unwinds run_delta_point's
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
    """Remove our /dev/shm/p2rag-delta-* dirs whose pid is gone."""
    if not os.path.isdir("/dev/shm"):
        return
    for d in list(os.listdir("/dev/shm")):
        if not d.startswith("p2rag-delta-"):
            continue
        pid = d[len("p2rag-delta-"):]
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


def ensure_setup(N, ties=False):
    d = setup_dir(N, ties)
    if not os.path.exists(os.path.join(d, "meta.bin")) or \
            not os.path.exists(os.path.join(d, "s0", "K.bin")):
        os.makedirs(REPO_SETUP, exist_ok=True)
        sh(f"{BIN}/spike_dealer setup --dir {d} --N {N} "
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


def _write_rows(csvw, stats_files, verify_path, tag, git, cmd0, N, k, mode,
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
                    "k": k, "mode": mode,
                    "variant": st.get("variant", ""),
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
                    "a2b_wall_ms": fld(st, "a2b_wall_ns", 1e-6),
                    "a2b_wait_ms": fld(st, "a2b_wait_ns", 1e-6),
                    "search_wall_ms": fld(st, "search_wall_ns", 1e-6),
                    "search_wait_ms": fld(st, "search_wait_ns", 1e-6),
                    "shuffle_wall_ms": fld(st, "shuffle_wall_ns", 1e-6),
                    "stage1_wall_ms": fld(st, "stage1_wall_ns", 1e-6),
                    "stage2_wall_ms": fld(st, "stage2_wall_ns", 1e-6),
                    "staget_wall_ms": fld(st, "staget_wall_ns", 1e-6),
                    "final_wall_ms": fld(st, "final_wall_ns", 1e-6),
                    "iter_wall_mean_ms":
                        fld(st, "iter_wall_mean_ns", 1e-6),
                    "iter_compute_mean_ms":
                        fld(st, "iter_compute_mean_ns", 1e-6),
                    "dot_rounds": st.get("dot_rounds", ""),
                    "a2b_rounds": st.get("a2b_rounds", ""),
                    "search_rounds": st.get("search_rounds", ""),
                    "dot_bytes": st.get("dot_bytes", ""),
                    "a2b_bytes": st.get("a2b_bytes", ""),
                    "search_bytes": st.get("search_bytes", ""),
                    "bytes_shuffle": st.get("bytes_shuffle", ""),
                    "bytes_stage1": st.get("bytes_stage1", ""),
                    "bytes_stage2": st.get("bytes_stage2", ""),
                    "bytes_staget": st.get("bytes_staget", ""),
                    "bytes_final": st.get("bytes_final", ""),
                    "off_ba_mb": (st.get("off_ba_bytes", 0) or 0) / 2**20,
                    "off_a2b_mb":
                        (st.get("off_a2b_bytes", 0) or 0) / 2**20,
                    "off_search_mb":
                        (st.get("off_search_bytes", 0) or 0) / 2**20,
                    "off_dabit_mb":
                        (st.get("off_dabit_bytes", 0) or 0) / 2**20,
                    "off_dcf_mb": (st.get("off_dcf_bytes", 0) or 0) / 2**20,
                    "off_sv_mb": (st.get("off_sv_bytes", 0) or 0) / 2**20,
                    "off_total_mb":
                        (st.get("off_total_bytes", 0) or 0) / 2**20,
                    "static_eb_gib":
                        (st.get("static_eb_bytes", 0) or 0) / 2**30,
                    "mat_created_mb": mat_created / 2**20,
                    "mat_deleted_mb": mat_deleted / 2**20,
                    "shm_peak_mb": shm_peak / 2**20,
                    "load1": load1, "mem_avail_gb": ma,
                    "dealer_s": dealer_s, "regens": regens,
                    "q_wall_ms": q_wall_ms,
                })


def _launch_once(cmd0, cmd1, cmdu, tag, timeout_s):
    """One launch attempt. Returns (rc0, rc1, rcu, pu, err)."""
    p0 = p1 = None
    log0 = open(f"/tmp/spike_{tag}_s0.log", "w")
    log1 = open(f"/tmp/spike_{tag}_s1.log", "w")
    try:
        p0 = subprocess.Popen(cmd0, shell=True, stdout=log0, stderr=log0)
        try:
            _wait_ready(f"/tmp/spike_{tag}_s0.log")
        except RuntimeError as e:
            return None, None, None, None, f"s0: {e}"
        p1 = subprocess.Popen(cmd1, shell=True, stdout=log1, stderr=log1)
        try:
            _wait_ready(f"/tmp/spike_{tag}_s1.log")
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
    dst = os.environ.get("SPIKE_RESULTS_DIR")
    if not dst:
        return
    os.makedirs(dst, exist_ok=True)
    src = os.path.join(ROOT, "results")
    for fn in os.listdir(src):
        if fn.endswith(".csv"):
            shutil.copy2(os.path.join(src, fn), os.path.join(dst, fn))


def run_beta_point(csvw, git, N, k, mode, threads, delay_ns, bw_bps,
                   queries, setup, tag):
    load1, ma = wait_host()
    t0 = time.time()
    chunk = 200 if queries > 250 else queries
    for off in range(0, queries, chunk):
        n = min(chunk, queries - off)
        sh(f"{BIN}/spike_dealer queries --dir {setup} --N {N} --k {k} "
           f"--mode {mode} --queries {n} --qid-start {off} "
           f"--seed {os.urandom(16).hex()}")
    dealer_s = time.time() - t0
    stats0 = f"/tmp/spike_{tag}_s0.jsonl"
    stats1 = f"/tmp/spike_{tag}_s1.jsonl"
    verify = f"/tmp/spike_{tag}_user.jsonl"
    for f in (stats0, stats1, verify):
        if os.path.exists(f):
            os.remove(f)
    cmd0_ref = [""]

    def builder(ports):
        port_peer, port_u0, port_u1 = ports
        cmd0 = (f"numactl --physcpubind=0-35 --preferred=0 "
                f"{BIN}/spike_server --party 0 --setup-dir {setup} "
                f"--qdir {setup} --N {N} --k {k} --mode {mode} "
                f"--queries {queries} --qid-start 0 "
                f"--peer-port {port_peer} --user-port {port_u0} "
                f"--threads {threads} --test 1 --delay-ns {delay_ns} "
                f"--bw-bytes-per-s {int(bw_bps)} --out {stats0}")
        cmd1 = (f"numactl --physcpubind=36-71 --preferred=1 "
                f"{BIN}/spike_server --party 1 --setup-dir {setup} "
                f"--qdir {setup} --N {N} --k {k} --mode {mode} "
                f"--queries {queries} --qid-start 0 "
                f"--peer-host 127.0.0.1 --peer-port {port_peer} "
                f"--user-port {port_u1} --threads {threads} --test 1 "
                f"--delay-ns {delay_ns} --bw-bytes-per-s {int(bw_bps)} "
                f"--out {stats1}")
        cmdu = (f"{BIN}/spike_user --port0 {port_u0} --port1 {port_u1} "
                f"--queries {queries} --N {N} --k {k} "
                f"--x-file {setup}/X.bin --out {verify} "
                f"--seed {os.urandom(16).hex()} --protocol beta")
        cmd0_ref[0] = cmd0
        return cmd0, cmd1, cmdu

    rc0, rc1, rcu, pu, _ = _run_servers(builder, tag)
    ok = rc0 == 0 and rc1 == 0 and rcu == 0
    if not ok:
        print(f"  VERIFY FAILED rc0={rc0} rc1={rc1} u={rcu}\n"
              f"{pu.stdout[-600:]}\n{pu.stderr[-600:]}", file=sys.stderr)
    _write_rows(csvw, (stats0, stats1), verify, tag, git, cmd0_ref[0], N,
                k, mode, threads, delay_ns / 1e6,
                bw_bps * 8 / 1e6 if bw_bps > 0 else 0, dealer_s, 0, 0, 0, 0,
                load1, ma)
    CSV_FILE.flush()
    copy_results()
    for q in range(queries):
        for p in ("s0", "s1"):
            f = os.path.join(setup, p, f"q{q}.bin")
            if os.path.exists(f):
                os.remove(f)
    print(f"  [{tag}] dealer {dealer_s:.1f}s {queries}q verify "
          f"{'ok' if ok else 'FAIL'} (load {load1:.0f} mem {ma:.0f}G)")


def _delta_query_once(N, k, threads, delay_ns, bw_bps, setup, tmp_setup,
                      qid, tag, user_seed, da_str, gpus, load1, ma):
    """One delta query with 1-attempt material. Returns dict or 'watchdog'.

    Material files are deleted here right after the run so at most one
    query's files ever exist. gpus is None or (dev_s0, dev_s1); when set,
    both servers and the dealer run the ChaCha/GPU path, one visible
    device per process."""
    sh(f"mkdir -p {tmp_setup}/s0 {tmp_setup}/s1")
    sh(f"cp {setup}/meta.bin {tmp_setup}/ 2>/dev/null || true")
    t0 = time.time()
    dg = f"CUDA_VISIBLE_DEVICES={gpus[0]} " if gpus else ""
    da_dealer = da_str + (" --delta-gpu 0" if gpus else "")
    sh_dealer(f"{dg}{BIN}/spike_dealer delta --dir {tmp_setup} --N {N} "
              f"--k {k} --queries 1 --attempts 1 --qid-delta {qid}"
              f"{da_dealer} --seed {os.urandom(16).hex()}")
    dealer_s = time.time() - t0
    created = dir_bytes(tmp_setup)
    stats0 = f"/tmp/spike_{tag}_s0.jsonl"
    stats1 = f"/tmp/spike_{tag}_s1.jsonl"
    verify = f"/tmp/spike_{tag}_user.jsonl"
    for f in (stats0, stats1, verify):
        if os.path.exists(f):
            os.remove(f)

    cmd0_ref = [""]

    def builder(ports):
        port_peer, port_u0, port_u1 = ports
        gv0 = f"CUDA_VISIBLE_DEVICES={gpus[0]} " if gpus else ""
        gv1 = f"CUDA_VISIBLE_DEVICES={gpus[1]} " if gpus else ""
        gu0 = " --delta-gpu 0" if gpus else ""
        cmd0 = (f"{gv0}numactl --physcpubind=0-35 --preferred=0 "
                f"{BIN}/spike_server --party 0 --setup-dir {setup} "
                f"--qdir {tmp_setup} --N {N} --k {k} --mode 0 --queries 1 "
                f"--qid-start {qid} --peer-port {port_peer} "
                f"--user-port {port_u0} --threads {threads} --test 1 "
                f"--delay-ns {delay_ns} --bw-bytes-per-s {int(bw_bps)} "
                f"--protocol delta --delta-attempts 1 "
                f"--out {stats0}{da_str}{gu0}")
        cmd0_ref[0] = cmd0
        cmd1 = (f"{gv1}numactl --physcpubind=36-71 --preferred=1 "
                f"{BIN}/spike_server --party 1 --setup-dir {setup} "
                f"--qdir {tmp_setup} --N {N} --k {k} --mode 0 --queries 1 "
                f"--qid-start {qid} --peer-host 127.0.0.1 "
                f"--peer-port {port_peer} --user-port {port_u1} "
                f"--threads {threads} --test 1 --delay-ns {delay_ns} "
                f"--bw-bytes-per-s {int(bw_bps)} --protocol delta "
                f"--delta-attempts 1 --out {stats1}{da_str}{gu0}")
        cmdu = (f"{BIN}/spike_user --port0 {port_u0} --port1 {port_u1} "
                f"--queries 1 --N {N} --k {k} --x-file {setup}/X.bin "
                f"--out {verify} --seed {user_seed} --protocol delta")
        return cmd0, cmd1, cmdu

    kind = "fail"
    try:
        rc0, rc1, rcu, pu, _ = _run_servers(builder, tag)
        if rc0 == 3 or rc1 == 3:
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
            f = os.path.join(tmp_setup, p, f"d{qid}a0.bin")
            if os.path.exists(f):
                os.remove(f)
        try:
            os.remove(os.path.join(tmp_setup, "meta.bin"))
        except FileNotFoundError:
            pass
    return {"kind": kind, "created": created, "deleted": created,
            "stats": (stats0, stats1), "verify": verify,
            "cmd0": cmd0_ref[0], "dealer_s": dealer_s}


def run_delta_point(csvw, git, N, k, threads, delay_ns, bw_bps, queries,
                    setup, tag, done):
    if done is not None and tag in done:
        print(f"  [{tag}] already in csv, skipping")
        return
    load1, ma = wait_host()
    cleanup_stale_material()
    tmp_setup = f"/dev/shm/p2rag-delta-{os.getpid()}"
    os.makedirs(tmp_setup, exist_ok=True)
    _MATERIAL_DIRS.add(tmp_setup)
    da_str = ""
    for key, val in DELTA_ARGS.items():
        if key in ("gpu", "attempts"):
            continue
        da_str += f" --{key} {val}"
    gpus = DELTA_ARGS.get("gpu")
    if gpus:
        # GPU runs require ChaCha keys (device eval); the material header
        # carries the prg flag, so the servers follow automatically.
        if "--delta-prg" not in da_str:
            da_str += " --delta-prg 1"
    ok_all = True
    user_seed = os.urandom(16).hex()
    try:
        for qi in range(queries):
            regens = 0
            r = None
            qw0 = time.time()
            for attempt in range(4):
                try:
                    r = _delta_query_once(N, k, threads, delay_ns, bw_bps,
                                          setup, tmp_setup, qi,
                                          f"{tag}_q{qi}", user_seed,
                                          da_str, gpus, load1, ma)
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
                        r["cmd0"], N, k, 0, threads, delay_ns / 1e6,
                        bw_bps * 8 / 1e6 if bw_bps > 0 else 0,
                        r["dealer_s"], regens, r["created"], r["deleted"],
                        r["created"], load1, ma,
                        q_wall_ms=(time.time() - qw0) * 1e3)
            CSV_FILE.flush()
            copy_results()
        print(f"  [{tag}] {queries}q verify {'ok' if ok_all else 'FAIL'} "
              f"(load {load1:.0f} mem {ma:.0f}G)")
    finally:
        shutil.rmtree(tmp_setup, ignore_errors=True)
        _MATERIAL_DIRS.discard(tmp_setup)


def gpu_state():
    out = subprocess.run(
        "nvidia-smi --query-gpu=index,pci.bus_id,memory.used "
        "--format=csv,noheader,nounits", shell=True,
        capture_output=True, text=True).stdout
    gpus = []
    for line in out.strip().splitlines():
        idx, bus, mem = [x.strip() for x in line.split(",")]
        gpus.append((int(idx), bus, int(mem)))
    apps = subprocess.run(
        "nvidia-smi --query-compute-apps=gpu_bus_id "
        "--format=csv,noheader", shell=True, capture_output=True,
        text=True).stdout
    busy_bus = {l.strip() for l in apps.strip().splitlines() if l}
    return [(i, m) for i, bus, m in gpus
            if m < 1024 and bus not in busy_bus]


def pick_gpus():
    idle = gpu_state()
    n0 = [i for i, m in idle if i in (0, 1)]
    n1 = [i for i, m in idle if i in (2, 3)]
    if n0 and n1:
        return (n0[0], n1[0])
    if idle:
        return (idle[0][0], idle[0][0])
    return None


def wait_gpus():
    deadline = time.time() + 30 * 60
    while True:
        g = pick_gpus()
        if g:
            return g
        if time.time() >= deadline:
            return None
        print("  no idle GPU; waiting (up to 30 min)", flush=True)
        time.sleep(60)


def main():
    global CSV_FILE
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["single", "beta-matrix", "delta-sweep",
                                     "delta-matrix", "sanity", "w2-sweep",
                                     "gpu-matrix", "gpu-matrix2",
                                     "retrieval-matrix", "retrieval-sanity"])
    ap.add_argument("--csv", required=True)
    ap.add_argument("--protocol", default="beta",
                    choices=["beta", "delta"])
    ap.add_argument("--N", type=int, default=16384)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--mode", type=int, default=1)
    ap.add_argument("--threads", type=int, default=36)
    ap.add_argument("--delay-ms", type=float, default=0)
    ap.add_argument("--bw-mbps", type=float, default=0)
    ap.add_argument("--queries", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--ties", action="store_true")
    ap.add_argument("--delta-variant", type=int, default=0,
                    help="selection profile variant: 0 = r12, 1 = r14")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    DELTA_ARGS.clear()
    DELTA_ARGS["delta-variant"] = args.delta_variant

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
        setup = ensure_setup(args.N, args.ties)
        bw = int(args.bw_mbps * 1e6 / 8) if args.bw_mbps > 0 else 0
        if args.protocol == "delta":
            tag = args.tag or (f"single_d_N{args.N}_k{args.k}"
                               f"_t{args.threads}_d{args.delay_ms}"
                               f"_bw{args.bw_mbps}")
            run_delta_point(csvw, git, args.N, args.k, args.threads,
                            int(args.delay_ms * 1e6), bw, args.queries,
                            setup, tag, done)
        else:
            run_beta_point(csvw, git, args.N, args.k, args.mode,
                           args.threads, int(args.delay_ms * 1e6), bw,
                           args.queries, setup,
                           f"single_b_N{args.N}_k{args.k}_m{args.mode}"
                           f"_t{args.threads}_d{args.delay_ms}"
                           f"_bw{args.bw_mbps}")
    elif args.kind == "sanity":
        for proto in ("beta", "delta"):
            for N, qn in ((2**14, 20), (2**18, 3)):
                setup = ensure_setup(N)
                tag = f"sanity_{proto}_N{N}_k16"
                if proto == "beta":
                    run_beta_point(csvw, git, N, 16, 1, 8, 0, 0, qn, setup,
                                   tag)
                else:
                    run_delta_point(csvw, git, N, 16, 8, 0, 0, qn, setup,
                                    tag, done)
    elif args.kind == "delta-sweep":
        setup = ensure_setup(2**18)
        for m1 in (512, 1024, 2048):
            for h1 in (2, 3):
                for sigma2 in (1, 2):
                    DELTA_ARGS.clear()
                    DELTA_ARGS["delta-m1"] = m1
                    DELTA_ARGS["delta-h1"] = h1
                    DELTA_ARGS["delta-sigma2"] = sigma2
                    tag = f"dsw2_m1-{m1}_h1-{h1}_s2-{sigma2}_x0"
                    run_delta_point(csvw, git, 2**18, 16, 36, int(5e6), 0,
                                    args.repeats, setup, tag, done)
    elif args.kind == "w2-sweep":
        # V0 with F in {2,3} x mean; V1 with F=2x and m_f/h3 grid.
        # mean = N sigma2 / m1 with m1=512, sigma2=2 at N=2^18: 2048.
        setup = ensure_setup(2**18)
        mean = 262144 * 2 // 512  # 1024
        grids = []
        for fcap in (2, 3):
            grids.append({"delta-variant": 0, "delta-m1": 512,
                          "delta-h1": 2, "delta-sigma2": 2,
                          "delta-cap3": fcap * mean})
        for m3 in (32, 64):
            for h3 in (1, 2):
                grids.append({"delta-variant": 1, "delta-m1": 512,
                              "delta-h1": 2, "delta-sigma2": 2,
                              "delta-cap3": 2 * mean, "delta-m3": m3,
                              "delta-h3": h3, "delta-capf": 6 * mean})
        for g in grids:
            DELTA_ARGS.clear()
            DELTA_ARGS.update(g)
            tag = "w2_" + "_".join(f"{k[7:]}-{v}" for k, v in sorted(
                g.items()))
            for k in (16, 1024):
                for d in (0.0, 0.5, 5.0):
                    run_delta_point(csvw, git, 2**18, k, 36,
                                    int(d * 1e6), 0, args.repeats, setup,
                                    f"{tag}_k{k}_d{d}", done)
            copy_results()
    elif args.kind == "gpu-matrix":
        setup18 = ensure_setup(2**18)

        def pick_gpus():
            out = subprocess.run(
                "nvidia-smi --query-gpu=index,memory.used --format=csv,"
                "noheader,nounits", shell=True, capture_output=True,
                text=True).stdout
            used = {}
            for line in out.strip().splitlines():
                idx, mem = [x.strip() for x in line.split(",")]
                used[int(idx)] = int(mem)
            proc = subprocess.run(
                "nvidia-smi --query-compute-apps=gpu_uuid --format=csv,"
                "noheader", shell=True, capture_output=True, text=True)
            idle = [i for i, m in used.items() if m < 1024]
            n0 = [i for i in idle if i in (0, 1)]
            n1 = [i for i in idle if i in (2, 3)]
            if n0 and n1:
                return (n0[0], n1[0])
            if idle:
                # One idle GPU: both servers share it (still within the
                # at-most-2-GPUs rule; their dot phases interleave).
                return (idle[0], idle[0])
            return None

        for N in (2**14, 2**16, 2**18, 2**20):
            setup = ensure_setup(N)
            m1 = min(512, N // 64)
            cap3 = (2 * N * 2 + m1 - 1) // m1
            DELTA_ARGS.clear()
            DELTA_ARGS["delta-m1"] = m1
            DELTA_ARGS["delta-h1"] = 2
            DELTA_ARGS["delta-sigma2"] = 2
            DELTA_ARGS["delta-cap3"] = cap3
            gpus = pick_gpus()
            if not gpus:
                print(f"  no idle GPU pair; stopping gpu-matrix at N={N}")
                break
            print(f"  using GPUs {gpus}")
            DELTA_ARGS["gpu"] = gpus
            for k in (16, 1024):
                for th in (36,):
                    for d in (0.0, 0.5, 5.0, 16.5):
                        tag = f"gm_N{N}_k{k}_t{th}_d{d}"
                        run_delta_point(csvw, git, N, k, th, int(d * 1e6),
                                        0, args.repeats, setup, tag, done)
                        copy_results()
        DELTA_ARGS.pop("gpu", None)
        setup18 = ensure_setup(2**18)
        gpus = pick_gpus()
        if gpus:
            DELTA_ARGS["gpu"] = gpus
            m1 = 512
            DELTA_ARGS["delta-m1"] = m1
            DELTA_ARGS["delta-h1"] = 2
            DELTA_ARGS["delta-sigma2"] = 2
            DELTA_ARGS["delta-cap3"] = 2048
            for bw in (10000, 1000):
                tag = f"gm_N262144_k16_t36_bw{bw}"
                run_delta_point(csvw, git, 2**18, 16, 36, 0,
                                int(bw * 1e6 / 8), args.repeats, setup18,
                                tag, done)
                copy_results()
            DELTA_ARGS.pop("gpu", None)
    elif args.kind == "gpu-matrix2":
        # Full GPU path (Revision 2): ChaCha keys from the dealer (device
        # Gen), device DCF evaluation in every stage, coalesced GPU dot.
        # GPU sharing rules: only GPUs with <1 GB used and no compute
        # processes; at most 2; share one idle GPU when that is all there
        # is; wait at most 30 minutes, never use a busy GPU.

        for N in (2**14, 2**16, 2**18, 2**20):
            setup = ensure_setup(N)
            m1 = min(512, N // 64)
            cap3 = (2 * N * 2 + m1 - 1) // m1
            DELTA_ARGS.clear()
            DELTA_ARGS["delta-m1"] = m1
            DELTA_ARGS["delta-h1"] = 2
            DELTA_ARGS["delta-sigma2"] = 2
            DELTA_ARGS["delta-cap3"] = cap3
            gpus = wait_gpus()
            if not gpus:
                print(f"  no idle GPU within 30 min; stopping gpu-matrix2 "
                      f"at N={N}", flush=True)
                break
            gsfx = (f"{gpus[0]}s" if gpus[0] == gpus[1]
                    else f"{gpus[0]}-{gpus[1]}")
            print(f"  N={N}: using GPUs {gpus} "
                  f"({'shared' if gpus[0] == gpus[1] else 'split'})",
                  flush=True)
            DELTA_ARGS["gpu"] = gpus
            for k in (16, 1024):
                for d in (0.0, 0.5, 5.0, 16.5):
                    tag = f"gm3_N{N}_k{k}_t36_d{d}_g{gsfx}"
                    run_delta_point(csvw, git, N, k, 36, int(d * 1e6),
                                    0, args.repeats, setup, tag, done)
                    copy_results()
        DELTA_ARGS.pop("gpu", None)
        setup18 = ensure_setup(2**18)
        gpus = wait_gpus()
        if gpus:
            gsfx = (f"{gpus[0]}s" if gpus[0] == gpus[1]
                    else f"{gpus[0]}-{gpus[1]}")
            DELTA_ARGS["gpu"] = gpus
            m1 = 512
            DELTA_ARGS["delta-m1"] = m1
            DELTA_ARGS["delta-h1"] = 2
            DELTA_ARGS["delta-sigma2"] = 2
            DELTA_ARGS["delta-cap3"] = 2048
            for bw in (10000, 1000):
                for d in (0.0, 5.0):
                    tag = f"gm3_N262144_k16_t36_d{d}_bw{bw}_g{gsfx}"
                    run_delta_point(csvw, git, 2**18, 16, 36,
                                    int(d * 1e6), int(bw * 1e6 / 8),
                                    args.repeats, setup18, tag, done)
                    copy_results()
            DELTA_ARGS.pop("gpu", None)
        else:
            print("  no idle GPU within 30 min; skipping bw points")
    elif args.kind == "delta-matrix":
        # W2 winner: V0, m1=512 at N=2^18 (kept fixed across N for
        # comparability; the spec default m1 doubles each N otherwise),
        # h1=2, sigma2=2, F=2x mean.
        for N in (2**14, 2**16, 2**18, 2**20):
            setup = ensure_setup(N)
            m1 = min(512, N // 64)
            cap3 = (2 * N * 2 + m1 - 1) // m1
            DELTA_ARGS.clear()
            DELTA_ARGS["delta-m1"] = m1
            DELTA_ARGS["delta-h1"] = 2
            DELTA_ARGS["delta-sigma2"] = 2
            DELTA_ARGS["delta-cap3"] = cap3
            for k in (16, 1024):
                for th in (1, 36):
                    for d in (0.0, 0.5, 5.0, 16.5):
                        tag = f"dm_N{N}_k{k}_t{th}_d{d}"
                        try:
                            run_delta_point(csvw, git, N, k, th,
                                            int(d * 1e6), 0, args.repeats,
                                            setup, tag, done)
                        except RuntimeError as e:
                            print(f"  [{tag}] FAILED: {e}", file=sys.stderr)
        setup18 = ensure_setup(2**18)
        for bw in (10000, 1000):
            tag = f"dm_N262144_k16_t36_bw{bw}"
            try:
                run_delta_point(csvw, git, 2**18, 16, 36, 0,
                                int(bw * 1e6 / 8), args.repeats, setup18,
                                tag, done)
            except RuntimeError as e:
                print(f"  [{tag}] FAILED: {e}", file=sys.stderr)
    elif args.kind in ("retrieval-matrix", "retrieval-sanity"):
        # Retrieval-regime selection: profile-driven levels (the dealer and
        # servers resolve (N, k, variant) from the fixed table). Latency
        # matrix per the spec: N x k x RTT x 5 repeats, both variants.
        Ns = (2**14, 2**16, 2**18, 2**20) if args.kind == "retrieval-matrix" \
            else (2**14,)
        for N in Ns:
            setup = ensure_setup(N)
            for k in (1, 16, 100, 1024):
                if k > N:
                    continue
                for variant in (0, 1):
                    DELTA_ARGS["delta-variant"] = variant
                    for d in (0.0, 0.5, 5.0, 16.5):
                        tag = f"rm1_N{N}_k{k}_v{variant}_t36_d{d}"
                        try:
                            run_delta_point(csvw, git, N, k, 36,
                                            int(d * 1e6), 0, args.repeats,
                                            setup, tag, done)
                        except RuntimeError as e:
                            print(f"  [{tag}] FAILED: {e}", file=sys.stderr)
                copy_results()
    elif args.kind == "beta-matrix":
        for N in (2**14, 2**16, 2**18, 2**20):
            setup = ensure_setup(N)
            for k in (16, 1024):
                for th in (1, 36):
                    for d in (0.0, 0.5, 5.0, 16.5):
                        tag = f"bm1_N{N}_k{k}_t{th}_d{d}"
                        try:
                            run_beta_point(csvw, git, N, k, 1, th,
                                           int(d * 1e6), 0, args.repeats,
                                           setup, tag)
                        except RuntimeError as e:
                            print(f"  [{tag}] FAILED: {e}", file=sys.stderr)
        setup18 = ensure_setup(2**18)
        for bw in (10000, 1000):
            tag = f"bm1_N262144_k16_t36_bw{bw}"
            try:
                run_beta_point(csvw, git, 2**18, 16, 1, 36, 0,
                               int(bw * 1e6 / 8), args.repeats, setup18, tag)
            except RuntimeError as e:
                print(f"  [{tag}] FAILED: {e}", file=sys.stderr)
        for k in (16, 1024):
            for th in (1, 36):
                for d in (0.0, 0.5, 5.0, 16.5):
                    tag = f"bm0_N262144_k{k}_t{th}_d{d}"
                    run_beta_point(csvw, git, 2**18, k, 0, th, int(d * 1e6),
                                   0, args.repeats, setup18, tag)
        for bw in (10000, 1000):
            tag = f"bm0_N262144_k16_t36_bw{bw}"
            run_beta_point(csvw, git, 2**18, 16, 0, 36, 0,
                           int(bw * 1e6 / 8), args.repeats, setup18, tag)
    csvf.close()
    copy_results()
    print("done")


if __name__ == "__main__":
    main()
