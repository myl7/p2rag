#!/usr/bin/env python3
"""Cross-machine sanity runs: S0 + user on cs11369a, S1 on cs659b, real
network between the servers (shim off), 16 threads each.

Runs from a machine that can ssh to both hosts. No cross-host data
transfer: both hosts regenerate identical setup and per-query material by
running their own dealer with the same seeds (generation is deterministic
given the seeds stored in the setup meta / passed on the command line).
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_local import (CSV_FIELDS, check_host, git_hash, sh)  # noqa: E402

A = "cs11369a"
B = "cs659b"
ADIR = "~/app/p2rag-spike"
BDIR = "~/app/p2rag-spike"
SETUP = ADIR + "/setup"
CROSS_SEED = "636f7373736565643132333435363738"  # fixed, both hosts agree


def ssh_run(host, cmd, **kw):
    return subprocess.run(["ssh", host, cmd], capture_output=True,
                          text=True, **kw)


def wait_ready(proc, timeout=900):
    deadline = time.time() + timeout
    lines = []
    while time.time() < deadline:
        line = proc.stdout.readline()
        if line:
            lines.append(line)
            if "READY" in line:
                return
        elif proc.poll() is not None:
            break
        else:
            time.sleep(0.2)
    raise RuntimeError("server not ready: " + "".join(lines)[-500:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--ks", type=str, default="16,1024")
    ap.add_argument("--ns", type=str, default="65536,262144")
    ap.add_argument("--queries", type=int, default=7)
    args = ap.parse_args()

    git = ""
    ghash = ssh_run(A, f"cat {ADIR}/GIT_HASH")
    if ghash.returncode == 0:
        git = ghash.stdout.strip().split()[0]
    a_ip = ssh_run(A, "hostname -I").stdout.split()[0]
    b_ip = ssh_run(B, "hostname -I").stdout.split()[0]
    print(f"S0+user on {A} ({a_ip}), S1 on {B} ({b_ip})")

    new_csv = not os.path.exists(args.csv)
    csvf = open(args.csv, "a", newline="")
    csvw = csv.DictWriter(csvf, fieldnames=CSV_FIELDS)
    if new_csv:
        csvw.writeheader()

    def pick_ports():
        import socket as _s
        def one():
            sk = _s.socket()
            sk.bind(("", 0))
            p = sk.getsockname()[1]
            sk.close()
            return p
        return [one()]

    for N in [int(x) for x in args.ns.split(",")]:
        # Identical setup on both hosts (deterministic, fixed seed).
        ssh_run(A, f"mkdir -p {SETUP}")
        ssh_run(B, f"mkdir -p {BDIR.replace('~', '$HOME')}/setup")
        sh(f"ssh {A} '{ADIR}/build/proto/spike_dealer setup --dir "
           f"{SETUP}/N{N}_crossA --N {N} --seed {CROSS_SEED}'")
        sh(f"ssh {B} '{BDIR}/build/proto/spike_dealer setup --dir "
           f"{SETUP}/N{N}_crossB --N {N} --seed {CROSS_SEED}'")
        # S1 uses crossB's s1; S0 uses crossA's s0.
        for k in [int(x) for x in args.ks.split(",")]:
            for host in (A, B):  # safety: wait out load spikes per spec
                for _ in range(60):
                    up = ssh_run(host, "cat /proc/loadavg").stdout.split()
                    if float(up[0]) < 40:
                        break
                    print(f"  {host} busy (load {up[0]}), waiting")
                    time.sleep(60)
            port_peer, port_u0, port_u1 = (pick_ports()[0] for _ in range(3))
            dealer_seed = os.urandom(16).hex()
            # Same dealer seed on both hosts -> identical material.
            sh(f"ssh {A} '{ADIR}/build/proto/spike_dealer queries --dir "
               f"{SETUP}/N{N}_crossA --N {N} --k {k} --mode 0 "
               f"--queries {args.queries} --seed {dealer_seed}'")
            sh(f"ssh {B} '{BDIR}/build/proto/spike_dealer queries --dir "
               f"{SETUP}/N{N}_crossB --N {N} --k {k} --mode 0 "
               f"--queries {args.queries} --seed {dealer_seed}'")

            tag = f"cross_N{N}_k{k}"
            cmd0 = (f"numactl --physcpubind=0-17 --membind=0 "
                    f"{ADIR}/build/proto/spike_server --party 0 "
                    f"--setup-dir {SETUP}/N{N}_crossA "
                    f"--qdir {SETUP}/N{N}_crossA --N {N} --k {k} --mode 0 "
                    f"--queries {args.queries} --peer-port {port_peer} "
                    f"--user-port {port_u0} --threads 16 --test 1 "
                    f"--out /tmp/{tag}_s0.jsonl")
            cmd1 = (f"numactl --physcpubind=0-15 --membind=0 "
                    f"{BDIR}/build/proto/spike_server --party 1 "
                    f"--setup-dir {SETUP}/N{N}_crossB "
                    f"--qdir {SETUP}/N{N}_crossB --N {N} --k {k} --mode 0 "
                    f"--queries {args.queries} --peer-host {a_ip} "
                    f"--peer-port {port_peer} --user-port {port_u1} "
                    f"--threads 16 --test 1 --out /tmp/{tag}_s1.jsonl")
            cmdu = (f"{ADIR}/build/proto/spike_user --port0 {port_u0} "
                    f"--host1 {b_ip} --port1 {port_u1} "
                    f"--queries {args.queries} --N {N} --k {k} "
                    f"--x-file {SETUP}/N{N}_crossA/X.bin "
                    f"--out /tmp/{tag}_user.jsonl")

            p0 = subprocess.Popen(["ssh", A, cmd0], stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True)
            p1 = None
            ok = False
            try:
                wait_ready(p0)
                p1 = subprocess.Popen(["ssh", B, cmd1], stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True)
                wait_ready(p1)
                pu = ssh_run(A, cmdu, timeout=3600)
                ok = pu.returncode == 0
                if not ok:
                    print(f"  VERIFY FAILED:\n{pu.stdout[-1000:]}\n"
                          f"{pu.stderr[-1000:]}", file=sys.stderr)
            finally:
                for p in (p0, p1):
                    if p is not None:
                        p.terminate()
                ssh_run(B, "pkill -x spike_server")
            user_rows = []
            u = ssh_run(A, f"cat /tmp/{tag}_user.jsonl")
            for line in u.stdout.splitlines():
                if line.strip():
                    user_rows.append(json.loads(line))
            for party, host, tmp in ((0, A, f"/tmp/{tag}_s0.jsonl"),
                                     (1, B, f"/tmp/{tag}_s1.jsonl")):
                out = ssh_run(host, f"cat {tmp}")
                for qi, line in enumerate(out.stdout.splitlines()):
                    if not line.strip():
                        continue
                    st = json.loads(line)
                    vrow = user_rows[qi] if qi < len(user_rows) else {}
                    row = {
                        "run_id": tag, "ts": int(time.time()), "git": git,
                        "cmdline": cmd0[:200], "topology": "cross", "N": N,
                        "k": k, "mode": 0, "threads": 16, "delay_ms": 0,
                        "bw_mbps": 0, "repeat": st.get("query", qi),
                        "party": party,
                        "verify_ok": 1 if vrow.get("mismatches",
                                                  99) == 0 else 0,
                        "e2e_ms": st["e2e_ns"] / 1e6,
                        "dot_wall_ms": st["dot_wall_ns"] / 1e6,
                        "dot_wait_ms": st["dot_wait_ns"] / 1e6,
                        "a2b_wall_ms": st["a2b_wall_ns"] / 1e6,
                        "a2b_wait_ms": st["a2b_wait_ns"] / 1e6,
                        "search_wall_ms": st["search_wall_ns"] / 1e6,
                        "search_wait_ms": st["search_wait_ns"] / 1e6,
                        "final_wall_ms": st["final_wall_ns"] / 1e6,
                        "iter_wall_mean_ms": st["iter_wall_mean_ns"] / 1e6,
                        "iter_compute_mean_ms":
                            st["iter_compute_mean_ns"] / 1e6,
                        "dot_rounds": st["dot_rounds"],
                        "a2b_rounds": st["a2b_rounds"],
                        "search_rounds": st["search_rounds"],
                        "dot_bytes": st["dot_bytes"],
                        "a2b_bytes": st["a2b_bytes"],
                        "search_bytes": st["search_bytes"],
                        "off_ba_mb": st["off_ba_bytes"] / 2**20,
                        "off_a2b_mb": st["off_a2b_bytes"] / 2**20,
                        "off_search_mb": st["off_search_bytes"] / 2**20,
                        "off_dabit_mb": st["off_dabit_bytes"] / 2**20,
                        "off_dcf_mb": st["off_dcf_bytes"] / 2**20,
                        "off_sv_mb": st["off_sv_bytes"] / 2**20,
                        "off_total_mb": st["off_total_bytes"] / 2**20,
                        "static_eb_gib": st["static_eb_bytes"] / 2**30,
                    }
                    csvw.writerow(row)
            csvf.flush()
            ssh_run(A, f"rm -f {SETUP}/N{N}_crossA/s*/q*.bin")
            ssh_run(B, f"rm -f {SETUP}/N{N}_crossB/s*/q*.bin")
            print(f"  [{tag}] verify {'ok' if ok else 'FAIL'}")
    csvf.close()
    print("done")


if __name__ == "__main__":
    main()
