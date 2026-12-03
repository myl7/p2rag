#!/usr/bin/env python3
"""Cross-machine sanity runs: S0 + user on host-a, S1 on host-b, real
network between the servers (shim off), 16 threads each.

Runs from a machine that can ssh to both hosts. No cross-host data
transfer: both hosts regenerate identical setup and per-query material by
running their own dealer with the same seeds (generation is deterministic
given the seeds passed on the command line). Each host then holds a full
setup directory, dealer-private part included; this is a sanity harness for
the network path, and each server is still given only its own directory
(--share-dir root/s<b>, --qdir root/s<b>) and the public parameter file.
"""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_local import (CSV_FIELDS, git_hash, sh)  # noqa: E402

A = os.environ.get("P2RAG_HOST_A", "host-a")
B = os.environ.get("P2RAG_HOST_B", "host-b")
ADIR = "~/app/p2rag-impl"
BDIR = "~/app/p2rag-impl"
SETUP = ADIR + "/setup"
CROSS_SEED = "636f7373736565643132333435363738"  # fixed, both hosts agree


def ssh_run(host, cmd, **kw):
    return subprocess.run(["ssh", host, cmd], capture_output=True,
                          text=True, **kw)


def host_load_mem(host):
    """1-minute load and MemAvailable (GB) of one host, right now."""
    up = ssh_run(host, "cat /proc/loadavg").stdout.split()
    load1 = float(up[0]) if up else 0.0
    mem = ssh_run(host, "awk '/MemAvailable/{print $2}' /proc/meminfo").stdout.strip()
    return load1, (int(mem) / 1024 / 1024 if mem else 0.0)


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


PROBE_FIELDS = ["ts", "point", "when", "host_a", "host_b", "rtt_med_ms",
                "rtt_p5_ms", "rtt_p95_ms", "up_mbps", "down_mbps", "mib",
                "pings"]


def probe_link(a, b, port_hint=None):
    """Probe of the a -> b link over the real transport: responder on b,
    prober on a (1000 one-byte pings, 64 MiB each way, median of 3)."""
    port = b.free_port()
    log = f"/tmp/p2rag_f6_probe_{os.getpid()}.log"
    pg = b.spawn(f"{b.bin}/p2rag_probe --listen {port}", log)
    for _ in range(100):
        if "READY" in b.run(f"cat {log}").stdout:
            break
        time.sleep(0.2)
    r = a.run(f"{a.bin}/p2rag_probe --host {b.ip()} --port {port}",
              timeout=600)
    b.kill_group(pg)
    line = [x for x in r.stdout.splitlines() if x.startswith("{")]
    if not line:
        raise RuntimeError(f"probe failed: {r.stdout[-300:]} {r.stderr[-300:]}")
    return json.loads(line[-1])


def f6_cross(args):
    """F6 real-network points: S0 and the user on host-a, S1 on host-b,
    16 threads per server, shim off. Each host holds the same full setup
    (fixed seed) and regenerates the same material from the same dealer
    seed; each server is given only its own directories. The link is
    probed before and after every point."""
    from run_local import (Host, Deployment, F6Csv, F6_ONETIME_FIELDS, BenchLock,
                           USER_BIND, run_f6_point, f6_record_startup,
                           F6_RESULTS)
    a, b = Host(A), Host(B)
    out = F6Csv(args.csv)
    onetime = F6Csv("onetime.csv", F6_ONETIME_FIELDS)
    probes = F6Csv("probes.csv", PROBE_FIELDS)
    out.prune_incomplete(args.measured,
                         [x for x in args.drop.split(",") if x])
    done = out.done_points(args.measured)
    git = a.run(f"cat {ADIR}/GIT_HASH").stdout.strip().split(" ")[0]
    for N in [int(x) for x in args.ns.split(",")]:
        ks = [int(x) for x in args.ks.split(",") if int(x) <= N // 32]
        pts = [(f"real_N{N}_k{k}_t16", k) for k in ks]
        pts = [(p, k) for p, k in pts if p not in done]
        if not pts:
            continue
        setup = {}
        for h in (a, b):
            d = f"{h.root}/setup/F6X_N{N}"
            if h.run(f"(test -f {d}/dealer/X.bin || "
                     f"test -f {d}/dealer/owner_map.jsonl || "
                     f"(test -f {d}/dealer/dealer.bin && "
                     f"test $(wc -c < {d}/dealer/dealer.bin) -ne 36) || "
                     f"(test -f {d}/public.bin && test ! -f {d}/owner/X.bin)) && "
                     "echo legacy").stdout.strip() == "legacy":
                raise RuntimeError(f"legacy or incomplete setup on {h.name}: {d}; "
                                   "keep it private and select a fresh setup directory")
            if h.run(f"test -f {d}/s1/K.bin && echo y").stdout.strip() != "y":
                r = h.run(f"rm -rf {d}; mkdir -p {h.root}/setup; "
                          f"OMP_NUM_THREADS=32 /usr/bin/time -f "
                          f"'TIME %e %M' {h.bin}/p2rag_dealer setup --dir {d} "
                          f"--N {N} --L 512 --seed {CROSS_SEED}")
                m = re.search(r"TIME ([\d.]+) (\d+)", r.stderr)
                if r.returncode != 0 or m is None:
                    raise RuntimeError(f"setup on {h.name}: {r.stderr[-300:]}")
                onetime.write({"ts": int(time.time()), "kind": "dealer_setup",
                               "N": N, "host": h.name,
                               "seconds": float(m.group(1)),
                               "peak_rss_mb": int(m.group(2)) / 1024,
                               "note": "cross setup (fixed seed)"})
            setup[h.name] = d
        bind0 = "numactl --physcpubind=0-15 --preferred=0"
        bind1 = "numactl --physcpubind=0-15 --preferred=0"
        dep = Deployment(f"x16_N{N}", N, 16, args.attempts, a, b,
                         setup[A], setup[B], bind0, bind1, USER_BIND,
                         net="real", rawdir=os.path.join(F6_RESULTS, "raw"))
        try:
            dep.start()
            f6_record_startup(onetime, dep, note="real network")
            # One lock for all of N's points (minutes each).
            with BenchLock(a):
                for p, k in pts:
                    pb = probe_link(a, b)
                    probes.write(dict(pb, ts=int(time.time()), point=p,
                                      when="before", host_a=A, host_b=B))
                    run_f6_point(out, [dep], p, k, git, None, probe=pb,
                                 n_warm=args.warmup, n_meas=args.measured)
                    pa = probe_link(a, b)
                    probes.write(dict(pa, ts=int(time.time()), point=p,
                                      when="after", host_a=A, host_b=B))
        finally:
            dep.stop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--ks", type=str, default="16,1024")
    ap.add_argument("--ns", type=str, default="65536,262144")
    ap.add_argument("--queries", type=int, default=7)
    ap.add_argument("--f6", action="store_true",
                    help="F6 real-network points (see f6_cross)")
    ap.add_argument("--attempts", type=int, default=2)
    ap.add_argument("--drop", default="")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--measured", type=int, default=20)
    args = ap.parse_args()
    if args.f6:
        f6_cross(args)
        return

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
        sh(f"ssh {A} '{ADIR}/build/proto/p2rag_dealer setup --dir "
           f"{SETUP}/N{N}_crossA --N {N} --seed {CROSS_SEED}'")
        sh(f"ssh {B} '{BDIR}/build/proto/p2rag_dealer setup --dir "
           f"{SETUP}/N{N}_crossB --N {N} --seed {CROSS_SEED}'")
        # S1 uses crossB's s1; S0 uses crossA's s0.
        for k in [int(x) for x in args.ks.split(",")]:
            for host in (A, B):  # safety: wait out load bursts per spec
                for _ in range(60):
                    up = ssh_run(host, "cat /proc/loadavg").stdout.split()
                    if float(up[0]) < 40:
                        break
                    print(f"  {host} busy (load {up[0]}), waiting")
                    time.sleep(60)
            port_peer, port_u0, port_u1 = (pick_ports()[0] for _ in range(3))
            # Per-query host state of both hosts, recorded with every row.
            a_load = host_load_mem(A)
            b_load = host_load_mem(B)
            dealer_seed = os.urandom(16).hex()
            # Both servers start at the larger durable qid mark.
            q0 = 0
            for host, d, b in ((A, f"{SETUP}/N{N}_crossA", 0),
                               (B, f"{SETUP}/N{N}_crossB", 1)):
                out = ssh_run(host, f"cat {d}/s{b}/qid_mark 2>/dev/null").stdout
                q0 = max(q0, int(out.strip()) if out.strip().isdigit() else 0)
            # Same dealer seed on both hosts -> identical material.
            for host, d in ((A, f"{SETUP}/N{N}_crossA"),
                            (B, f"{SETUP}/N{N}_crossB")):
                sh(f"ssh {host} '{ADIR if host == A else BDIR}"
                   f"/build/proto/p2rag_dealer material --dir {d} --N {N} "
                   f"--k {k} --queries {args.queries} --attempts 2 "
                   f"--qid-start {q0} --seed {dealer_seed}'")

            tag = f"cross_N{N}_k{k}"
            cmd0 = (f"numactl --physcpubind=0-17 --membind=0 "
                    f"{ADIR}/build/proto/p2rag_server --party 0 "
                    f"--public {SETUP}/N{N}_crossA/public.bin "
                    f"--share-dir {SETUP}/N{N}_crossA/s0 "
                    f"--qdir {SETUP}/N{N}_crossA/s0 --N {N} "
                    f"--queries {args.queries} --qid-start {q0} --peer-port {port_peer} "
                    f"--user-port {port_u0} --threads 16 "
                    f"--out /tmp/{tag}_s0.jsonl")
            cmd1 = (f"numactl --physcpubind=0-15 --membind=0 "
                    f"{BDIR}/build/proto/p2rag_server --party 1 "
                    f"--public {SETUP}/N{N}_crossB/public.bin "
                    f"--share-dir {SETUP}/N{N}_crossB/s1 "
                    f"--qdir {SETUP}/N{N}_crossB/s1 --N {N} "
                    f"--queries {args.queries} --qid-start {q0} --peer-host {a_ip} "
                    f"--peer-port {port_peer} --user-port {port_u1} "
                    f"--threads 16 --out /tmp/{tag}_s1.jsonl")
            cmdu = (f"{ADIR}/build/proto/p2rag_user --port0 {port_u0} "
                    f"--host1 {b_ip} --port1 {port_u1} "
                    f"--queries {args.queries} --N {N} "
                    f"--x-file {SETUP}/N{N}_crossA/owner/X.bin "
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
                ssh_run(B, "pkill -x p2rag_server")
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
                        "k": k, "threads": 16, "delay_ms": 0,
                        "bw_mbps": 0, "repeat": st.get("query", qi),
                        "party": party,
                        "verify_ok": 1 if vrow.get("mismatches",
                                                  99) == 0 else 0,
                        "e2e_ms": st["e2e_ns"] / 1e6,
                        "dot_wall_ms": st["dot_wall_ns"] / 1e6,
                        "dot_wait_ms": st["dot_wait_ns"] / 1e6,
                        "shuffle_wall_ms": st["shuffle_wall_ns"] / 1e6,
                        "level1_wall_ms": st["level1_wall_ns"] / 1e6,
                        "level2_wall_ms": st["level2_wall_ns"] / 1e6,
                        "level3_wall_ms": st["level3_wall_ns"] / 1e6,
                        "final_wall_ms": st["final_wall_ns"] / 1e6,
                        "load1": a_load[0], "mem_avail_gb": a_load[1],
                        "load1_peer": b_load[0], "mem_avail_gb_peer": b_load[1],
                        "restarts": st.get("restarts", ""),
                        "rounds_total": st.get("rounds_total", ""),
                        "evals": st.get("evals", ""),
                        "provisioned_mb":
                            st.get("provisioned_bytes", 0) / 2**20,
                        "used_mb": st.get("used_bytes", 0) / 2**20,
                    }
                    csvw.writerow(row)
            csvf.flush()
            for host, d in ((A, f"{SETUP}/N{N}_crossA"),
                            (B, f"{SETUP}/N{N}_crossB")):
                ssh_run(host, f"rm -f {d}/s*/q*a*.bin")
            print(f"  [{tag}] verify {'ok' if ok else 'FAIL'}")
    csvf.close()
    print("done")


if __name__ == "__main__":
    main()
