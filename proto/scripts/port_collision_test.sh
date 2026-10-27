#!/usr/bin/env bash
# Port-collision robustness test: hold thousands of ephemeral ports while a
# real delta query runs; the driver must retry with fresh ports and finish.
# Run ON the measurement host.
set -u
cd ~/app/p2rag-spike || exit 1
rm -f results/portcoll.csv
python3 - <<'PYEOF' &
import socket, time
held = []
try:
    for _ in range(2800):
        s = socket.socket()
        s.bind(("", 0))
        s.listen(1)
        held.append(s)
    time.sleep(120)
except OSError:
    pass
finally:
    for s in held:
        s.close()
PYEOF
HOG=$!
python3 proto/scripts/run_local.py single --csv results/portcoll.csv \
  --tag portcoll --protocol delta --N 16384 --k 16 --threads 8 \
  --queries 1 2>&1 | grep -aE "launch attempt|verify|FAIL"
RC=${PIPESTATUS[0]}
kill $HOG 2>/dev/null
wait $HOG 2>/dev/null
python3 - <<'PYEOF'
import csv
rows = list(csv.DictReader(open("results/portcoll.csv")))
assert rows and all(r["verify_ok"] == "1" for r in rows), rows
print("PORT_COLLISION_RUN_OK", len(rows), "rows")
PYEOF
