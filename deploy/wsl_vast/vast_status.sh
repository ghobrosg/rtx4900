#!/usr/bin/env bash
# usage (from WSL): bash /mnt/c/Users/Adriana/Documents/School/CSC490/vast_status.sh
# Read-only: instance status, hourly cost, running total, and the account credit.
/home/adriana/bin/vastai show instances --raw 2>&1 | python3 -c "
import sys, json
t = sys.stdin.read()
try:
    for x in json.loads(t):
        print('instance', x['id'], 'status', x.get('actual_status'), 'intended', x.get('intended_status'), 'gpu', x.get('gpu_name'), 'dph', round(x.get('dph_total', 0), 3), 'duration_h', round(x.get('duration', 0) / 3600, 1) if x.get('duration') else None, 'status_msg', str(x.get('status_msg'))[:120])
except Exception:
    print(t[:600])
"
echo "--- user"
/home/adriana/bin/vastai show user --raw 2>&1 | python3 -c "
import sys, json
t = sys.stdin.read()
try:
    u = json.loads(t)
    print({k: u.get(k) for k in ('credit', 'balance', 'balance_threshold', 'balance_threshold_enabled', 'email') if k in u})
except Exception:
    print(t[:600])
"
