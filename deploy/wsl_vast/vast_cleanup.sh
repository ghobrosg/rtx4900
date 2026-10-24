#!/usr/bin/env bash
# At the user's instruction (23 Oct): destroy the helper instance 57370352 (data already pulled), stop the A100 57127330 (cancels the queued restart; NOT destroyed), end the background watcher; then show the state.
V=/home/adriana/bin/vastai
pkill -f vast_wait_and_pull.sh 2>/dev/null && echo "watcher stopped" || echo "no watcher running"
pkill -f vast_copy_loop.sh 2>/dev/null
$V destroy instance 57370352 2>&1 | tail -2
$V stop instance 57127330 2>&1 | tail -2
sleep 5
$V show instances --raw 2>&1 | python3 -c "
import sys, json
t = sys.stdin.read()
for x in json.loads(t):
    print(x['id'], x.get('actual_status'), 'intended', x.get('intended_status'), 'dph', round(x.get('dph_total', 0), 3))
print('instances listed:', len(json.loads(t)))
"
$V show user --raw 2>&1 | python3 -c "import sys,json; u=json.load(sys.stdin); print('credit', round(u.get('credit',0),2), 'balance', round(u.get('balance',0),2))"
