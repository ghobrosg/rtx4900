#!/usr/bin/env bash
# At the user's explicit instruction (23 Oct, "STOP THE INSTANCE DESTROY"): destroy the stopped A100 instance 57127330. All its data was pulled before (day-5 checkpoints, logs, ToonCrafter outputs); the MoG environment and weights on it are lost.
V=/home/adriana/bin/vastai
echo y | $V destroy instance 57127330 2>&1 | tail -2
sleep 6
$V show instances --raw 2>&1 | python3 -c "
import sys, json
t = json.loads(sys.stdin.read())
for x in t:
    print(x['id'], x.get('actual_status'), 'dph', round(x.get('dph_total', 0), 3))
print('instances listed:', len(t))
"
$V show user --raw 2>&1 | python3 -c "import sys,json; u=json.load(sys.stdin); print('credit', round(u.get('credit',0),2), 'balance', round(u.get('balance',0),2))"
