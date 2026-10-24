#!/usr/bin/env bash
# At the user's instruction (23 Oct, "destroy and stop"): destroy ONLY the helper instance 57370352 (its data is already on the local disk). The A100 57127330 is not touched here.
V=/home/adriana/bin/vastai
echo y | $V destroy instance 57370352 2>&1 | tail -2
sleep 5
$V show instances --raw 2>&1 | python3 -c "
import sys, json
t = json.loads(sys.stdin.read())
for x in t:
    print(x['id'], x.get('actual_status'), 'intended', x.get('intended_status'), 'dph', round(x.get('dph_total', 0), 3))
print('instances listed:', len(t))
"
