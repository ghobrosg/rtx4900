#!/usr/bin/env bash
# Read-only: cheapest reliable single-GPU offers with enough disk, to host a data copy from the stopped instance.
V=/home/adriana/bin/vastai
$V search offers 'reliability>0.97 num_gpus=1 disk_space>=60 inet_down>300 dph<0.25 rentable=true' -o 'dph' --raw 2>&1 | python3 -c "
import sys, json
t = sys.stdin.read()
try:
    rows = json.loads(t)
    for x in rows[:8]:
        print(x['id'], x.get('gpu_name'), 'dph', round(x['dph_total'], 3), 'disk', round(x.get('disk_space', 0)), 'down', round(x.get('inet_down', 0)), 'rel', round(x.get('reliability2', 0), 3), x.get('geolocation'))
except Exception:
    print(t[:800])
"
