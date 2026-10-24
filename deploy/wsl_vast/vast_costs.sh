#!/usr/bin/env bash
# Read-only: cost-related fields of the Vast instance (stopped instances keep paying for disk).
/home/adriana/bin/vastai show instances --raw 2>&1 | python3 -c "
import sys, json
for x in json.loads(sys.stdin.read()):
    keys = ('id', 'actual_status', 'dph_total', 'storage_cost', 'storage_total_cost', 'disk_space', 'total_hour', 'start_date', 'end_date', 'status_msg', 'gpu_name')
    print({k: x.get(k) for k in keys})
    import datetime
    print('start', datetime.datetime.fromtimestamp(x['start_date']) if x.get('start_date') else None)
"
