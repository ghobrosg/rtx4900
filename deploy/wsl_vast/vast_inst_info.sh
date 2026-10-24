#!/usr/bin/env bash
# Read-only: full status messages and connection details of the instances.
/home/adriana/bin/vastai show instances --raw 2>&1 | python3 -c "
import sys, json
for x in json.loads(sys.stdin.read()):
    print(x['id'], x.get('actual_status'), 'proxy', x.get('ssh_host'), x.get('ssh_port'), 'direct', x.get('public_ipaddr'), (x.get('ports') or {}).get('22/tcp'), 'dph', round(x.get('dph_total', 0), 3))
    print('   status_msg:', str(x.get('status_msg'))[:900].replace('\n', ' | '))
"
