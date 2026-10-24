#!/usr/bin/env bash
# Rents the cheap helper instance (offer id given) only to receive a copy of the stopped instance's data; prints the new instance id, waits for "running", prints ssh host and port.
V=/home/adriana/bin/vastai
offer=$1
$V create instance $offer --image pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime --disk 60 --ssh --direct 2>&1 | tail -3
sleep 5
$V show instances --raw 2>/dev/null | python3 -c "
import sys, json
for x in json.load(sys.stdin):
    print(x['id'], x.get('actual_status'), x.get('ssh_host'), x.get('ssh_port'), round(x.get('dph_total', 0), 3))
"
