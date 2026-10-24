#!/usr/bin/env bash
# usage (from WSL): bash /mnt/c/Users/Adriana/Documents/School/CSC490/vast_start.sh INSTANCE_ID
# Shows the balance, restarts the (stopped) instance and waits up to about 6 minutes for status "running"; prints status, ssh host, ssh port.
V=/home/adriana/bin/vastai
id=$1
$V show user --raw 2>&1 | python3 -c "import sys,json; u=json.load(sys.stdin); print('balance', round(u.get('balance',0),2), 'credit', u.get('credit'))"
$V start instance $id 2>&1 | tail -2
for i in $(seq 1 36); do
  s=$($V show instances --raw 2>/dev/null | python3 -c "
import sys, json
r = [x for x in json.load(sys.stdin) if x['id'] == $id]
r = r[0] if r else {}
print(r.get('actual_status'), r.get('ssh_host'), r.get('ssh_port'), round(r.get('dph_total', 0), 3), str(r.get('status_msg'))[:90])
")
  echo "$s"
  case "$s" in running*) break;; esac
  sleep 10
done
