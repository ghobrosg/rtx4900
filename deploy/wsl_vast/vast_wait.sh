#!/usr/bin/env bash
# usage: bash vast_wait.sh INSTANCE_ID   (waits up to about 4 minutes for status "running" and prints status, ssh host, ssh port, $/hr)
id=$1
for i in $(seq 1 40); do
  s=$(vastai show instances --raw 2>/dev/null | python3 -c "
import sys, json
r = [x for x in json.load(sys.stdin) if x['id'] == $id]
r = r[0] if r else {}
print(r.get('actual_status'), r.get('ssh_host'), r.get('ssh_port'), round(r.get('dph_total', 0), 3))
")
  echo "$s"
  case "$s" in running*) break;; esac
  sleep 6
done
