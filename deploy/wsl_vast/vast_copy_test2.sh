#!/usr/bin/env bash
# One more attempt, alone: copy only toon_out_test2 from the stopped instance to the helper, then poll the helper every 45 s (up to 10 min) for the files.
V=/home/adriana/bin/vastai
SSH="ssh -i $HOME/.ssh/id_ed25519_vast -o ConnectTimeout=25 -o StrictHostKeyChecking=accept-new -o BatchMode=yes -p 53025 root@38.49.42.120"
$V copy 57127330:/root/csc490/toon_out_test2/ 57370352:/root/s_toon_out_test2b/ 2>&1 | tail -1
for i in $(seq 1 14); do
  sleep 45
  n=$($SSH 'ls /root/s_toon_out_test2b 2>/dev/null | grep -v _tmp | wc -l' 2>/dev/null | tail -1)
  echo "$(date +%T) test2b: ${n:-?} entries"
  [ "${n:-0}" -ge 100 ] && break
done
$V show instances --raw 2>&1 | python3 -c "
import sys, json
for x in json.loads(sys.stdin.read()):
    print(x['id'], x.get('actual_status'), '|', str(x.get('status_msg'))[:200].replace('\n', ' | '))
"
