#!/usr/bin/env bash
# usage (from WSL): bash vast_copy_out.sh SRC_ID DST_ID
# Waits for the helper instance DST to run, then asks Vast to copy the wanted directories from the STOPPED instance SRC to /root/stage on DST (nothing is deleted at the source).
V=/home/adriana/bin/vastai
src=$1; dst=$2
for i in $(seq 1 60); do
  s=$($V show instances --raw 2>/dev/null | python3 -c "
import sys, json
r = [x for x in json.load(sys.stdin) if x['id'] == $dst]
r = r[0] if r else {}
print(r.get('actual_status'), r.get('ssh_host'), r.get('ssh_port'))
")
  echo "$s"
  case "$s" in running*) break;; esac
  sleep 10
done
for p in logs toon_out_test2 toon_out_train_a toon_out_train_b rtx4900/runs/AMT-S_gan_a003_s1 rtx4900/runs/AMT-S_gan_a003_s2 rtx4900/runs/AMT-L_gan_a003_s0; do
  echo "== copy $p"
  $V copy $src:/root/csc490/$p/ $dst:/root/stage/$p/ 2>&1 | tail -3
done
