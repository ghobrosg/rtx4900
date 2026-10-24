#!/usr/bin/env bash
# Resumable copy loop: re-issue the Vast copy of toon_out_test2 into the same helper folder (rsync resumes, finished files are skipped) until 100 complete triplets (gt, pred7, pred8) are there or six rounds passed.
V=/home/adriana/bin/vastai
SSH="ssh -i $HOME/.ssh/id_ed25519_vast -o ConnectTimeout=25 -o StrictHostKeyChecking=accept-new -o BatchMode=yes -p 53025 root@38.49.42.120"
last=-1
for r in 1 2 3 4 5 6; do
  $V copy 57127330:/root/csc490/toon_out_test2/ 57370352:/root/s_toon_out_test2b/ 2>&1 | tail -1
  sleep 150
  n=$($SSH 'c=0; for d in /root/s_toon_out_test2b/*/; do [ -f $d/gt.png ] && [ -f $d/pred7.png ] && [ -f $d/pred8.png ] && c=$((c+1)); done; echo $c' 2>/dev/null | tail -1)
  echo "$(date +%T) round $r: complete triplets ${n:-?}"
  [ "${n:-0}" -ge 100 ] && break
  [ "${n:-0}" = "$last" ] && [ $r -ge 3 ] && break
  last=${n:-0}
done
