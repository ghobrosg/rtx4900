#!/usr/bin/env bash
# usage (from WSL): bash /mnt/c/Users/Adriana/Documents/School/CSC490/vast_wait_and_pull.sh INSTANCE_ID
# The restart of the stopped instance is queued at Vast ("required resources unavailable"). This waits (polling every 60 s for up to 12 h) until it is running, then pulls everything that matters
# (logs, checkpoints, ToonCrafter stage-1 outputs) to CSC490/remote_results and writes CSC490/pull_done.flag. It does NOT stop or destroy the instance (only the user decides that).
V=/home/adriana/bin/vastai
D=/mnt/c/Users/Adriana/Documents/School/CSC490
id=$1
rm -f $D/pull_done.flag
for i in $(seq 1 720); do
  s=$($V show instances --raw 2>/dev/null | python3 -c "
import sys, json
r = [x for x in json.load(sys.stdin) if x['id'] == $id]
r = r[0] if r else {}
print(r.get('actual_status'), r.get('ssh_host'), r.get('ssh_port'))
")
  echo "$(date '+%F %T') $s" >> $D/vast_wait.log
  case "$s" in running*) break;; esac
  sleep 60
done
set -- $s
HOST=$2; PORT=$3
SSH="ssh -i $HOME/.ssh/id_ed25519_vast -p $PORT -o StrictHostKeyChecking=accept-new -o BatchMode=yes"
for i in $(seq 1 30); do $SSH root@$HOST true 2>/dev/null && break; sleep 10; done
echo "$(date '+%F %T') ssh ok, pulling" >> $D/vast_wait.log
DST=$D/remote_results
mkdir -p $DST/logs $DST/runs $DST/toon
rsync -az -e "$SSH" root@$HOST:~/csc490/logs/ $DST/logs/ >> $D/vast_wait.log 2>&1
rsync -az -e "$SSH" --include='*/' --include='config.json' --include='last.pth' --include='best.pth' --exclude='*' root@$HOST:~/csc490/rtx4900/runs/ $DST/runs/ >> $D/vast_wait.log 2>&1
for d in toon_out_test2 toon_out_train_a toon_out_train_b; do
  rsync -az -e "$SSH" --exclude='_tmp' root@$HOST:~/csc490/$d/ $DST/toon/$d/ >> $D/vast_wait.log 2>&1
done
echo "$(date '+%F %T') pull done" >> $D/vast_wait.log
date '+%F %T' > $D/pull_done.flag
