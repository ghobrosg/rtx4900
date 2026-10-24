#!/usr/bin/env bash
# Pull the ToonCrafter test outputs (second attempt folder) from the helper, with retries; report how many complete triplets (gt, pred7, pred8) arrived and their levels.
D=/mnt/c/Users/Adriana/Documents/School/CSC490
SSH="ssh -i $HOME/.ssh/id_ed25519_vast -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ServerAliveInterval=15 -p 53025"
H=root@38.49.42.120
DST=$D/remote_results/toon/toon_out_test2
mkdir -p $DST
for t in 1 2 3 4 5 6; do rsync -az --partial --exclude=_tmp -e "$SSH" $H:/root/s_toon_out_test2b/ $DST/ && break; echo "retry $t"; sleep 8; done
n=0; for d in $DST/*/; do [ -f "$d/gt.png" ] && [ -f "$d/pred7.png" ] && [ -f "$d/pred8.png" ] && n=$((n+1)); done
echo "complete triplets: $n"
