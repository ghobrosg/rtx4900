#!/usr/bin/env bash
# Retrying pull from the helper (the connection dropped once): runs, logs, ToonCrafter halves; also asks Vast again for toon_out_test2 (it did not arrive the first time).
D=/mnt/c/Users/Adriana/Documents/School/CSC490
SSH="ssh -i $HOME/.ssh/id_ed25519_vast -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ServerAliveInterval=15 -p 53025"
H=root@38.49.42.120
DST=$D/remote_results
V=/home/adriana/bin/vastai
$V copy 57127330:/root/csc490/toon_out_test2/ 57370352:/root/s_toon_out_test2/ 2>&1 | tail -1
pull() { src=$1; dst=$2; mkdir -p $dst; for t in 1 2 3 4 5 6; do rsync -az --partial -e "$SSH" $H:$src $dst/ && return 0; echo "retry $t for $src"; sleep 8; done; return 1; }
pull /root/s_logs/ $DST/logs
for n in AMT-S_gan_a003_s1 AMT-S_gan_a003_s2 AMT-L_gan_a003_s0; do pull /root/s_$n/ $DST/runs/$n; done
for d in toon_out_train_a toon_out_train_b; do pull /root/s_$d/ $DST/toon/$d; done
echo "pull finished"
for n in AMT-S_gan_a003_s1 AMT-S_gan_a003_s2 AMT-L_gan_a003_s0; do ls -la $DST/runs/$n | awk '{print $5, $9}' | tail -3; done
for d in toon_out_train_a toon_out_train_b; do echo "$d: $(ls $DST/toon/$d | wc -l) triplets"; done
