#!/usr/bin/env bash
# Pull what arrived on the helper instance (/root/s_*) into CSC490/remote_results (direct port).
D=/mnt/c/Users/Adriana/Documents/School/CSC490
SSH="ssh -i $HOME/.ssh/id_ed25519_vast -o StrictHostKeyChecking=accept-new -o BatchMode=yes -p 53025"
H=root@38.49.42.120
DST=$D/remote_results
mkdir -p $DST/logs $DST/runs $DST/toon
rsync -az -e "$SSH" $H:/root/s_logs/ $DST/logs/
for n in AMT-S_gan_a003_s1 AMT-S_gan_a003_s2 AMT-L_gan_a003_s0; do
  mkdir -p $DST/runs/$n
  rsync -az -e "$SSH" $H:/root/s_$n/ $DST/runs/$n/
done
for d in toon_out_train_a toon_out_train_b toon_out_test2; do
  mkdir -p $DST/toon/$d
  rsync -az -e "$SSH" $H:/root/s_$d/ $DST/toon/$d/ 2>&1 | tail -1
done
echo "pulled"
ls $DST/runs/AMT-S_gan_a003_s1 $DST/runs/AMT-L_gan_a003_s0
for d in toon_out_train_a toon_out_train_b toon_out_test2; do echo "$d: $(ls $DST/toon/$d | wc -l) triplets"; done
