#!/usr/bin/env bash
# usage (from WSL): bash vast_copy_out2.sh SRC_ID DST_ID
# Second attempt: (1) attach the ssh key to the helper instance, (2) copy each wanted directory from the stopped SRC to a single-level destination under /root of DST (rsync cannot create nested missing parents).
V=/home/adriana/bin/vastai
src=$1; dst=$2
$V attach ssh $dst "$(cat $HOME/.ssh/id_ed25519_vast.pub)" 2>&1 | tail -2
i=0
for p in logs toon_out_test2 toon_out_train_a toon_out_train_b rtx4900/runs/AMT-S_gan_a003_s1 rtx4900/runs/AMT-S_gan_a003_s2 rtx4900/runs/AMT-L_gan_a003_s0; do
  name=$(basename $p)
  echo "== copy $p -> /root/s_$name/"
  $V copy $src:/root/csc490/$p/ $dst:/root/s_$name/ 2>&1 | tail -2
  sleep 20
done
