#!/usr/bin/env bash
# Run from WSL on the local machine: uploads the section 68 stage-1 selections and scripts to the rented machine (no data, no weights).
D=/mnt/c/Users/Adriana/Documents/School/CSC490
SSHO="-i $HOME/.ssh/id_ed25519_vast -o BatchMode=yes"
ssh $SSHO -p 16260 root@ssh1.vast.ai 'mkdir -p ~/csc490/sel' 2>&1 | grep -v -E "^(Welcome|Have fun)"
scp $SSHO -P 16260 $D/scratch_sel/sel_test2.json $D/scratch_sel/sel_train_a.json $D/scratch_sel/sel_train_b.json root@ssh1.vast.ai:csc490/sel/ 2>&1 | grep -v -E "^(Welcome|Have fun)"
scp $SSHO -P 16260 $D/rtx4900/scripts/diagnostics/toon_baseline_split.py root@ssh1.vast.ai:csc490/tooncrafter/ 2>&1 | grep -v -E "^(Welcome|Have fun)"
scp $SSHO -P 16260 $D/rtx4900/deploy/toon_stage1.sh root@ssh1.vast.ai:csc490/rtx4900/deploy/ 2>&1 | grep -v -E "^(Welcome|Have fun)"
ssh $SSHO -p 16260 root@ssh1.vast.ai 'ls ~/csc490/sel; ls ~/csc490/tooncrafter/toon_baseline_split.py ~/csc490/rtx4900/deploy/toon_stage1.sh' 2>&1 | grep -v -E "^(Welcome|Have fun)"
