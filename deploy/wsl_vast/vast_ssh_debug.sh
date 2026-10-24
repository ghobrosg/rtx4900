#!/usr/bin/env bash
# Diagnose the ssh connection to the helper instance (direct port).
ssh -v -i $HOME/.ssh/id_ed25519_vast -o ConnectTimeout=20 -o StrictHostKeyChecking=accept-new -o BatchMode=yes -p 53025 root@38.49.42.120 true 2>&1 | grep -v -E "^(Welcome|Have fun)" | tail -14
echo "--- execute"
/home/adriana/bin/vastai execute 57370352 'du -sh /root/s_*' 2>&1 | tail -12
