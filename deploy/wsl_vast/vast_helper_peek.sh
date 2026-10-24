#!/usr/bin/env bash
# Shows whether the ToonCrafter test outputs arrived on the helper instance, and the Vast status messages of both instances.
SSH="ssh -i $HOME/.ssh/id_ed25519_vast -o ConnectTimeout=25 -o StrictHostKeyChecking=accept-new -o BatchMode=yes -p 53025 root@38.49.42.120"
$SSH 'cd /root && ls -d s_* ; echo "test2: $(ls s_toon_out_test2 2>/dev/null | grep -v _tmp | wc -l) triplets"; du -sh s_toon_out_test2 2>/dev/null' 2>&1 | grep -v -E "^(Welcome|Have fun)"
/home/adriana/bin/vastai show instances --raw 2>&1 | python3 -c "
import sys, json
for x in json.loads(sys.stdin.read()):
    print(x['id'], x.get('actual_status'), '|', str(x.get('status_msg'))[:300].replace('\n', ' | '))
"
