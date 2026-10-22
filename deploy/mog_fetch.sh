#!/usr/bin/env bash
# Run ON the rented machine (ssh ... 'bash -s' < mog_fetch.sh): fetch the MoG-VFI code (Apache-2.0, MCG-NJU) and show what its setup needs. Nothing is installed here; the output decides how to set it up. RESEARCH_LOG.md section 69.
cd ~/csc490
[ -d MoG ] || git clone --depth 1 https://github.com/MCG-NJU/MoG-VFI.git MoG 2>&1 | tail -2
cd MoG
git log -1 --format='commit %H %ad' 2>/dev/null
echo "--- install.sh"; cat install.sh 2>/dev/null | head -30
echo "--- scripts/run_ani.sh"; cat scripts/run_ani.sh 2>/dev/null | head -30
echo "--- layout"; ls
echo "--- prompts"; ls prompts 2>/dev/null | head
df -h ~ | tail -1
