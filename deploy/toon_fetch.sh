#!/usr/bin/env bash
# Run on the rented machine (ssh ... 'bash -s' < toon_fetch.sh): clone ToonCrafter (Apache-2.0) and show what its environment needs. No GPU use.
set -e
cd ~/csc490
[ -d tooncrafter ] || git clone -q --depth 1 https://github.com/ToonCrafter/ToonCrafter tooncrafter
cd tooncrafter
echo "commit: $(git log -1 --format=%H)"
echo "--- requirements.txt"; cat requirements.txt
echo "--- scripts"; ls scripts 2>/dev/null | head; ls
